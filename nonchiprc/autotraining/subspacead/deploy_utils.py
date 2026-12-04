import json
import logging
import pickle
import random
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve

from subspacead.config import parse_grouped_layers, parse_layer_indices
from subspacead.core.patching import process_image_patched
from subspacead.post_process.scoring import calculate_anomaly_scores, post_process_map
from subspacead.post_process.specular import (
    filter_specular_anomalies,
    specular_mask_torch,
)
from subspacead.utils.common import min_max_norm, topk_mean

ARTIFACT_FORMAT = "subspacead_pca_artifact"
ARTIFACT_VERSION = 1
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
NORMAL_DIR_NAMES = {"good", "normal", "ok", "pass"}
ANOMALY_DIR_NAMES = {
    "ng",
    "bad",
    "defect",
    "defects",
    "damage",
    "crack",
    "anomaly",
}


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def safe_name(value, fallback="artifact"):
    s = str(value).strip().replace("\\", "/").rstrip("/")
    s = s.split("/")[-1] if s else fallback
    s = "".join("_" if c in '<>:"/\\|?*' else c for c in s)
    s = "_".join(s.split())
    return s or fallback


def args_to_dict(args):
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def namespace_from_config(config: dict):
    return SimpleNamespace(**config)


def apply_runtime_defaults(args):
    defaults = {
        "patch_size": None,
        "patch_overlap": 0.0,
        "batch_size": 1,
        "image_res": 256,
        "layers": "-12,-13,-14,-15,-16,-17,-18",
        "agg_method": "mean",
        "grouped_layers": None,
        "docrop": False,
        "use_clahe": False,
        "dino_saliency_layer": 6,
        "bg_mask_method": None,
        "mask_threshold_method": "percentile",
        "percentile_threshold": 0.15,
        "score_method": "reconstruction",
        "drop_k": 0,
        "img_score_agg": "mtop1p",
        "use_specular_filter": False,
        "specular_tau": 0.6,
    }
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    return args


def get_layers(args):
    layers = parse_layer_indices(args.layers)
    grouped_layers = (
        parse_grouped_layers(args.grouped_layers)
        if args.agg_method == "group"
        else []
    )
    return layers, grouped_layers


def list_image_paths(path, recursive=True):
    root = Path(path)
    if root.is_file():
        return [str(root)] if root.suffix.lower() in IMAGE_EXTENSIONS else []
    if not root.exists():
        return []

    iterator = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        str(p)
        for p in iterator
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def collect_train_paths(dataset_path=None, category=None, train_dir=None):
    if train_dir:
        return list_image_paths(train_dir, recursive=True)

    if not dataset_path:
        return []

    root = Path(dataset_path)
    candidates = []
    if category:
        candidates.append(root / category / "train" / "good")
    candidates.extend(
        [
            root / "train" / "good",
            root / "train_jpg",
            root / "train",
        ]
    )
    for candidate in candidates:
        paths = list_image_paths(candidate, recursive=True)
        if paths:
            return paths
    return []


def collect_test_paths(dataset_path=None, category=None, input_path=None):
    if input_path:
        return list_image_paths(input_path, recursive=True)

    if not dataset_path:
        return []

    root = Path(dataset_path)
    candidates = []
    if category:
        candidates.append(root / category / "test")
    candidates.extend([root / "test_jpg", root / "test"])
    for candidate in candidates:
        paths = list_image_paths(candidate, recursive=True)
        if paths:
            return paths
    return []


def discover_categories(dataset_path):
    root = Path(dataset_path)
    if not root.exists():
        return []
    excluded = {
        "split_csv",
        "result",
        "results",
        "train",
        "test",
        "train_jpg",
        "test_jpg",
    }
    categories = []
    for child in root.iterdir():
        if child.is_dir() and child.name not in excluded:
            if (child / "train").exists() or (child / "test").exists():
                categories.append(child.name)
    return sorted(categories)


def infer_label_from_path(path):
    parts = {part.lower() for part in Path(path).parts}
    if parts & NORMAL_DIR_NAMES:
        return 0
    if parts & ANOMALY_DIR_NAMES:
        return 1
    return None


def image_score(anomaly_map, method):
    if method == "max":
        return float(np.max(anomaly_map))
    if method == "p99":
        return float(np.percentile(anomaly_map, 99))
    if method == "mtop5":
        return float(np.mean(np.sort(anomaly_map.flatten())[-5:]))
    if method == "mtop1p":
        return topk_mean(anomaly_map, frac=0.01)
    return float(np.mean(anomaly_map))


def _saliency_background_mask(saliency_maps, args):
    background_mask = np.zeros_like(saliency_maps, dtype=bool)
    for j, saliency_map in enumerate(saliency_maps):
        try:
            if args.mask_threshold_method == "percentile":
                threshold = np.percentile(
                    saliency_map, args.percentile_threshold * 100
                )
                background_mask[j] = saliency_map < threshold
            else:
                norm_mask = cv2.normalize(
                    saliency_map,
                    None,
                    0,
                    255,
                    cv2.NORM_MINMAX,
                    dtype=cv2.CV_8U,
                )
                _, binary_mask = cv2.threshold(
                    norm_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                background_mask[j] = binary_mask == 0
        except Exception as exc:
            logging.warning("Saliency mask failed for image %s: %s", j, exc)
    return background_mask


def _pca_normality_background_mask(tokens, anomaly_maps, h_p, w_p):
    threshold = 10.0
    kernel_size = 3
    border = 0.2
    grid_size = (h_p, w_p)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    background_mask = np.zeros_like(anomaly_maps, dtype=bool)
    mask_for_viz = np.zeros_like(anomaly_maps)

    for j in range(tokens.shape[0]):
        img_features = tokens[j].reshape(-1, tokens.shape[-1])
        try:
            pca = PCA(n_components=1, svd_solver="randomized")
            first_pc = pca.fit_transform(img_features.astype(np.float32))
            mask = first_pc > threshold
            mask_2d = mask.reshape(grid_size)

            h_start = int(grid_size[0] * border)
            h_end = int(grid_size[0] * (1 - border))
            w_start = int(grid_size[1] * border)
            w_end = int(grid_size[1] * (1 - border))
            center = mask_2d[h_start:h_end, w_start:w_end]

            if center.sum() <= center.size * 0.35:
                mask = -first_pc > threshold
                mask_2d = mask.reshape(grid_size)

            mask_processed = cv2.dilate(
                mask_2d.astype(np.uint8), kernel
            ).astype(bool)
            mask_processed = cv2.morphologyEx(
                mask_processed.astype(np.uint8), cv2.MORPH_CLOSE, kernel
            ).astype(bool)
            background_mask[j] = ~mask_processed
            mask_for_viz[j] = mask_processed.astype(np.float32)
        except Exception as exc:
            logging.warning(
                "PCA normality mask failed for image %s: %s", j, exc
            )

    return background_mask, mask_for_viz


def _apply_specular_filter(pil_img, anomaly_map, args, device):
    img_tensor = TF.to_tensor(pil_img).unsqueeze(0).to(device)
    _, _, conf = specular_mask_torch(img_tensor, tau=args.specular_tau)
    conf = torch.nn.functional.interpolate(
        conf,
        size=anomaly_map.shape,
        mode="bilinear",
        align_corners=False,
    )
    conf_map = conf.squeeze().detach().cpu().numpy()
    return filter_specular_anomalies(anomaly_map, conf_map).cpu().numpy()


def process_batch(
    pil_imgs, extractor, pca_params, args, h_p, w_p, feature_dim, device
):
    args = apply_runtime_defaults(args)

    if args.patch_size:
        anomaly_maps, saliency_maps = process_image_patched(
            pil_imgs, extractor, pca_params, args, h_p, w_p, feature_dim
        )
        if args.use_specular_filter:
            anomaly_maps = [
                _apply_specular_filter(img, anomaly_map, args, device)
                for img, anomaly_map in zip(pil_imgs, anomaly_maps)
            ]
        return anomaly_maps, saliency_maps

    layers, grouped_layers = get_layers(args)
    tokens, (actual_h, actual_w), saliency_maps = extractor.extract_tokens(
        pil_imgs,
        args.image_res,
        layers,
        args.agg_method,
        grouped_layers,
        args.docrop,
        use_clahe=args.use_clahe,
        dino_saliency_layer=args.dino_saliency_layer,
    )
    b, _, _, c = tokens.shape
    scores = calculate_anomaly_scores(
        tokens.reshape(b * actual_h * actual_w, c),
        pca_params,
        args.score_method,
        args.drop_k,
    )
    anomaly_maps = scores.reshape(b, actual_h, actual_w)
    mask_for_viz = None

    if args.bg_mask_method == "dino_saliency":
        background_mask = _saliency_background_mask(saliency_maps, args)
        anomaly_maps[background_mask] = 0.0
        mask_for_viz = saliency_maps
    elif args.bg_mask_method == "pca_normality":
        background_mask, mask_for_viz = _pca_normality_background_mask(
            tokens, anomaly_maps, actual_h, actual_w
        )
        anomaly_maps[background_mask] = 0.0

    final_maps = []
    for img, anomaly_map in zip(pil_imgs, anomaly_maps):
        final_map = post_process_map(anomaly_map, args.image_res)
        if args.use_specular_filter:
            final_map = _apply_specular_filter(img, final_map, args, device)
        final_maps.append(final_map)

    return final_maps, mask_for_viz


def score_paths(
    paths, extractor, pca_params, args, h_p, w_p, feature_dim, device
):
    rows = []
    for start in range(0, len(paths), args.batch_size):
        batch_paths = paths[start : start + args.batch_size]
        pil_imgs = [Image.open(path).convert("RGB") for path in batch_paths]
        anomaly_maps, _ = process_batch(
            pil_imgs, extractor, pca_params, args, h_p, w_p, feature_dim, device
        )
        for path, anomaly_map in zip(batch_paths, anomaly_maps):
            label = infer_label_from_path(path)
            rows.append(
                {
                    "path": str(path),
                    "file": Path(path).name,
                    "defect_type": Path(path).parent.name,
                    "y_true": label,
                    "score": image_score(anomaly_map, args.img_score_agg),
                    "anomaly_map": anomaly_map,
                }
            )
    return rows


def best_f1_threshold(y_true, y_score):
    y_true = np.asarray(y_true).astype(np.uint8)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.size == 0 or y_score.size == 0 or y_true.max() == y_true.min():
        return None, 0.0
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if thresholds.size == 0:
        return None, 0.0
    f1 = (2 * precision[:-1] * recall[:-1]) / np.clip(
        precision[:-1] + recall[:-1], 1e-12, None
    )
    index = int(np.nanargmax(f1))
    return float(thresholds[index]), float(f1[index])


def quantile_threshold_from_negatives(y_true, y_score, target_fpr=0.05):
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true is None:
        neg = y_score
    else:
        y_true = np.asarray(y_true)
        neg = y_score[y_true == 0]
    if neg.size == 0:
        return None
    q = np.clip(1.0 - float(target_fpr), 0.0, 1.0)
    return float(np.quantile(neg, q))


def calibrate_threshold(rows, mode, target_fpr):
    if not rows or mode == "none":
        return None, "none", {}

    scores = np.asarray([row["score"] for row in rows], dtype=np.float64)
    labels = [row.get("y_true") for row in rows]
    labeled = [label is not None for label in labels]

    if mode == "calib_pr" and all(labeled) and len(set(labels)) > 1:
        threshold, f1 = best_f1_threshold(labels, scores)
        return threshold, "calib_pr", {"calib_f1": f1}

    if all(labeled):
        threshold = quantile_threshold_from_negatives(
            labels, scores, target_fpr
        )
    else:
        threshold = quantile_threshold_from_negatives(None, scores, target_fpr)

    source = f"{mode}_quantile_fpr{target_fpr}"
    stats = {
        "score_min": float(np.min(scores)),
        "score_mean": float(np.mean(scores)),
        "score_max": float(np.max(scores)),
        "score_count": int(scores.size),
    }
    return threshold, source if threshold is not None else "none", stats


def create_artifact(category, pca_params, config, metadata):
    return {
        "format": ARTIFACT_FORMAT,
        "version": ARTIFACT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "category": category,
        "pca_params": pca_params,
        "config": config,
        "metadata": metadata,
    }


def save_artifact(artifact, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)

    metadata_path = path.with_suffix(path.suffix + ".json")
    metadata = {
        "format": artifact.get("format"),
        "version": artifact.get("version"),
        "created_at": artifact.get("created_at"),
        "category": artifact.get("category"),
        "config": artifact.get("config"),
        "metadata": artifact.get("metadata"),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    return path


def load_artifact(path):
    with open(path, "rb") as f:
        artifact = pickle.load(f)
    if artifact.get("format") != ARTIFACT_FORMAT:
        raise ValueError(
            f"Unsupported artifact format: {artifact.get('format')}"
        )
    return artifact


def save_anomaly_outputs(
    path, pil_img, anomaly_map, outdir, index, save_overlay=True
):
    outdir = Path(outdir)
    map_dir = outdir / "anomaly_maps"
    map_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{index:05d}_{safe_name(Path(path).stem)}"
    anomaly_norm = min_max_norm(anomaly_map)
    map_u8 = (anomaly_norm * 255).astype(np.uint8)
    map_path = map_dir / f"{stem}_map.png"
    Image.fromarray(map_u8).save(map_path)

    overlay_path = None
    if save_overlay:
        overlay_dir = outdir / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        img_np = np.array(
            pil_img.resize((anomaly_norm.shape[1], anomaly_norm.shape[0]))
        )
        if img_np.ndim == 2:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
        heatmap = cv2.applyColorMap(map_u8, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)
        overlay_path = overlay_dir / f"{stem}_overlay.png"
        Image.fromarray(overlay).save(overlay_path)

    return str(map_path), str(overlay_path) if overlay_path else None
