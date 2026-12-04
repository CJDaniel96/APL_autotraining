"""Evaluate BiCov predictions at image level and, when masks exist, pixel level."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

NORMAL_NAMES = {"ok", "good", "normal", "pass"}
ANOMALY_NAMES = {"ng", "bad", "defect", "defects", "damage", "crack", "anomaly"}
PIXEL_BINS = 65536


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-column", default="decision_score")
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help="Optional CSV with path/file plus y_true or label. Otherwise labels are inferred from folders.",
    )
    parser.add_argument("--mask-dir", type=Path, default=None)
    parser.add_argument("--map-column", default="region_map_path")
    parser.add_argument("--pro-fpr-limit", type=float, default=0.30)
    return parser.parse_args()


def normalize_label(value: object) -> int:
    if isinstance(value, (int, np.integer, bool)):
        return int(value)
    if isinstance(value, float) and np.isfinite(value):
        return int(value)
    text = str(value).strip().lower()
    if text in NORMAL_NAMES or text in {"0", "false"}:
        return 0
    if text in ANOMALY_NAMES or text in {"1", "true"}:
        return 1
    raise ValueError(f"unknown label: {value!r}")


def infer_label(path: Path) -> int:
    names = {part.lower() for part in path.parts}
    if names & NORMAL_NAMES:
        return 0
    if names & ANOMALY_NAMES:
        return 1
    raise ValueError(
        f"cannot infer OK/NG label from {path}; provide --labels-csv instead"
    )


def attach_labels(frame: pd.DataFrame, label_csv: Path | None) -> pd.DataFrame:
    output = frame.copy()
    if label_csv is None:
        output["y_true"] = [
            infer_label(Path(value)) for value in output["path"]
        ]
        return output
    labels = pd.read_csv(label_csv)
    label_column = "y_true" if "y_true" in labels.columns else "label"
    if label_column not in labels.columns:
        raise KeyError("labels CSV must contain y_true or label")
    key = (
        "path"
        if "path" in labels.columns and "path" in output.columns
        else "file"
    )
    if key not in labels.columns or key not in output.columns:
        raise KeyError(
            "labels CSV and predictions need a shared path or file column"
        )
    lookup = {}
    for row in labels.itertuples(index=False):
        value = getattr(row, key)
        normalized_key = (
            str(Path(str(value)).resolve()) if key == "path" else str(value)
        )
        label = normalize_label(getattr(row, label_column))
        if normalized_key in lookup and lookup[normalized_key] != label:
            raise ValueError(f"conflicting labels for {normalized_key}")
        lookup[normalized_key] = label
    resolved = []
    for value in output[key].tolist():
        normalized_key = (
            str(Path(str(value)).resolve()) if key == "path" else str(value)
        )
        if normalized_key not in lookup:
            raise KeyError(f"missing label for {value}")
        resolved.append(lookup[normalized_key])
    output["y_true"] = resolved
    return output


def confusion(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, int]:
    return {
        "tp": int(np.sum((prediction == 1) & (y_true == 1))),
        "tn": int(np.sum((prediction == 0) & (y_true == 0))),
        "fp_overkill": int(np.sum((prediction == 1) & (y_true == 0))),
        "fn_underkill": int(np.sum((prediction == 0) & (y_true == 1))),
    }


def minimum_error(
    y_true: np.ndarray, scores: np.ndarray
) -> tuple[float, dict[str, int]]:
    candidates = list(np.unique(scores))
    candidates.append(math.nextafter(float(np.max(scores)), math.inf))
    best = None
    for threshold in candidates:
        counts = confusion(y_true, (scores >= threshold).astype(np.int64))
        errors = counts["fp_overkill"] + counts["fn_underkill"]
        rank = (errors, counts["fn_underkill"], -float(threshold))
        if best is None or rank < best[0]:
            best = (rank, float(threshold), counts)
    assert best is not None
    return best[1], best[2]


def image_metrics(frame: pd.DataFrame, score_column: str) -> dict[str, object]:
    if score_column not in frame.columns:
        raise KeyError(f"score column not found: {score_column}")
    y_true = frame["y_true"].to_numpy(dtype=np.int64)
    scores = frame[score_column].to_numpy(dtype=np.float64)
    if np.unique(y_true).size != 2:
        raise ValueError("image AUROC/AUPR require both OK and NG images")
    threshold, counts = minimum_error(y_true, scores)
    ok_scores = scores[y_true == 0]
    zero_fp_threshold = math.nextafter(float(np.max(ok_scores)), math.inf)
    zero_fp_prediction = (scores >= zero_fp_threshold).astype(np.int64)
    zero_fp_counts = confusion(y_true, zero_fp_prediction)
    metrics = {
        "count": int(len(frame)),
        "ok_count": int(np.sum(y_true == 0)),
        "ng_count": int(np.sum(y_true == 1)),
        "auroc": float(roc_auc_score(y_true, scores)),
        "aupr": float(average_precision_score(y_true, scores)),
        "minimum_error_threshold": threshold,
        "minimum_total_errors": counts["fp_overkill"] + counts["fn_underkill"],
        **counts,
        "zero_fp_threshold": zero_fp_threshold,
        "zero_fp_detected": zero_fp_counts["tp"],
        "zero_fp_total_ng": int(np.sum(y_true == 1)),
    }
    if "decision_threshold" in frame.columns:
        model_thresholds = (
            pd.to_numeric(frame["decision_threshold"], errors="coerce")
            .dropna()
            .to_numpy(dtype=np.float64)
        )
        unique_thresholds = np.unique(model_thresholds)
        if unique_thresholds.size > 1:
            raise ValueError(
                "predictions contain multiple decision_threshold values: "
                f"{unique_thresholds.tolist()}"
            )
        if unique_thresholds.size == 1:
            model_threshold = float(unique_thresholds[0])
            model_counts = confusion(
                y_true, (scores >= model_threshold).astype(np.int64)
            )
            metrics.update(
                {
                    "model_threshold": model_threshold,
                    "model_total_errors": (
                        model_counts["fp_overkill"]
                        + model_counts["fn_underkill"]
                    ),
                    "model_accuracy": float(
                        (model_counts["tp"] + model_counts["tn"]) / len(frame)
                    ),
                    **{
                        f"model_{key}": value
                        for key, value in model_counts.items()
                    },
                }
            )
    return metrics


def find_mask(mask_root: Path, image_path: Path) -> Path | None:
    stems = (image_path.stem, f"{image_path.stem}_mask")
    candidates = []
    for stem in stems:
        for extension in (".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"):
            candidates.extend(mask_root.rglob(f"{stem}{extension}"))
    unique = sorted({path.resolve() for path in candidates})
    if len(unique) > 1:
        exact_mask = [
            path for path in unique if path.stem == f"{image_path.stem}_mask"
        ]
        if len(exact_mask) == 1:
            return exact_mask[0]
        raise ValueError(f"multiple masks found for {image_path}: {unique}")
    return unique[0] if unique else None


def load_mask(mask_path: Path, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(mask_path) as opened:
        mask = np.asarray(
            opened.convert("L").resize(
                (shape[1], shape[0]), Image.Resampling.NEAREST
            )
        )
    return mask > 0


def histogram_metrics(
    positive: np.ndarray, negative: np.ndarray
) -> tuple[float, float]:
    tp = np.cumsum(positive[::-1], dtype=np.float64)
    fp = np.cumsum(negative[::-1], dtype=np.float64)
    positives = max(float(positive.sum()), 1.0)
    negatives = max(float(negative.sum()), 1.0)
    recall = tp / positives
    fpr = fp / negatives
    roc_auc = float(np.trapezoid(np.r_[0.0, recall], np.r_[0.0, fpr]))
    precision = tp / np.maximum(tp + fp, 1.0)
    average_precision = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return roc_auc, average_precision


def compute_aupro(
    predictions: list[np.ndarray], masks: list[np.ndarray], fpr_limit: float
) -> float:
    try:
        import torch
        from anomalib.metrics.aupro import _AUPRO
    except ImportError as exc:
        raise RuntimeError(
            "Pixel AU-PRO requires PyTorch and Anomalib. Run uv sync --locked from the project root."
        ) from exc
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds = (
        torch.from_numpy(np.stack(predictions)).unsqueeze(1).float().to(device)
    )
    targets = torch.from_numpy(np.stack(masks)).unsqueeze(1).bool().to(device)
    metric = _AUPRO(fpr_limit=fpr_limit).to(device)
    value = float(metric(preds, targets).item())
    del preds, targets, metric
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return value


def pixel_metrics(
    frame: pd.DataFrame,
    mask_root: Path,
    map_column: str,
    pro_fpr_limit: float,
) -> dict[str, object]:
    if map_column not in frame.columns:
        raise KeyError(f"map column not found: {map_column}")
    map_paths = [Path(value) for value in frame[map_column].tolist()]
    minimum = math.inf
    maximum = -math.inf
    for path in map_paths:
        value = np.load(path, allow_pickle=False)
        minimum = min(minimum, float(np.min(value)))
        maximum = max(maximum, float(np.max(value)))
    scale = max(maximum - minimum, np.finfo(np.float32).eps)
    positive = np.zeros(PIXEL_BINS, dtype=np.int64)
    negative = np.zeros(PIXEL_BINS, dtype=np.int64)
    anomaly_predictions: list[np.ndarray] = []
    anomaly_masks: list[np.ndarray] = []
    mask_manifest = []

    for record, map_path in zip(frame.itertuples(index=False), map_paths):
        anomaly_map = np.asarray(
            np.load(map_path, allow_pickle=False), dtype=np.float32
        )
        image_path = Path(str(record.path))
        mask_path = find_mask(mask_root, image_path)
        if int(record.y_true) == 1 and mask_path is None:
            raise FileNotFoundError(f"NG mask not found for {image_path}")
        mask = (
            np.zeros(anomaly_map.shape, dtype=bool)
            if mask_path is None
            else load_mask(mask_path, anomaly_map.shape)
        )
        indices = np.floor(
            np.clip((anomaly_map.reshape(-1) - minimum) / scale, 0.0, 1.0)
            * (PIXEL_BINS - 1)
        ).astype(np.int32)
        flat_mask = mask.reshape(-1)
        positive += np.bincount(indices[flat_mask], minlength=PIXEL_BINS)
        negative += np.bincount(indices[~flat_mask], minlength=PIXEL_BINS)
        if int(record.y_true) == 1:
            anomaly_predictions.append(anomaly_map)
            anomaly_masks.append(mask.astype(np.uint8))
        mask_manifest.append(
            {
                "image": str(image_path),
                "mask": None if mask_path is None else str(mask_path),
            }
        )
    auroc, aupr = histogram_metrics(positive, negative)
    return {
        "auroc": auroc,
        "aupr": aupr,
        "au_pro": compute_aupro(
            anomaly_predictions, anomaly_masks, pro_fpr_limit
        ),
        "pro_fpr_limit": pro_fpr_limit,
        "positive_pixels": int(positive.sum()),
        "negative_pixels": int(negative.sum()),
        "histogram_bins": PIXEL_BINS,
        "global_map_min": minimum,
        "global_map_max": maximum,
        "mask_manifest": mask_manifest,
    }


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.predictions.resolve())
    frame = attach_labels(
        frame, None if args.labels_csv is None else args.labels_csv.resolve()
    )
    metrics: dict[str, object] = {
        "predictions": str(args.predictions.resolve()),
        "score_column": args.score_column,
        "image_level": image_metrics(frame, args.score_column),
        "pixel_level": None,
    }
    if args.mask_dir is not None:
        metrics["pixel_level"] = pixel_metrics(
            frame,
            args.mask_dir.resolve(),
            args.map_column,
            args.pro_fpr_limit,
        )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
