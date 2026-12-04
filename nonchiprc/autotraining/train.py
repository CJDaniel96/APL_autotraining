"""Train BiCov v2.3 from normal images and export one portable .bicov model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from bicov_subspacead import BiCovConfig, BiCovSubspaceAD
from bicov_v23.anchor_confirmed import AnchorConfirmedBiCovV2, AnchorConfirmedConfig
from bicov_v23.bundle import pack_bundle, pack_subspace_bundle
from subspacead.core.extractor import DEVICE, FeatureExtractor
from subspacead.core.pca import PCAModel
from subspacead.deploy_utils import create_artifact, save_artifact
from subspacead.post_process.scoring import (
    aggregate_image_score,
    calculate_anomaly_scores,
    post_process_map,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    known, _ = pre_parser.parse_known_args(argv)
    defaults = {}
    if known.config is not None:
        defaults = json.loads(known.config.read_text(encoding="utf-8"))
        if not isinstance(defaults, dict):
            raise TypeError("training config must be a JSON object")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=known.config)
    parser.add_argument(
        "--train-dir", type=Path, default=None, help="OK images only"
    )
    parser.add_argument("--backbone", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=None, help="Training output directory"
    )
    parser.add_argument("--model-name", default="bicov_v2_3.bicov")
    parser.add_argument("--category", default="default")
    parser.add_argument(
        "--training-backend",
        choices=("bicov_v2_3", "subspacead"),
        default="bicov_v2_3",
    )
    parser.add_argument("--shots", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-res", type=int, default=448)
    parser.add_argument("--layers", default="-5,-4,-3")
    parser.add_argument(
        "--agg-method", choices=("mean", "concat", "group"), default="mean"
    )
    parser.add_argument(
        "--grouped-layers",
        default=None,
        help="For group aggregation, for example '-5,-4:-3,-2'.",
    )
    parser.add_argument("--docrop", action="store_true")
    parser.add_argument("--use-clahe", action="store_true")
    parser.add_argument("--dino-saliency-layer", type=int, default=6)
    parser.add_argument("--pca-dim", type=int, default=None)
    parser.add_argument("--pca-ev", type=float, default=0.99)
    parser.add_argument("--whiten", action="store_true")
    parser.add_argument(
        "--score-method",
        choices=("reconstruction", "mahalanobis", "euclidean", "cosine"),
        default="reconstruction",
    )
    parser.add_argument("--drop-k", type=int, default=0)
    parser.add_argument(
        "--image-score-aggregation",
        choices=("max", "p99", "mtop5", "mtop1p", "mean"),
        default="mtop1p",
    )
    parser.add_argument(
        "--target-normal-fpr",
        type=float,
        default=0.05,
        help="Normal-only quantile used for references and the deployment threshold.",
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=None,
        help="Optional externally calibrated threshold. Test-label optima are not recommended.",
    )
    parser.add_argument(
        "--threshold-policy",
        choices=("fixed_one", "normal_quantile", "production_count_aware"),
        default="production_count_aware",
        help=(
            "Default production_count_aware uses pseudo OK below the configured split and "
            "LOO/OOF from that split (default: 8). fixed_one remains available for research reproduction."
        ),
    )
    parser.add_argument("--initial-threshold-split", type=int, default=8)
    parser.add_argument("--initial-threshold-min-support", type=int, default=1)
    parser.add_argument(
        "--initial-threshold-loo-max-count", type=int, default=30
    )
    parser.add_argument("--initial-threshold-oof-folds", type=int, default=5)
    parser.add_argument(
        "--initial-threshold-quantile", type=float, default=0.995
    )
    parser.add_argument("--initial-threshold-robust-k", type=float, default=5.0)
    parser.add_argument(
        "--initial-threshold-gap-search-quantile", type=float, default=0.5
    )
    parser.add_argument(
        "--initial-threshold-gap-min-ratio", type=float, default=3.0
    )
    parser.add_argument(
        "--initial-threshold-gap-min-sigma", type=float, default=2.0
    )
    parser.add_argument("--pseudo-count", type=int, default=32)
    parser.add_argument("--pseudo-brightness-delta", type=float, default=0.05)
    parser.add_argument("--pseudo-contrast-delta", type=float, default=0.05)
    parser.add_argument("--pseudo-noise-sigma", type=float, default=1.0)
    parser.add_argument("--pseudo-blur-prob", type=float, default=0.0)
    valid_keys = {action.dest for action in parser._actions}
    unknown = sorted(set(defaults) - valid_keys)
    if unknown:
        raise KeyError(f"unknown training config keys: {unknown}")
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    missing = [
        name
        for name in ("train_dir", "backbone", "output")
        if getattr(args, name) is None
    ]
    if missing:
        raise ValueError(
            "missing required training settings: " + ", ".join(missing)
        )
    return args


def parse_layers(value: str) -> list[int]:
    layers = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not layers:
        raise ValueError("at least one DINO layer is required")
    return layers


def parse_grouped_layers(value: str | None) -> list[list[int]]:
    if not value:
        return []
    return [parse_layers(group) for group in value.split(":")]


def list_images(root: Path) -> list[Path]:
    return sorted(
        path.resolve()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def select_supports(
    paths: list[Path], shots: int | None, seed: int
) -> list[Path]:
    if shots is None:
        return paths
    if shots <= 0:
        raise ValueError("--shots must be positive")
    if shots > len(paths):
        raise ValueError(
            f"requested {shots} shots but only {len(paths)} images exist"
        )
    rng = random.Random(seed)
    selected = rng.sample(paths, shots)
    return sorted(selected, key=lambda path: str(path).lower())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_support_features(
    paths: list[Path],
    extractor: FeatureExtractor,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    token_parts: list[np.ndarray] = []
    saliency_parts: list[np.ndarray] = []
    layers = parse_layers(args.layers)
    grouped_layers = parse_grouped_layers(args.grouped_layers)
    if args.agg_method == "group" and not grouped_layers:
        raise ValueError("--grouped-layers is required when --agg-method=group")
    for start in range(0, len(paths), args.batch_size):
        batch_paths = paths[start : start + args.batch_size]
        images: list[Image.Image] = []
        try:
            for path in batch_paths:
                with Image.open(path) as opened:
                    images.append(opened.convert("RGB"))
            tokens, _, saliency = extractor.extract_tokens(
                images,
                args.image_res,
                layers,
                args.agg_method,
                grouped_layers,
                args.docrop,
                use_clahe=args.use_clahe,
                dino_saliency_layer=args.dino_saliency_layer,
            )
            token_parts.append(np.asarray(tokens, dtype=np.float32))
            saliency_parts.append(np.asarray(saliency, dtype=np.float32))
        finally:
            for image in images:
                image.close()
        print(
            f"features {min(start + args.batch_size, len(paths))}/{len(paths)}",
            flush=True,
        )
    return np.concatenate(token_parts, axis=0), np.concatenate(
        saliency_parts, axis=0
    )


def fit_global_pca(
    tokens: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, object]:
    count, height, width, feature_dim = tokens.shape

    def feature_generator():
        for start in range(0, count, args.batch_size):
            yield tokens[start : start + args.batch_size].reshape(
                -1, feature_dim
            )

    model = PCAModel(k=args.pca_dim, ev=args.pca_ev, whiten=args.whiten)
    return model.fit(
        feature_generator,
        feature_dim,
        count * height * width,
        math.ceil(count / args.batch_size),
    )


def compute_global_scores(
    tokens: np.ndarray,
    pca_params: dict[str, object],
    args: argparse.Namespace,
) -> np.ndarray:
    output_scores: list[float] = []
    for start in range(0, len(tokens), args.batch_size):
        batch = tokens[start : start + args.batch_size]
        count, height, width, channels = batch.shape
        flat_scores = calculate_anomaly_scores(
            batch.reshape(count * height * width, channels),
            pca_params,
            args.score_method,
            args.drop_k,
        )
        patch_maps = np.asarray(flat_scores).reshape(count, height, width)
        for patch_map in patch_maps:
            anomaly_map = post_process_map(patch_map, args.image_res)
            output_scores.append(
                aggregate_image_score(anomaly_map, args.image_score_aggregation)
            )
    return np.asarray(output_scores, dtype=np.float64)


def top_fraction_mean(value: np.ndarray, fraction: float = 0.01) -> float:
    flat = np.asarray(value, dtype=np.float32).reshape(-1)
    count = max(1, int(np.ceil(flat.size * fraction)))
    return float(np.mean(np.partition(flat, -count)[-count:]))


def reverse_map_reference(model: BiCovSubspaceAD, tokens: np.ndarray) -> float:
    count = min(len(tokens), model.config.calibration_image_budget)
    indices = np.unique(np.linspace(0, len(tokens) - 1, count, dtype=np.int64))
    values = [
        top_fraction_mean(model.score(tokens[index]).anomaly_map)
        for index in indices
    ]
    reference = float(np.quantile(values, model.config.normal_quantile))
    return max(reference, model.config.epsilon)


def score_decision_tokens(
    tokens: np.ndarray,
    pca_params: dict[str, object],
    global_reference: float,
    reverse_model: BiCovSubspaceAD,
    anchor_model: AnchorConfirmedBiCovV2,
    args: argparse.Namespace,
) -> np.ndarray:
    global_scores = compute_global_scores(tokens, pca_params, args)
    output: list[float] = []
    for query_tokens, global_score in zip(tokens, global_scores):
        reverse = reverse_model.score(
            query_tokens,
            global_score=float(global_score),
            global_reference=global_reference,
        )
        anchor = anchor_model.score(
            query_tokens,
            reverse_ratio=reverse.reverse_ratio,
            global_score=float(global_score),
            global_reference=global_reference,
        )
        output.append(float(anchor.fused_score))
    return np.asarray(output, dtype=np.float64)


def fit_scoring_heads(
    tokens: np.ndarray,
    saliency: np.ndarray,
    args: argparse.Namespace,
    reference_quantile: float,
) -> tuple[
    dict[str, object],
    float,
    BiCovSubspaceAD,
    AnchorConfirmedBiCovV2,
]:
    pca_params = fit_global_pca(tokens, args)
    global_scores = compute_global_scores(tokens, pca_params, args)
    global_reference = max(
        float(np.quantile(global_scores, reference_quantile)), 1.0e-6
    )
    reverse_model = BiCovSubspaceAD(BiCovConfig()).fit(tokens)
    reverse_model.global_reference = global_reference
    anchor_model = AnchorConfirmedBiCovV2(AnchorConfirmedConfig()).fit(
        tokens, saliency
    )
    return pca_params, global_reference, reverse_model, anchor_model


def oof_splits(count: int, args: argparse.Namespace) -> list[np.ndarray]:
    indices = np.arange(count, dtype=np.int64)
    if count <= args.initial_threshold_loo_max_count:
        return [indices[index : index + 1] for index in range(count)]
    rng = np.random.default_rng(args.seed)
    shuffled = indices.copy()
    rng.shuffle(shuffled)
    fold_count = min(args.initial_threshold_oof_folds, count)
    return [part for part in np.array_split(shuffled, fold_count) if part.size]


def compute_oof_decision_scores(
    tokens: np.ndarray,
    saliency: np.ndarray,
    args: argparse.Namespace,
    reference_quantile: float,
) -> tuple[np.ndarray, np.ndarray, str, int]:
    splits = oof_splits(len(tokens), args)
    scores = np.empty(len(tokens), dtype=np.float64)
    global_ratios = np.empty(len(tokens), dtype=np.float64)
    all_indices = np.arange(len(tokens), dtype=np.int64)
    method = "loo" if len(splits) == len(tokens) else f"{len(splits)}fold_oof"
    for fold_index, held_out in enumerate(splits, start=1):
        train_indices = np.setdiff1d(all_indices, held_out, assume_unique=True)
        print(
            f"initial-threshold {method} fold {fold_index}/{len(splits)} "
            f"train={len(train_indices)} holdout={len(held_out)}",
            flush=True,
        )
        pca, global_reference, reverse, anchor = fit_scoring_heads(
            tokens[train_indices],
            saliency[train_indices],
            args,
            reference_quantile,
        )
        scores[held_out] = score_decision_tokens(
            tokens[held_out], pca, global_reference, reverse, anchor, args
        )
        global_ratios[held_out] = (
            compute_global_scores(tokens[held_out], pca, args)
            / global_reference
        )
    return scores, global_ratios, method, len(splits)


def compute_oof_global_ratio_scores(
    tokens: np.ndarray,
    args: argparse.Namespace,
    reference_quantile: float,
) -> tuple[np.ndarray, str, int]:
    """Score held-out OK images on the SubspaceAD ``global_ratio`` scale."""

    splits = oof_splits(len(tokens), args)
    ratios = np.empty(len(tokens), dtype=np.float64)
    all_indices = np.arange(len(tokens), dtype=np.int64)
    method = "loo" if len(splits) == len(tokens) else f"{len(splits)}fold_oof"
    for fold_index, held_out in enumerate(splits, start=1):
        train_indices = np.setdiff1d(all_indices, held_out, assume_unique=True)
        print(
            f"subspace-initial-threshold {method} fold {fold_index}/{len(splits)} "
            f"train={len(train_indices)} holdout={len(held_out)}",
            flush=True,
        )
        pca = fit_global_pca(tokens[train_indices], args)
        train_scores = compute_global_scores(tokens[train_indices], pca, args)
        reference = max(
            float(np.quantile(train_scores, reference_quantile)), 1.0e-6
        )
        ratios[held_out] = (
            compute_global_scores(tokens[held_out], pca, args) / reference
        )
    return ratios, method, len(splits)


def robust_score_stats(values: np.ndarray) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    robust_sigma = max(1.4826 * mad, np.finfo(np.float64).eps)
    return median, mad, robust_sigma


def gap_aware_initial_threshold(
    calibration_scores: np.ndarray,
    train_self_scores: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, str, dict[str, object]]:
    scores = np.sort(np.asarray(calibration_scores, dtype=np.float64))
    if scores.size == 0:
        raise ValueError("OOF calibration scores are empty")
    median, mad, robust_sigma = robust_score_stats(scores)
    probability = args.initial_threshold_quantile
    quantile_score = float(np.quantile(scores, probability))
    robust_score = float(
        median + args.initial_threshold_robust_k * robust_sigma
    )
    raw_threshold = min(quantile_score, robust_score)
    strategy = "min_quantile_robust"
    gap_details: dict[str, object] = {"detected": False}
    if scores.size >= 3:
        gaps = np.diff(scores)
        start = min(
            max(
                int(
                    math.floor(
                        len(gaps) * args.initial_threshold_gap_search_quantile
                    )
                ),
                0,
            ),
            len(gaps) - 1,
        )
        gap_index = start + int(np.argmax(gaps[start:]))
        gap_size = float(gaps[gap_index])
        positive = gaps[gaps > 0.0]
        median_gap = float(np.median(positive)) if positive.size else 0.0
        ratio_ok = gap_size >= args.initial_threshold_gap_min_ratio * max(
            median_gap, np.finfo(np.float64).eps
        )
        sigma_ok = (
            gap_size >= args.initial_threshold_gap_min_sigma * robust_sigma
        )
        detected = bool(ratio_ok and sigma_ok)
        gap_details = {
            "detected": detected,
            "index": int(gap_index),
            "left": float(scores[gap_index]),
            "right": float(scores[gap_index + 1]),
            "size": gap_size,
            "median_positive_gap": median_gap,
            "ratio_ok": bool(ratio_ok),
            "sigma_ok": bool(sigma_ok),
        }
        # v5: a gap among known OK scores is not an OK/NG boundary.
        # Keep this diagnostic, but never inflate the initial threshold from it.
        gap_details["applied"] = False
        gap_details["policy"] = "v5_gap_interpolation_disabled"
    train_max = (
        float(np.max(train_self_scores))
        if np.asarray(train_self_scores).size
        else None
    )
    threshold = raw_threshold
    if train_max is not None:
        threshold = max(threshold, train_max)
    threshold = min(threshold, float(scores[-1]))
    return (
        float(threshold),
        strategy,
        {
            "score_count": int(scores.size),
            "score_min": float(scores[0]),
            "score_max": float(scores[-1]),
            "score_median": median,
            "score_mad": mad,
            "score_robust_sigma": robust_sigma,
            "quantile": probability,
            "quantile_score": quantile_score,
            "robust_k": args.initial_threshold_robust_k,
            "robust_score": robust_score,
            "raw_threshold": raw_threshold,
            "train_self_max": train_max,
            "gap": gap_details,
            "scores": [float(value) for value in scores],
        },
    )


def generate_pseudo_ok_images(
    paths: list[Path], args: argparse.Namespace
) -> list[Image.Image]:
    rng = random.Random(args.seed + 100003)
    np_rng = np.random.default_rng(args.seed + 100003)
    images: list[Image.Image] = []
    for index in range(args.pseudo_count):
        source = paths[index % len(paths)]
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        brightness = 1.0 + rng.uniform(
            -args.pseudo_brightness_delta, args.pseudo_brightness_delta
        )
        contrast = 1.0 + rng.uniform(
            -args.pseudo_contrast_delta, args.pseudo_contrast_delta
        )
        image = ImageEnhance.Brightness(image).enhance(brightness)
        image = ImageEnhance.Contrast(image).enhance(contrast)
        array = np.asarray(image, dtype=np.float32)
        if args.pseudo_noise_sigma > 0.0:
            array += np_rng.normal(
                0.0, args.pseudo_noise_sigma, size=array.shape
            ).astype(np.float32)
        image = Image.fromarray(
            np.clip(array, 0.0, 255.0).astype(np.uint8), "RGB"
        )
        if args.pseudo_blur_prob > 0.0 and rng.random() < args.pseudo_blur_prob:
            image = image.filter(ImageFilter.GaussianBlur(radius=0.35))
        images.append(image)
    return images


def extract_pseudo_tokens(
    images: list[Image.Image],
    extractor: FeatureExtractor,
    args: argparse.Namespace,
) -> np.ndarray:
    token_parts: list[np.ndarray] = []
    layers = parse_layers(args.layers)
    grouped_layers = parse_grouped_layers(args.grouped_layers)
    for start in range(0, len(images), args.batch_size):
        batch = images[start : start + args.batch_size]
        tokens, _, _ = extractor.extract_tokens(
            batch,
            args.image_res,
            layers,
            args.agg_method,
            grouped_layers,
            args.docrop,
            use_clahe=args.use_clahe,
            dino_saliency_layer=args.dino_saliency_layer,
        )
        token_parts.append(np.asarray(tokens, dtype=np.float32))
    return np.concatenate(token_parts, axis=0)


def production_initial_threshold(
    support_paths: list[Path],
    tokens: np.ndarray,
    saliency: np.ndarray,
    extractor: FeatureExtractor,
    final_pca: dict[str, object],
    final_global_reference: float,
    final_reverse: BiCovSubspaceAD,
    final_anchor: AnchorConfirmedBiCovV2,
    train_self_scores: np.ndarray,
    reference_quantile: float,
    args: argparse.Namespace,
    pseudo_tokens: np.ndarray | None = None,
) -> tuple[float, str, str, dict[str, object]]:
    support_count = len(support_paths)
    common = {
        "policy": "production_count_aware",
        "support_count": support_count,
        "split": args.initial_threshold_split,
        "minimum_support": args.initial_threshold_min_support,
    }
    if support_count < args.initial_threshold_min_support:
        return (
            1.0,
            "production_insufficient_support_fallback_1.0",
            "insufficient",
            {
                **common,
                "method": "fixed_one_fallback",
                "reason": "support_count_below_minimum",
            },
        )
    if support_count >= args.initial_threshold_split:
        scores, global_ratios, method, fold_count = compute_oof_decision_scores(
            tokens, saliency, args, reference_quantile
        )
        threshold, strategy, details = gap_aware_initial_threshold(
            scores, train_self_scores, args
        )
        return (
            threshold,
            f"production_{method}_{strategy}",
            "oof_calibrated",
            {
                **common,
                "method": method,
                "fold_count": fold_count,
                "threshold_strategy": strategy,
                "global_ratio_calibration": {
                    "method": method,
                    "fold_count": fold_count,
                    "scores": [
                        float(value) for value in np.sort(global_ratios)
                    ],
                },
                **details,
            },
        )

    if pseudo_tokens is None:
        pseudo_images = generate_pseudo_ok_images(support_paths, args)
        try:
            pseudo_tokens = extract_pseudo_tokens(
                pseudo_images, extractor, args
            )
        finally:
            for image in pseudo_images:
                image.close()
    pseudo_scores = score_decision_tokens(
        pseudo_tokens,
        final_pca,
        final_global_reference,
        final_reverse,
        final_anchor,
        args,
    )
    probability = args.initial_threshold_quantile
    pseudo_quantile = float(np.quantile(pseudo_scores, probability))
    train_max = float(np.max(train_self_scores))
    threshold = max(pseudo_quantile, train_max)
    return (
        threshold,
        f"production_pseudo_ok_q{probability:.4f}",
        "provisional",
        {
            **common,
            "method": "pseudo_ok",
            "pseudo_count": len(pseudo_scores),
            "pseudo_quantile": probability,
            "pseudo_quantile_score": pseudo_quantile,
            "pseudo_score_min": float(np.min(pseudo_scores)),
            "pseudo_score_max": float(np.max(pseudo_scores)),
            "train_self_max": train_max,
            "augmentation": {
                "brightness_delta": args.pseudo_brightness_delta,
                "contrast_delta": args.pseudo_contrast_delta,
                "noise_sigma": args.pseudo_noise_sigma,
                "blur_probability": args.pseudo_blur_prob,
            },
            "scores": [float(value) for value in np.sort(pseudo_scores)],
        },
    )


def production_subspacead_threshold(
    support_paths: list[Path],
    tokens: np.ndarray,
    extractor: FeatureExtractor,
    final_pca: dict[str, object],
    final_global_reference: float,
    train_self_ratios: np.ndarray,
    reference_quantile: float,
    args: argparse.Namespace,
    pseudo_tokens: np.ndarray | None = None,
    oof_calibration: dict[str, object] | None = None,
) -> tuple[float, str, str, dict[str, object]]:
    """Select an initial threshold specifically for the ``global_ratio`` score."""

    support_count = len(support_paths)
    common = {
        "policy": "production_count_aware",
        "score_field": "global_ratio",
        "support_count": support_count,
        "split": args.initial_threshold_split,
        "minimum_support": args.initial_threshold_min_support,
    }
    if support_count < args.initial_threshold_min_support:
        return (
            1.0,
            "subspacead_insufficient_support_fallback_1.0",
            "insufficient",
            {
                **common,
                "method": "fixed_one_fallback",
                "reason": "support_count_below_minimum",
            },
        )
    if support_count >= args.initial_threshold_split:
        if oof_calibration is None:
            ratios, method, fold_count = compute_oof_global_ratio_scores(
                tokens, args, reference_quantile
            )
        else:
            ratios = np.asarray(oof_calibration["scores"], dtype=np.float64)
            method = str(oof_calibration["method"])
            fold_count = int(oof_calibration["fold_count"])
        threshold, strategy, details = gap_aware_initial_threshold(
            ratios, train_self_ratios, args
        )
        return (
            threshold,
            f"subspacead_production_{method}_{strategy}",
            "oof_calibrated",
            {
                **common,
                "method": method,
                "fold_count": fold_count,
                "threshold_strategy": strategy,
                **details,
            },
        )

    owns_pseudo_images = pseudo_tokens is None
    pseudo_images: list[Image.Image] = []
    if owns_pseudo_images:
        pseudo_images = generate_pseudo_ok_images(support_paths, args)
        try:
            pseudo_tokens = extract_pseudo_tokens(
                pseudo_images, extractor, args
            )
        finally:
            for image in pseudo_images:
                image.close()
    assert pseudo_tokens is not None
    pseudo_raw_scores = compute_global_scores(pseudo_tokens, final_pca, args)
    pseudo_ratios = pseudo_raw_scores / max(final_global_reference, 1.0e-6)
    probability = args.initial_threshold_quantile
    pseudo_quantile = float(np.quantile(pseudo_ratios, probability))
    train_max = float(np.max(train_self_ratios))
    threshold = max(pseudo_quantile, train_max)
    return (
        threshold,
        f"subspacead_production_pseudo_ok_q{probability:.4f}",
        "provisional",
        {
            **common,
            "method": "pseudo_ok",
            "pseudo_count": len(pseudo_ratios),
            "pseudo_quantile": probability,
            "pseudo_quantile_score": pseudo_quantile,
            "pseudo_score_min": float(np.min(pseudo_ratios)),
            "pseudo_score_max": float(np.max(pseudo_ratios)),
            "train_self_max": train_max,
            "scores": [float(value) for value in np.sort(pseudo_ratios)],
        },
    )


def train_subspace_only(
    args: argparse.Namespace,
    support_paths: list[Path],
    tokens: np.ndarray,
    extractor: FeatureExtractor,
    pca_params: dict[str, object],
    global_scores: np.ndarray,
    global_reference: float,
    quantile: float,
    protocol: str,
) -> Path:
    """Keep the existing PCA, fold splits and global-ratio threshold rules."""
    train_ratios = (
        np.asarray(global_scores, dtype=np.float64) / global_reference
    )
    if args.threshold_policy == "production_count_aware":
        threshold, source, confidence, details = (
            production_subspacead_threshold(
                support_paths,
                tokens,
                extractor,
                pca_params,
                global_reference,
                train_ratios,
                quantile,
                args,
            )
        )
    else:
        # This is the existing SubspaceAD policy for both non-production modes.
        threshold, source, confidence = (
            1.0,
            "normalized_global_ratio_1.0",
            "research_baseline",
        )
        details = {
            "policy": "normalized_global_ratio",
            "score_field": "global_ratio",
            "support_count": len(support_paths),
        }
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(f"invalid SubspaceAD threshold: {threshold}")
    _, height, width, feature_dim = tokens.shape
    global_config = {
        "model_ckpt": str(args.backbone.resolve()),
        "image_res": args.image_res,
        "patch_size": None,
        "patch_overlap": 0.0,
        "agg_method": args.agg_method,
        "layers": args.layers,
        "grouped_layers": parse_grouped_layers(args.grouped_layers)
        if args.agg_method == "group"
        else None,
        "docrop": args.docrop,
        "use_clahe": args.use_clahe,
        "dino_saliency_layer": args.dino_saliency_layer,
        "bg_mask_method": None,
        "mask_threshold_method": "percentile",
        "percentile_threshold": 0.15,
        "score_method": args.score_method,
        "drop_k": args.drop_k,
        "img_score_agg": args.image_score_aggregation,
        "use_specular_filter": False,
        "specular_tau": 0.6,
        "pca_dim": args.pca_dim,
        "pca_ev": args.pca_ev,
        "whiten": args.whiten,
        "k_shot": args.shots,
        "seed": args.seed,
        "threshold_policy": args.threshold_policy,
        "initial_threshold_split": args.initial_threshold_split,
        "initial_threshold_min_support": args.initial_threshold_min_support,
    }
    global_metadata = {
        "feature_dim": feature_dim,
        "h_p": height,
        "w_p": width,
        "train_count": len(support_paths),
        "train_paths": [str(p) for p in support_paths],
        "threshold": global_reference,
        "threshold_source": f"normal_only_quantile_q{quantile:.4f}",
        "threshold_stats": {
            "score_min": float(np.min(global_scores)),
            "score_mean": float(np.mean(global_scores)),
            "score_max": float(np.max(global_scores)),
            "score_count": int(global_scores.size),
        },
    }
    output_root = args.output.resolve()
    global_path = save_artifact(
        create_artifact(
            args.category, pca_params, global_config, global_metadata
        ),
        output_root / "artifacts" / "subspacead.pkl",
    )
    model_path = output_root / args.model_name
    if model_path.suffix.lower() != ".bicov":
        raise ValueError("--model-name must end with .bicov")
    pack_subspace_bundle(
        global_path,
        model_path,
        subspacead_threshold=float(threshold),
        threshold_source=source,
        threshold_metadata={"confidence": confidence, **details},
        protocol=protocol,
    )
    manifest = {
        "release": "Global SubspaceAD / BiCov v2.3 PCA",
        "training_backend": "subspacead",
        "skipped_heads": ["reverse", "anchor"],
        "protocol": protocol,
        "normal_only_training": True,
        "train_root": str(args.train_dir.resolve()),
        "support_count": len(support_paths),
        "support_images": [
            {"path": str(p), "sha256": sha256(p)} for p in support_paths
        ],
        "backbone": str(args.backbone.resolve()),
        "grid_shape": [height, width],
        "feature_dim": feature_dim,
        "global_reference": global_reference,
        "reverse_map_reference": None,
        "decision_threshold": float(threshold),
        "threshold_source": source,
        "threshold_confidence": confidence,
        "initial_threshold": details,
        "subspacead_threshold": float(threshold),
        "subspacead_threshold_source": source,
        "subspacead_threshold_confidence": confidence,
        "subspacead_initial_threshold": details,
        "normal_quantile_threshold_diagnostic": float(
            np.quantile(train_ratios, quantile)
        ),
        "model": str(model_path),
        "model_sha256": sha256(model_path),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (output_root / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved SubspaceAD-only model: {model_path}", flush=True)
    print(
        f"SubspaceAD global_ratio threshold: {threshold:.8f} ({source}; confidence={confidence})",
        flush=True,
    )
    return model_path


def train_with_args(
    args: argparse.Namespace, *, extractor: FeatureExtractor | None = None
) -> Path:
    """Train one model, optionally reusing a caller-owned DINO extractor."""
    if not 0.0 < args.target_normal_fpr < 0.5:
        raise ValueError("--target-normal-fpr must be between 0 and 0.5")
    if args.initial_threshold_split < 2:
        raise ValueError("--initial-threshold-split must be at least 2")
    if args.initial_threshold_min_support < 1:
        raise ValueError("--initial-threshold-min-support must be positive")
    if args.initial_threshold_min_support >= args.initial_threshold_split:
        raise ValueError(
            "--initial-threshold-min-support must be less than the split"
        )
    if args.initial_threshold_oof_folds < 2:
        raise ValueError("--initial-threshold-oof-folds must be at least 2")
    if not 0.0 < args.initial_threshold_quantile < 1.0:
        raise ValueError("--initial-threshold-quantile must be between 0 and 1")
    if args.pseudo_count <= 0:
        raise ValueError("--pseudo-count must be positive")
    train_root = args.train_dir.resolve()
    backbone = args.backbone.resolve()
    if not train_root.is_dir():
        raise NotADirectoryError(train_root)
    if not backbone.exists():
        raise FileNotFoundError(backbone)
    all_paths = list_images(train_root)
    if not all_paths:
        raise RuntimeError(f"no training images found: {train_root}")
    support_paths = select_supports(all_paths, args.shots, args.seed)

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_root = args.output.resolve()
    artifact_root = output_root / "artifacts"
    output_root.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)
    protocol = (
        f"{args.shots}-shot (seed={args.seed})"
        if args.shots is not None
        else f"full-shot ({len(support_paths)} supports)"
    )
    print(
        f"device={DEVICE}; protocol={protocol}; train={train_root}; backbone={backbone}",
        flush=True,
    )

    if extractor is None:
        extractor = FeatureExtractor(str(backbone))
    tokens, saliency = extract_support_features(support_paths, extractor, args)
    _, grid_height, grid_width, feature_dim = tokens.shape

    print("fitting Global SubspaceAD PCA", flush=True)
    pca_params = fit_global_pca(tokens, args)
    global_scores = compute_global_scores(tokens, pca_params, args)
    quantile = 1.0 - args.target_normal_fpr
    global_reference = max(float(np.quantile(global_scores, quantile)), 1.0e-6)

    if getattr(args, "training_backend", "bicov_v2_3") == "subspacead":
        print(
            "SubspaceAD-only training: PCA/global_ratio; skipping Reverse/Anchor heads",
            flush=True,
        )
        return train_subspace_only(
            args,
            support_paths,
            tokens,
            extractor,
            pca_params,
            global_scores,
            global_reference,
            quantile,
            protocol,
        )

    print("fitting Reverse Coverage", flush=True)
    reverse_model = BiCovSubspaceAD(BiCovConfig()).fit(tokens)
    reverse_model.global_reference = global_reference
    map_reference = reverse_map_reference(reverse_model, tokens)

    print("fitting Anchor Confirmation", flush=True)
    anchor_model = AnchorConfirmedBiCovV2(AnchorConfirmedConfig()).fit(
        tokens, saliency
    )

    normal_decision_scores = score_decision_tokens(
        tokens,
        pca_params,
        global_reference,
        reverse_model,
        anchor_model,
        args,
    )
    learned_threshold = float(np.quantile(normal_decision_scores, quantile))
    shared_pseudo_tokens: np.ndarray | None = None
    if (
        args.threshold_policy == "production_count_aware"
        and args.initial_threshold_min_support
        <= len(support_paths)
        < args.initial_threshold_split
    ):
        pseudo_images = generate_pseudo_ok_images(support_paths, args)
        try:
            shared_pseudo_tokens = extract_pseudo_tokens(
                pseudo_images, extractor, args
            )
        finally:
            for image in pseudo_images:
                image.close()
    if args.decision_threshold is not None:
        decision_threshold = float(args.decision_threshold)
        threshold_source = "command_line_external_calibration"
        threshold_confidence = "external"
        initial_threshold_details = {
            "policy": "external",
            "support_count": len(support_paths),
        }
    elif args.threshold_policy == "production_count_aware":
        (
            decision_threshold,
            threshold_source,
            threshold_confidence,
            initial_threshold_details,
        ) = production_initial_threshold(
            support_paths,
            tokens,
            saliency,
            extractor,
            pca_params,
            global_reference,
            reverse_model,
            anchor_model,
            normal_decision_scores,
            quantile,
            args,
            shared_pseudo_tokens,
        )
    elif args.threshold_policy == "fixed_one":
        decision_threshold = 1.0
        threshold_source = "fixed_normalized_ratio_1.0_no_test_label"
        threshold_confidence = "research_baseline"
        initial_threshold_details = {
            "policy": "fixed_one",
            "support_count": len(support_paths),
        }
    else:
        decision_threshold = learned_threshold
        threshold_source = f"normal_only_quantile_q{quantile:.4f}"
        threshold_confidence = "in_sample_normal_quantile"
        initial_threshold_details = {
            "policy": "normal_quantile",
            "support_count": len(support_paths),
            "quantile": quantile,
            "score_count": len(normal_decision_scores),
        }
    if not np.isfinite(decision_threshold) or decision_threshold <= 0.0:
        raise ValueError(f"invalid decision threshold: {decision_threshold}")

    train_global_ratios = (
        np.asarray(global_scores, dtype=np.float64) / global_reference
    )
    if args.threshold_policy == "production_count_aware":
        (
            subspacead_threshold,
            subspacead_threshold_source,
            subspacead_threshold_confidence,
            subspacead_threshold_details,
        ) = production_subspacead_threshold(
            support_paths,
            tokens,
            extractor,
            pca_params,
            global_reference,
            train_global_ratios,
            quantile,
            args,
            shared_pseudo_tokens,
            initial_threshold_details.get("global_ratio_calibration"),
        )
    else:
        subspacead_threshold = 1.0
        subspacead_threshold_source = "normalized_global_ratio_1.0"
        subspacead_threshold_confidence = "research_baseline"
        subspacead_threshold_details = {
            "policy": "normalized_global_ratio",
            "score_field": "global_ratio",
            "support_count": len(support_paths),
        }
    if not np.isfinite(subspacead_threshold) or subspacead_threshold <= 0.0:
        raise ValueError(
            f"invalid SubspaceAD threshold: {subspacead_threshold}"
        )

    global_config = {
        "model_ckpt": str(backbone),
        "image_res": args.image_res,
        "patch_size": None,
        "patch_overlap": 0.0,
        "agg_method": args.agg_method,
        "layers": args.layers,
        "grouped_layers": (
            parse_grouped_layers(args.grouped_layers)
            if args.agg_method == "group"
            else None
        ),
        "docrop": args.docrop,
        "use_clahe": args.use_clahe,
        "dino_saliency_layer": args.dino_saliency_layer,
        "bg_mask_method": None,
        "mask_threshold_method": "percentile",
        "percentile_threshold": 0.15,
        "score_method": args.score_method,
        "drop_k": args.drop_k,
        "img_score_agg": args.image_score_aggregation,
        "use_specular_filter": False,
        "specular_tau": 0.6,
        "pca_dim": args.pca_dim,
        "pca_ev": args.pca_ev,
        "whiten": args.whiten,
        "k_shot": args.shots,
        "seed": args.seed,
        "threshold_policy": args.threshold_policy,
        "initial_threshold_split": args.initial_threshold_split,
        "initial_threshold_min_support": args.initial_threshold_min_support,
    }
    global_metadata = {
        "feature_dim": feature_dim,
        "h_p": grid_height,
        "w_p": grid_width,
        "train_count": len(support_paths),
        "train_paths": [str(path) for path in support_paths],
        "threshold": global_reference,
        "threshold_source": f"normal_only_quantile_q{quantile:.4f}",
        "threshold_stats": {
            "score_min": float(np.min(global_scores)),
            "score_mean": float(np.mean(global_scores)),
            "score_max": float(np.max(global_scores)),
            "score_count": int(global_scores.size),
        },
    }
    global_artifact = create_artifact(
        args.category, pca_params, global_config, global_metadata
    )
    global_path = save_artifact(
        global_artifact, artifact_root / "subspacead.pkl"
    )
    reverse_path = artifact_root / "reverse_coverage.npz"
    reverse_model.save(reverse_path)
    anchor_path = artifact_root / "anchor_confirmation.npz"
    anchor_model.save(anchor_path)
    anchor_metadata_path = anchor_path.with_suffix(".json")
    anchor_metadata = {
        **anchor_model.metadata(),
        "protocol": protocol,
        "global_reference": global_reference,
        "reverse_map_reference": map_reference,
        "support_count": len(support_paths),
    }
    anchor_metadata_path.write_text(
        json.dumps(anchor_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    model_path = output_root / args.model_name
    if model_path.suffix.lower() != ".bicov":
        raise ValueError("--model-name must end with .bicov")
    pack_bundle(
        global_path,
        reverse_path,
        anchor_path,
        anchor_metadata_path,
        model_path,
        decision_threshold=float(decision_threshold),
        threshold_source=threshold_source,
        threshold_metadata={
            "confidence": threshold_confidence,
            **initial_threshold_details,
        },
        subspacead_threshold=float(subspacead_threshold),
        subspacead_threshold_source=subspacead_threshold_source,
        subspacead_threshold_metadata={
            "confidence": subspacead_threshold_confidence,
            **subspacead_threshold_details,
        },
    )

    manifest = {
        "release": "BiCov v2.3 Region-coherent",
        "protocol": protocol,
        "normal_only_training": True,
        "train_root": str(train_root),
        "support_count": len(support_paths),
        "support_images": [
            {"path": str(path), "sha256": sha256(path)}
            for path in support_paths
        ],
        "backbone": str(backbone),
        "grid_shape": [grid_height, grid_width],
        "feature_dim": feature_dim,
        "global_reference": global_reference,
        "reverse_map_reference": map_reference,
        "decision_threshold": float(decision_threshold),
        "threshold_source": threshold_source,
        "threshold_confidence": threshold_confidence,
        "initial_threshold": initial_threshold_details,
        "subspacead_threshold": float(subspacead_threshold),
        "subspacead_threshold_source": subspacead_threshold_source,
        "subspacead_threshold_confidence": subspacead_threshold_confidence,
        "subspacead_initial_threshold": subspacead_threshold_details,
        "normal_quantile_threshold_diagnostic": learned_threshold,
        "model": str(model_path),
        "model_sha256": sha256(model_path),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (output_root / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"saved model: {model_path}", flush=True)
    print(f"sha256: {manifest['model_sha256']}", flush=True)
    print(
        f"decision threshold: {decision_threshold:.8f} "
        f"({threshold_source}; confidence={threshold_confidence})",
        flush=True,
    )
    print(
        f"SubspaceAD global_ratio threshold: {subspacead_threshold:.8f} "
        f"({subspacead_threshold_source}; confidence={subspacead_threshold_confidence})",
        flush=True,
    )
    return model_path


def main() -> None:
    train_with_args(parse_args())


if __name__ == "__main__":
    main()
