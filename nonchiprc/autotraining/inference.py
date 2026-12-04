"""Run artifact-only BiCov v2.3 inference with the final Region-coherent map."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from bicov_v23 import __version__
from bicov_v23.runtime import BiCovDeploymentModel
from bicov_v23.visualization import render_final_visuals
from subspacead.core.extractor import DEVICE, FeatureExtractor
from runtime_timing import StageTimer, rates

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, default=None)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--score-field",
        choices=("decision_score", "global_ratio"),
        default="decision_score",
    )
    parser.add_argument(
        "--map-version", choices=("v2.3", "v2.2"), default="v2.3"
    )
    parser.add_argument("--save-components", action="store_true")
    parser.add_argument(
        "--save-inference-visuals",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save raw/region maps, heatmaps and overlays (default: enabled)",
    )
    parser.add_argument("--no-recursive", action="store_true")
    parser.add_argument("--product", default="")
    parser.add_argument("--component", default="")
    parser.add_argument("--backend", default="")
    parser.add_argument("--model-version", default="")
    parser.add_argument(
        "--stop-at-last-feature-layer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def list_images(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return (
            [path.resolve()] if path.suffix.lower() in IMAGE_EXTENSIONS else []
        )
    iterator = path.rglob("*") if recursive else path.glob("*")
    return sorted(
        item.resolve()
        for item in iterator
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def safe_stem(path: Path) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", path.stem).strip("_") or "image"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_inference(
    args: argparse.Namespace,
    extractor: FeatureExtractor | None = None,
    detector=None,
) -> dict[str, object]:
    started = perf_counter()
    timer = StageTimer()
    extractor_reused = extractor is not None
    with timer.measure("detector_load_seconds"):
        model = (
            detector
            if detector is not None
            else BiCovDeploymentModel(args.model)
        )
        if Path(model.model_path).resolve() != Path(args.model).resolve():
            raise ValueError(
                "Cached detector identity does not match the requested artifact"
            )
        if (
            model.manifest.get("training_backend") == "subspacead"
            and args.score_field != "global_ratio"
        ):
            raise ValueError(
                "SubspaceAD-only bundle requires score_field=global_ratio"
            )
    image_paths = list_images(
        args.input.resolve(), recursive=not args.no_recursive
    )
    if not image_paths:
        raise RuntimeError(f"no images found: {args.input}")
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    backbone = args.backbone
    if backbone is None:
        hint = model.manifest.get("backbone_hint")
        backbone = Path(hint) if hint else None
    if backbone is None or not backbone.exists():
        raise FileNotFoundError(
            "DINOv2 backbone not found; pass --backbone <local Hugging Face model>"
        )
    if extractor is None:
        with timer.measure("backbone_load_seconds"):
            extractor = FeatureExtractor(str(backbone.resolve()))
    config = model.preprocessing
    layers = [
        int(value.strip())
        for value in str(config["layers"]).split(",")
        if value.strip()
    ]
    grouped_layers = config.get("grouped_layers") or []
    rows: list[dict[str, object]] = []
    inference_time_utc = datetime.now(timezone.utc).isoformat()
    save_visuals = bool(args.save_inference_visuals or args.save_components)
    print(
        f"release={__version__}; device={DEVICE}; images={len(image_paths)}; model={args.model}",
        flush=True,
    )

    for start in range(0, len(image_paths), args.batch_size):
        batch_paths = image_paths[start : start + args.batch_size]
        images: list[Image.Image] = []
        try:
            from inference_pipeline import take_batch

            feature_started = perf_counter()
            prefetched = take_batch(args, batch_paths, config)
            if prefetched is not None:
                images = prefetched["images"]
                tokens = prefetched["tokens"]
            else:
                read_started = perf_counter()
                for path in batch_paths:
                    with Image.open(path) as opened:
                        images.append(opened.convert("RGB"))
                timer.seconds["image_read_seconds"] = (
                    timer.seconds.get("image_read_seconds", 0.0)
                    + perf_counter()
                    - read_started
                )
                feature_started = perf_counter()
                tokens, _, _ = extractor.extract_tokens(
                    images,
                    int(config["image_res"]),
                    layers,
                    str(config["agg_method"]),
                    grouped_layers,
                    bool(config.get("docrop", False)),
                    use_clahe=bool(config.get("use_clahe", False)),
                    dino_saliency_layer=int(
                        config.get("dino_saliency_layer", 6)
                    ),
                    return_saliency=False,
                    stop_at_last_feature_layer=(
                        args.score_field == "global_ratio"
                        and bool(
                            getattr(args, "stop_at_last_feature_layer", True)
                        )
                    ),
                )
            tokens = np.asarray(tokens, dtype=np.float32)
            # extract_tokens returns CPU NumPy arrays: GPU completion is included.
            timer.seconds["feature_seconds"] = (
                timer.seconds.get("feature_seconds", 0.0)
                + perf_counter()
                - feature_started
            )
            with timer.measure("scoring_seconds"):
                score_future = (
                    None
                    if prefetched is None
                    else prefetched.get("global_scores_future")
                )
                if score_future is not None:
                    if str(model.model_path) != prefetched["detector_path"]:
                        raise ValueError(
                            "Prefetched scores belong to a different detector"
                        )
                    global_maps, global_scores = score_future.result()
                else:
                    global_maps, global_scores = model.global_maps_and_scores(
                        tokens
                    )
            for offset, (
                path,
                image,
                query,
                global_map,
                global_score,
            ) in enumerate(
                zip(batch_paths, images, tokens, global_maps, global_scores)
            ):
                index = start + offset
                score_started = perf_counter()
                if args.score_field == "global_ratio":
                    # Match AnchorConfirmedBiCovV2.score's global_ratio formula
                    # without evaluating the unused Reverse/Anchor branches.
                    global_ratio = model.global_ratio(global_score)
                    threshold = (
                        model.decision_threshold
                        if args.threshold is None
                        else float(args.threshold)
                    )
                    decision = (
                        None
                        if threshold is None
                        else bool(global_ratio >= threshold)
                    )
                    result = {
                        "global_score": float(global_score),
                        "global_ratio": float(global_ratio),
                        "reverse_ratio": None,
                        "anchor_score": None,
                        "anchor_ratio": None,
                        "anchor_excess": None,
                        "confirmation": None,
                        "v1_gate": None,
                        "confirmed_rescue": None,
                        "base_v1_score": None,
                        "decision_score": float(global_ratio),
                        "decision_threshold": threshold,
                        "is_anomaly": decision,
                        "decision": None
                        if decision is None
                        else ("NG" if decision else "OK"),
                        "map_version": args.map_version,
                        "bicov_decision_score": None,
                    }
                    maps = {"global": np.asarray(global_map, dtype=np.float32)}
                else:
                    result, maps = model.score(
                        query,
                        global_map,
                        global_score,
                        map_version=args.map_version,
                        decision_threshold=args.threshold,
                    )
                result["decision_score_field"] = args.score_field
                timer.seconds["scoring_seconds"] += (
                    perf_counter() - score_started
                )
                stem = f"{index:05d}_{safe_stem(path)}"
                visuals = (
                    render_final_visuals(
                        image,
                        maps.get("fused", maps["global"]),
                        stem,
                        output_root,
                    )
                    if save_visuals
                    else None
                )
                if args.save_components:
                    for name, value in maps.items():
                        render_final_visuals(
                            image,
                            value,
                            stem,
                            output_root / "components" / name,
                        )
                row = {
                    "product": args.product,
                    "component": args.component,
                    "backend": args.backend,
                    "model_version": args.model_version,
                    "inference_time_utc": inference_time_utc,
                    "image_sha256": sha256_file(path),
                    "path": str(path),
                    "file": path.name,
                    **result,
                    "raw_map_path": ""
                    if visuals is None
                    else str(visuals.raw_map),
                    "region_map_path": ""
                    if visuals is None
                    else str(visuals.region_map),
                    "region_sigma": "" if visuals is None else visuals.sigma,
                    "heatmap_path": ""
                    if visuals is None
                    else str(visuals.heatmap),
                    "overlay_path": ""
                    if visuals is None
                    else str(visuals.overlay),
                }
                rows.append(row)
                decision = result["decision"] or "NO_THRESHOLD"
                print(
                    f"[{index + 1}/{len(image_paths)}] {path.name} "
                    f"score={result['decision_score']:.8f} decision={decision}",
                    flush=True,
                )
        finally:
            for image in images:
                image.close()

    csv_path = output_root / "predictions.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    effective_threshold = (
        args.threshold
        if args.threshold is not None
        else model.decision_threshold
    )
    summary = {
        "release": __version__,
        "model": str(args.model.resolve()),
        "product": args.product,
        "component": args.component,
        "backend": args.backend,
        "model_version": args.model_version,
        "inference_time_utc": inference_time_utc,
        "model_method": model.manifest["method"],
        "input": str(args.input.resolve()),
        "count": len(rows),
        "score_map_version": args.map_version,
        "decision_score_field": args.score_field,
        "display_map": (
            "Global PCA"
            if args.score_field == "global_ratio"
            else "fixed Region-coherent"
        ),
        "inference_visuals_saved": save_visuals,
        "threshold": effective_threshold,
        "threshold_source": (
            "command_line_override"
            if args.threshold is not None
            else model.manifest.get("decision_threshold_source")
        ),
        "training_images_read": False,
        "predictions_csv": str(csv_path),
    }
    core_seconds = sum(
        timer.seconds.get(key, 0.0)
        for key in ("image_read_seconds", "feature_seconds", "scoring_seconds")
    )
    elapsed = perf_counter() - started
    summary["timing"] = {
        "schema_version": 1,
        "image_unit": "component_image",
        "device": str(DEVICE),
        "batch_size": args.batch_size,
        "backbone_reused": extractor_reused,
        "count": len(rows),
        **timer.seconds,
        "core_seconds": core_seconds,
        "core_rates": rates(len(rows), core_seconds),
        "elapsed_seconds": elapsed,
        "elapsed_rates": rates(len(rows), elapsed),
        "other_seconds": max(0.0, elapsed - sum(timer.seconds.values())),
        "scope": "function entry through prediction CSV write; excludes summary write, routing/archive and process imports",
        "warmup": "no extra warmup; first real batch included",
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"saved: {csv_path}", flush=True)
    return summary


def main() -> None:
    run_inference(parse_args())


if __name__ == "__main__":
    main()
