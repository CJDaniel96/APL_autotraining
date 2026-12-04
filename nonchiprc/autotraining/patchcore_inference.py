"""Run registry-managed PatchCore inference with the established heatmap profile."""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from patchcore_runtime import PatchCoreRuntime
from production_registry import sha256_file

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--product", required=True)
    parser.add_argument("--component", required=True)
    parser.add_argument("--backend", default="patchcore")
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--heatmap-q", type=float, default=99.5)
    parser.add_argument("--heatmap-alpha-max", type=float, default=0.75)
    parser.add_argument("--heatmap-show-threshold", type=float, default=0.75)
    parser.add_argument("--no-recursive", action="store_true")
    parser.add_argument(
        "--trust-registry-model", action="store_true", required=True
    )
    parser.add_argument(
        "--save-inference-visuals",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save raw maps, heatmaps and overlays (default: enabled)",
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


def render_visuals(
    image_path: Path,
    raw_map_path: Path,
    stem: str,
    output: Path,
    global_vmax: float,
    alpha_max: float,
    show_threshold: float,
) -> tuple[Path, Path]:
    import cv2

    anomaly_map = np.load(raw_map_path, allow_pickle=False).astype(np.float32)
    normalized = np.clip(anomaly_map / max(global_vmax, 1e-12), 0.0, 1.0)
    visible = normalized.copy()
    visible[visible < show_threshold] = 0.0
    heatmap_bgr = cv2.applyColorMap(
        np.rint(visible * 255.0).astype(np.uint8), cv2.COLORMAP_JET
    )
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    with Image.open(image_path) as opened:
        source = np.asarray(
            opened.convert("RGB").resize(
                (anomaly_map.shape[1], anomaly_map.shape[0]),
                Image.Resampling.BILINEAR,
            ),
            dtype=np.uint8,
        )
    alpha = (visible * alpha_max)[..., None].astype(np.float32)
    overlay = np.clip(
        source.astype(np.float32) * (1.0 - alpha)
        + heatmap_rgb.astype(np.float32) * alpha,
        0,
        255,
    ).astype(np.uint8)
    heatmap_dir = output / "heatmaps"
    overlay_dir = output / "overlays"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = heatmap_dir / f"{stem}_heatmap.png"
    overlay_path = overlay_dir / f"{stem}_overlay.png"
    Image.fromarray(heatmap_rgb).save(heatmap_path)
    Image.fromarray(overlay).save(overlay_path)
    return heatmap_path, overlay_path


def main() -> None:
    args = parse_args()
    if args.threshold <= 0.0 or not np.isfinite(args.threshold):
        raise ValueError("--threshold must be finite and positive")
    image_paths = list_images(
        args.input.resolve(), recursive=not args.no_recursive
    )
    if not image_paths:
        raise RuntimeError(f"no images found: {args.input}")
    output = args.output.resolve()
    raw_dir = output / "raw_maps"
    if args.save_inference_visuals:
        raw_dir.mkdir(parents=True, exist_ok=True)
    else:
        output.mkdir(parents=True, exist_ok=True)
    runtime = PatchCoreRuntime(
        args.model, device=args.device, trust=args.trust_registry_model
    )
    inference_time = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, object]] = []
    map_percentiles: list[float] = []
    for index, path in enumerate(image_paths):
        prediction = runtime.predict(path)
        stem = f"{index:05d}_{safe_stem(path)}"
        raw_map_path = raw_dir / f"{stem}.npy"
        if args.save_inference_visuals:
            np.save(raw_map_path, prediction.anomaly_map)
            map_percentiles.append(
                float(np.percentile(prediction.anomaly_map, args.heatmap_q))
            )
        decision = "NG" if prediction.score >= args.threshold else "OK"
        rows.append(
            {
                "product": args.product,
                "component": args.component,
                "backend": args.backend,
                "model_version": args.model_version,
                "inference_time_utc": inference_time,
                "image_sha256": sha256_file(path),
                "path": str(path),
                "file": path.name,
                "decision_score": prediction.score,
                "decision_score_field": "decision_score",
                "decision_threshold": args.threshold,
                "decision": decision,
                "is_anomaly": decision == "NG",
                "raw_map_path": str(raw_map_path)
                if args.save_inference_visuals
                else "",
                "heatmap_path": "",
                "overlay_path": "",
            }
        )
        print(
            f"[{index + 1}/{len(image_paths)}] {path.name} "
            f"score={prediction.score:.8f} decision={decision}",
            flush=True,
        )
    if args.save_inference_visuals:
        global_vmax = max(map_percentiles) if map_percentiles else 1.0
        for row in rows:
            heatmap_path, overlay_path = render_visuals(
                Path(str(row["path"])),
                Path(str(row["raw_map_path"])),
                Path(str(row["raw_map_path"])).stem,
                output,
                global_vmax,
                args.heatmap_alpha_max,
                args.heatmap_show_threshold,
            )
            row["heatmap_path"] = str(heatmap_path)
            row["overlay_path"] = str(overlay_path)
    predictions_path = output / "predictions.csv"
    with predictions_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "backend": args.backend,
        "artifact_format": "anomalib_patchcore_torch_export",
        "model": str(args.model.resolve()),
        "model_version": args.model_version,
        "product": args.product,
        "component": args.component,
        "inference_time_utc": inference_time,
        "input": str(args.input.resolve()),
        "count": len(rows),
        "decision_score_field": "decision_score",
        "threshold": args.threshold,
        "heatmap_normalization": "global_p",
        "heatmap_quantile": args.heatmap_q,
        "inference_visuals_saved": bool(args.save_inference_visuals),
        "predictions_csv": str(predictions_path),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved: {predictions_path}", flush=True)


if __name__ == "__main__":
    main()
