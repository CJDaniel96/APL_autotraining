"""Fixed Region-coherent localization display used by the final v2.3 release."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

FEATURE_GRID_SIDE = 32.0
RAW_WEIGHT = 0.25
LOCAL_WEIGHT = 0.75
SOURCE_WEIGHT = 0.60
HEATMAP_WEIGHT = 0.40


@dataclass(frozen=True)
class VisualPaths:
    raw_map: Path
    region_map: Path
    heatmap: Path
    overlay: Path
    sigma: float


def normalize_map(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    low = float(np.min(array))
    high = float(np.max(array))
    if high <= low:
        return np.zeros_like(array, dtype=np.float32)
    return ((array - low) / (high - low)).astype(np.float32)


def region_coherent_map(value: np.ndarray) -> tuple[np.ndarray, float]:
    """Apply the final fixed v2.3 Region-coherent localization rule."""

    raw = np.asarray(value, dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError(
            f"anomaly map must be two-dimensional, got {raw.shape}"
        )
    sigma = max(1.0, min(raw.shape) / FEATURE_GRID_SIDE)
    local_mean = cv2.GaussianBlur(
        raw,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT101,
    )
    coherent = RAW_WEIGHT * raw + LOCAL_WEIGHT * local_mean
    return coherent.astype(np.float32), float(sigma)


def render_final_visuals(
    image: Image.Image,
    anomaly_map: np.ndarray,
    stem: str,
    output_root: Path,
) -> VisualPaths:
    """Save raw/display maps, JET heatmap, and the validated 60/40 overlay."""

    raw_dir = output_root / "raw_maps"
    region_dir = output_root / "region_maps"
    heatmap_dir = output_root / "heatmaps"
    overlay_dir = output_root / "overlays"
    for directory in (raw_dir, region_dir, heatmap_dir, overlay_dir):
        directory.mkdir(parents=True, exist_ok=True)

    raw = np.asarray(anomaly_map, dtype=np.float32)
    coherent, sigma = region_coherent_map(raw)
    map_u8 = np.rint(np.clip(normalize_map(coherent), 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    heatmap_bgr = cv2.applyColorMap(map_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    source = np.asarray(
        image.convert("RGB").resize(
            (raw.shape[1], raw.shape[0]), Image.Resampling.BILINEAR
        ),
        dtype=np.uint8,
    )
    overlay = cv2.addWeighted(
        source, SOURCE_WEIGHT, heatmap_rgb, HEATMAP_WEIGHT, 0.0
    )

    raw_path = raw_dir / f"{stem}.npy"
    region_path = region_dir / f"{stem}.npy"
    heatmap_path = heatmap_dir / f"{stem}_heatmap.png"
    overlay_path = overlay_dir / f"{stem}_overlay.png"
    np.save(raw_path, raw)
    np.save(region_path, coherent)
    Image.fromarray(heatmap_rgb).save(heatmap_path)
    Image.fromarray(overlay).save(overlay_path)
    return VisualPaths(raw_path, region_path, heatmap_path, overlay_path, sigma)
