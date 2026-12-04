"""Shared calibration eligibility without model or GPU imports."""

from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any


def held_out_rows(
    rows: list[dict[str, Any]],
    version: dict[str, Any],
    registry: Path,
    *,
    exclude_training: bool = True,
) -> tuple[list[dict[str, Any]], int, str]:
    """Exclude training hashes, duplicate copies and conflicting labels.

    Never substitute old-model scores. The caller has already selected one
    model version. Keep the original score pool for audit; filter only evidence.
    """
    trained = set()
    if exclude_training:
        manifest_value = version.get("training_manifest_path")
        if not manifest_value:
            return [], 0, "training_manifest_missing"
        manifest_path = Path(manifest_value)
        if not manifest_path.is_absolute():
            manifest_path = registry.resolve().parent / manifest_path
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            support = manifest.get("support_images")
            if not isinstance(support, list) or not support:
                return [], 0, "training_manifest_support_hashes_missing"
            trained = {str(item.get("sha256") or "") for item in support}
            if "" in trained:
                return [], 0, "training_manifest_support_hashes_missing"
        except (OSError, ValueError, TypeError, AttributeError):
            return [], 0, "training_manifest_unreadable"
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        image_hash = str(row.get("image_sha256") or "")
        if not image_hash:
            return [], 0, "calibration_image_hash_missing"
        grouped.setdefault(image_hash, []).append(row)
    retained = []
    excluded = 0
    for image_hash, copies in grouped.items():
        if image_hash in trained:
            excluded += 1
            continue
        labels = {str(row.get("confirm_label") or "") for row in copies}
        if len(labels) != 1 or not labels.issubset({"OK", "NG"}):
            return [], excluded, "calibration_label_conflict"
        try:
            scores = [float(row["score"]) for row in copies]
        except (KeyError, ValueError, TypeError):
            return [], excluded, "calibration_score_invalid"
        if not all(math.isfinite(score) for score in scores):
            return [], excluded, "calibration_score_invalid"
        if any(score != scores[0] for score in scores):
            return [], excluded, "same_model_image_score_conflict"
        retained.append(copies[0])
    return retained, excluded, ""
