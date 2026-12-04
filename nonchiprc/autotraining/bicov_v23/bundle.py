"""Pack the three fitted BiCov artifacts into one pickle-free model file.

The resulting ``.bicov`` file is a compressed NumPy archive.  It contains the
SubspaceAD PCA parameters, the BiCov reverse-coverage bank, the Anchor head,
and every normal-only calibration reference required at inference time.  Raw
support/training image paths are deliberately not included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

BUNDLE_FORMAT = "bicov_deployment_bundle"
BUNDLE_VERSION = 1
RELEASE_VERSION = "2.3-region-coherent"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _portable_preprocessing(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "image_res",
        "patch_size",
        "patch_overlap",
        "agg_method",
        "layers",
        "grouped_layers",
        "docrop",
        "use_clahe",
        "dino_saliency_layer",
        "bg_mask_method",
        "mask_threshold_method",
        "percentile_threshold",
        "score_method",
        "drop_k",
        "img_score_agg",
        "use_specular_filter",
        "specular_tau",
    )
    return {key: config.get(key) for key in keys}


def pack_bundle(
    global_artifact_path: Path,
    reverse_artifact_path: Path,
    anchor_artifact_path: Path,
    anchor_metadata_path: Path,
    output_path: Path,
    decision_threshold: float | None = None,
    threshold_source: str | None = None,
    threshold_metadata: dict[str, Any] | None = None,
    subspacead_threshold: float | None = None,
    subspacead_threshold_source: str | None = None,
    subspacead_threshold_metadata: dict[str, Any] | None = None,
) -> Path:
    for source in (
        global_artifact_path,
        reverse_artifact_path,
        anchor_artifact_path,
        anchor_metadata_path,
    ):
        if not source.is_file():
            raise FileNotFoundError(source)

    # This packer is for trusted, locally produced SubspaceAD artifacts only.
    with global_artifact_path.open("rb") as stream:
        global_artifact = pickle.load(stream)
    if global_artifact.get("format") != "subspacead_pca_artifact":
        raise ValueError("unsupported global artifact format")

    global_config = dict(global_artifact["config"])
    global_metadata = dict(global_artifact["metadata"])
    pca_params = dict(global_artifact["pca_params"])
    anchor_metadata = _read_json(anchor_metadata_path)

    global_reference = float(global_metadata["threshold"])
    reverse_map_reference = float(anchor_metadata["reverse_map_reference"])
    if not np.isfinite(global_reference) or global_reference <= 0.0:
        raise ValueError("global_reference must be finite and positive")
    if not np.isfinite(reverse_map_reference) or reverse_map_reference <= 0.0:
        raise ValueError("reverse_map_reference must be finite and positive")

    arrays: dict[str, np.ndarray] = {}
    pca_keys: list[str] = []
    for key, value in pca_params.items():
        encoded = np.asarray(value)
        if encoded.dtype == object:
            raise TypeError(f"global PCA value {key!r} is not pickle-free")
        arrays[f"global_pca__{key}"] = encoded
        pca_keys.append(key)

    with np.load(reverse_artifact_path, allow_pickle=False) as archive:
        reverse_keys = list(archive.files)
        for key in reverse_keys:
            arrays[f"reverse__{key}"] = np.asarray(archive[key])

    with np.load(anchor_artifact_path, allow_pickle=False) as archive:
        anchor_keys = list(archive.files)
        for key in anchor_keys:
            arrays[f"anchor__{key}"] = np.asarray(archive[key])

    preprocessing = _portable_preprocessing(global_config)
    if preprocessing.get("patch_size") is not None:
        raise ValueError("BiCov deployment currently requires patch_size=None")

    manifest = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "BiCov v2.2 image score + BiCov v2.3 localization",
        "release_version": RELEASE_VERSION,
        "category": global_artifact.get("category", "default"),
        "protocol": anchor_metadata.get("protocol"),
        "support_count": int(global_metadata.get("train_count", 0)),
        "feature_dim": int(global_metadata["feature_dim"]),
        "grid_shape": [
            int(global_metadata["h_p"]),
            int(global_metadata["w_p"]),
        ],
        "preprocessing": preprocessing,
        "backbone_hint": global_config.get("model_ckpt"),
        "global_reference": global_reference,
        "reverse_map_reference": reverse_map_reference,
        "decision_threshold": decision_threshold,
        "decision_threshold_source": threshold_source,
        "decision_threshold_metadata": threshold_metadata or {},
        "subspacead_threshold": subspacead_threshold,
        "subspacead_threshold_source": subspacead_threshold_source,
        "subspacead_threshold_metadata": subspacead_threshold_metadata or {},
        "global_pca_keys": pca_keys,
        "reverse_keys": reverse_keys,
        "anchor_keys": anchor_keys,
        "source_sha256": {
            "subspacead": _sha256(global_artifact_path),
            "reverse": _sha256(reverse_artifact_path),
            "anchor": _sha256(anchor_artifact_path),
        },
        "privacy": "raw support paths and support images are not stored",
        "display_policy": {
            "name": "region_coherent",
            "feature_grid_side": 32.0,
            "raw_map_weight": 0.25,
            "local_mean_weight": 0.75,
            "source_image_weight": 0.60,
            "heatmap_weight": 0.40,
            "colormap": "JET",
        },
    }
    arrays["manifest_json"] = np.asarray(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True), dtype=np.str_
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Passing a file handle prevents NumPy from appending '.npz' to '.bicov'.
    with output_path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)

    with np.load(output_path, allow_pickle=False) as check:
        saved_manifest = json.loads(
            str(np.asarray(check["manifest_json"]).item())
        )
        if saved_manifest.get("format") != BUNDLE_FORMAT:
            raise RuntimeError("bundle verification failed")
    return output_path


def pack_subspace_bundle(
    global_artifact_path: Path,
    output_path: Path,
    *,
    subspacead_threshold: float,
    threshold_source: str,
    threshold_metadata: dict[str, Any],
    protocol: str,
) -> Path:
    """Pack a declared PCA-only model; never fabricate unfitted BiCov heads."""
    with global_artifact_path.open("rb") as stream:
        artifact = pickle.load(stream)
    if artifact.get("format") != "subspacead_pca_artifact":
        raise ValueError("unsupported global artifact format")
    metadata = artifact["metadata"]
    config = artifact["config"]
    reference = float(metadata["threshold"])
    if not np.isfinite(reference) or reference <= 0.0:
        raise ValueError("global_reference must be finite and positive")
    if not np.isfinite(subspacead_threshold) or subspacead_threshold <= 0.0:
        raise ValueError("subspacead_threshold must be finite and positive")
    preprocessing = _portable_preprocessing(config)
    if preprocessing.get("patch_size") is not None:
        raise ValueError("SubspaceAD deployment requires patch_size=None")
    arrays = {}
    for key, value in artifact["pca_params"].items():
        encoded = np.asarray(value)
        if encoded.dtype == object:
            raise TypeError(f"global PCA value {key!r} is not pickle-free")
        arrays[f"global_pca__{key}"] = encoded
    manifest = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "Global SubspaceAD PCA / global_ratio",
        "release_version": RELEASE_VERSION,
        "training_backend": "subspacead",
        "score_fields": ["global_ratio"],
        "global_ratio_epsilon": 1.0e-6,
        "category": artifact.get("category", "default"),
        "protocol": protocol,
        "support_count": int(metadata["train_count"]),
        "feature_dim": int(metadata["feature_dim"]),
        "grid_shape": [int(metadata["h_p"]), int(metadata["w_p"])],
        "preprocessing": preprocessing,
        "backbone_hint": config.get("model_ckpt"),
        "global_reference": reference,
        "reverse_map_reference": None,
        "decision_threshold": subspacead_threshold,
        "decision_threshold_source": threshold_source,
        "decision_threshold_metadata": threshold_metadata,
        "subspacead_threshold": subspacead_threshold,
        "subspacead_threshold_source": threshold_source,
        "subspacead_threshold_metadata": threshold_metadata,
        "global_pca_keys": list(artifact["pca_params"]),
        "reverse_keys": [],
        "anchor_keys": [],
        "source_sha256": {"subspacead": _sha256(global_artifact_path)},
        "privacy": "raw support paths and support images are not stored",
    }
    arrays["manifest_json"] = np.asarray(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True), dtype=np.str_
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(output_path, allow_pickle=False) as check:
        saved = json.loads(str(np.asarray(check["manifest_json"]).item()))
        if (
            saved.get("training_backend") != "subspacead"
            or saved["anchor_keys"]
            or saved["reverse_keys"]
        ):
            raise RuntimeError("SubspaceAD bundle verification failed")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-artifact", type=Path, required=True)
    parser.add_argument("--reverse-artifact", type=Path, required=True)
    parser.add_argument("--anchor-artifact", type=Path, required=True)
    parser.add_argument("--anchor-metadata", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decision-threshold", type=float, default=None)
    parser.add_argument(
        "--threshold-source",
        default=None,
        help="Describe how the deployment threshold was calibrated.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_path = args.anchor_metadata or args.anchor_artifact.with_suffix(
        ".json"
    )
    output = pack_bundle(
        args.global_artifact.resolve(),
        args.reverse_artifact.resolve(),
        args.anchor_artifact.resolve(),
        metadata_path.resolve(),
        args.output.resolve(),
        decision_threshold=args.decision_threshold,
        threshold_source=args.threshold_source,
    )
    print(f"saved: {output}")
    print(f"size_bytes: {output.stat().st_size}")


if __name__ == "__main__":
    main()
