"""Validate and register an existing BiCov/SubspaceAD/PatchCore model."""

# 匯入已訓練的 .bicov 或 PatchCore .pt

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bicov_v23.runtime import BiCovDeploymentModel
from patchcore_runtime import PatchCoreRuntime
from production_config import canonical_backend, load_production_config
from production_registry import (
    identity_dict,
    read_bicov_manifest,
    register_model,
    register_patchcore_model,
    safe_name,
    sha256_file,
)

SUPPORTED_BACKENDS = {"bicov_v2_3", "subspacead", "patchcore"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def generated_version_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"import-{timestamp}-{uuid.uuid4().hex[:8]}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--product")
    parser.add_argument("--component", required=True)
    parser.add_argument("--backend")
    parser.add_argument("--version-id")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--note", default="")
    parser.add_argument(
        "--trust-patchcore-model",
        action="store_true",
        help="allow loading the selected PatchCore .pt pickle after verifying its origin",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def validate_threshold(value: float | None, field: str) -> float | None:
    if value is None:
        return None
    threshold = float(value)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(f"{field} must be finite and positive")
    return threshold


def import_existing_model(
    config_path: Path,
    source_model: Path,
    component: str,
    product: str | None = None,
    backend: str | None = None,
    version_id: str | None = None,
    threshold: float | None = None,
    note: str = "",
    dry_run: bool = False,
    trust_patchcore_model: bool = False,
) -> dict[str, Any]:
    production = load_production_config(config_path)
    source = source_model.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    identity = identity_dict(product or production.product, component)
    selected_backend = canonical_backend(
        backend or production.backend_for(identity["component"])
    )
    if selected_backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"existing-model import is not implemented for backend {selected_backend!r}"
        )

    override_threshold = validate_threshold(threshold, "--threshold")
    if selected_backend == "patchcore":
        if source.suffix.lower() != ".pt":
            raise ValueError(
                f"PatchCore production model must use .pt: {source}"
            )
        if override_threshold is None:
            raise ValueError("PatchCore import requires --threshold")
        if not trust_patchcore_model:
            raise PermissionError(
                "PatchCore .pt uses Python pickle; verify its origin and pass "
                "--trust-patchcore-model"
            )
        # A real load validates the Anomalib export and its serialized preprocessing.
        PatchCoreRuntime(source, device="cpu", trust=True)
        bundle_manifest: dict[str, Any] = {
            "artifact_format": "anomalib_patchcore_torch_export",
            "decision_threshold": override_threshold,
            "decision_threshold_source": "existing_model_import_override",
        }
    else:
        if source.suffix.lower() != ".bicov":
            raise ValueError(
                f"BiCov/SubspaceAD production model must use .bicov: {source}"
            )
        bundle_manifest = read_bicov_manifest(source)
        # Fully load the artifact to validate arrays and preprocessing, not only its header.
        BiCovDeploymentModel(source)

    source_hash = sha256_file(source)
    if selected_backend == "bicov_v2_3":
        bundled_threshold = validate_threshold(
            bundle_manifest.get("decision_threshold"),
            "bundled decision_threshold",
        )
        if bundled_threshold is None and override_threshold is None:
            raise ValueError(
                "BiCov import requires a bundled decision_threshold or --threshold"
            )

    selected_version = safe_name(version_id or generated_version_id())
    run_root = (
        production.model_root
        / "models"
        / safe_name(identity["product"])
        / safe_name(identity["component"])
        / selected_backend
        / selected_version
    )
    deployed_model = run_root / (
        "model.pt" if selected_backend == "patchcore" else "model.bicov"
    )
    import_manifest_path = run_root / "import_manifest.json"
    result: dict[str, Any] = {
        "format": "aoi.production.model_import",
        "version": 1,
        "imported_at": utc_now(),
        "identity": identity,
        "backend": selected_backend,
        "model_version": selected_version,
        "source_model_path": str(source),
        "source_model_sha256": source_hash,
        "deployed_model_path": str(deployed_model),
        "registry_path": str(production.registry_path),
        "threshold_override": override_threshold,
        "decision_threshold_source": (
            "existing_model_import_override"
            if override_threshold is not None
            else "bundled_model_threshold"
        ),
        "note": note.strip(),
        "bundle_manifest": bundle_manifest,
        "dry_run": dry_run,
    }
    if dry_run:
        return result
    if run_root.exists():
        raise FileExistsError(
            f"model version directory already exists: {run_root}"
        )

    run_root.mkdir(parents=True, exist_ok=False)
    temp_model = run_root / f".{deployed_model.name}.{uuid.uuid4().hex}.tmp"
    try:
        shutil.copy2(source, temp_model)
        copied_hash = sha256_file(temp_model)
        if copied_hash != source_hash:
            raise RuntimeError("copied model SHA-256 does not match the source")
        os.replace(temp_model, deployed_model)
        result["deployed_model_sha256"] = copied_hash
        atomic_write_json(import_manifest_path, result)
        if selected_backend == "patchcore":
            version = register_patchcore_model(
                production.registry_path,
                deployed_model,
                identity,
                selected_version,
                import_manifest_path,
                deployment_threshold=float(override_threshold),
            )
        else:
            version = register_model(
                production.registry_path,
                deployed_model,
                identity,
                selected_version,
                import_manifest_path,
                backend=selected_backend,
                deployment_threshold_override=override_threshold,
                deployment_threshold_source="existing_model_import_override",
            )
        result["active"] = True
        result["deployment_threshold"] = version.get("deployment_threshold")
        result["score_field"] = version.get("score_field")
        atomic_write_json(import_manifest_path, result)
        return result
    except Exception as exc:
        failure = {
            **result,
            "active": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        try:
            atomic_write_json(run_root / "IMPORT_FAILED.json", failure)
        except OSError:
            pass
        raise
    finally:
        if temp_model.exists():
            temp_model.unlink()


def main() -> None:
    args = parse_args()
    result = import_existing_model(
        config_path=args.config,
        source_model=args.model,
        component=args.component,
        product=args.product,
        backend=args.backend,
        version_id=args.version_id,
        threshold=args.threshold,
        note=args.note,
        dry_run=args.dry_run,
        trust_patchcore_model=args.trust_patchcore_model,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
