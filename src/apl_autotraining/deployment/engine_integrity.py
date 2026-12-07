"""Verify the ordered manifest history of the deployed nonCHIPRC engine."""

import collections.abc
import pathlib
import typing

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment import common

_PATCH_MANIFESTS = (
    "POLICY_PATCH_MANIFEST.json",
    "LIVE_PATCH_MANIFEST.json",
    "FINAL_PATCH_MANIFEST.json",
    "RECOVERY_PATCH_MANIFEST.json",
    "CONSOLE_PATCH_MANIFEST.json",
    "GPU_POLICY_PATCH_MANIFEST.json",
    "FEEDBACK_PATCH_MANIFEST.json",
    "SERVICES_PATCH_MANIFEST.json",
    "SNAPSHOT_PATCH_MANIFEST.json",
    "RS_FEEDBACK_PATCH_MANIFEST.json",
    "STORAGE_PATCH_MANIFEST.json",
    "ROUTING_RETENTION_PATCH_MANIFEST.json",
    "INITIAL_INCREMENTAL_PATCH_MANIFEST.json",
    "INITIAL_ROOT_PATCH_MANIFEST.json",
    "REQUEST_IO_PATCH_MANIFEST.json",
    "RECEIVER_LATENCY_PATCH_MANIFEST.json",
    "WAITING_SAMPLES_PATCH_MANIFEST.json",
    "V5_CHANNELS_PATCH_MANIFEST.json",
    "V5_CALIBRATION_PATCH_MANIFEST.json",
    "V5_FEEDBACK_INDEX_PATCH_MANIFEST.json",
    "PRODUCTION_TRIM_MANIFEST.json",
    "TXT_DELIVERY_PATCH_MANIFEST.json",
    "TXT_OUTPUT_PATH_PATCH_MANIFEST.json",
    "DATA_ROOT_PATCH_MANIFEST.json",
    "LINE_ADAPTER_PATCH_MANIFEST.json",
    "AI_FLAG_PATCH_MANIFEST.json",
    "GROUPING_PATCH_MANIFEST.json",
    "PATHFIX_PATCH_MANIFEST.json",
    "SUBSPACE_TRAINING_PATCH_MANIFEST.json",
    "INFERENCE_SPEED_PATCH_MANIFEST.json",
    "RS_ADAPTER_PATCH_MANIFEST.json",
    "V12_PATCH_MANIFEST.json",
    "APL_PATCH_MANIFEST.json",
    "DELIVERY_CLEANUP_PATCH_MANIFEST.json",
    "REFACTOR_PATCH_MANIFEST.json",
    layout.PATCH_MANIFEST,
)


def expected_file_hashes(engine_root: pathlib.Path) -> dict[str, str]:
    """Return the expected engine hashes after applying recorded patches.

    Raises:
        ValueError: A patch does not match the preceding manifest history.
    """
    source_manifest = engine_root / "SOURCE_COPY_MANIFEST.json"
    source_hash = common.sha(source_manifest)
    expected_hashes = dict(common.read(source_manifest)["files"])
    for manifest_name in _PATCH_MANIFESTS:
        manifest = common.read(engine_root / manifest_name)
        if not manifest:
            continue
        # This historical overlay validates its per-file baselines only.
        if manifest_name != "APL_PATCH_MANIFEST.json":
            if manifest.get("source_manifest_sha256") != source_hash:
                raise ValueError(f"Source manifest mismatch in {manifest_name}")
        _apply_changes(engine_root, manifest_name, manifest, expected_hashes)
    return expected_hashes


def _apply_changes(
    engine_root: pathlib.Path,
    manifest_name: str,
    manifest: collections.abc.Mapping[str, typing.Any],
    expected_hashes: dict[str, str],
) -> None:
    for name, file_change in manifest["files"].items():
        common.inside(engine_root, engine_root / name)
        if expected_hashes.get(name) != file_change["before_sha256"]:
            raise ValueError(
                f"Patch baseline mismatch in {manifest_name}: {name}"
            )
        expected_hashes[name] = file_change["sha256"]

    removed_files = manifest.get("removed_verified_files", {})
    if isinstance(removed_files, list):
        # The first trim manifest recorded only the names of removed files.
        removed_files = {
            name: expected_hashes.get(name) for name in removed_files
        }
    for name, old_hash in removed_files.items():
        common.inside(engine_root, engine_root / name)
        if name not in expected_hashes or expected_hashes[name] != old_hash:
            raise ValueError(
                f"Removal baseline mismatch in {manifest_name}: {name}"
            )
        del expected_hashes[name]


def changed_files(
    engine_root: pathlib.Path,
    expected_hashes: collections.abc.Mapping[str, str],
) -> list[str]:
    """Return manifest paths whose files are missing or whose hashes differ."""
    changed = []
    for name, checksum in expected_hashes.items():
        path = layout.manifest_path(engine_root, name)
        if not path.is_file() or common.sha(path) != checksum:
            changed.append(name)
    return changed
