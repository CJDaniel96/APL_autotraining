"""Production registry for independently versioned AOI detector model units.

The algorithm-owned ``.bicov`` format is never modified here.  This module adds
only production routing metadata around it so Auto Training and AutoFinetune can
address one ``product × component × detector_backend`` unit at a time.
"""

# 管理元件模型版本、active model 與 Threshold

from __future__ import annotations

import hashlib
import errno
import json
import logging
import os
import re
import time
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from registry_file_io import read_registry_text, record_registry_access_event

REGISTRY_FORMAT = "aoi.production.model_registry"
REGISTRY_VERSION = 4
LEGACY_REGISTRY_VERSIONS = {2, 3}
MODEL_FORMAT = "bicov_deployment_bundle"
PATCHCORE_MODEL_FORMAT = "anomalib_patchcore_torch_export"
IDENTITY_FIELDS = ("product", "component")
DEFAULT_BACKEND = "bicov_v2_3"
THRESHOLD_STATUSES = {"CALIBRATING", "READY"}
STABLE_STATUSES = {"COLLECTING", "READY"}
DEPLOYMENT_STATUSES = {"SHADOW", "ACTIVE", "MONITORING", "RETIRED", "PAUSED"}
VERSION_ROLES = {"active", "candidate"}
_REGISTRY_LOCK_STATE = threading.local()
_READ_SNAPSHOTS = threading.local()


@contextmanager
def registry_read_snapshot(path):
    """One parsed, consistent read snapshot per inference batch and thread."""
    key = str(Path(path).resolve())
    snapshots = getattr(_READ_SNAPSHOTS, "values", None)
    if snapshots is None:
        snapshots = _READ_SNAPSHOTS.values = {}
    if key in snapshots:
        yield snapshots[key]
        return
    value = load_registry(Path(path))
    snapshots[key] = value
    try:
        yield value
    finally:
        del snapshots[key]


@contextmanager
def independent_registry_reads():
    """Review sees fresh registry reads, as when it ran in a separate process."""
    previous = getattr(_READ_SNAPSHOTS, "values", None)
    _READ_SNAPSHOTS.values = {}
    try:
        yield
    finally:
        if previous is None:
            del _READ_SNAPSHOTS.values
        else:
            _READ_SNAPSHOTS.values = previous


def snapshot_inference_batch(function):
    from functools import wraps

    @wraps(function)
    def call(args, production, *rest, **kwargs):
        with registry_read_snapshot(production.registry_path):
            return function(args, production, *rest, **kwargs)

    return call


ADAPTATION_STATUSES = {
    "IDLE",
    "CANDIDATE_EVALUATION",
    "SECOND_ROUND_OBSERVING",
    "COMPLETED",
    "FROZEN",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def identity_dict(product: str, component: str) -> dict[str, str]:
    values = {
        "product": product.strip(),
        "component": component.strip(),
    }
    missing = [field for field, value in values.items() if not value]
    if missing:
        raise ValueError(
            "model identity contains empty fields: " + ", ".join(missing)
        )
    return values


def identity_key(
    identity: dict[str, str], backend: str = DEFAULT_BACKEND
) -> str:
    normalized = [
        *(str(identity[field]).strip() for field in IDENTITY_FIELDS),
        str(backend).strip().lower(),
    ]
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def adaptation_identity_key(identity: dict[str, str]) -> str:
    """Return a backend-independent key for one component adaptation incident."""

    normalized = [str(identity[field]).strip() for field in IDENTITY_FIELDS]
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _same_identity(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(
        str(left.get(field) or "").strip().casefold()
        == str(right.get(field) or "").strip().casefold()
        for field in IDENTITY_FIELDS
    )


def _matching_units(
    registry: dict[str, Any], identity: dict[str, str]
) -> list[tuple[str, dict[str, Any]]]:
    return [
        (route, unit)
        for route, unit in registry.get("models", {}).items()
        if _same_identity(unit.get("identity") or {}, identity)
    ]


def _role_references(
    registry: dict[str, Any], identity: dict[str, str], role: str
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    pointer = f"{role}_version"
    references: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for _route, unit in _matching_units(registry, identity):
        version_id = str(unit.get(pointer) or "")
        if not version_id:
            continue
        version = next(
            (
                item
                for item in unit.get("versions") or []
                if str(item.get("version_id") or "") == version_id
            ),
            None,
        )
        if version is not None:
            references.append(
                (str(unit.get("backend") or "").lower(), unit, version)
            )
    return references


def safe_name(value: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in value.strip()
    ).strip("._")
    return cleaned or "unnamed"


def review_cycle_name(version: dict[str, Any], index: int) -> str:
    """Return the stable human-review cycle name for one registry version."""

    explicit = str(version.get("review_cycle") or "").strip()
    if explicit:
        return explicit
    if index == 0:
        return "initial"
    version_id = str(version.get("version_id") or "").strip()
    if not version_id:
        raise ValueError("registered model version has no version_id")
    created_at = str(version.get("created_at") or "").strip()
    candidates = (created_at[:10], version_id[:10], version_id[:8])
    date = ""
    for candidate in candidates:
        match = re.fullmatch(r"(20\d{2})[-_/]?(\d{2})[-_/]?(\d{2})", candidate)
        if match:
            date = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
            break
    if not date:
        raise ValueError(
            f"registered model version has no usable created_at: {version_id}"
        )
    version_short = hashlib.sha256(version_id.encode("utf-8")).hexdigest()[:8]
    return f"retrain_{date}_{version_short}"


def review_cycle_lookup(
    registry_path: Path,
) -> dict[tuple[str, str, str, str], str]:
    """Map product/component/backend/version to its isolated review cycle."""

    registry = load_registry(registry_path)
    lookup: dict[tuple[str, str, str, str], str] = {}
    for unit in registry.get("models", {}).values():
        identity = unit.get("identity") or {}
        product = str(identity.get("product") or "").strip()
        component = str(identity.get("component") or "").strip()
        backend = str(unit.get("backend") or "").strip().lower()
        if not all((product, component, backend)):
            continue
        for index, version in enumerate(unit.get("versions") or []):
            version_id = str(version.get("version_id") or "").strip()
            if version_id:
                lookup[(product, component, backend, version_id)] = (
                    review_cycle_name(version, index)
                )
    return lookup


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_bicov_manifest(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        if "manifest_json" not in archive.files:
            raise ValueError(f"not a formal BiCov deployment bundle: {path}")
        manifest = json.loads(str(np.asarray(archive["manifest_json"]).item()))
    if manifest.get("format") != MODEL_FORMAT:
        raise ValueError(
            f"unsupported .bicov format {manifest.get('format')!r}: {path}"
        )
    release = str(manifest.get("release_version") or "")
    if not release.startswith("2.3"):
        raise ValueError(f"model is not a BiCov v2.3 release: {release!r}")
    return manifest


def empty_registry() -> dict[str, Any]:
    return {
        "format": REGISTRY_FORMAT,
        "version": REGISTRY_VERSION,
        "updated_at": utc_now(),
        "model_unit": [*IDENTITY_FIELDS, "detector_backend"],
        "backend_contracts": {
            "bicov_v2_3": {
                "model_format": MODEL_FORMAT,
                "release_version": "2.3-region-coherent",
                "score_field": "decision_score",
            },
            "subspacead": {
                "model_format": MODEL_FORMAT,
                "score_field": "global_ratio",
            },
            "patchcore": {
                "model_format": PATCHCORE_MODEL_FORMAT,
                "anomalib_version": "2.5.0",
                "score_field": "decision_score",
            },
        },
        "models": {},
        "adaptations": {},
    }


def _initialize_version_lifecycle(
    version: dict[str, Any], *, deployment_status: str = "SHADOW"
) -> None:
    version.setdefault("threshold_status", "CALIBRATING")
    version.setdefault("stable_status", "COLLECTING")
    version.setdefault("deployment_status", deployment_status)
    version.setdefault("stable_bundle", None)
    version.setdefault("retraining", {})
    version.setdefault(
        "lifecycle_updated_at", version.get("created_at") or utc_now()
    )


def migrate_registry(registry: dict[str, Any]) -> dict[str, Any]:
    """Upgrade legacy registry data in memory without changing model artifacts."""

    version_number = int(registry.get("version", -1))
    if version_number == REGISTRY_VERSION:
        pass
    elif version_number in LEGACY_REGISTRY_VERSIONS:
        registry["version"] = REGISTRY_VERSION
        registry["migrated_from_version"] = version_number
        registry["migrated_at"] = utc_now()
    else:
        raise ValueError(
            f"unsupported registry version: {registry.get('version')!r}"
        )
    registry.setdefault("adaptations", {})
    if not isinstance(registry["adaptations"], dict):
        raise ValueError("registry adaptations must be an object")
    for unit in registry.get("models", {}).values():
        unit.setdefault("candidate_version", None)
        active = str(unit.get("active_version") or "")
        candidate = str(unit.get("candidate_version") or "")
        for index, item in enumerate(unit.get("versions") or []):
            version_id = str(item.get("version_id") or "")
            if version_id == candidate:
                status = "SHADOW"
                role = "candidate"
            elif version_id == active:
                status = str(item.get("deployment_status") or "SHADOW")
                role = "active"
            else:
                status = "RETIRED"
                role = str(item.get("registry_role") or "retired")
            _initialize_version_lifecycle(item, deployment_status=status)
            item.setdefault("registry_role", role)
            item.setdefault(
                "review_cycle",
                "initial" if index == 0 else review_cycle_name(item, index),
            )
    return registry


def _default_adaptation_state(identity: dict[str, str]) -> dict[str, Any]:
    return {
        "identity": dict(identity),
        "incident_id": None,
        "status": "IDLE",
        "attempt_count": 0,
        "pending_candidate_backend": None,
        "pending_candidate_version": None,
        "observation_baseline_hashes": [],
        "last_attempt_result": None,
        "updated_at": utc_now(),
        "history": [],
    }


def get_adaptation_state(
    registry_path: Path, identity: dict[str, str]
) -> dict[str, Any]:
    """Read backend-independent retraining state for one component."""

    registry = load_registry(registry_path)
    state = registry.get("adaptations", {}).get(
        adaptation_identity_key(identity)
    )
    if state is None:
        return _default_adaptation_state(identity)
    result = dict(state)
    result["observation_baseline_hashes"] = list(
        state.get("observation_baseline_hashes") or []
    )
    result["history"] = list(state.get("history") or [])
    return result


def update_adaptation_state(
    registry_path: Path,
    identity: dict[str, str],
    updates: dict[str, Any],
    *,
    event: str,
    metadata: dict[str, Any] | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Atomically update one component's adaptation incident state."""

    if not event.strip():
        raise ValueError("adaptation event must not be empty")
    allowed = {
        "incident_id",
        "status",
        "attempt_count",
        "pending_candidate_backend",
        "pending_candidate_version",
        "observation_baseline_hashes",
        "last_attempt_result",
    }
    unknown = sorted(set(updates) - allowed)
    if unknown:
        raise ValueError(f"unsupported adaptation fields: {unknown}")
    status = str(updates.get("status") or "").upper()
    if status and status not in ADAPTATION_STATUSES:
        raise ValueError(f"unsupported adaptation status: {status!r}")
    attempt_count = updates.get("attempt_count")
    if attempt_count is not None and (
        isinstance(attempt_count, bool)
        or not isinstance(attempt_count, int)
        or attempt_count < 0
    ):
        raise ValueError(
            "adaptation attempt_count must be a non-negative integer"
        )
    baseline = updates.get("observation_baseline_hashes")
    if baseline is not None and (
        not isinstance(baseline, list)
        or any(not isinstance(item, str) for item in baseline)
    ):
        raise TypeError(
            "observation_baseline_hashes must be an array of strings"
        )

    key = adaptation_identity_key(identity)
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        adaptations = registry.setdefault("adaptations", {})
        state = (
            _default_adaptation_state(identity)
            if reset
            else dict(
                adaptations.get(key) or _default_adaptation_state(identity)
            )
        )
        before = {
            name: state.get(name)
            for name in allowed
            if name != "observation_baseline_hashes"
        }
        state.update(updates)
        if status:
            state["status"] = status
        if baseline is not None:
            state["observation_baseline_hashes"] = sorted(set(baseline))
        state["identity"] = dict(identity)
        state["updated_at"] = utc_now()
        history = list(state.get("history") or [])
        history.append(
            {
                "updated_at": state["updated_at"],
                "event": event.strip(),
                "before": before,
                "metadata": metadata or {},
            }
        )
        state["history"] = history[-100:]
        adaptations[key] = state
        save_registry(registry_path, registry)
        return dict(state)


def _assign_registration_role(
    registry: dict[str, Any],
    unit: dict[str, Any],
    identity: dict[str, str],
    version: dict[str, Any],
    registration_role: str,
) -> str:
    role = str(registration_role or "auto").strip().lower()
    if role not in {"auto", *VERSION_ROLES}:
        raise ValueError(
            f"unsupported registration role: {registration_role!r}"
        )
    active_references = _role_references(registry, identity, "active")
    if role == "auto":
        role = "candidate" if active_references else "active"
    if role == "candidate" and not active_references:
        raise ValueError(
            "cannot register a candidate before an active model exists"
        )

    all_existing_versions = sum(
        len(item.get("versions") or [])
        for _route, item in _matching_units(registry, identity)
    )
    version["registry_role"] = role
    version["review_cycle"] = (
        "initial"
        if role == "active" and all_existing_versions == 0
        else review_cycle_name(version, 1)
    )
    unit["versions"].append(version)

    if role == "active":
        for _route, other in _matching_units(registry, identity):
            for pointer in ("active_version", "candidate_version"):
                old_id = str(other.get(pointer) or "")
                if old_id and old_id != str(version["version_id"]):
                    old = next(
                        (
                            item
                            for item in other.get("versions") or []
                            if str(item.get("version_id") or "") == old_id
                        ),
                        None,
                    )
                    if old is not None:
                        old["deployment_status"] = "RETIRED"
                        old["registry_role"] = "retired"
                        old["lifecycle_updated_at"] = utc_now()
                other[pointer] = None
        unit["active_version"] = version["version_id"]
    else:
        for _route, other in _matching_units(registry, identity):
            old_id = str(other.get("candidate_version") or "")
            if old_id and old_id != str(version["version_id"]):
                old = next(
                    (
                        item
                        for item in other.get("versions") or []
                        if str(item.get("version_id") or "") == old_id
                    ),
                    None,
                )
                if old is not None:
                    old["deployment_status"] = "RETIRED"
                    old["registry_role"] = "retired"
                    old["lifecycle_updated_at"] = utc_now()
            other["candidate_version"] = None
        unit["candidate_version"] = version["version_id"]
    return role


def load_registry(path: Path) -> dict[str, Any]:
    cached = getattr(_READ_SNAPSHOTS, "values", {}).get(
        str(Path(path).resolve())
    )
    if cached is not None:
        return cached
    # Writers already hold this same reentrant lock. Decode/migrate outside the
    # inner read lock so normal readers do not hold an OS file open while parsing.
    with registry_lock(path):
        if not path.exists():
            return empty_registry()
        snapshot = read_registry_text(path)
    registry = json.loads(snapshot)
    if registry.get("format") != REGISTRY_FORMAT:
        raise ValueError(
            f"unsupported registry format: {registry.get('format')!r}"
        )
    if not isinstance(registry.get("models"), dict):
        raise ValueError("registry models must be an object")
    return migrate_registry(registry)


def _replace_registry_file_with_retry(source: Path, destination: Path) -> None:
    """Keep atomic replacement while tolerating brief Windows sharing errors."""
    attempts = 8
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            if attempt:
                logging.warning(
                    "Registry replacement recovered after %s attempts: %s",
                    attempt + 1,
                    destination,
                )
                record_registry_access_event(
                    source,
                    destination,
                    event="replace_recovered",
                    attempt=attempt + 1,
                )
            return
        except PermissionError as error:
            retry = (
                os.name == "nt"
                and getattr(error, "winerror", None) in {5, 32, 33}
                and attempt < attempts - 1
            )
            logging.warning(
                "Registry replacement denied: pid=%s attempt=%s/%s winerror=%s retry=%s destination=%s",
                os.getpid(),
                attempt + 1,
                attempts,
                getattr(error, "winerror", None),
                retry,
                destination,
            )
            if attempt == 0 or not retry:
                record_registry_access_event(
                    source,
                    destination,
                    event="replace_denied",
                    attempt=attempt + 1,
                    error=error,
                    preserve_pending=not retry,
                )
            if not retry:
                raise
            time.sleep(min(0.05 * (2**attempt), 0.5))


def save_registry(path: Path, registry: dict[str, Any]) -> None:
    with registry_lock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        registry["version"] = REGISTRY_VERSION
        registry["updated_at"] = utc_now()
        temp = path.with_name(
            f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            temp.write_text(
                json.dumps(
                    registry, ensure_ascii=False, indent=2, sort_keys=True
                ),
                encoding="utf-8",
            )
            _replace_registry_file_with_retry(temp, path)
        finally:
            try:
                if temp.exists():
                    temp.unlink()
            except OSError:
                # Preserve the original replacement error and its diagnostics.
                logging.exception(
                    "Could not clean failed registry temporary file: %s", temp
                )


@contextmanager
def registry_lock(
    registry_path: Path, timeout_seconds: float = 60.0
) -> Iterator[None]:
    registry_path = registry_path.resolve()
    key = os.path.normcase(str(registry_path))
    held = getattr(_REGISTRY_LOCK_STATE, "held", None)
    if held is None:
        held = _REGISTRY_LOCK_STATE.held = {}
    if key in held:
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
        return
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = registry_path.with_suffix(registry_path.suffix + ".lock")
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            descriptor = os.open(
                lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY
            )
            try:
                stream = os.fdopen(descriptor, "w", encoding="utf-8")
            except BaseException:
                os.close(descriptor)
                lock_path.unlink(missing_ok=True)
                raise
            try:
                with stream:
                    stream.write(
                        json.dumps(
                            {
                                "pid": os.getpid(),
                                "thread": threading.get_ident(),
                                "created_at": utc_now(),
                            }
                        )
                    )
            except BaseException:
                lock_path.unlink(missing_ok=True)
                raise
            break
        except (FileExistsError, PermissionError) as acquisition_error:
            # On Windows a recently unlinked lock may briefly be delete-pending;
            # CRT os.open reports EACCES instead of FileExistsError in that race.
            if isinstance(acquisition_error, PermissionError) and not (
                os.name == "nt"
                and (
                    acquisition_error.errno == errno.EACCES
                    or getattr(acquisition_error, "winerror", None)
                    in {5, 32, 33}
                )
            ):
                raise
            if time.monotonic() >= deadline:
                error = TimeoutError(
                    f"timed out waiting for registry lock: {lock_path}; last_error={acquisition_error!r}"
                )
                record_registry_access_event(
                    lock_path,
                    registry_path,
                    event="registry_lock_timeout",
                    attempt=1,
                    error=error,
                )
                raise error from acquisition_error
            # Never delete another worker's lock based only on its age. A long
            # running live worker must keep exclusivity; abandoned locks need
            # explicit owner verification before recovery.
            time.sleep(0.01)
    held[key] = 1
    try:
        yield
    finally:
        del held[key]
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _prepare_bicov_registration(
    registry_path: Path,
    model_path: Path,
    identity: dict[str, str],
    version_id: str,
    training_manifest_path: Path | None = None,
    backend: str = DEFAULT_BACKEND,
    deployment_threshold_override: float | None = None,
    deployment_threshold_source: str | None = None,
    registration_role: str = "auto",
) -> dict[str, Any]:
    registry_root = registry_path.parent.resolve()
    model_path = model_path.resolve()
    model_relative = model_path.relative_to(registry_root).as_posix()
    training_relative = None
    if training_manifest_path is not None:
        training_relative = (
            training_manifest_path.resolve()
            .relative_to(registry_root)
            .as_posix()
        )
    manifest = read_bicov_manifest(model_path)
    backend = backend.strip().lower()
    if backend not in {"bicov_v2_3", "subspacead"}:
        raise ValueError(
            f"model registration backend is not implemented: {backend!r}"
        )
    if (
        manifest.get("training_backend") == "subspacead"
        and backend != "subspacead"
    ):
        raise ValueError(
            "SubspaceAD-only artifact cannot be registered as a BiCov model"
        )
    route = identity_key(identity, backend)
    if backend == "subspacead":
        model_threshold = manifest.get("subspacead_threshold", 1.0)
        model_threshold_source = manifest.get(
            "subspacead_threshold_source", "legacy_normalized_global_ratio_1.0"
        )
        initial_threshold_metadata = manifest.get(
            "subspacead_threshold_metadata",
            {
                "policy": "legacy_normalized_global_ratio",
                "confidence": "research_baseline",
                "support_count": manifest.get("support_count"),
            },
        )
        score_field = "global_ratio"
        method = "Global SubspaceAD channel from formal BiCov bundle"
    else:
        model_threshold = manifest.get("decision_threshold")
        model_threshold_source = manifest.get("decision_threshold_source")
        initial_threshold_metadata = manifest.get(
            "decision_threshold_metadata", {}
        )
        score_field = "decision_score"
        method = manifest.get("method")
    if deployment_threshold_override is not None and (
        not np.isfinite(deployment_threshold_override)
        or deployment_threshold_override <= 0.0
    ):
        raise ValueError(
            "deployment threshold override must be finite and positive"
        )
    deployment_threshold = (
        model_threshold
        if deployment_threshold_override is None
        else float(deployment_threshold_override)
    )
    deployment_source = (
        model_threshold_source
        if deployment_threshold_override is None
        else str(deployment_threshold_source or "registration_override")
    )
    version = {
        "version_id": version_id,
        "created_at": utc_now(),
        "model_path": model_relative,
        "model_sha256": sha256_file(model_path),
        "training_manifest_path": training_relative,
        "release_version": manifest.get("release_version"),
        "backend": backend,
        "score_field": score_field,
        "method": method,
        "support_count": manifest.get("support_count"),
        "model_threshold": model_threshold,
        "model_threshold_source": model_threshold_source,
        "initial_threshold_metadata": initial_threshold_metadata,
        "threshold_confidence": initial_threshold_metadata.get("confidence"),
        "deployment_threshold": deployment_threshold,
        "deployment_threshold_source": deployment_source,
        "threshold_status": "CALIBRATING",
        "stable_status": "COLLECTING",
        "deployment_status": "SHADOW",
        "stable_bundle": None,
        "lifecycle_updated_at": utc_now(),
    }
    return {
        "route": route,
        "identity": identity,
        "backend": backend,
        "version": version,
        "registration_role": registration_role,
    }


def _apply_prepared_registration(
    registry: dict[str, Any], prepared: dict[str, Any], *, allow_existing: bool
) -> dict[str, Any]:
    route = str(prepared["route"])
    identity = dict(prepared["identity"])
    backend = str(prepared["backend"])
    version = dict(prepared["version"])
    unit = registry["models"].setdefault(
        route,
        {
            "identity": identity,
            "backend": backend,
            "active_version": None,
            "candidate_version": None,
            "versions": [],
        },
    )
    if unit.get("identity") != identity or unit.get("backend") != backend:
        raise ValueError(f"identity hash collision for route {route}")
    existing = next(
        (
            item
            for item in unit["versions"]
            if item.get("version_id") == version["version_id"]
        ),
        None,
    )
    if existing is not None:
        if allow_existing and existing.get("model_path") == version.get(
            "model_path"
        ):
            return existing
        raise ValueError(f"duplicate version_id {version['version_id']!r}")
    _assign_registration_role(
        registry,
        unit,
        identity,
        version,
        str(prepared["registration_role"]),
    )
    return version


def register_model(
    registry_path: Path,
    model_path: Path,
    identity: dict[str, str],
    version_id: str,
    training_manifest_path: Path | None = None,
    backend: str = DEFAULT_BACKEND,
    deployment_threshold_override: float | None = None,
    deployment_threshold_source: str | None = None,
    registration_role: str = "auto",
) -> dict[str, Any]:
    prepared = _prepare_bicov_registration(
        registry_path,
        model_path,
        identity,
        version_id,
        training_manifest_path,
        backend,
        deployment_threshold_override,
        deployment_threshold_source,
        registration_role,
    )
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        version = _apply_prepared_registration(
            registry, prepared, allow_existing=False
        )
        save_registry(registry_path, registry)
    return version


def register_models_batch(
    registry_path: Path,
    requests: list[dict[str, Any]],
    *,
    allow_existing: bool = True,
) -> list[dict[str, Any]]:
    """Register multiple BiCov/SubspaceAD models with one Registry rewrite."""

    if not requests:
        return []
    prepared = [
        _prepare_bicov_registration(
            registry_path,
            Path(request["model_path"]),
            dict(request["identity"]),
            str(request["version_id"]),
            Path(request["training_manifest_path"])
            if request.get("training_manifest_path")
            else None,
            str(request.get("backend") or DEFAULT_BACKEND),
            request.get("deployment_threshold_override"),
            request.get("deployment_threshold_source"),
            str(request.get("registration_role") or "auto"),
        )
        for request in requests
    ]
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        versions = [
            _apply_prepared_registration(
                registry, item, allow_existing=allow_existing
            )
            for item in prepared
        ]
        save_registry(registry_path, registry)
    return versions


def register_patchcore_model(
    registry_path: Path,
    model_path: Path,
    identity: dict[str, str],
    version_id: str,
    manifest_path: Path,
    deployment_threshold: float,
    registration_role: str = "auto",
) -> dict[str, Any]:
    """Register one validated Anomalib PatchCore Torch export."""
    if not np.isfinite(deployment_threshold) or deployment_threshold <= 0.0:
        raise ValueError(
            "PatchCore deployment threshold must be finite and positive"
        )
    registry_root = registry_path.parent.resolve()
    model_path = model_path.resolve()
    manifest_path = manifest_path.resolve()
    model_relative = model_path.relative_to(registry_root).as_posix()
    manifest_relative = manifest_path.relative_to(registry_root).as_posix()
    if model_path.suffix.lower() != ".pt" or not model_path.is_file():
        raise ValueError(
            f"PatchCore model must be an existing .pt export: {model_path}"
        )
    artifact_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(artifact_manifest, dict):
        raise TypeError("PatchCore manifest must be a JSON object")
    backend = "patchcore"
    route = identity_key(identity, backend)
    version = {
        "version_id": version_id,
        "created_at": utc_now(),
        "model_path": model_relative,
        "model_sha256": sha256_file(model_path),
        "training_manifest_path": manifest_relative,
        "release_version": "anomalib-2.5.0",
        "backend": backend,
        "artifact_format": PATCHCORE_MODEL_FORMAT,
        "score_field": "decision_score",
        "method": "PatchCore (Anomalib Torch export)",
        "support_count": artifact_manifest.get(
            "support_count", artifact_manifest.get("train_images")
        ),
        "model_threshold": float(deployment_threshold),
        "model_threshold_source": artifact_manifest.get(
            "decision_threshold_source", "patchcore_import"
        ),
        "initial_threshold_metadata": artifact_manifest.get(
            "decision_threshold_metadata", {}
        ),
        "threshold_confidence": artifact_manifest.get(
            "decision_threshold_metadata", {}
        ).get("confidence"),
        "deployment_threshold": float(deployment_threshold),
        "deployment_threshold_source": artifact_manifest.get(
            "decision_threshold_source", "patchcore_import"
        ),
        "threshold_status": "CALIBRATING",
        "stable_status": "COLLECTING",
        "deployment_status": "SHADOW",
        "stable_bundle": None,
        "lifecycle_updated_at": utc_now(),
    }
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        contracts = registry.setdefault("backend_contracts", {})
        contracts.setdefault(
            "patchcore",
            {
                "model_format": PATCHCORE_MODEL_FORMAT,
                "anomalib_version": "2.5.0",
                "score_field": "decision_score",
            },
        )
        unit = registry["models"].setdefault(
            route,
            {
                "identity": identity,
                "backend": backend,
                "active_version": None,
                "candidate_version": None,
                "versions": [],
            },
        )
        if unit.get("identity") != identity or unit.get("backend") != backend:
            raise ValueError(f"identity hash collision for route {route}")
        if any(
            item.get("version_id") == version_id for item in unit["versions"]
        ):
            raise ValueError(f"duplicate version_id {version_id!r}")
        _assign_registration_role(
            registry, unit, identity, version, registration_role
        )
        save_registry(registry_path, registry)
    return version


def resolve_version(
    registry_path: Path,
    identity: dict[str, str],
    backend: str = DEFAULT_BACKEND,
    *,
    role: str = "active",
    version_id: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    registry = load_registry(registry_path)
    backend = backend.strip().lower()
    route = identity_key(identity, backend)
    unit = registry["models"].get(route)
    if (
        unit is None
        or unit.get("identity") != identity
        or unit.get("backend") != backend
    ):
        raise KeyError(f"model unit is not registered: {identity} / {backend}")
    normalized_role = str(role or "active").strip().lower()
    if normalized_role not in VERSION_ROLES:
        raise ValueError(f"unsupported registry version role: {role!r}")
    selected = str(version_id or unit.get(f"{normalized_role}_version") or "")
    if not selected:
        raise KeyError(
            f"{normalized_role} version is not registered for {identity} / {backend}"
        )
    version = next(
        (
            item
            for item in unit.get("versions", [])
            if item.get("version_id") == selected
        ),
        None,
    )
    if version is None:
        raise ValueError(
            f"{normalized_role} version {selected!r} is missing for {identity}"
        )
    version["registry_role"] = (
        "candidate"
        if selected == str(unit.get("candidate_version") or "")
        else "active"
    )
    model_path = (registry_path.parent / version["model_path"]).resolve()
    model_path.relative_to(registry_path.parent.resolve())
    if backend == "patchcore":
        if model_path.suffix.lower() != ".pt" or not model_path.is_file():
            raise ValueError(
                f"invalid registered PatchCore artifact: {model_path}"
            )
    else:
        read_bicov_manifest(model_path)
    return model_path, version


def resolve_active(
    registry_path: Path,
    identity: dict[str, str],
    backend: str = DEFAULT_BACKEND,
) -> tuple[Path, dict[str, Any]]:
    return resolve_version(registry_path, identity, backend, role="active")


def resolve_candidate(
    registry_path: Path,
    identity: dict[str, str],
    backend: str = DEFAULT_BACKEND,
) -> tuple[Path, dict[str, Any]]:
    return resolve_version(registry_path, identity, backend, role="candidate")


def resolve_component_version(
    registry_path: Path,
    identity: dict[str, str],
    *,
    role: str,
    preferred_backend: str | None = None,
) -> tuple[str, Path, dict[str, Any]]:
    """Resolve a component role even when active and candidate use different backends."""

    normalized_role = str(role or "").strip().lower()
    if normalized_role not in VERSION_ROLES:
        raise ValueError(f"unsupported registry version role: {role!r}")
    registry = load_registry(registry_path)
    references = _role_references(registry, identity, normalized_role)
    if not references:
        raise KeyError(
            f"{normalized_role} model is not registered for {identity}"
        )
    preferred = str(preferred_backend or "").strip().lower()
    if len(references) > 1 and preferred:
        preferred_matches = [
            item for item in references if item[0] == preferred
        ]
        if len(preferred_matches) == 1:
            references = preferred_matches
    if len(references) > 1:
        monitoring = [
            item
            for item in references
            if str(item[2].get("deployment_status") or "").upper()
            == "MONITORING"
        ]
        if len(monitoring) == 1:
            references = monitoring
    if len(references) != 1:
        routes = [
            f"{backend}/{version.get('version_id')}"
            for backend, _unit, version in references
        ]
        raise RuntimeError(
            f"multiple {normalized_role} routes found for {identity}: "
            + ", ".join(routes)
        )
    backend, _unit, version = references[0]
    model_path, resolved = resolve_version(
        registry_path,
        identity,
        backend,
        role=normalized_role,
        version_id=str(version["version_id"]),
    )
    return backend, model_path, resolved


def record_promotion_evaluation(
    registry_path: Path,
    identity: dict[str, str],
    backend: str,
    version_id: str,
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    """Attach auditable paired active/candidate comparison evidence to a version."""

    backend = backend.strip().lower()
    route = identity_key(identity, backend)
    payload = dict(evaluation)
    payload["evaluated_at"] = str(payload.get("evaluated_at") or utc_now())
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        unit = registry["models"].get(route)
        if unit is None or not _same_identity(
            unit.get("identity") or {}, identity
        ):
            raise KeyError(
                f"model unit is not registered: {identity} / {backend}"
            )
        version = next(
            (
                item
                for item in unit.get("versions") or []
                if str(item.get("version_id") or "") == str(version_id)
            ),
            None,
        )
        if version is None:
            raise KeyError(f"registry version is missing: {version_id!r}")
        version["promotion_evaluation"] = payload
        version["lifecycle_updated_at"] = utc_now()
        save_registry(registry_path, registry)
        return dict(version)


def record_retraining_metadata(
    registry_path: Path,
    identity: dict[str, str],
    backend: str,
    version_id: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Attach auditable adaptation state to one exact model version."""

    if not isinstance(metadata, dict):
        raise TypeError("retraining metadata must be a JSON object")
    backend = backend.strip().lower()
    route = identity_key(identity, backend)
    payload = dict(metadata)
    round_value = payload.get("adaptation_round")
    if isinstance(round_value, bool) or not isinstance(round_value, int):
        raise TypeError("retraining adaptation_round must be an integer")
    if round_value < 0:
        raise ValueError("retraining adaptation_round must not be negative")
    payload["updated_at"] = str(payload.get("updated_at") or utc_now())
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        unit = registry["models"].get(route)
        if unit is None or not _same_identity(
            unit.get("identity") or {}, identity
        ):
            raise KeyError(
                f"model unit is not registered: {identity} / {backend}"
            )
        version = next(
            (
                item
                for item in unit.get("versions") or []
                if str(item.get("version_id") or "") == str(version_id)
            ),
            None,
        )
        if version is None:
            raise KeyError(f"registry version is missing: {version_id!r}")
        version["retraining"] = payload
        version["lifecycle_updated_at"] = payload["updated_at"]
        version.setdefault("lifecycle_history", []).append(
            {
                "updated_at": payload["updated_at"],
                "event": "RETRAINING_METADATA_UPDATED",
                "metadata": payload,
            }
        )
        if len(version["lifecycle_history"]) > 100:
            del version["lifecycle_history"][:-100]
        save_registry(registry_path, registry)
        return dict(version)


def lifecycle_allows_daily(version: dict[str, Any]) -> bool:
    return (
        str(version.get("registry_role") or "active").lower() == "active"
        and str(version.get("threshold_status") or "").upper() == "READY"
        and str(version.get("stable_status") or "").upper() == "READY"
        and str(version.get("deployment_status") or "").upper() == "MONITORING"
    )


def update_version_lifecycle(
    registry_path: Path,
    identity: dict[str, str],
    backend: str,
    version_id: str,
    *,
    threshold_status: str | None = None,
    stable_status: str | None = None,
    deployment_status: str | None = None,
    stable_bundle: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    backend = backend.strip().lower()
    route = identity_key(identity, backend)
    normalized_threshold = (
        None if threshold_status is None else threshold_status.upper()
    )
    normalized_stable = None if stable_status is None else stable_status.upper()
    normalized_deployment = (
        None if deployment_status is None else deployment_status.upper()
    )
    if (
        normalized_threshold is not None
        and normalized_threshold not in THRESHOLD_STATUSES
    ):
        raise ValueError(f"unsupported threshold status: {threshold_status!r}")
    if (
        normalized_stable is not None
        and normalized_stable not in STABLE_STATUSES
    ):
        raise ValueError(f"unsupported stable status: {stable_status!r}")
    if (
        normalized_deployment is not None
        and normalized_deployment not in DEPLOYMENT_STATUSES
    ):
        raise ValueError(
            f"unsupported deployment status: {deployment_status!r}"
        )
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        unit = registry["models"].get(route)
        if (
            unit is None
            or unit.get("identity") != identity
            or unit.get("backend") != backend
        ):
            raise KeyError(
                f"model unit is not registered: {identity} / {backend}"
            )
        version = next(
            (
                item
                for item in unit.get("versions", [])
                if item.get("version_id") == version_id
            ),
            None,
        )
        if version is None:
            raise KeyError(f"registry version is missing: {version_id!r}")
        before = {
            "threshold_status": version.get("threshold_status"),
            "stable_status": version.get("stable_status"),
            "deployment_status": version.get("deployment_status"),
            "stable_bundle": version.get("stable_bundle"),
        }
        if normalized_threshold is not None:
            version["threshold_status"] = normalized_threshold
        if normalized_stable is not None:
            version["stable_status"] = normalized_stable
        if normalized_deployment is not None:
            version["deployment_status"] = normalized_deployment
        if stable_bundle is not None:
            version["stable_bundle"] = stable_bundle
        version["lifecycle_updated_at"] = utc_now()
        version.setdefault("lifecycle_history", []).append(
            {
                "updated_at": version["lifecycle_updated_at"],
                "before": before,
                "after": {
                    "threshold_status": version.get("threshold_status"),
                    "stable_status": version.get("stable_status"),
                    "deployment_status": version.get("deployment_status"),
                    "stable_bundle": version.get("stable_bundle"),
                },
                "metadata": metadata or {},
            }
        )
        if len(version["lifecycle_history"]) > 100:
            del version["lifecycle_history"][:-100]
        save_registry(registry_path, registry)
        return dict(version)


def activate_candidate_version(
    registry_path: Path,
    identity: dict[str, str],
    backend: str,
    version_id: str,
    *,
    force: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replace Active after an offline paired comparison, before Stable is ready.

    This is deliberately different from :func:`promote_version`: the accepted
    detector becomes the sole production inference route immediately, while its
    Threshold may continue calibrating and its version-specific Stable remains
    COLLECTING.  MONITORING is still entered only through ``promote_version``.
    """

    backend = backend.strip().lower()
    route = identity_key(identity, backend)
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        unit = registry["models"].get(route)
        if unit is None or not _same_identity(
            unit.get("identity") or {}, identity
        ):
            raise KeyError(
                f"model unit is not registered: {identity} / {backend}"
            )
        if str(unit.get("candidate_version") or "") != str(version_id):
            raise RuntimeError("requested version is not the current candidate")
        version = next(
            (
                item
                for item in unit.get("versions") or []
                if str(item.get("version_id") or "") == str(version_id)
            ),
            None,
        )
        if version is None:
            raise KeyError(f"registry version is missing: {version_id!r}")
        evaluation = version.get("promotion_evaluation") or {}
        if not force and str(evaluation.get("status") or "").upper() != "PASS":
            raise RuntimeError(
                "candidate cannot become Active until paired comparison passes"
            )

        active_references = _role_references(registry, identity, "active")
        expected = {
            (str(name).lower(), str(item.get("version_id") or ""))
            for name, _old_unit, item in active_references
        }
        evaluated = {
            (
                str(evaluation.get("active_backend") or "").lower(),
                str(evaluation.get("active_version") or ""),
            )
        }
        if not force and expected != evaluated:
            raise RuntimeError(
                "candidate comparison is stale because the Active model changed"
            )

        previous_active: list[dict[str, str]] = []
        for _other_route, other in _matching_units(registry, identity):
            old_active = str(other.get("active_version") or "")
            if old_active:
                old = next(
                    (
                        item
                        for item in other.get("versions") or []
                        if str(item.get("version_id") or "") == old_active
                    ),
                    None,
                )
                if old is not None:
                    previous_active.append(
                        {
                            "backend": str(other.get("backend") or "").lower(),
                            "version_id": old_active,
                        }
                    )
                    old["deployment_status"] = "RETIRED"
                    old["registry_role"] = "retired"
                    old["lifecycle_updated_at"] = utc_now()
            other["active_version"] = None
            other["candidate_version"] = None

        unit["active_version"] = version_id
        version["registry_role"] = "active"
        version["deployment_status"] = "ACTIVE"
        version["stable_status"] = "COLLECTING"
        version["stable_bundle"] = None
        version["activated_at"] = utc_now()
        version["lifecycle_updated_at"] = version["activated_at"]
        version.setdefault("lifecycle_history", []).append(
            {
                "updated_at": version["activated_at"],
                "event": "CANDIDATE_ACCEPTED_AS_ACTIVE",
                "previous_active": previous_active,
                "metadata": metadata or {},
            }
        )
        save_registry(registry_path, registry)
        return dict(version)


def reject_candidate_version(
    registry_path: Path,
    identity: dict[str, str],
    backend: str,
    version_id: str,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retain an auditable failed Candidate without changing Active routing."""

    backend = backend.strip().lower()
    route = identity_key(identity, backend)
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        unit = registry["models"].get(route)
        if unit is None or not _same_identity(
            unit.get("identity") or {}, identity
        ):
            raise KeyError(
                f"model unit is not registered: {identity} / {backend}"
            )
        if str(unit.get("candidate_version") or "") != str(version_id):
            raise RuntimeError("requested version is not the current candidate")
        version = next(
            (
                item
                for item in unit.get("versions") or []
                if str(item.get("version_id") or "") == str(version_id)
            ),
            None,
        )
        if version is None:
            raise KeyError(f"registry version is missing: {version_id!r}")
        version["registry_role"] = "rejected"
        version["deployment_status"] = "RETIRED"
        version["rejected_at"] = utc_now()
        version["lifecycle_updated_at"] = version["rejected_at"]
        version.setdefault("lifecycle_history", []).append(
            {
                "updated_at": version["rejected_at"],
                "event": "CANDIDATE_REJECTED",
                "metadata": metadata or {},
            }
        )
        unit["candidate_version"] = None
        save_registry(registry_path, registry)
        return dict(version)


def promote_version(
    registry_path: Path,
    identity: dict[str, str],
    backend: str,
    version_id: str,
    *,
    force: bool = False,
    require_better_than_active: bool = True,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically promote a ready active/candidate version to production monitoring."""

    backend = backend.strip().lower()
    route = identity_key(identity, backend)
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        unit = registry["models"].get(route)
        if (
            unit is None
            or unit.get("identity") != identity
            or unit.get("backend") != backend
        ):
            raise KeyError(
                f"model unit is not registered: {identity} / {backend}"
            )
        version = next(
            (
                item
                for item in unit.get("versions", [])
                if item.get("version_id") == version_id
            ),
            None,
        )
        if version is None:
            raise KeyError(f"registry version is missing: {version_id!r}")
        if not force and (
            version.get("threshold_status") != "READY"
            or version.get("stable_status") != "READY"
        ):
            raise RuntimeError(
                "model version cannot enter MONITORING until threshold and Stable are READY"
            )
        active_references = _role_references(registry, identity, "active")
        target_is_active = any(
            backend_name == backend
            and str(item.get("version_id") or "") == str(version_id)
            for backend_name, _active_unit, item in active_references
        )
        previous_active = [
            {
                "backend": backend_name,
                "version_id": str(item.get("version_id") or ""),
            }
            for backend_name, _active_unit, item in active_references
            if not (
                backend_name == backend
                and str(item.get("version_id") or "") == str(version_id)
            )
        ]
        if (
            not force
            and require_better_than_active
            and previous_active
            and not target_is_active
        ):
            evaluation = version.get("promotion_evaluation") or {}
            if str(evaluation.get("status") or "").upper() != "PASS":
                raise RuntimeError(
                    "candidate cannot replace active model until paired promotion evaluation passes"
                )
            expected = {
                (item["backend"], item["version_id"])
                for item in previous_active
            }
            evaluated = {
                (
                    str(evaluation.get("active_backend") or "").lower(),
                    str(evaluation.get("active_version") or ""),
                )
            }
            if expected != evaluated:
                raise RuntimeError(
                    "candidate promotion evaluation is stale because the active model changed"
                )

        for _other_route, other in _matching_units(registry, identity):
            old_active = str(other.get("active_version") or "")
            if old_active and not (
                other is unit and old_active == str(version_id)
            ):
                old = next(
                    (
                        item
                        for item in other.get("versions") or []
                        if str(item.get("version_id") or "") == old_active
                    ),
                    None,
                )
                if old is not None:
                    old["deployment_status"] = "RETIRED"
                    old["registry_role"] = "retired"
                    old["lifecycle_updated_at"] = utc_now()
                other["active_version"] = None
            other["candidate_version"] = None
        unit["active_version"] = version_id
        version["registry_role"] = "active"
        version["deployment_status"] = "MONITORING"
        version["promoted_at"] = utc_now()
        version["lifecycle_updated_at"] = version["promoted_at"]
        version.setdefault("lifecycle_history", []).append(
            {
                "updated_at": version["promoted_at"],
                "event": "PROMOTED_TO_MONITORING",
                "previous_active": previous_active,
                "metadata": metadata or {},
            }
        )
        save_registry(registry_path, registry)
        return dict(version)


def refresh_threshold_readiness(
    registry_path: Path,
    identity: dict[str, str],
    backend: str,
    version_id: str,
    *,
    minimum_applies: int = 2,
    consecutive_rounds: int = 2,
    relative_tolerance: float = 0.05,
    minimum_balanced_accuracy: float = 0.0,
    minimum_ok_only: int = 10,
    maximum_ok_only_overkill_rate: float = 0.20,
) -> dict[str, Any]:
    """Derive Threshold readiness from consecutive applied human-review updates."""

    if minimum_applies < 1 or consecutive_rounds < 1:
        raise ValueError("Threshold readiness counts must be positive")
    if not 0.0 <= relative_tolerance < 1.0:
        raise ValueError(
            "Threshold readiness relative tolerance must be in [0, 1)"
        )
    if not 0.0 <= minimum_balanced_accuracy <= 1.0:
        raise ValueError("minimum balanced accuracy must be in [0, 1]")
    if minimum_ok_only < 1 or not 0.0 <= maximum_ok_only_overkill_rate <= 1.0:
        raise ValueError("invalid OK-only readiness limits")
    registry = load_registry(registry_path)
    backend = backend.strip().lower()
    unit = registry["models"].get(identity_key(identity, backend))
    if unit is None:
        raise KeyError(f"model unit is not registered: {identity} / {backend}")
    version = next(
        (
            item
            for item in unit.get("versions", [])
            if item.get("version_id") == version_id
        ),
        None,
    )
    if version is None:
        raise KeyError(f"registry version is missing: {version_id!r}")
    events = [
        event
        for event in version.get("threshold_history") or []
        if str(event.get("new_source") or "").startswith("confirmed_review:")
    ]
    changes: list[float] = []
    for event in events:
        old_value = event.get("old_threshold")
        new_value = event.get("new_threshold")
        try:
            old = float(old_value)
            new = float(new_value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(old) and np.isfinite(new) and old > 0.0:
            changes.append(abs(new - old) / old)
    recent = changes[-consecutive_rounds:]
    balanced_accuracy: float | None = None
    if events:
        metadata = events[-1].get("metadata") or {}
        try:
            value = float(metadata.get("balanced_accuracy"))
            if np.isfinite(value):
                balanced_accuracy = value
        except (TypeError, ValueError):
            ok_count = metadata.get("ok_count")
            ng_count = metadata.get("ng_count")
            overkill_count = metadata.get("overkill_count")
            underkill_count = metadata.get("underkill_count")
            try:
                ok_total = int(ok_count)
                ng_total = int(ng_count)
                if ok_total > 0 and ng_total > 0:
                    balanced_accuracy = (
                        1.0
                        - (
                            int(overkill_count) / ok_total
                            + int(underkill_count) / ng_total
                        )
                        / 2.0
                    )
            except (TypeError, ValueError):
                balanced_accuracy = None
    latest_metadata = (events[-1].get("metadata") or {}) if events else {}
    ok_only = (
        bool(events)
        and "ng_count" in latest_metadata
        and "ok_count" in latest_metadata
        and int(latest_metadata.get("ng_count") or 0) == 0
    )
    ok_only_count = int(latest_metadata.get("ok_count") or 0)
    ok_only_overkill_rate = (
        int(latest_metadata.get("overkill_count") or 0) / ok_only_count
        if ok_only_count
        else None
    )
    ok_only_ready = (
        ok_only
        and ok_only_count >= minimum_ok_only
        and ok_only_overkill_rate is not None
        and ok_only_overkill_rate <= maximum_ok_only_overkill_rate + 1.0e-12
    )
    balanced_accuracy_ready = (
        ok_only_ready
        if ok_only
        else minimum_balanced_accuracy <= 0.0
        or (
            balanced_accuracy is not None
            and balanced_accuracy + 1.0e-12 >= minimum_balanced_accuracy
        )
    )
    adaptation = (
        registry.get("adaptations", {}).get(adaptation_identity_key(identity))
        or {}
    )
    adaptation_attempts = int(adaptation.get("attempt_count") or 0)
    adaptation_status = str(adaptation.get("status") or "IDLE").upper()
    adaptation_ready = adaptation_attempts == 0 or adaptation_status in {
        "COMPLETED",
        "FROZEN",
    }
    ready = (
        len(events) >= minimum_applies
        and len(recent) == consecutive_rounds
        and all(change <= relative_tolerance for change in recent)
        and balanced_accuracy_ready
        and adaptation_ready
    )
    status = "READY" if ready else "CALIBRATING"
    updated = update_version_lifecycle(
        registry_path,
        identity,
        backend,
        version_id,
        threshold_status=status,
        metadata={
            "event": "THRESHOLD_READINESS_EVALUATED",
            "applied_updates": len(events),
            "recent_relative_changes": recent,
            "minimum_applies": minimum_applies,
            "consecutive_rounds": consecutive_rounds,
            "relative_tolerance": relative_tolerance,
            "balanced_accuracy": balanced_accuracy,
            "minimum_balanced_accuracy": minimum_balanced_accuracy,
            "balanced_accuracy_ready": balanced_accuracy_ready,
            "validation_mode": "OK_ONLY_NG_UNVERIFIED"
            if ok_only
            else "OK_AND_NG",
            "ok_only_count": ok_only_count if ok_only else None,
            "ok_only_overkill_rate": ok_only_overkill_rate if ok_only else None,
            "minimum_ok_only": minimum_ok_only,
            "maximum_ok_only_overkill_rate": maximum_ok_only_overkill_rate,
            "adaptation_status": adaptation_status,
            "adaptation_attempts": adaptation_attempts,
            "adaptation_ready": adaptation_ready,
            "ready": ready,
        },
    )
    if ready and adaptation_attempts > 0 and adaptation_status != "FROZEN":
        update_adaptation_state(
            registry_path,
            identity,
            {"status": "FROZEN"},
            event="THRESHOLD_FINALIZED",
            metadata={"backend": backend, "version_id": version_id},
        )
        adaptation_status = "FROZEN"
    return {
        "ready": ready,
        "threshold_status": status,
        "applied_updates": len(events),
        "recent_relative_changes": recent,
        "balanced_accuracy": balanced_accuracy,
        "minimum_balanced_accuracy": minimum_balanced_accuracy,
        "balanced_accuracy_ready": balanced_accuracy_ready,
        "validation_mode": "OK_ONLY_NG_UNVERIFIED" if ok_only else "OK_AND_NG",
        "ok_only_count": ok_only_count if ok_only else None,
        "ok_only_overkill_rate": ok_only_overkill_rate if ok_only else None,
        "adaptation_status": adaptation_status,
        "adaptation_ready": adaptation_ready,
        "version": updated,
    }


def set_deployment_threshold(
    registry_path: Path,
    identity: dict[str, str],
    threshold: float,
    source: str,
    backend: str = DEFAULT_BACKEND,
    expected_version_id: str | None = None,
    target_version_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("deployment threshold must be finite and positive")
    if not source.strip():
        raise ValueError("threshold source must not be empty")
    backend = backend.strip().lower()
    route = identity_key(identity, backend)
    with registry_lock(registry_path):
        registry = load_registry(registry_path)
        unit = registry["models"].get(route)
        if (
            unit is None
            or unit.get("identity") != identity
            or unit.get("backend") != backend
        ):
            raise KeyError(
                f"model unit is not registered: {identity} / {backend}"
            )
        active = str(unit.get("active_version") or "")
        selected = str(target_version_id or active)
        if expected_version_id is not None and selected != expected_version_id:
            raise RuntimeError(
                "target model changed during threshold calibration: "
                f"expected {expected_version_id!r}, found {selected!r}"
            )
        version = next(
            item
            for item in unit["versions"]
            if item.get("version_id") == selected
        )
        old_threshold = version.get("deployment_threshold")
        old_source = version.get("deployment_threshold_source")
        history = version.setdefault("threshold_history", [])
        history.append(
            {
                "updated_at": utc_now(),
                "old_threshold": old_threshold,
                "old_source": old_source,
                "new_threshold": float(threshold),
                "new_source": source.strip(),
                "metadata": metadata or {},
            }
        )
        if len(history) > 100:
            del history[:-100]
        version["deployment_threshold"] = float(threshold)
        version["deployment_threshold_source"] = source.strip()
        version["threshold_updated_at"] = utc_now()
        save_registry(registry_path, registry)
    return version
