"""Launch a small program package against a separate, persistent data directory.

The engine intentionally retains its original relative-path contract. A tiny
program mirror in data_root/engine lets existing inference and update code keep
using that contract while the transferable program package stays data-free.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

SKIP_DIRS = {
    "runtime",
    "reports",
    "inbox",
    "__pycache__",
    ".pytest_cache",
    "bench",
}
MUTABLE_CONFIG = {"config/deployment.json", "config/production_ks.json"}
ENTRIES = {
    "check",
    "initial",
    "cutover",
    "receiver",
    "worker",
    "updater",
    "report",
    "control",
}
CLEANUP_MANIFEST = "DELIVERY_CLEANUP_PATCH_MANIFEST.json"
REFACTOR_MANIFEST = "REFACTOR_PATCH_MANIFEST.json"

# Standalone reports do not participate in receiving, inference or updates.
# Unknown modules inside deployment/autotraining remain protected by default.
REPORT_MODULES = {
    "deployment/offline_xml_rs_report.py",
    "deployment/offline_txt_results.py",
    "deployment/current_model_evaluation.py",
}
CORE_TOOLS = {
    "tools/data_root_bootstrap.py",
    "tools/production_entry.ps1",
    "tools/production_cutover.py",
    "tools/ok_collector/collect_ok.py",
    "tools/ok_collector/source_discovery.py",
    "tools/collect_initial_ok.py",
}
CORE_ROOT_LAUNCHERS = {
    "00_production_check.bat",
    "02_train_initial.bat",
    "23_approve_candidates.bat",
    "09_production_cutover.bat",
    "10_production_receiver.bat",
    "20_production_worker.bat",
    "25_production_updater.bat",
}
SNAPSHOT_POLICY = "service-core-v1"


@contextmanager
def file_lock(path: Path, *, timeout: float = 0):
    """An OS-held lock; closing a crashed launcher releases it on Windows."""
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        limit = time.monotonic() + timeout
        while True:
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= limit:
                    raise RuntimeError(
                        f"Another launcher holds {path.name}"
                    ) from None
                time.sleep(0.1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def atomic_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(target: Path, value: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_files(root: Path) -> list[tuple[str, Path, str]]:
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(
            part in SKIP_DIRS or part.startswith("_tmp")
            for part in relative.parts[:-1]
        ):
            continue
        name = relative.as_posix()
        files.append(
            (name, path, hashlib.sha256(path.read_bytes()).hexdigest())
        )
    return sorted(files)


def service_core(name: str) -> bool:
    """Separate executable service dependencies from independent tool files."""
    path = Path(name)
    normalized = path.as_posix().casefold()
    if normalized in {
        "config/type_routes.json",
        "config/type_routes.example.json",
        "config/chiprc_types.txt",
        "config/tri_integration.json",
        "config/3d_defect_exclusions.json",
    }:
        return False  # Front/merge configuration; the model owner consumes frozen tasks.
    parts = normalized.split("/")
    if normalized in REPORT_MODULES or path.suffix.casefold() in {
        ".md",
        ".rst",
    }:
        return False
    if parts[0] in {"deployment", "autotraining", "config"}:
        return True
    if parts[0] == "launchers":
        return not parts[-1].startswith(
            ("30_", "31_", "32_", "35_", "50_", "99_")
        )
    if normalized in CORE_TOOLS:
        return True
    if len(parts) == 1:
        return normalized in CORE_ROOT_LAUNCHERS or path.suffix.casefold() in {
            ".py",
            ".pyd",
            ".dll",
            ".pth",
        }
    return False


def fingerprint(files: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(sorted(files.items()), separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def bootstrap_manifest(source_root: Path, checksums: dict[str, str]):
    """Keep v10's existing 00 verification chain valid for this one-file patch.

    Only the bootstrap's own final hash is updated in the engine-side manifest.
    The upstream before_sha256 and all inference/training entries stay intact.
    The original program package and its manifests are never modified here.
    """
    own_name = "tools/data_root_bootstrap.py"
    own_hash = checksums.get(own_name)
    if own_hash is None:
        raise ValueError("Program package is missing " + own_name)
    # Reverse order of the v10 verification chain for manifests containing us.
    for name in (
        REFACTOR_MANIFEST,
        CLEANUP_MANIFEST,
        "APL_PATCH_MANIFEST.json",
        "V12_PATCH_MANIFEST.json",
        "RS_ADAPTER_PATCH_MANIFEST.json",
        "INFERENCE_SPEED_PATCH_MANIFEST.json",
        "SUBSPACE_TRAINING_PATCH_MANIFEST.json",
        "DATA_ROOT_PATCH_MANIFEST.json",
    ):
        source = source_root / name
        if not source.is_file():
            continue
        value = load(source)
        for key, evidence in value.get("files", {}).items():
            if key.replace("\\", "/").casefold() != own_name:
                continue
            if evidence.get("sha256") != own_hash:
                previous = evidence["sha256"]
                evidence["sha256"] = own_hash
                value["startup_guard_patch"] = {
                    "policy": SNAPSHOT_POLICY,
                    "file": own_name,
                    "packaged_sha256": previous,
                    "installed_sha256": own_hash,
                    "scope": "Bootstrap version checks only; no model or scoring changes",
                }
            return name, value
    return None, None


def configured_root(source_root: Path, settings: dict) -> Path:
    value = settings.get("data_root")
    if (
        not isinstance(value, str)
        or not value.strip()
        or not Path(value).is_absolute()
    ):
        raise ValueError(
            "config/deployment.json: data_root must be an absolute directory path"
        )
    data_root = Path(value).resolve()
    if data_root == Path(data_root.anchor):
        raise ValueError("data_root cannot be a drive root")
    if (
        data_root == source_root
        or data_root.is_relative_to(source_root)
        or source_root.is_relative_to(data_root)
    ):
        raise ValueError(
            "data_root and program folder must be separate, non-overlapping folders"
        )
    aoi = settings.get("aoi_source")
    if isinstance(aoi, str) and Path(aoi).is_absolute():
        aoi_root = Path(aoi).resolve()
        if (
            data_root == aoi_root
            or data_root.is_relative_to(aoi_root)
            or aoi_root.is_relative_to(data_root)
        ):
            raise ValueError("data_root must not overlap the AOI input tree")
    return data_root


def active_entries(data_root: Path) -> list[str]:
    active = []
    # 05 runs from the program folder, outside the mirrored engine. Its own
    # lock prevents duplicate 05 instances, but it does not use the mirror.
    for entry in sorted(ENTRIES):
        path = data_root / ".active" / (entry + ".lock")
        if not path.exists():
            continue
        try:
            with file_lock(path):
                pass
        except RuntimeError:
            active.append(entry)
    return active


def sync(source_root: Path, data_root: Path, settings: dict) -> Path:
    engine = data_root / "engine"
    snapshot = data_root / ".program_snapshot.json"
    files = source_files(source_root)
    checksums = {name: checksum for name, _, checksum in files}
    core = {
        name: checksum
        for name, checksum in checksums.items()
        if service_core(name)
    }
    core_fingerprint = fingerprint(core)
    previous = load(snapshot) if snapshot.is_file() else {}
    modern = (
        previous.get("schema_version") == 2
        and previous.get("policy") == SNAPSHOT_POLICY
        and isinstance(previous.get("core_files"), dict)
        and isinstance(previous.get("source_files"), dict)
    )
    previous_core = previous.get("core_files", {}) if modern else {}
    changed_core = sorted(
        name
        for name in set(core) | set(previous_core)
        if core.get(name) != previous_core.get(name)
    )
    core_sync = (
        not modern
        or bool(changed_core)
        or not (engine / "deployment/live.py").is_file()
    )
    previous_files = previous.get("source_files", {}) if modern else {}
    if not core_sync and previous_files == checksums:
        return engine
    if core_sync:
        running = active_entries(data_root)
        if running:
            if not modern:
                reason = "Startup checker upgrade needs one full restart"
            else:
                reason = "Service core/settings changed"
            detail = (
                "; changed files: " + ", ".join(changed_core[:8])
                if modern
                else ""
            )
            if modern and len(changed_core) > 8:
                detail += f" (+{len(changed_core) - 8} more)"
            raise RuntimeError(
                reason
                + " while BATs are running: "
                + ", ".join(running)
                + detail
                + ". Close 10/20/25/01, then start them again. Existing models/results are retained."
            )
        retired = {}
        for manifest_name in (CLEANUP_MANIFEST, REFACTOR_MANIFEST):
            manifest_path = source_root / manifest_name
            if manifest_path.is_file():
                manifest = load(manifest_path)
                retired.update(
                    {
                        name.replace("\\", "/"): checksum
                        for name, checksum in manifest.get(
                            "removed_verified_files", {}
                        ).items()
                    }
                )
        removed = sorted(
            name
            for name in previous_core.keys() - core.keys()
            if not (source_root / name).is_file()
            and retired.get(name) != previous_core[name]
        )
        if removed:
            raise RuntimeError(
                "Service core files are missing from the program package: "
                + ", ".join(removed[:8])
                + ". Restore them before restarting."
            )

    current_settings_path = engine / "config/deployment.json"
    if core_sync and current_settings_path.is_file():
        current = load(current_settings_path)
        if current.get("product") != settings.get("product"):
            raise ValueError(
                "Existing data_root belongs to a different base product"
            )
        # Product registration is runtime state created by 01. Keep it across
        # program updates while allowing explicit source JSON entries to win.
        products = dict(current.get("products") or {})
        products.update(settings.get("products") or {})
        settings = dict(settings, products=products)

    manifest_name, manifest_payload = bootstrap_manifest(source_root, checksums)
    for name, source, checksum in files:
        if name in MUTABLE_CONFIG or name == manifest_name:
            continue
        if not core_sync:
            # Tool-only sync must not touch any live service file or configuration.
            if service_core(name) or previous_files.get(name) == checksum:
                continue
        target = engine / Path(name)
        # Product configs are published runtime state, like production_ks.json.
        # A program-side check must not overwrite the service's product config.
        if name.startswith("config/products/") and target.is_file():
            continue
        if (
            target.is_file()
            and hashlib.sha256(target.read_bytes()).hexdigest() == checksum
        ):
            continue
        atomic_copy(source, target)
    base_config = engine / "config/production_ks.json"
    if core_sync and not base_config.exists():
        atomic_copy(source_root / "config/production_ks.json", base_config)
    if core_sync:
        for folder in (
            "runtime",
            "reports",
            "inbox/aoi",
            "inbox/rs",
            "inbox/initial_ok",
            "inbox/manual_feedback",
        ):
            (engine / folder).mkdir(parents=True, exist_ok=True)
        atomic_json(current_settings_path, settings)
    if manifest_name and (
        core_sync
        or previous_files.get(manifest_name) != checksums[manifest_name]
    ):
        target = engine / manifest_name
        if not target.is_file() or load(target) != manifest_payload:
            atomic_json(target, manifest_payload)
    atomic_json(
        snapshot,
        {
            "schema_version": 2,
            "policy": SNAPSHOT_POLICY,
            "fingerprint": core_fingerprint,
            "program_root": str(source_root),
            "core_files": core,
            "source_files": checksums,
        },
    )
    return engine


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[2] not in ENTRIES:
        raise ValueError(
            "Usage: data_root_bootstrap.py PROGRAM_ROOT ENTRY [ENTRY_ARGS...]"
        )
    source_root = Path(sys.argv[1]).resolve()
    entry = sys.argv[2]
    settings = load(source_root / "config/deployment.json")
    data_root = configured_root(source_root, settings)
    data_root.mkdir(parents=True, exist_ok=True)
    with file_lock(data_root / ".sync.lock", timeout=30):
        engine = sync(source_root, data_root, settings)
        active_lock = file_lock(data_root / ".active" / (entry + ".lock"))
        active_lock.__enter__()
    try:
        environment = dict(os.environ, KS_V9_DATA_MIRROR="1")
        print(
            f"[資料目錄] {data_root} | 模型與執行資料：{engine / 'runtime'}",
            flush=True,
        )
        command = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(engine / "tools/production_entry.ps1"),
            entry,
            *sys.argv[3:],
        ]
        return subprocess.call(command, env=environment)
    finally:
        active_lock.__exit__(None, None, None)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(
            f"Deployment data-root startup failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)
