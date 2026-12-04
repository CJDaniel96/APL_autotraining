"""Optimized batch trainer with one resident DINO and batched Registry writes.

BiCov/SubspaceAD model units share one locked FeatureExtractor.  GPU feature
extraction stays serialized on that extractor while independent CPU fitting can
overlap in worker threads.  Successful registrations are journaled immediately
and compacted into model_registry.json in configurable batches.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from auto_train_multimodel import (
    EXECUTABLE_TRAINING_BACKENDS,
    TrainingUnit,
    count_images,
    discover_units,
    filter_units_by_capture_channels,
    remove_packed_training_artifacts,
    single_component_backend_override,
)
from production_config import load_production_config
from runtime_progress import emit_progress
from production_registry import (
    register_models_batch,
    register_patchcore_model,
    safe_name,
)
from subspacead.core.extractor import FeatureExtractor
from train import parse_args as parse_model_args
from train import train_with_args


@dataclass(frozen=True)
class TrainingJob:
    index: int
    total: int
    unit: TrainingUnit
    version_id: str
    run_root: Path
    model_path: Path
    manifest_path: Path
    config_path: Path


class LockedFeatureExtractor:
    """Serialize calls into one caller-owned DINO model while CPU work overlaps."""

    def __init__(self, extractor: FeatureExtractor) -> None:
        self._extractor = extractor
        self._lock = threading.Lock()
        self.call_count = 0

    def extract_tokens(self, *args: Any, **kwargs: Any):
        with self._lock:
            self.call_count += 1
            return self._extractor.extract_tokens(*args, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-template", type=Path, default=None)
    parser.add_argument("--component", action="append")
    parser.add_argument(
        "--backend",
        default=None,
        help="override the JSON backend for exactly one --component",
    )
    parser.add_argument("--shots", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--threshold-policy",
        choices=("production_count_aware", "fixed_one", "normal_quantile"),
        default="production_count_aware",
    )
    parser.add_argument("--initial-threshold-split", type=int, default=None)
    parser.add_argument("--initial-threshold-min-support", type=int, default=1)
    parser.add_argument(
        "--initial-threshold-loo-max-count", type=int, default=None
    )
    parser.add_argument("--initial-threshold-oof-folds", type=int, default=None)
    parser.add_argument(
        "--initial-threshold-quantile", type=float, default=0.995
    )
    parser.add_argument("--pseudo-count", type=int, default=32)
    parser.add_argument(
        "--bulk-threshold-mode",
        choices=("preserve", "3fold"),
        default=None,
        help="preserve keeps full LOO defaults; 3fold uses OOF for support >= split",
    )
    parser.add_argument("--cpu-workers", type=int, default=None)
    parser.add_argument("--registry-batch-size", type=int, default=None)
    parser.add_argument(
        "--registration-role",
        choices=("auto", "active", "candidate"),
        default="auto",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def new_version_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def append_journal(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def pending_from_journal(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    trained: dict[str, dict[str, Any]] = {}
    committed: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") == "trained":
            request = dict(event["registration"])
            trained[str(request["version_id"])] = request
        elif event.get("event") == "registry_checkpoint":
            committed.update(
                str(value) for value in event.get("version_ids") or []
            )
    return [request for key, request in trained.items() if key not in committed]


def checkpoint_registry(
    registry_path: Path,
    journal_path: Path,
    requests: list[dict[str, Any]],
) -> None:
    if not requests:
        return
    register_models_batch(registry_path, requests, allow_existing=True)
    version_ids = [str(request["version_id"]) for request in requests]
    append_journal(
        journal_path,
        {
            "event": "registry_checkpoint",
            "version_ids": version_ids,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"Registry checkpoint: {len(requests)} models", flush=True)


def training_template(args: argparse.Namespace) -> dict[str, Any]:
    if args.config_template is None:
        return {}
    value = json.loads(args.config_template.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("config template must be a JSON object")
    return value


def make_job(
    unit: TrainingUnit,
    index: int,
    total: int,
    model_root: Path,
    template: dict[str, Any],
    backbone: Path,
    args: argparse.Namespace,
) -> TrainingJob:
    identity = unit.identity
    version_id = new_version_id()
    run_root = (
        model_root
        / "models"
        / safe_name(identity["product"])
        / safe_name(identity["component"])
        / safe_name(unit.backend)
        / version_id
    )
    model_path = run_root / (
        "model.pt" if unit.backend == "patchcore" else "model.bicov"
    )
    manifest_path = run_root / "training_manifest.json"
    config_path = run_root / "training_config.json"
    config = dict(template)
    config.update(
        {
            "train_dir": str(unit.ok_dir),
            "backbone": str(backbone),
            "output": str(run_root),
            "model_name": model_path.name,
            "category": f"{identity['product']} / {identity['component']} / {unit.backend}",
            "shots": args.shots,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "threshold_policy": args.threshold_policy,
            "initial_threshold_split": args.initial_threshold_split,
            "initial_threshold_min_support": args.initial_threshold_min_support,
            "initial_threshold_loo_max_count": args.initial_threshold_loo_max_count,
            "initial_threshold_oof_folds": args.initial_threshold_oof_folds,
            "initial_threshold_quantile": args.initial_threshold_quantile,
            "pseudo_count": args.pseudo_count,
        }
    )
    if unit.backend != "patchcore":
        config["training_backend"] = unit.backend
    run_root.mkdir(parents=True, exist_ok=False)
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return TrainingJob(
        index,
        total,
        unit,
        version_id,
        run_root,
        model_path,
        manifest_path,
        config_path,
    )


def train_bicov_job(
    job: TrainingJob,
    extractor: LockedFeatureExtractor,
    keep_training_artifacts: bool,
    registration_role: str,
) -> dict[str, Any]:
    print(
        f"[{job.index}/{job.total}] {job.unit.identity} backend={job.unit.backend} "
        f"-> {job.model_path}",
        flush=True,
    )
    model_args = parse_model_args(["--config", str(job.config_path)])
    train_with_args(model_args, extractor=extractor)
    if not keep_training_artifacts:
        remove_packed_training_artifacts(job.run_root)
    return {
        "model_path": str(job.model_path),
        "identity": job.unit.identity,
        "version_id": job.version_id,
        "training_manifest_path": str(job.manifest_path),
        "backend": job.unit.backend,
        "registration_role": registration_role,
    }


def record_failure(job: TrainingJob, error: Exception) -> str:
    failure = (
        f"{job.unit.identity} / {job.unit.backend}: "
        f"{type(error).__name__}: {error}"
    )
    (job.run_root / "FAILED.json").write_text(
        json.dumps(
            {
                "identity": job.unit.identity,
                "backend": job.unit.backend,
                "error": failure,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"FAILED: {failure}", flush=True)
    return failure


def train_patchcore_jobs(
    jobs: list[TrainingJob],
    release_root: Path,
    registry_path: Path,
    keep_training_artifacts: bool,
    registration_role: str,
) -> list[str]:
    failures: list[str] = []
    for display_index, job in enumerate(jobs, 1):
        print(
            f"[{job.index}/{job.total}] {job.unit.identity} backend=patchcore "
            f"-> {job.model_path}",
            flush=True,
        )
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(release_root / "patchcore_train.py"),
                    "--config",
                    str(job.config_path),
                ],
                cwd=release_root,
                check=True,
            )
            manifest = json.loads(job.manifest_path.read_text(encoding="utf-8"))
            register_patchcore_model(
                registry_path,
                job.model_path,
                job.unit.identity,
                job.version_id,
                job.manifest_path,
                deployment_threshold=float(manifest["decision_threshold"]),
                registration_role=registration_role,
            )
            if not keep_training_artifacts:
                remove_packed_training_artifacts(job.run_root)
        except Exception as exc:
            failures.append(record_failure(job, exc))
        emit_progress(
            "訓練PatchCore",
            completed=display_index,
            total=len(jobs),
            scope="patchcore",
            detail=f"失敗{len(failures)}個",
        )
    return failures


def main() -> None:
    args = parse_args()
    production = load_production_config(args.config)
    training_settings = production.raw.get("training") or {}
    args.initial_threshold_split = int(
        args.initial_threshold_split
        if args.initial_threshold_split is not None
        else training_settings.get("initial_threshold_split", 8)
    )
    mode = str(
        args.bulk_threshold_mode
        or training_settings.get("bulk_threshold_mode", "preserve")
    ).lower()
    if mode not in {"preserve", "3fold"}:
        raise ValueError(
            "training.bulk_threshold_mode must be preserve or 3fold"
        )
    args.initial_threshold_loo_max_count = int(
        args.initial_threshold_loo_max_count
        if args.initial_threshold_loo_max_count is not None
        else 0
        if mode == "3fold"
        else 30
    )
    args.initial_threshold_oof_folds = int(
        args.initial_threshold_oof_folds
        if args.initial_threshold_oof_folds is not None
        else 3
        if mode == "3fold"
        else 5
    )
    cpu_count = os.cpu_count() or 1
    args.cpu_workers = int(
        args.cpu_workers
        if args.cpu_workers is not None
        else training_settings.get(
            "fast_cpu_workers", min(4, max(1, cpu_count // 2))
        )
    )
    args.registry_batch_size = int(
        args.registry_batch_size
        if args.registry_batch_size is not None
        else training_settings.get("registry_batch_size", 100)
    )
    if args.cpu_workers < 1 or args.registry_batch_size < 1:
        raise ValueError("cpu-workers and registry-batch-size must be positive")

    backend_override = single_component_backend_override(
        args.backend, args.component
    )
    backend_for = (
        (lambda _component: backend_override)
        if backend_override is not None
        else production.backend_for
    )
    units, warnings = discover_units(
        production.train_root,
        production.product,
        backend_for,
        components=args.component,
    )
    units, channel_warnings = filter_units_by_capture_channels(
        units, production.channels_for
    )
    warnings.extend(channel_warnings)
    for warning in warnings:
        print(f"WARNING: {warning}", flush=True)
    if not units:
        raise RuntimeError(
            "no model units found; expected train/product/component/OK"
        )
    unsupported = sorted(
        {
            unit.backend
            for unit in units
            if unit.backend not in EXECUTABLE_TRAINING_BACKENDS
        }
    )
    if unsupported:
        raise RuntimeError(
            "unsupported training backends: " + ", ".join(unsupported)
        )

    plan = [
        {
            **unit.identity,
            "backend": unit.backend,
            "ok_dir": str(unit.ok_dir),
            "ok_count": count_images(unit.ok_dir),
        }
        for unit in units
    ]
    runtime = {
        "dino_resident": any(unit.backend != "patchcore" for unit in units),
        "cpu_workers": args.cpu_workers,
        "registry_batch_size": args.registry_batch_size,
        "bulk_threshold_mode": mode,
        "initial_threshold_loo_max_count": args.initial_threshold_loo_max_count,
        "initial_threshold_oof_folds": args.initial_threshold_oof_folds,
    }
    print(
        json.dumps(
            {"runtime": runtime, "training_plan": plan},
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.dry_run:
        return
    if (
        any(unit.backend != "patchcore" for unit in units)
        and not production.backbone.exists()
    ):
        raise FileNotFoundError(production.backbone)

    production.model_root.mkdir(parents=True, exist_ok=True)
    (production.model_root / "training_plan_fast.json").write_text(
        json.dumps(
            {"runtime": runtime, "units": plan}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    registry_path = production.registry_path
    journal_path = production.model_root / "registry_journal.jsonl"
    recovery = [
        request
        for request in pending_from_journal(journal_path)
        if Path(request["model_path"]).is_file()
        and Path(request["training_manifest_path"]).is_file()
    ]
    if recovery:
        print(f"Recovering {len(recovery)} journaled registrations", flush=True)
        for start in range(0, len(recovery), args.registry_batch_size):
            checkpoint_registry(
                registry_path,
                journal_path,
                recovery[start : start + args.registry_batch_size],
            )

    template = training_template(args)
    jobs = [
        make_job(
            unit,
            index,
            len(units),
            production.model_root,
            template,
            production.backbone,
            args,
        )
        for index, unit in enumerate(units, start=1)
    ]
    bicov_jobs = [job for job in jobs if job.unit.backend != "patchcore"]
    patchcore_jobs = [job for job in jobs if job.unit.backend == "patchcore"]
    failures: list[str] = []
    pending_registrations: list[dict[str, Any]] = []

    if bicov_jobs:
        emit_progress(
            "載入訓練用DINO",
            total=len(bicov_jobs),
            completed=0,
            detail=f"CPU訓練併行{args.cpu_workers}個元件",
        )
        print(
            f"Loading one resident DINO extractor: {production.backbone}",
            flush=True,
        )
        extractor = LockedFeatureExtractor(
            FeatureExtractor(str(production.backbone))
        )
        try:
            from threadpoolctl import threadpool_limits

            threadpool_limits(limits=max(1, cpu_count // args.cpu_workers))
        except ImportError:
            print(
                "WARNING: threadpoolctl unavailable; BLAS may oversubscribe CPU",
                flush=True,
            )
        with ThreadPoolExecutor(
            max_workers=args.cpu_workers, thread_name_prefix="component-fit"
        ) as executor:
            futures: dict[Future[dict[str, Any]], TrainingJob] = {
                executor.submit(
                    train_bicov_job,
                    job,
                    extractor,
                    production.storage["keep_training_artifacts"],
                    args.registration_role,
                ): job
                for job in bicov_jobs
            }
            display_completed = 0
            emit_progress(
                "訓練元件", completed=0, total=len(bicov_jobs), scope="bicov"
            )
            for future in as_completed(futures):
                job = futures[future]
                try:
                    request = future.result()
                    append_journal(
                        journal_path,
                        {
                            "event": "trained",
                            "registration": request,
                            "created_at": datetime.now(
                                timezone.utc
                            ).isoformat(),
                        },
                    )
                    pending_registrations.append(request)
                    if len(pending_registrations) >= args.registry_batch_size:
                        checkpoint_registry(
                            registry_path, journal_path, pending_registrations
                        )
                        pending_registrations.clear()
                    display_completed += 1
                except Exception as exc:
                    failures.append(record_failure(job, exc))
                emit_progress(
                    "訓練元件",
                    completed=display_completed,
                    total=len(bicov_jobs),
                    scope="bicov",
                    detail=f"失敗{len(failures)}個",
                )
        checkpoint_registry(registry_path, journal_path, pending_registrations)
        print(
            f"Resident DINO extraction calls: {extractor.call_count}",
            flush=True,
        )

    failures.extend(
        train_patchcore_jobs(
            patchcore_jobs,
            Path(__file__).resolve().parent,
            registry_path,
            production.storage["keep_training_artifacts"],
            args.registration_role,
        )
    )
    if failures:
        message = "training failed for:\n" + "\n".join(failures)
        if args.continue_on_error:
            print(f"WARNING: {message}", flush=True)
        else:
            raise RuntimeError(message)
    print(f"registry: {registry_path}", flush=True)


if __name__ == "__main__":
    main()
