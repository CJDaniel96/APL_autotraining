"""Batch-train product × component detector models from one production JSON."""

# 掃描產品／元件、選 backend、批次訓練、註冊版本: 決定要使用哪個train.py

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from production_config import (
    EXECUTABLE_TRAINING_BACKENDS,
    canonical_backend,
    load_production_config,
    single_component_backend_override,
)
from production_registry import (
    identity_dict,
    register_model,
    register_patchcore_model,
    safe_name,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class TrainingUnit:
    product: str
    component: str
    backend: str
    ok_dir: Path

    @property
    def identity(self) -> dict[str, str]:
        return identity_dict(self.product, self.component)


def _selected(value: str, filters: list[str] | None) -> bool:
    if filters is None:
        return True
    selected = {item.casefold() for item in filters}
    value_key = value.casefold()
    physical_component = (
        value_key.rsplit("__", 1)[0] if "__" in value_key else value_key
    )
    return value_key in selected or physical_component in selected


def filter_units_by_capture_channels(
    units: list[TrainingUnit],
    channels_for: Callable[[str], tuple[str, ...]],
) -> tuple[list[TrainingUnit], list[str]]:
    """Keep only model units selected for each product in capture_channels."""

    kept: list[TrainingUnit] = []
    skipped: dict[tuple[str, tuple[str, ...]], int] = {}
    for unit in units:
        channels = channels_for(unit.product)
        if channels == ("mixed",):
            kept.append(unit)
            continue
        component_key = unit.component.casefold()
        channel = (
            component_key.rsplit("__", 1)[-1] if "__" in component_key else ""
        )
        if channel in channels:
            kept.append(unit)
            continue
        key = (unit.product, channels)
        skipped[key] = skipped.get(key, 0) + 1
    warnings = [
        f"{product}: skipped {count} model units outside capture_channels={list(channels)}"
        for (product, channels), count in sorted(
            skipped.items(), key=lambda item: item[0][0].casefold()
        )
    ]
    return kept, warnings


def count_images(path: Path) -> int:
    return sum(
        1
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def discover_units(
    source: Path,
    product: str,
    backend_for: Callable[[str], str],
    components: list[str] | None = None,
) -> tuple[list[TrainingUnit], list[str]]:
    """Auto-detect ``component/OK`` or ``product/component/OK``."""

    units: list[TrainingUnit] = []
    warnings: list[str] = []

    def add_component(component_dir: Path, product_name: str) -> None:
        if not _selected(component_dir.name, components):
            return
        ok_dir = component_dir / "OK"
        if not ok_dir.is_dir():
            direct_count = sum(
                1
                for item in component_dir.iterdir()
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            )
            if direct_count:
                warnings.append(
                    f"{component_dir.name}: found {direct_count} images directly under the "
                    "component folder; move them to its OK folder"
                )
            return
        image_count = count_images(ok_dir)
        if image_count == 0:
            warnings.append(
                f"{component_dir.name}: OK folder contains no images"
            )
            return
        units.append(
            TrainingUnit(
                product=product_name,
                component=component_dir.name,
                backend=canonical_backend(backend_for(component_dir.name)),
                ok_dir=ok_dir.resolve(),
            )
        )

    top_directories = sorted(path for path in source.iterdir() if path.is_dir())
    component_first = any((path / "OK").is_dir() for path in top_directories)
    if component_first:
        for component_dir in top_directories:
            add_component(component_dir, product)
    else:
        for product_dir in top_directories:
            for component_dir in sorted(
                path for path in product_dir.iterdir() if path.is_dir()
            ):
                add_component(component_dir, product_dir.name)
    return units, warnings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--product")
    parser.add_argument(
        "--backend",
        default=None,
        help=(
            "override JSON backend for exactly one --component; otherwise use "
            "component_overrides/default_backend"
        ),
    )
    parser.add_argument("--config-template", type=Path, default=None)
    parser.add_argument("--component", action="append")
    parser.add_argument("--shots", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--threshold-policy",
        choices=("production_count_aware", "fixed_one", "normal_quantile"),
        default="production_count_aware",
    )
    parser.add_argument(
        "--initial-threshold-split",
        type=int,
        default=None,
        help="LOO/OOF starts at this image count (JSON training value, default: 8)",
    )
    parser.add_argument("--initial-threshold-min-support", type=int, default=1)
    parser.add_argument(
        "--initial-threshold-loo-max-count", type=int, default=30
    )
    parser.add_argument("--initial-threshold-oof-folds", type=int, default=5)
    parser.add_argument(
        "--initial-threshold-quantile", type=float, default=0.995
    )
    parser.add_argument("--pseudo-count", type=int, default=32)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--registration-role",
        choices=("auto", "active", "candidate"),
        default="auto",
        help="auto: first model becomes active; later retrains become shadow candidates",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def version_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def remove_packed_training_artifacts(run_root: Path) -> bool:
    """Remove only the transient artifacts embedded into the verified bundle."""

    resolved_run = run_root.resolve()
    artifact_root = (resolved_run / "artifacts").resolve()
    artifact_root.relative_to(resolved_run)
    if not artifact_root.is_dir():
        return False
    shutil.rmtree(artifact_root)
    return True


def resolve_inputs(args: argparse.Namespace):
    if args.config is not None:
        production = load_production_config(args.config)
        source = production.train_root
        output = production.model_root
        backbone = production.backbone
        product = production.product
        backend_override = single_component_backend_override(
            args.backend, args.component
        )
        backend_for = (
            (lambda _component: backend_override)
            if backend_override is not None
            else production.backend_for
        )
    else:
        missing = [
            name
            for name in ("source", "output", "backbone", "product")
            if getattr(args, name) is None
        ]
        if missing:
            raise ValueError(
                "pass --config or provide: "
                + ", ".join(f"--{name}" for name in missing)
            )
        source = args.source.resolve()
        output = args.output.resolve()
        backbone = args.backbone.resolve()
        product = str(args.product).strip()
        selected_backend = canonical_backend(args.backend or "bicov_v2_3")
        backend_for = lambda _component: selected_backend
    return (
        source.resolve(),
        output.resolve(),
        backbone.resolve(),
        product,
        backend_for,
    )


def resolve_initial_threshold_split(args: argparse.Namespace) -> int:
    if args.initial_threshold_split is not None:
        split = args.initial_threshold_split
    elif args.config is not None:
        production = load_production_config(args.config)
        split = int(
            (production.raw.get("training") or {}).get(
                "initial_threshold_split", 8
            )
        )
    else:
        split = 8
    if split < 2:
        raise ValueError("--initial-threshold-split must be at least 2")
    return split


def main() -> None:
    args = parse_args()
    args.initial_threshold_split = resolve_initial_threshold_split(args)
    release_root = Path(__file__).resolve().parent
    source, output, backbone, product, backend_for = resolve_inputs(args)
    production = (
        load_production_config(args.config) if args.config is not None else None
    )
    keep_training_artifacts = (
        production.storage["keep_training_artifacts"]
        if production is not None
        else True
    )
    if not source.is_dir():
        raise NotADirectoryError(source)
    units, warnings = discover_units(
        source, product, backend_for, components=args.component
    )
    if production is not None:
        units, channel_warnings = filter_units_by_capture_channels(
            units, production.channels_for
        )
        warnings.extend(channel_warnings)
    for warning in warnings:
        print(f"WARNING: {warning}", flush=True)
    if not units:
        raise RuntimeError(
            "no model units found; expected train/component/OK/images"
        )
    if (
        any(unit.backend != "patchcore" for unit in units)
        and not backbone.exists()
    ):
        raise FileNotFoundError(backbone)

    plan = [
        {
            **unit.identity,
            "backend": unit.backend,
            "ok_dir": str(unit.ok_dir),
            "ok_count": count_images(unit.ok_dir),
            "adapter_status": (
                "ready"
                if unit.backend in EXECUTABLE_TRAINING_BACKENDS
                else "not_implemented"
            ),
        }
        for unit in units
    ]
    print(
        json.dumps(
            {"training_plan": plan, "warnings": warnings},
            ensure_ascii=False,
            indent=2,
        )
    )
    unsupported = sorted(
        {
            unit.backend
            for unit in units
            if unit.backend not in EXECUTABLE_TRAINING_BACKENDS
        }
    )
    if unsupported and not args.dry_run:
        raise RuntimeError(
            "selected backend training adapter is not production-ready: "
            + ", ".join(unsupported)
            + "; PatchCore requires its own initial-threshold/scoring adapter"
        )
    if args.dry_run:
        return

    template = {}
    if args.config_template is not None:
        template = json.loads(args.config_template.read_text(encoding="utf-8"))
        if not isinstance(template, dict):
            raise TypeError("config template must be a JSON object")

    output.mkdir(parents=True, exist_ok=True)
    (output / "training_plan.json").write_text(
        json.dumps(
            {"product": product, "units": plan}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    registry_path = output / "model_registry.json"
    failures: list[str] = []
    for index, unit in enumerate(units, start=1):
        identity = unit.identity
        current_version = version_id()
        run_root = (
            output
            / "models"
            / safe_name(identity["product"])
            / safe_name(identity["component"])
            / safe_name(unit.backend)
            / current_version
        )
        is_patchcore = unit.backend == "patchcore"
        model_path = run_root / ("model.pt" if is_patchcore else "model.bicov")
        training_manifest = run_root / "training_manifest.json"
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
        print(
            f"[{index}/{len(units)}] {identity} backend={unit.backend} -> {model_path}",
            flush=True,
        )
        if not is_patchcore:
            config["training_backend"] = unit.backend
        run_root.mkdir(parents=True, exist_ok=False)
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        trainer = "patchcore_train.py" if is_patchcore else "train.py"
        command = [
            sys.executable,
            str(release_root / trainer),
            "--config",
            str(config_path),
        ]
        try:
            subprocess.run(command, cwd=release_root, check=True)
            if is_patchcore:
                manifest = json.loads(
                    training_manifest.read_text(encoding="utf-8")
                )
                register_patchcore_model(
                    registry_path,
                    model_path,
                    identity,
                    current_version,
                    training_manifest,
                    deployment_threshold=float(manifest["decision_threshold"]),
                    registration_role=args.registration_role,
                )
            else:
                register_model(
                    registry_path,
                    model_path,
                    identity,
                    current_version,
                    training_manifest,
                    backend=unit.backend,
                    registration_role=args.registration_role,
                )
            if not keep_training_artifacts:
                try:
                    if remove_packed_training_artifacts(run_root):
                        print(
                            f"removed packed training artifacts: {run_root / 'artifacts'}",
                            flush=True,
                        )
                except OSError as cleanup_error:
                    print(
                        f"WARNING: could not remove packed training artifacts: {cleanup_error}",
                        flush=True,
                    )
        except Exception as exc:
            failure = (
                f"{identity} / {unit.backend}: {type(exc).__name__}: {exc}"
            )
            failures.append(failure)
            (run_root / "FAILED.json").write_text(
                json.dumps(
                    {
                        "identity": identity,
                        "backend": unit.backend,
                        "error": failure,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            if not args.continue_on_error:
                raise
    if failures:
        raise RuntimeError("training failed for:\n" + "\n".join(failures))
    print(f"registry: {registry_path}", flush=True)


if __name__ == "__main__":
    main()
