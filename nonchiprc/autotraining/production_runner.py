"""Run one product/date batch across independently versioned component models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from time import perf_counter
from runtime_timing import rates
import inference_pipeline
import inference_recovery

from inference_multimodel import IMAGE_SUFFIXES, production_date, run_routed_inference
from production_config import load_production_config, single_component_backend_override
from production_ingest import prepare_inference_batch
from production_registry import identity_dict, load_registry, resolve_component_version, snapshot_inference_batch


def safe_part(value: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in value.strip()
    ).strip("._")
    return cleaned or "unnamed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--input",
        type=Path,
        help="optional one-batch override; omitted scans paths.production_input_root",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="optional output override; omitted uses paths.product_runs_root",
    )
    parser.add_argument("--product", default="")
    parser.add_argument("--production-date", default="")
    parser.add_argument("--component", action="append")
    parser.add_argument(
        "--backend",
        default=None,
        help=(
            "override JSON backend for exactly one --component; omitted uses "
            "component_overrides/default_backend"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--map-version", choices=("v2.3", "v2.2"), default="v2.3"
    )
    parser.add_argument("--save-components", action="store_true")
    parser.add_argument("--no-daily-archive", action="store_true")
    parser.add_argument(
        "--sample-review", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--force-reprocess",
        action="store_true",
        help="process an unchanged auto-discovered batch again",
    )
    parser.add_argument(
        "--cpu-gpu-overlap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="overlap original SubspaceAD batches; resident setting comes from deployment.json",
    )
    parser.add_argument("--recovery-key", default="", help=argparse.SUPPRESS)
    parser.add_argument(
        "--stop-at-last-feature-layer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--prefetch-model-and-scores",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def registered_components(registry_path: Path, product: str) -> set[str]:
    components = set()
    for unit in load_registry(registry_path).get("models", {}).values():
        identity = unit.get("identity") or {}
        if str(identity.get("product") or "").casefold() == product.casefold():
            component = str(identity.get("component") or "").strip()
            if component:
                components.add(component)
    return components


def registered_products(registry_path: Path) -> set[str]:
    products: set[str] = set()
    for unit in load_registry(registry_path).get("models", {}).values():
        value = str((unit.get("identity") or {}).get("product") or "").strip()
        if value:
            products.add(value)
    return products


def resolve_batch_product(
    value: str, input_root: Path, registry_path: Path, default_product: str
) -> str:
    if value.strip():
        return value.strip()
    products = registered_products(registry_path)
    lookup = {product.casefold(): product for product in products}
    matches = {
        lookup[part.casefold()]
        for part in input_root.resolve().parts
        if part.casefold() in lookup
    }
    if len(matches) > 1:
        raise ValueError(
            f"input path contains multiple registered products: {sorted(matches)}"
        )
    return next(iter(matches), default_product)


def contains_images(path: Path) -> bool:
    return any(
        item.is_file() and item.suffix.casefold() in IMAGE_SUFFIXES
        for item in path.rglob("*")
    )


def discover_component_inputs(
    input_root: Path, choices: set[str], selected: list[str] | None = None
) -> dict[str, Path]:
    selected_lookup = {value.casefold() for value in selected or []}
    lookup = {
        component.casefold(): component
        for component in choices
        if not selected_lookup or component.casefold() in selected_lookup
    }
    candidates = [
        input_root,
        *(path for path in input_root.rglob("*") if path.is_dir()),
    ]
    result: dict[str, Path] = {}
    for path in candidates:
        component = lookup.get(path.name.casefold())
        if component is None or not contains_images(path):
            continue
        if component in result and result[component] != path:
            raise ValueError(
                f"multiple input folders found for component {component!r}: "
                f"{result[component]} and {path}"
            )
        result[component] = path.resolve()
    if (
        not result
        and selected
        and len(selected) == 1
        and contains_images(input_root)
    ):
        requested = selected[0]
        component = lookup.get(requested.casefold())
        if component is not None:
            result[component] = input_root.resolve()
    missing = sorted(
        value
        for value in selected or []
        if value.casefold() not in {key.casefold() for key in result}
    )
    if missing:
        raise ValueError(
            "selected components have no input folder: " + ", ".join(missing)
        )
    return dict(sorted(result.items(), key=lambda item: item[0].casefold()))


def resolve_batch_date(value: str, input_root: Path) -> str:
    if value:
        normalized = production_date(value)
        if not normalized:
            raise ValueError(f"invalid --production-date: {value!r}")
        return normalized
    for part in reversed(input_root.resolve().parts):
        normalized = production_date(part)
        if normalized:
            return normalized
    return datetime.now().astimezone().date().isoformat()


def component_model_routes(
    registry_path: Path,
    product: str,
    component: str,
    preferred_backend: str,
    candidate_inference_mode: str = "offline",
) -> list[tuple[str, str]]:
    identity = identity_dict(product, component)
    active_backend, _active_path, _active = resolve_component_version(
        registry_path,
        identity,
        role="active",
        preferred_backend=preferred_backend,
    )
    routes = [(active_backend, "active")]
    if (
        str(candidate_inference_mode or "offline").strip().lower()
        != "full_shadow"
    ):
        return routes
    try:
        candidate_backend, _candidate_path, _candidate = (
            resolve_component_version(
                registry_path,
                identity,
                role="candidate",
                preferred_backend=preferred_backend,
            )
        )
    except KeyError:
        pass
    else:
        routes.append((candidate_backend, "candidate"))
    return routes


def discover_automatic_batches(
    input_root: Path,
    products: set[str],
    *,
    default_product: str,
    product_filter: str = "",
    date_filter: str = "",
    accepted_layouts: list[str] | None = None,
) -> list[tuple[str, str, Path]]:
    """Discover product/date or date/product batches under the production inbox."""

    if not input_root.is_dir():
        raise NotADirectoryError(input_root)
    wanted_product = product_filter.strip().casefold()
    wanted_date = production_date(date_filter) if date_filter else ""
    if date_filter and not wanted_date:
        raise ValueError(f"invalid --production-date: {date_filter!r}")
    product_lookup = {value.casefold(): value for value in products}
    layouts = set(
        accepted_layouts
        or [
            "product/date/component",
            "date/product/component",
            "product/date/panel",
            "date/product/panel",
        ]
    )
    allow_product_date = any(
        item.startswith("product/date/") for item in layouts
    )
    allow_date_product = any(
        item.startswith("date/product/") for item in layouts
    )
    batches: list[tuple[str, str, Path]] = []

    def add_batch(product: str, date: str, root: Path) -> None:
        if wanted_product and product.casefold() != wanted_product:
            return
        if wanted_date and date != wanted_date:
            return
        if contains_images(root):
            batches.append((product, date, root.resolve()))

    def add_dates(product: str, root: Path) -> None:
        if wanted_product and product.casefold() != wanted_product:
            return
        for date_dir in sorted(
            path for path in root.iterdir() if path.is_dir()
        ):
            date = production_date(date_dir.name)
            if not date:
                continue
            add_batch(product, date, date_dir)

    for child in sorted(path for path in input_root.iterdir() if path.is_dir()):
        product = product_lookup.get(child.name.casefold())
        if product and allow_product_date:
            add_dates(product, child)
            continue
        if not allow_date_product:
            continue
        date = production_date(child.name)
        if not date:
            continue
        matched_product = False
        for product_dir in sorted(
            path for path in child.iterdir() if path.is_dir()
        ):
            product = product_lookup.get(product_dir.name.casefold())
            if product:
                add_batch(product, date, product_dir)
                matched_product = True
        if not matched_product:
            add_batch(default_product, date, child)
    if not batches and allow_product_date:
        add_dates(default_product, input_root)
    unique = {
        (product.casefold(), date, str(path).casefold()): (product, date, path)
        for product, date, path in batches
    }
    return sorted(
        unique.values(),
        key=lambda item: (item[0].casefold(), item[1], str(item[2]).casefold()),
    )


def batch_fingerprint(path: Path) -> str:
    rows = []
    for item in sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix.casefold() in IMAGE_SUFFIXES
    ):
        stat = item.stat()
        rows.append(
            [
                item.relative_to(path).as_posix(),
                int(stat.st_size),
                int(stat.st_mtime_ns),
            ]
        )
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_processed_batches(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "batches": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(
        payload.get("batches"), dict
    ):
        raise ValueError(f"invalid processed-batch ledger: {path}")
    return payload


def save_processed_batches(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def inference_args(
    args: argparse.Namespace,
    *,
    product: str,
    component: str,
    backend: str,
    date: str,
    model_role: str,
    input_path: Path,
    output_path: Path,
    run_id: str,
) -> argparse.Namespace:
    return argparse.Namespace(
        config=args.config,
        stop_at_last_feature_layer=bool(
            getattr(args, "stop_at_last_feature_layer", True)
        ),
        registry=None,
        product=product,
        component=component,
        metadata=None,
        backend=backend,
        model_role=model_role,
        backbone=None,
        input=input_path,
        output=output_path,
        batch_size=args.batch_size,
        map_version=args.map_version,
        save_components=args.save_components,
        device=args.device,
        production_date=date,
        no_daily_archive=args.no_daily_archive,
        archive_run_id=f"{run_id}-{safe_part(component)}-{model_role}",
    )


@snapshot_inference_batch
@inference_pipeline.pipeline_scope
@inference_recovery.recoverable_batch
def run_batch(
    args: argparse.Namespace,
    production,
    *,
    product: str,
    date: str,
    input_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    from ng_monitor import isolated_path

    batch_started = perf_counter()
    output_root = isolated_path(output_root)
    backend_override = single_component_backend_override(
        args.backend, args.component
    )
    if not input_root.is_dir():
        raise NotADirectoryError(input_root)
    components = registered_components(production.registry_path, product)
    ingestion_result = None
    if bool(production.ingestion.get("enabled", False)):
        ingestion_result = prepare_inference_batch(
            production,
            input_root,
            product,
            date,
            components,
            args.component,
            dry_run=args.dry_run,
        )
        inputs = ingestion_result.component_inputs
    else:
        inputs = discover_component_inputs(
            input_root, components, args.component
        )
    if not inputs:
        raise RuntimeError(
            "no registered component folders containing images were found under the input root"
        )
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    recovery = getattr(args, "_recovery_state", None) or {}
    run_id = recovery.get("run_id", run_id)
    window_time = recovery.get(
        "window_time", datetime.now(timezone.utc).isoformat()
    )
    inference_recovery.save(args, run_id=run_id, window_time=window_time)
    run_root = isolated_path(
        output_root.resolve() / safe_part(product) / date / run_id
    )
    plan: list[dict[str, Any]] = []
    for component, path in inputs.items():
        preferred_backend = backend_override or production.backend_for(
            component
        )
        routes = component_model_routes(
            production.registry_path,
            product,
            component,
            preferred_backend,
            str(
                production.model_promotion.get(
                    "candidate_inference_mode", "offline"
                )
            ),
        )
        for backend, role in routes:
            plan.append(
                {
                    "product": product,
                    "component": component,
                    "backend": backend,
                    "model_role": role,
                    "input": str(path),
                    "output": str(run_root / safe_part(component) / role),
                }
            )
    if args.dry_run:
        payload = {
            "dry_run": True,
            "date": date,
            "run_root": str(run_root),
            "ingestion": ingestion_result.summary if ingestion_result else None,
            "plan": plan,
        }
        print(json.dumps(payload, ensure_ascii=True, indent=2))
        return payload

    saved_routes = inference_recovery.routes(args)
    remaining_plan = [
        item
        for item in plan
        if inference_recovery.route_key(item) not in saved_routes
    ]
    needs_dino = any(item["backend"] != "patchcore" for item in remaining_plan)
    pre_inference_seconds = perf_counter() - batch_started
    backbone_started = perf_counter()
    backbone_reused = (
        needs_dino and getattr(args, "shared_extractor", None) is not None
    )
    if needs_dino:
        shared_extractor = getattr(args, "shared_extractor", None)
        if shared_extractor is None:
            from subspacead.core.extractor import FeatureExtractor

            shared_extractor = FeatureExtractor(str(production.backbone))
            args.shared_extractor = shared_extractor
    else:
        shared_extractor = None
    backbone_seconds = perf_counter() - backbone_started
    routes_started = perf_counter()
    completed: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    inference_pipeline.begin_xml(
        remaining_plan, args, production, shared_extractor
    )
    for index, item in enumerate(plan, 1):
        if inference_recovery.route_key(item) in saved_routes:
            completed.append(saved_routes[inference_recovery.route_key(item)])
            print(
                f"Recovered completed route: {item['component']}/{item['model_role']}",
                flush=True,
            )
            continue
        print(
            f"[{index}/{len(plan)}] {item['product']}/{item['component']} "
            f"backend={item['backend']} role={item['model_role']}",
            flush=True,
        )
        routed_args = inference_args(
            args,
            product=product,
            component=str(item["component"]),
            backend=str(item["backend"]),
            date=date,
            model_role=str(item["model_role"]),
            input_path=Path(str(item["input"])),
            output_path=Path(str(item["output"])),
            run_id=run_id,
        )
        try:
            cache = getattr(args, "detector_cache", None)
            routed_options = {"shared_extractor": shared_extractor}
            if cache is not None:
                routed_options["detector_cache"] = cache
            result = run_routed_inference(routed_args, **routed_options)
            inference_recovery.complete_route(args, item, result)
            completed.append(result)
        except Exception as exc:
            # Stop and drain prefetch before continuing a failed route serially.
            inference_pipeline.finish_xml(abort=True)
            failure = {
                "component": str(item["component"]),
                "model_role": str(item["model_role"]),
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(failure)
            print(f"ERROR: {failure}", file=sys.stderr, flush=True)
            if args.stop_on_error:
                raise
        finally:
            interval = int(getattr(args, "cleanup_every_routes", 1))
            if interval <= 0 or index % interval:
                continue_cleanup = False
            else:
                continue_cleanup = True
            import gc

            if continue_cleanup:
                gc.collect()
            try:
                import torch

                if continue_cleanup and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    inference_pipeline.finish_xml()
    # Observe complete active decisions before review sampling or READY filtering.
    if getattr(args, "detector_cache", None) is not None:
        import gc

        gc.collect()  # Once per XML, before a sampler process needs memory.
        args.detector_cache.trim_pressure()
        from memory_budget import available_bytes

        if available_bytes() < 2 * 1024**3:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    routes_seconds = perf_counter() - routes_started
    # A monitor failure remains visible and retryable, without discarding inference output.
    from ng_monitor import monitor_completed

    try:
        monitoring = recovery.get("monitoring")
        if monitoring is None:
            monitoring = monitor_completed(
                production,
                completed,
                window_id=run_id,
                window_time=window_time,
                production_date=date,
                ingestion_root=ingestion_result.input_root
                if ingestion_result
                else input_root,
            )
            inference_recovery.save(args, monitoring=monitoring)
    except Exception as exc:
        monitoring = {
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(
            f"NG MONITOR ERROR: {monitoring['error']}",
            file=sys.stderr,
            flush=True,
        )

    review_command: list[str] | None = None
    if args.sample_review and completed:
        review_command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "review_sampler.py"),
            "--config",
            str(args.config.resolve()),
            "--inference-root",
            str(run_root),
            "--run-id",
            run_id,
        ]
        from review_sampler import main as run_review

        if getattr(args, "recovery_key", ""):
            review_command.append("--transactional")
        from production_registry import independent_registry_reads
        # Same synchronous XML order and original sampler; each task reloads its
        # config/history/registry instead of inheriting the inference snapshot.
        with independent_registry_reads():
            run_review(review_command[2:])

    run_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": 1,
        "product": product,
        "production_date": date,
        "run_id": run_id,
        "input": str(input_root),
        "normalized_input": str(ingestion_result.input_root)
        if ingestion_result
        else str(input_root),
        "ingestion": ingestion_result.summary if ingestion_result else None,
        "run_root": str(run_root),
        "shared_dino_backbone": needs_dino,
        "planned_model_routes": len(plan),
        "completed": completed,
        "failures": failures,
        "ng_monitor": monitoring,
        "review_sampling_command": review_command,
        "review_sampling_mode": "in_process" if review_command else None,
        "cpu_gpu_overlap": inference_pipeline.result(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    component_timings = []
    for item in completed:
        component_summary = Path(item["output"]) / "summary.json"
        try:
            payload = (
                json.loads(component_summary.read_text(encoding="utf-8"))
                if component_summary.is_file()
                else {}
            )
        except (OSError, ValueError):
            # Telemetry must not hide the original inference/monitor outcome.
            payload = {}
        component_timings.append(
            {
                "component": item.get(
                    "component", payload.get("component", "")
                ),
                "model_role": item["model_role"],
                "backend": item.get("backend", payload.get("backend", "")),
                "count": payload.get("count"),
                "timing": payload.get("timing"),
            }
        )
    active_count = sum(
        int(row["count"] or 0)
        for row in component_timings
        if row["model_role"] == "active"
    )
    shadow_count = sum(
        int(row["count"] or 0)
        for row in component_timings
        if row["model_role"] != "active"
    )
    elapsed = perf_counter() - batch_started
    summary["timing"] = {
        "schema_version": 1,
        "image_unit": "component_image",
        "active_count": active_count,
        "shadow_count": shadow_count,
        "pre_inference_seconds": pre_inference_seconds,
        "shared_backbone_seconds": backbone_seconds,
        "shared_backbone_reused": backbone_reused,
        "routes_seconds": routes_seconds,
        "post_inference_seconds": max(
            0.0,
            elapsed - pre_inference_seconds - backbone_seconds - routes_seconds,
        ),
        "elapsed_seconds": elapsed,
        "elapsed_rates": rates(active_count, elapsed),
        "components": component_timings,
        "scope": "run_batch including ingestion, backbone, all routes/archive, cleanup, NG monitor and optional review sampling; excludes process imports, summary write, calibration and retraining",
    }
    summary_path = run_root / "product_run_summary.json"
    inference_recovery.atomic_json(summary_path, summary)
    print(f"saved: {summary_path}", flush=True)
    if failures:
        raise RuntimeError(
            f"{len(failures)} model route(s) failed; see {summary_path}"
        )
    if monitoring.get("status") == "ERROR":
        raise RuntimeError(
            f"NG monitoring failed ({monitoring.get('error')}); inference is saved but batch remains retryable: {summary_path}"
        )
    return summary


def main() -> None:
    args = parse_args()
    production = load_production_config(args.config)
    output_root = (args.output or production.product_runs_root).resolve()
    if args.input is not None:
        input_root = args.input.resolve()
        product = resolve_batch_product(
            args.product,
            input_root,
            production.registry_path,
            production.product,
        )
        date = resolve_batch_date(args.production_date, input_root)
        run_batch(
            args,
            production,
            product=product,
            date=date,
            input_root=input_root,
            output_root=output_root,
        )
        return

    production.production_input_root.mkdir(parents=True, exist_ok=True)
    batches = discover_automatic_batches(
        production.production_input_root,
        registered_products(production.registry_path),
        default_product=production.product,
        product_filter=args.product,
        date_filter=args.production_date,
        accepted_layouts=production.ingestion.get("accepted_layouts")
        if bool(production.ingestion.get("enabled", False))
        else None,
    )
    if not batches:
        print(
            f"no unprocessed product/date folders found under {production.production_input_root}",
            flush=True,
        )
        return
    ledger_path = output_root / "_processed_batches.json"
    ledger = load_processed_batches(ledger_path)
    for product, date, input_root in batches:
        fingerprint = batch_fingerprint(input_root)
        key = f"{product}|{date}|{input_root}"
        previous = (ledger.get("batches") or {}).get(key) or {}
        if (
            not args.force_reprocess
            and previous.get("fingerprint") == fingerprint
        ):
            print(
                f"skip unchanged batch: {product}/{date} ({input_root})",
                flush=True,
            )
            continue
        summary = run_batch(
            args,
            production,
            product=product,
            date=date,
            input_root=input_root,
            output_root=output_root,
        )
        if not args.dry_run:
            ledger.setdefault("batches", {})[key] = {
                "fingerprint": fingerprint,
                "run_id": summary.get("run_id"),
                "run_root": summary.get("run_root"),
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            save_processed_batches(ledger_path, ledger)


if __name__ == "__main__":
    main()
