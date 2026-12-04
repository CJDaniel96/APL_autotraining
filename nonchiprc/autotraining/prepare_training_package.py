"""Convert an HLAOI export root or date folder into Auto Training folders."""

from __future__ import annotations

import argparse
import copy
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from production_config import load_production_config
from production_ingest import (
    contains_images,
    prepare_training_batch,
    resolved_ingestion_settings,
    safe_part,
)

DATE_PATTERNS = ("%Y%m%d", "%Y-%m-%d")
UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
BOARD_NAME_RE = re.compile(r"^\s*Board\s+Name\s*:\s*(.+?)\s*$", re.IGNORECASE)


def _configured_path(config_path: Path, value: object, default: Path) -> Path:
    text = str(value or "").strip()
    path = Path(text) if text else default
    if not path.is_absolute():
        path = config_path.resolve().parent / path
    return path.resolve()


def product_config_generation_settings(
    config_path: Path, raw: dict[str, Any]
) -> dict[str, Any]:
    section = raw.get("product_config_generation") or {}
    if not isinstance(section, dict):
        raise TypeError("product_config_generation must be a JSON object")
    enabled = section.get("enabled", False)
    overwrite = section.get("overwrite_existing", False)
    generate_integration = False  # standalone v8 never creates bridge configs
    for field, value in (
        ("enabled", enabled),
        ("overwrite_existing", overwrite),
        ("generate_integration_config", generate_integration),
    ):
        if not isinstance(value, bool):
            raise TypeError(
                f"product_config_generation.{field} must be true or false"
            )
    base = config_path.resolve().parent
    return {
        "enabled": enabled,
        "overwrite_existing": overwrite,
        "generate_integration_config": generate_integration,
        "workspace_root": _configured_path(
            config_path,
            section.get("workspace_root"),
            base / "product_workspaces",
        ),
        "config_root": _configured_path(
            config_path, section.get("config_root"), base / "configs"
        ),
    }


def product_workspace(settings: dict[str, Any], product: str) -> Path:
    return Path(settings["workspace_root"]) / safe_part(product)


def generated_product_config(
    template: dict[str, Any],
    *,
    product: str,
    workspace: Path,
    capture_channels: tuple[str, ...],
    cad_files: list[Path],
    source_template: Path,
) -> dict[str, Any]:
    generated = copy.deepcopy(template)
    generated.pop("product_config_generation", None)
    generated["product"] = product
    if template.get("experiment_root"):
        # The generated JSON lives in configs/, not beside the bootstrap JSON.
        # Preserve isolation without inheriting an incorrectly relative '.'.
        generated["experiment_root"] = str(workspace.resolve())
    paths = generated.setdefault("paths", {})
    if not isinstance(paths, dict):
        raise TypeError("paths must be a JSON object")
    runtime = workspace / "runtime"
    if generated.get("ng_monitor", {}).get("enabled"):
        generated["ng_monitor"]["output_root"] = str(
            (runtime / "ng_monitor").resolve()
        )
    paths.update(
        {
            "train_root": str(workspace / "train"),
            "production_input_root": str(runtime / "production_input"),
            "normalized_input_root": str(runtime / "normalized_input"),
            "ingestion_quarantine_root": str(runtime / "ingestion_quarantine"),
            "product_runs_root": str(runtime / "product_runs"),
            "review_root": str(runtime / "review"),
            "review_queue_root": str(runtime / "review_queue"),
            "model_root": str(workspace / "models"),
            "calibration_root": str(runtime / "calibration"),
            "inference_history_root": str(runtime / "inference_history"),
        }
    )
    channels = list(capture_channels)
    generated["capture_channels"] = {"*": channels, product: channels}
    ingestion = generated.setdefault("ingestion", {})
    if not isinstance(ingestion, dict):
        raise TypeError("ingestion must be a JSON object")
    ingestion["cad_files"] = [str(path.resolve()) for path in cad_files]
    integration = generated.setdefault("integration", {})
    if not isinstance(integration, dict):
        raise TypeError("integration must be a JSON object")
    from standalone_mode import disable_autofinetune

    disable_autofinetune(generated)
    generated["_generated_product_config"] = {
        "source_template": str(source_template.resolve()),
        "generated_at": datetime.now().astimezone().isoformat(),
        "workspace": str(workspace.resolve()),
    }
    return generated


def generated_integration_config(
    template: dict[str, Any], *, workspace: Path, product_config_path: Path
) -> dict[str, Any]:
    generated = copy.deepcopy(template)
    paths = generated.setdefault("paths", {})
    if not isinstance(paths, dict):
        raise TypeError("integration template paths must be a JSON object")
    runtime = workspace / "runtime"
    paths.update(
        {
            "autotraining_config": str(product_config_path.resolve()),
            "registry": str(workspace / "models" / "model_registry.json"),
            "daily_archive_root": str(runtime / "production_daily"),
            "inference_history_root": str(runtime / "inference_history"),
            "state_root": str(runtime / "integration_state"),
            "generated_config_root": str(
                runtime / "integration_state" / "generated_configs"
            ),
            "stable_work_root": str(runtime / "stable_work"),
            "autofinetune_output_root": str(runtime / "autofinetune_results"),
        }
    )
    return generated


def load_integration_template() -> dict[str, Any] | None:
    # No AutoFinetune filesystem dependency in standalone v8.
    return None


def materialize_json(
    path: Path, payload: dict[str, Any], *, overwrite: bool, dry_run: bool
) -> str:
    existed = path.exists()
    if existed and not overwrite:
        return "preserved"
    if dry_run:
        return "planned_overwrite" if existed else "planned_create"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return "overwritten" if existed else "created"


def normalized_date(value: str) -> str:
    for pattern in DATE_PATTERNS:
        try:
            return datetime.strptime(value, pattern).date().isoformat()
        except ValueError:
            pass
    return ""


def discover_date_roots(input_root: Path) -> list[tuple[str, Path]]:
    direct = normalized_date(input_root.name)
    if direct:
        return [(direct, input_root.resolve())]
    dates = [
        (date, path.resolve())
        for path in sorted(
            item for item in input_root.iterdir() if item.is_dir()
        )
        for date in [normalized_date(path.name)]
        if date
    ]
    if not dates:
        raise RuntimeError(
            "input must be a YYYYMMDD/YYYY-MM-DD folder or contain date folders"
        )
    return dates


def panel_directories(product_root: Path) -> list[Path]:
    panels: list[Path] = []
    for path in sorted(
        item for item in product_root.iterdir() if item.is_dir()
    ):
        has_direct_xml = any(item.is_file() for item in path.glob("*.xml"))
        if contains_images(path) and (
            has_direct_xml or UUID_RE.fullmatch(path.name)
        ):
            panels.append(path.resolve())
    return panels


def discover_product_roots(
    date_root: Path, product_filter: str = ""
) -> list[tuple[str, Path, int, bool]]:
    wanted = product_filter.strip().casefold()
    products: list[tuple[str, Path, int, bool]] = []

    def add_product(path: Path, trusted_ok: bool) -> None:
        if wanted and path.name.casefold() != wanted:
            return
        panels = panel_directories(path)
        if panels:
            products.append(
                (path.name, path.resolve(), len(panels), trusted_ok)
            )

    for path in sorted(item for item in date_root.iterdir() if item.is_dir()):
        if path.name.casefold() in {"ok", "pass", "good", "normal"}:
            for product_path in sorted(
                item for item in path.iterdir() if item.is_dir()
            ):
                add_product(product_path, True)
            continue
        if path.name.casefold() in {"ng", "fail", "bad", "defect"}:
            continue
        add_product(path, False)
    if not products:
        suffix = f" matching {product_filter!r}" if product_filter else ""
        raise RuntimeError(
            f"no product/Panel image folders found under {date_root}{suffix}"
        )
    return products


def cad_board_name(path: Path) -> str:
    for line in path.read_text(
        encoding="utf-8-sig", errors="replace"
    ).splitlines()[:20]:
        match = BOARD_NAME_RE.match(line)
        if match:
            return match.group(1).strip()
    return ""


def cad_candidates(input_root: Path, configured: list[str]) -> list[Path]:
    candidates: list[Path] = []
    for path in [
        *(Path(value) for value in configured),
        *input_root.rglob("*.hlcad"),
    ]:
        resolved = path.resolve()
        if resolved.is_file() and resolved not in candidates:
            candidates.append(resolved)
    return candidates


def select_product_cad(
    product: str,
    candidates: list[Path],
    *,
    required: bool,
    prefer_single: bool = False,
) -> list[Path]:
    matches = [
        path.resolve()
        for path in candidates
        if cad_board_name(path).casefold() == product.casefold()
        or path.stem.casefold() == product.casefold()
    ]
    if len(matches) > 1:
        raise RuntimeError(
            f"multiple CAD files match product {product!r}: {matches}"
        )
    if not matches and len(candidates) == 1 and (required or prefer_single):
        return [candidates[0].resolve()]
    if not matches and required:
        available = {path.name: cad_board_name(path) for path in candidates}
        raise RuntimeError(
            f"no unique CAD Board Name matches product {product!r}; available={available}"
        )
    return matches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="prepared training root; defaults to paths.train_root",
    )
    parser.add_argument(
        "--product", default="", help="optional exact product folder filter"
    )
    parser.add_argument("--component", action="append")
    parser.add_argument(
        "--cad",
        type=Path,
        action="append",
        default=[],
        help="optional CAD path outside the input package; may be repeated",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    production = load_production_config(args.config)
    source_template = args.config.resolve()
    generation = product_config_generation_settings(
        source_template, production.raw
    )
    if generation["enabled"] and args.output is not None:
        generation["workspace_root"] = args.output.resolve()
    integration_template = load_integration_template()
    if (
        generation["enabled"]
        and generation["generate_integration_config"]
        and integration_template is None
    ):
        raise RuntimeError(
            "product config generation requires an existing integration.bridge_config "
            "template, or set generate_integration_config=false"
        )
    input_root = args.input.resolve()
    if not input_root.is_dir():
        raise NotADirectoryError(input_root)
    output_root = (
        Path(generation["workspace_root"])
        if generation["enabled"]
        else args.output.resolve()
        if args.output
        else production.train_root
    )
    import_settings = production.training_import
    require_cad = bool(import_settings.get("require_cad", False))
    product_name_source = str(
        import_settings.get("product_name_source", "folder")
    ).lower()
    ingestion = resolved_ingestion_settings(production)
    configured_cads = [
        *list(ingestion.get("cad_files") or []),
        *(str(path.resolve()) for path in args.cad),
    ]
    cads = cad_candidates(input_root, configured_cads)

    batches: list[dict[str, Any]] = []
    prepared_products: dict[str, dict[str, Any]] = {}
    for date, date_root in discover_date_roots(input_root):
        for (
            product,
            product_root,
            panel_count,
            trusted_ok,
        ) in discover_product_roots(date_root, args.product):
            trusted_ok = trusted_ok or bool(
                import_settings.get("assume_input_is_ok", False)
            )
            selected_cad = select_product_cad(
                product,
                cads,
                required=require_cad,
                prefer_single=product_name_source == "cad",
            )
            canonical_product = product
            if product_name_source == "cad" and selected_cad:
                canonical_product = cad_board_name(selected_cad[0]) or product
            batch_output_root = (
                product_workspace(generation, canonical_product) / "train"
                if generation["enabled"]
                else output_root
            )
            try:
                result = prepare_training_batch(
                    production,
                    product_root,
                    canonical_product,
                    date,
                    args.component,
                    dry_run=args.dry_run,
                    output_root=batch_output_root,
                    cad_files=selected_cad,
                    trusted_ok_batch=trusted_ok,
                )
            except RuntimeError as exc:
                if "found no reliably labelled OK images" not in str(exc):
                    raise
                batches.append(
                    {
                        "date": date,
                        "product": canonical_product,
                        "source_product_folder": product,
                        "source_root": str(product_root),
                        "train_root": str(batch_output_root),
                        "panel_count": panel_count,
                        "cad_files": [str(path) for path in selected_cad],
                        "capture_channels": list(
                            production.channels_for(canonical_product)
                        ),
                        "components": 0,
                        "training_images": 0,
                        "assumed_ok_from_xml_complement": 0,
                        "excluded_known_non_ok": {},
                        "unresolved_images": 0,
                        "trusted_ok_batch": trusted_ok,
                        "training_layout": "component_source_date_v2",
                        "source_type": "initial",
                        "manifest_path": "",
                        "status": "skipped_no_training_ok",
                        "reused": False,
                    }
                )
                continue
            batches.append(
                {
                    "date": date,
                    "product": canonical_product,
                    "source_product_folder": product,
                    "source_root": str(product_root),
                    "train_root": str(batch_output_root),
                    "panel_count": panel_count,
                    "cad_files": [str(path) for path in selected_cad],
                    "capture_channels": list(
                        production.channels_for(canonical_product)
                    ),
                    "components": result.summary.get("components", 0),
                    "training_images": result.summary.get("images_routed", 0),
                    "assumed_ok_from_xml_complement": result.summary.get(
                        "xml_defect_complement_assumed_ok", 0
                    ),
                    "excluded_known_non_ok": result.summary.get(
                        "excluded_known_non_ok", {}
                    ),
                    "unresolved_images": result.summary.get(
                        "unresolved_images", 0
                    ),
                    "trusted_ok_batch": trusted_ok,
                    "training_layout": result.summary.get(
                        "training_layout", "component_source_date_v2"
                    ),
                    "source_type": result.summary.get("source_type", "initial"),
                    "manifest_path": result.summary.get("manifest_path", ""),
                    "status": "prepared",
                    "reused": result.summary.get("reused", False),
                }
            )
            prepared_products[canonical_product] = {
                "capture_channels": production.channels_for(canonical_product),
                "cad_files": selected_cad,
                "workspace": product_workspace(generation, canonical_product)
                if generation["enabled"]
                else None,
            }

    generated_configs: list[dict[str, Any]] = []
    if generation["enabled"]:
        for product in sorted(prepared_products, key=str.casefold):
            details = prepared_products[product]
            workspace = Path(details["workspace"])
            stem = safe_part(product)
            config_path = Path(generation["config_root"]) / f"{stem}.json"
            integration_path = (
                Path(generation["config_root"]) / f"{stem}_integration.json"
                if generation["generate_integration_config"]
                else None
            )
            product_payload = generated_product_config(
                production.raw,
                product=product,
                workspace=workspace,
                capture_channels=details["capture_channels"],
                cad_files=details["cad_files"],
                source_template=source_template,
            )
            product_status = materialize_json(
                config_path,
                product_payload,
                overwrite=generation["overwrite_existing"],
                dry_run=args.dry_run,
            )
            integration_status = "disabled"
            if (
                integration_path is not None
                and integration_template is not None
            ):
                integration_payload = generated_integration_config(
                    integration_template,
                    workspace=workspace,
                    product_config_path=config_path,
                )
                integration_status = materialize_json(
                    integration_path,
                    integration_payload,
                    overwrite=generation["overwrite_existing"],
                    dry_run=args.dry_run,
                )
            generated_configs.append(
                {
                    "product": product,
                    "workspace": str(workspace),
                    "product_config": str(config_path),
                    "product_config_status": product_status,
                    "integration_config": str(integration_path)
                    if integration_path is not None
                    else "",
                    "integration_config_status": integration_status,
                }
            )

    summary = {
        "schema_version": 2,
        "purpose": "prepare_training_package",
        "training_layout": "component_source_date_v2",
        "dry_run": args.dry_run,
        "input_root": str(input_root),
        "output_root": str(output_root),
        "batch_count": len(batches),
        "total_components": sum(int(row["components"]) for row in batches),
        "total_training_images": sum(
            int(row["training_images"]) for row in batches
        ),
        "manifests": [
            row["manifest_path"] for row in batches if row["manifest_path"]
        ],
        "product_config_generation_enabled": bool(generation["enabled"]),
        "generated_product_configs": generated_configs,
        "batches": batches,
        "created_at": datetime.now().astimezone().isoformat(),
    }
    if not args.dry_run:
        summary_root = (
            Path(generation["workspace_root"]) / "_summaries"
            if generation["enabled"]
            else output_root
        )
        summary_root.mkdir(parents=True, exist_ok=True)
        run_id = (
            datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:8]
        )
        summary_path = summary_root / f"training_package_summary_{run_id}.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary["summary_path"] = str(summary_path)
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
