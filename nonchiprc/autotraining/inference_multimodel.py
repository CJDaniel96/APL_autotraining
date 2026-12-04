"""Route inference to one product/component's active detector backend."""

# 讀取json backend，決定要使用用哪個inference.py

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from production_config import canonical_backend, load_production_config
from production_registry import (
    identity_dict,
    lifecycle_allows_daily,
    load_registry,
    resolve_version,
)

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
METADATA_ALIASES = {
    "product": {"product", "productid", "productname"},
    "component": {
        "component",
        "componentid",
        "componentname",
        "comp",
        "compid",
        "compname",
        "partid",
        "partname",
    },
    "production_date": {
        "capturedate",
        "capturedat",
        "date",
        "productiondate",
        "productionday",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument(
        "--product",
        default="",
        help="人工指定產品；未指定時依 metadata、路徑、檔名、config 解析",
    )
    parser.add_argument(
        "--component",
        default="",
        help="人工指定元件；未指定時依 metadata、路徑、檔名解析",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="選用的 XML/JSON metadata；人工指定 product/component 仍優先",
    )
    parser.add_argument("--backend")
    parser.add_argument(
        "--model-role",
        choices=("active", "candidate"),
        default="active",
        help="active=official route; candidate=shadow retrain route",
    )
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--map-version", choices=("v2.3", "v2.2"), default="v2.3"
    )
    parser.add_argument("--save-components", action="store_true")
    parser.add_argument(
        "--save-inference-visuals",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override config storage.save_inference_visuals",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--production-date",
        default="",
        help="YYYY-MM-DD/YYYYMMDD；適合模擬/重播，未指定時自動解析或使用本機日期",
    )
    parser.add_argument(
        "--no-daily-archive",
        action="store_true",
        help="即使 integration.daily_archive_enabled=true 也不要整理本次 OK/NG",
    )
    parser.add_argument(
        "--archive-run-id",
        default="",
        help="本次每日歸檔的唯一識別；未指定時自動產生",
    )
    return parser.parse_args()


def production_date(value: str) -> str:
    text = str(value or "").strip()
    match = re.fullmatch(r"(20\d{2})[-_/]?(\d{2})[-_/]?(\d{2})", text)
    if not match:
        return ""
    normalized = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    try:
        return datetime.strptime(normalized, "%Y-%m-%d").date().isoformat()
    except ValueError:
        return ""


def date_in_text(value: object) -> str:
    text = str(value or "")
    for match in re.finditer(
        r"(?<!\d)(20\d{2})[-_/]?(\d{2})[-_/]?(\d{2})(?!\d)", text
    ):
        normalized = production_date("".join(match.groups()))
        if normalized:
            return normalized
    return ""


def normalized_metadata_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


def _collect_mapping_values(
    value: object, output: dict[str, list[str]]
) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = normalized_metadata_key(key)
            for field, aliases in METADATA_ALIASES.items():
                if normalized in aliases and not isinstance(
                    child, (dict, list)
                ):
                    text = str(child or "").strip()
                    if text:
                        output[field].append(text)
            _collect_mapping_values(child, output)
    elif isinstance(value, list):
        for child in value:
            _collect_mapping_values(child, output)


def read_metadata(path: Path) -> dict[str, str]:
    """Read common product/component/date fields from one XML or JSON sidecar."""

    values: dict[str, list[str]] = {field: [] for field in METADATA_ALIASES}
    suffix = path.suffix.casefold()
    if suffix == ".json":
        _collect_mapping_values(
            json.loads(path.read_text(encoding="utf-8-sig")), values
        )
    elif suffix == ".xml":
        root = ElementTree.parse(path).getroot()
        for element in root.iter():
            tag = normalized_metadata_key(str(element.tag).split("}")[-1])
            text = str(element.text or "").strip()
            for field, aliases in METADATA_ALIASES.items():
                if tag in aliases and text:
                    values[field].append(text)
            for key, raw_value in element.attrib.items():
                normalized = normalized_metadata_key(key)
                for field, aliases in METADATA_ALIASES.items():
                    if normalized in aliases and str(raw_value).strip():
                        values[field].append(str(raw_value).strip())
    else:
        raise ValueError(f"metadata must be XML or JSON: {path}")

    resolved: dict[str, str] = {}
    for field, candidates in values.items():
        normalized_candidates = {
            date_in_text(candidate)
            if field == "production_date"
            else candidate.strip()
            for candidate in candidates
        }
        normalized_candidates.discard("")
        if len(normalized_candidates) > 1:
            raise ValueError(
                f"metadata contains conflicting {field} values in {path}: "
                + ", ".join(sorted(normalized_candidates))
            )
        if normalized_candidates:
            resolved[field] = next(iter(normalized_candidates))
    return resolved


def metadata_paths(input_path: Path, explicit: Path | None) -> list[Path]:
    if explicit is not None:
        resolved = explicit.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        return [resolved]
    if input_path.is_file():
        return [
            candidate
            for suffix in (".xml", ".json")
            if (candidate := input_path.with_suffix(suffix)).is_file()
        ]
    if not input_path.is_dir():
        return []
    xml_paths = sorted(input_path.rglob("*.xml"))
    conventional_json = [
        candidate
        for name in ("metadata.json", "batch.json", "manifest.json")
        if (candidate := input_path / name).is_file()
    ]
    return [*xml_paths, *conventional_json]


def combined_metadata(paths: list[Path]) -> dict[str, str]:
    collected: dict[str, set[str]] = {
        field: set() for field in METADATA_ALIASES
    }
    for path in paths:
        for field, value in read_metadata(path).items():
            collected[field].add(value)
    result: dict[str, str] = {}
    for field, values in collected.items():
        if len(values) > 1:
            raise ValueError(
                f"input metadata contains multiple {field} values: "
                + ", ".join(sorted(values))
            )
        if values:
            result[field] = next(iter(values))
    return result


def registered_identities(
    registry_path: Path,
) -> tuple[set[str], dict[str, set[str]]]:
    registry = load_registry(registry_path)
    products: set[str] = set()
    components_by_product: dict[str, set[str]] = {}
    for unit in registry.get("models", {}).values():
        identity = unit.get("identity") or {}
        product = str(identity.get("product") or "").strip()
        component = str(identity.get("component") or "").strip()
        if not product or not component:
            continue
        products.add(product)
        components_by_product.setdefault(product.casefold(), set()).add(
            component
        )
    return products, components_by_product


def exact_path_identifier(
    input_path: Path, choices: set[str], field: str
) -> str:
    lookup = {choice.casefold(): choice for choice in choices}
    matches = {
        lookup[part.casefold()]
        for part in input_path.resolve().parts
        if part.casefold() in lookup
    }
    if len(matches) > 1:
        raise ValueError(
            f"input path contains multiple registered {field} values: {sorted(matches)}"
        )
    return next(iter(matches), "")


def image_paths(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return (
            [input_path]
            if input_path.suffix.casefold() in IMAGE_SUFFIXES
            else []
        )
    if input_path.is_dir():
        return [
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
        ]
    return []


def _identifier_matches_filename(identifier: str, filename: str) -> bool:
    escaped = re.escape(identifier)
    return (
        re.search(
            rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])",
            filename,
            re.IGNORECASE,
        )
        is not None
    )


def filename_identifier(
    paths: list[Path], choices: set[str], field: str
) -> str:
    """Resolve one registered identifier; eliminate shorter prefix matches first."""

    found: set[str] = set()
    for path in paths:
        matches = {
            choice
            for choice in choices
            if _identifier_matches_filename(choice, path.stem)
        }
        longest = {
            choice
            for choice in matches
            if not any(
                choice.casefold() != other.casefold()
                and choice.casefold() in other.casefold()
                for other in matches
            )
        }
        if len(longest) > 1:
            raise ValueError(
                f"filename {path.name!r} matches multiple registered {field} values: "
                + ", ".join(sorted(longest))
            )
        found.update(longest)
    if len(found) > 1:
        raise ValueError(
            f"input contains multiple registered {field} values: "
            + ", ".join(sorted(found))
        )
    return next(iter(found), "")


def resolve_routing(args: argparse.Namespace, production) -> dict[str, str]:
    registry_path = args.registry.resolve()
    products, components_by_product = registered_identities(registry_path)
    input_path = args.input.resolve()
    images = image_paths(input_path)
    metadata_files = metadata_paths(input_path, args.metadata)
    metadata = combined_metadata(metadata_files)

    product = str(args.product or "").strip()
    product_source = "cli" if product else ""
    if not product and metadata.get("product"):
        product, product_source = metadata["product"], "metadata"
    if not product:
        product = exact_path_identifier(input_path, products, "product")
        product_source = "folder" if product else ""
    if not product:
        product = filename_identifier(images, products, "product")
        product_source = "filename" if product else ""
    if not product and production is not None:
        product, product_source = production.product, "config"
    if not product:
        raise ValueError(
            "cannot resolve product; pass --product or provide XML/JSON metadata, "
            "a product folder, or a config with product"
        )

    registered_components = components_by_product.get(product.casefold(), set())
    component = str(args.component or "").strip()
    component_source = "cli" if component else ""
    if not component and metadata.get("component"):
        component, component_source = metadata["component"], "metadata"
    if not component:
        component = exact_path_identifier(
            input_path, registered_components, "component"
        )
        component_source = "folder" if component else ""
    if not component:
        component = filename_identifier(
            images, registered_components, "component"
        )
        component_source = "filename" if component else ""
    if not component:
        raise ValueError(
            f"cannot uniquely resolve component for product {product!r}; pass --component, "
            "provide CompName metadata, use product/component folders, or include exactly "
            "one registered component name in each filename"
        )

    requested_date = str(args.production_date or "").strip()
    if requested_date:
        date = production_date(requested_date)
        if not date:
            raise ValueError(f"invalid --production-date: {requested_date!r}")
        date_source = "cli"
    elif metadata.get("production_date"):
        date, date_source = metadata["production_date"], "metadata"
    else:
        path_dates = {production_date(part) for part in input_path.parts}
        path_dates.discard("")
        if len(path_dates) > 1:
            raise ValueError(
                f"input path contains multiple dates: {sorted(path_dates)}"
            )
        if path_dates:
            date, date_source = next(iter(path_dates)), "folder"
        else:
            filename_dates = {date_in_text(path.stem) for path in images}
            filename_dates.discard("")
            if len(filename_dates) > 1:
                raise ValueError(
                    "input contains multiple production dates; split it by date or pass "
                    "--production-date explicitly"
                )
            if filename_dates:
                date, date_source = next(iter(filename_dates)), "filename"
            else:
                date = datetime.now().astimezone().date().isoformat()
                date_source = "system_clock"

    return {
        "product": product,
        "product_source": product_source,
        "component": component,
        "component_source": component_source,
        "production_date": date,
        "production_date_source": date_source,
    }


def annotate_output_production_date(output_root: Path, date: str) -> None:
    """Persist the explicit production date for downstream review sampling."""

    normalized = production_date(date)
    if not normalized:
        return
    summary_path = output_root.resolve() / "summary.json"
    if not summary_path.is_file():
        return
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(
            f"inference summary must be a JSON object: {summary_path}"
        )
    payload["production_date"] = normalized
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(summary_path)


def annotate_output_routing(
    output_root: Path,
    routing: dict[str, str],
    version: dict[str, Any] | None = None,
) -> None:
    summary_path = output_root.resolve() / "summary.json"
    if not summary_path.is_file():
        return
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(
            f"inference summary must be a JSON object: {summary_path}"
        )
    payload.update(
        {
            "product": routing["product"],
            "component": routing["component"],
            "production_date": routing["production_date"],
            "routing_sources": {
                "product": routing["product_source"],
                "component": routing["component_source"],
                "production_date": routing["production_date_source"],
            },
        }
    )
    if version is not None:
        payload["model_role"] = str(version.get("registry_role") or "active")
        payload["lifecycle"] = {
            "threshold_status": str(
                version.get("threshold_status") or "CALIBRATING"
            ),
            "stable_status": str(version.get("stable_status") or "COLLECTING"),
            "deployment_status": str(
                version.get("deployment_status") or "SHADOW"
            ),
            "daily_archive_allowed": lifecycle_allows_daily(version),
        }
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(summary_path)


def integration_path(config_path: Path, value: object, field: str) -> Path:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"production config integration.{field} is required")
    path = Path(text)
    if not path.is_absolute():
        path = config_path.resolve().parent / path
    return path.resolve()


def run_routed_inference(
    args: argparse.Namespace, *, shared_extractor=None, detector_cache=None
) -> dict[str, Any]:
    production = None
    if args.config is not None:
        production = load_production_config(args.config)
        args.registry = args.registry or production.registry_path
        args.backbone = args.backbone or production.backbone
    else:
        if args.registry is None:
            raise ValueError("pass --config or provide --registry")
    configured_visuals = (
        production.storage["save_inference_visuals"]
        if production is not None
        else True
    )
    requested_visuals = getattr(args, "save_inference_visuals", None)
    save_inference_visuals = (
        configured_visuals
        if requested_visuals is None
        else bool(requested_visuals)
    )
    routing = resolve_routing(args, production)
    args.product = routing["product"]
    args.component = routing["component"]
    args.production_date = routing["production_date"]
    if production is not None:
        backend = canonical_backend(
            args.backend or production.backend_for(args.component)
        )
    else:
        backend = canonical_backend(args.backend or "bicov_v2_3")
        if backend != "patchcore" and args.backbone is None:
            raise ValueError(
                "BiCov/SubspaceAD inference also requires --backbone"
            )
    print(
        "Resolved routing: "
        f"product={args.product!r} ({routing['product_source']}), "
        f"component={args.component!r} ({routing['component_source']}), "
        f"production_date={args.production_date} "
        f"({routing['production_date_source']})",
        flush=True,
    )
    identity = identity_dict(args.product, args.component)
    model_path, version = resolve_version(
        args.registry.resolve(), identity, backend, role=args.model_role
    )
    release_root = Path(__file__).resolve().parent
    threshold = version.get("deployment_threshold")
    common = [
        "--model",
        str(model_path),
        "--input",
        str(args.input.resolve()),
        "--output",
        str(args.output.resolve()),
        "--product",
        args.product,
        "--component",
        args.component,
        "--backend",
        backend,
        "--model-version",
        str(version["version_id"]),
    ]
    common.append(
        "--save-inference-visuals"
        if save_inference_visuals
        else "--no-save-inference-visuals"
    )
    if backend == "patchcore":
        if threshold is None:
            raise ValueError(
                "registered PatchCore model has no deployment threshold"
            )
        command = [
            sys.executable,
            str(release_root / "patchcore_inference.py"),
            *common,
            "--threshold",
            str(threshold),
            "--device",
            args.device,
            "--trust-registry-model",
        ]
    else:
        if args.backbone is None:
            raise ValueError("BiCov/SubspaceAD inference requires --backbone")
        command = [
            sys.executable,
            str(release_root / "inference.py"),
            *common,
            "--backbone",
            str(args.backbone.resolve()),
            "--batch-size",
            str(args.batch_size),
            "--map-version",
            args.map_version,
            "--score-field",
            str(version.get("score_field", "decision_score")),
        ]
        if threshold is not None:
            command.extend(("--threshold", str(threshold)))
        if args.save_components:
            command.append("--save-components")
        if not bool(getattr(args, "stop_at_last_feature_layer", True)):
            command.append("--no-stop-at-last-feature-layer")
    if backend != "patchcore" and shared_extractor is not None:
        from inference import run_inference
        from inference_pipeline import prefetched_detector

        detector = prefetched_detector(
            model_path, args.product, args.component, str(version["version_id"])
        )
        if detector is None and detector_cache is not None:
            detector = detector_cache.get(model_path)

        run_inference(
            argparse.Namespace(
                model=model_path,
                backbone=args.backbone,
                input=args.input,
                output=args.output,
                batch_size=args.batch_size,
                threshold=None if threshold is None else float(threshold),
                score_field=str(version.get("score_field", "decision_score")),
                map_version=args.map_version,
                save_components=args.save_components,
                save_inference_visuals=save_inference_visuals,
                no_recursive=False,
                product=args.product,
                component=args.component,
                backend=backend,
                model_version=str(version["version_id"]),
                stop_at_last_feature_layer=bool(
                    getattr(args, "stop_at_last_feature_layer", True)
                ),
            ),
            extractor=shared_extractor,
            detector=detector,
        )
    else:
        subprocess.run(command, cwd=release_root, check=True)
    annotate_output_routing(args.output, routing, version)
    return {
        "product": args.product,
        "component": args.component,
        "backend": backend,
        "model_role": args.model_role,
        "model_version": str(version["version_id"]),
        "output": str(args.output.resolve()),
        "inference_visuals_saved": save_inference_visuals,
        "daily_archive_allowed": lifecycle_allows_daily(version),
    }


def main() -> None:
    run_routed_inference(parse_args())


if __name__ == "__main__":
    main()
