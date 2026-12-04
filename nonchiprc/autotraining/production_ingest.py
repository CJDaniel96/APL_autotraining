"""Normalize vendor production batches into product/date/component folders.

The router is intentionally separate from model inference.  It preserves the raw
batch, prefers XML mappings, falls back to configured filename regexes, validates
against an optional CAD file, and quarantines anything it cannot route safely.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Iterable
from xml.etree import ElementTree

from production_config import ProductionConfig, load_production_config
from production_registry import load_registry

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
DEFAULT_FILENAME_PATTERNS = [
    r"^(?:.*__)?(?P<base>[^@]+)@(?P<board_index>\d+)_(?P<label>.+)_(?P<view>top|side)$",
    r"^(?:.*~)?(?P<component>[A-Za-z0-9.-]+_\d+)_(?P<view>top|side)$",
]
TRAINING_LAYOUT = "component_source_date_v2"
TRAINING_MANIFEST_FIELDS = [
    "source_type",
    "product",
    "component",
    "physical_component",
    "capture_channel",
    "production_date",
    "panel",
    "view",
    "aoi_label",
    "method",
    "source_path",
    "destination_path",
    "source_path_sha256",
    "materialization_status",
]


@dataclass(frozen=True)
class RoutedImage:
    source: Path
    component: str
    panel: str
    view: str
    aoi_label: str
    method: str
    physical_component: str = ""
    capture_channel: str = "mixed"


@dataclass(frozen=True)
class UnresolvedImage:
    source: Path
    reason: str


@dataclass
class IngestionResult:
    input_root: Path
    component_inputs: dict[str, Path]
    summary: dict[str, Any]


def safe_part(value: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in value.strip()
    ).strip("._")
    return cleaned or "UNKNOWN"


def _effective_component(component: str, channel: str) -> str:
    return f"{component}__{channel}"


def _selected_component(
    physical_component: str,
    effective_component: str,
    selected_lookup: set[str],
) -> bool:
    return not selected_lookup or bool(
        {physical_component.casefold(), effective_component.casefold()}
        & selected_lookup
    )


def _expanded_selected(
    selected: list[str] | None, capture_channels: tuple[str, ...]
) -> list[str] | None:
    if not selected or capture_channels == ("mixed",):
        return selected
    expanded: list[str] = []
    for component in selected:
        value = str(component).strip()
        if not value:
            continue
        if any(
            value.casefold().endswith(f"__{channel}")
            for channel in capture_channels
        ):
            expanded.append(value)
        else:
            expanded.extend(
                _effective_component(value, channel)
                for channel in capture_channels
            )
    return expanded


def local_name(tag: object) -> str:
    return str(tag).split("}")[-1]


def image_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.casefold() in IMAGE_SUFFIXES else []
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
    )


def contains_images(root: Path) -> bool:
    return any(
        path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
        for path in root.rglob("*")
    )


def batch_fingerprint(root: Path) -> str:
    rows: list[list[object]] = []
    for path in image_files(root):
        stat = path.stat()
        rows.append(
            [
                path.relative_to(root).as_posix(),
                int(stat.st_size),
                int(stat.st_mtime_ns),
            ]
        )
    for path in sorted(
        candidate
        for candidate in root.rglob("*")
        if candidate.is_file()
        and candidate.suffix.casefold() in {".xml", ".hlcad"}
    ):
        stat = path.stat()
        rows.append(
            [
                path.relative_to(root).as_posix(),
                int(stat.st_size),
                int(stat.st_mtime_ns),
            ]
        )
    encoded = json.dumps(
        rows, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def discover_normalized_components(
    root: Path,
    registered_components: set[str],
    selected: list[str] | None = None,
) -> dict[str, Path]:
    selected_lookup = {str(item).casefold() for item in selected or []}
    lookup = {
        component.casefold(): component
        for component in registered_components
        if not selected_lookup or component.casefold() in selected_lookup
    }
    found: dict[str, Path] = {}
    for path in [
        root,
        *(candidate for candidate in root.rglob("*") if candidate.is_dir()),
    ]:
        component = lookup.get(path.name.casefold())
        if component is None or not contains_images(path):
            continue
        if component in found and found[component] != path.resolve():
            raise ValueError(
                f"multiple normalized folders found for component {component!r}: "
                f"{found[component]} and {path}"
            )
        found[component] = path.resolve()
    return dict(sorted(found.items(), key=lambda item: item[0].casefold()))


def _format_component(
    raw: str, board_index: str, settings: dict[str, Any]
) -> str:
    component = str(raw or "").strip()
    board = str(board_index or "").strip()
    if not component:
        return ""
    template = str(
        settings.get("component_key_format", "{component}_{board_index}")
    )
    if not board:
        return component
    try:
        return template.format(
            component=component, base=component, board_index=board
        ).strip()
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"invalid ingestion.component_key_format: {template!r}"
        ) from exc


def _aoi_label(raw: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "", str(raw or "")).casefold()
    if normalized in {"ok", "pass", "good", "normal", "aoiok"}:
        return "AOI_OK"
    if normalized:
        return "AOI_NG"
    return "UNKNOWN"


def _panel_from_path(path: Path, input_root: Path) -> str:
    try:
        parts = path.relative_to(input_root).parts[:-1]
    except ValueError:
        parts = path.parts[:-1]
    for part in reversed(parts):
        if UUID_RE.fullmatch(part):
            return part
    return path.parent.name or "NO_PANEL"


def _xml_settings(settings: dict[str, Any]) -> dict[str, Any]:
    configured = settings.get("xml") or {}
    if not isinstance(configured, dict):
        raise TypeError("ingestion.xml must be a JSON object")
    defaults: dict[str, Any] = {
        "board_tag": "Board",
        "component_tag": "Component",
        "image_tag": "Image",
        "board_index_attribute": "imulti",
        "component_attribute": "CompName",
        "defect_attribute": "MachineDefect",
        "panel_attribute": "Carrier",
        "component_includes_board_index": True,
        "image_attributes": {"PicPath1": "top", "PicPath2": "side"},
    }
    defaults.update(configured)
    if not isinstance(defaults["image_attributes"], dict):
        raise TypeError("ingestion.xml.image_attributes must be a JSON object")
    return defaults


def _candidate_from_xml_path(
    xml_path: Path,
    raw_value: str,
    indexed: dict[str, list[Path]],
) -> tuple[Path | None, str]:
    leaf = PureWindowsPath(str(raw_value)).name
    if not leaf:
        return None, "xml_image_path_missing"
    local = xml_path.parent / leaf
    if local.is_file():
        return local.resolve(), ""
    candidates = indexed.get(leaf.casefold(), [])
    if len(candidates) == 1:
        return candidates[0], ""
    if not candidates:
        return None, "xml_referenced_image_missing"
    return None, "xml_referenced_image_ambiguous"


def route_xml_images(
    input_root: Path,
    settings: dict[str, Any],
    indexed: dict[str, list[Path]],
) -> tuple[list[RoutedImage], list[UnresolvedImage]]:
    config = _xml_settings(settings)
    routed: list[RoutedImage] = []
    unresolved: list[UnresolvedImage] = []
    for xml_path in sorted(input_root.rglob("*.xml")):
        try:
            root = ElementTree.parse(xml_path).getroot()
        except (ElementTree.ParseError, OSError) as exc:
            unresolved.append(
                UnresolvedImage(xml_path, f"xml_parse_error:{exc}")
            )
            continue
        panel = str(root.attrib.get(str(config["panel_attribute"]), "")).strip()
        panel = panel or _panel_from_path(xml_path, input_root)
        for board in root.iter():
            if (
                local_name(board.tag).casefold()
                != str(config["board_tag"]).casefold()
            ):
                continue
            board_index = str(
                board.attrib.get(str(config["board_index_attribute"]), "")
            ).strip()
            for component_node in board.iter():
                if (
                    local_name(component_node.tag).casefold()
                    != str(config["component_tag"]).casefold()
                ):
                    continue
                raw_component = str(
                    component_node.attrib.get(
                        str(config["component_attribute"]), ""
                    )
                ).strip()
                if bool(config.get("component_includes_board_index", True)):
                    component = raw_component
                else:
                    component = _format_component(
                        raw_component, board_index, settings
                    )
                if not component:
                    unresolved.append(
                        UnresolvedImage(xml_path, "xml_component_missing")
                    )
                    continue
                defect = str(
                    component_node.attrib.get(
                        str(config["defect_attribute"]), ""
                    )
                ).strip()
                label = _aoi_label(defect or "OK")
                image_node = next(
                    (
                        child
                        for child in component_node.iter()
                        if local_name(child.tag).casefold()
                        == str(config["image_tag"]).casefold()
                    ),
                    None,
                )
                if image_node is None:
                    unresolved.append(
                        UnresolvedImage(xml_path, "xml_component_image_missing")
                    )
                    continue
                for attribute, view in config["image_attributes"].items():
                    source, reason = _candidate_from_xml_path(
                        xml_path,
                        str(image_node.attrib.get(str(attribute), "")),
                        indexed,
                    )
                    if source is None:
                        unresolved.append(UnresolvedImage(xml_path, reason))
                        continue
                    routed.append(
                        RoutedImage(
                            source=source,
                            component=component,
                            panel=panel,
                            view=str(view),
                            aoi_label=label,
                            method="xml",
                        )
                    )
    return routed, unresolved


def _compiled_filename_patterns(
    settings: dict[str, Any],
) -> list[re.Pattern[str]]:
    raw_patterns = (
        settings.get("filename_patterns") or DEFAULT_FILENAME_PATTERNS
    )
    return [re.compile(str(pattern), re.IGNORECASE) for pattern in raw_patterns]


def route_filename_images(
    paths: Iterable[Path], input_root: Path, settings: dict[str, Any]
) -> tuple[list[RoutedImage], list[UnresolvedImage]]:
    patterns = _compiled_filename_patterns(settings)
    routed: list[RoutedImage] = []
    unresolved: list[UnresolvedImage] = []
    for path in paths:
        match = None
        for pattern in patterns:
            match = pattern.fullmatch(path.stem)
            if match is not None:
                break
        if match is None:
            unresolved.append(
                UnresolvedImage(path, "filename_pattern_no_match")
            )
            continue
        groups = match.groupdict()
        component = str(groups.get("component") or "").strip()
        if not component:
            component = _format_component(
                str(groups.get("base") or ""),
                str(groups.get("board_index") or ""),
                settings,
            )
        if not component:
            unresolved.append(
                UnresolvedImage(path, "filename_component_missing")
            )
            continue
        routed.append(
            RoutedImage(
                source=path.resolve(),
                component=component,
                panel=str(groups.get("panel") or "").strip()
                or _panel_from_path(path, input_root),
                view=str(groups.get("view") or "").strip(),
                aoi_label=_aoi_label(str(groups.get("label") or "")),
                method="filename",
            )
        )
    return routed, unresolved


def read_cad_components(
    input_root: Path, settings: dict[str, Any]
) -> tuple[set[str], list[Path]]:
    validation = str(settings.get("cad_validation", "optional")).strip().lower()
    if validation == "off":
        return set(), []
    configured = [Path(str(item)) for item in settings.get("cad_files") or []]
    cad_paths = [path for path in configured if path.is_file()]
    cad_paths.extend(
        path for path in input_root.rglob("*.hlcad") if path not in cad_paths
    )
    if validation == "required" and not cad_paths:
        raise RuntimeError("ingestion requires a CAD file but none was found")
    components: set[str] = set()
    for path in cad_paths:
        for line in path.read_text(
            encoding="utf-8-sig", errors="replace"
        ).splitlines():
            match = re.match(r"^\s*\d+\s*,\s*([^,]+?)\s*,\s*([^,]+?)\s*,", line)
            if match:
                components.add(
                    _format_component(match.group(1), match.group(2), settings)
                )
    if validation == "required" and not components:
        raise RuntimeError(
            "CAD file was found but no component rows could be parsed"
        )
    return components, cad_paths


def route_raw_batch(
    input_root: Path,
    settings: dict[str, Any],
    registered_components: set[str],
    selected: list[str] | None,
    capture_channels: tuple[str, ...] = ("mixed",),
) -> tuple[list[RoutedImage], list[UnresolvedImage], dict[str, Any]]:
    all_images = image_files(input_root)
    indexed: dict[str, list[Path]] = defaultdict(list)
    for path in all_images:
        indexed[path.name.casefold()].append(path.resolve())

    mode = str(settings.get("mode", "auto")).strip().lower()
    xml_paths = sorted(input_root.rglob("*.xml"))
    xml_routed: list[RoutedImage] = []
    xml_unresolved: list[UnresolvedImage] = []
    if mode == "xml_panel" and not xml_paths:
        raise RuntimeError(
            "ingestion.mode=xml_panel but the batch contains no XML"
        )
    filename_routed: list[RoutedImage] = []
    filename_unresolved: list[UnresolvedImage] = []
    if mode == "xml_panel":
        methods = ["xml"]
    elif mode == "filename_panel":
        methods = ["filename"]
    else:
        methods = [
            method
            for method in settings.get(
                "metadata_priority", ["xml", "folder", "filename"]
            )
            if method in {"xml", "filename"}
        ]
    claimed: set[Path] = set()
    for method in methods:
        remaining = [
            path for path in all_images if path.resolve() not in claimed
        ]
        if method == "xml" and xml_paths:
            current, current_unresolved = route_xml_images(
                input_root, settings, indexed
            )
            current = [item for item in current if item.source not in claimed]
            xml_routed.extend(current)
            xml_unresolved.extend(current_unresolved)
            claimed.update(item.source for item in current)
        elif method == "filename":
            current, current_unresolved = route_filename_images(
                remaining, input_root, settings
            )
            filename_routed.extend(current)
            filename_unresolved.extend(current_unresolved)
            claimed.update(item.source for item in current)
    remaining = [path for path in all_images if path.resolve() not in claimed]
    already_unresolved = {
        item.source.resolve()
        for item in [*xml_unresolved, *filename_unresolved]
        if item.source.is_file()
    }
    filename_unresolved.extend(
        UnresolvedImage(path, "no_enabled_router_matched")
        for path in remaining
        if path.resolve() not in already_unresolved
    )

    selected_lookup = {str(item).casefold() for item in selected or []}
    registered_lookup = {
        component.casefold(): component for component in registered_components
    }
    cad_components, cad_paths = read_cad_components(input_root, settings)
    cad_lookup = {
        component.casefold(): component for component in cad_components
    }
    cad_validation = (
        str(settings.get("cad_validation", "optional")).strip().lower()
    )

    routed_by_source: dict[Path, RoutedImage] = {}
    rejected: list[UnresolvedImage] = []
    unselected = 0
    ignored_capture_channels = 0
    for item in [*xml_routed, *filename_routed]:
        physical_component = item.component
        component = physical_component
        capture_channel = "mixed"
        if capture_channels != ("mixed",):
            capture_channel = item.view.strip().casefold()
            if not capture_channel:
                rejected.append(
                    UnresolvedImage(item.source, "capture_channel_missing")
                )
                continue
            if capture_channel not in capture_channels:
                ignored_capture_channels += 1
                continue
            component = _effective_component(
                physical_component, capture_channel
            )
        canonical = registered_lookup.get(component.casefold())
        if registered_components and canonical is None:
            rejected.append(
                UnresolvedImage(
                    item.source, f"unregistered_component:{component}"
                )
            )
            continue
        if canonical:
            component = canonical
        if not _selected_component(
            physical_component, component, selected_lookup
        ):
            unselected += 1
            continue
        if cad_components and physical_component.casefold() not in cad_lookup:
            reason = f"component_not_in_cad:{physical_component}"
            if cad_validation == "required":
                rejected.append(UnresolvedImage(item.source, reason))
                continue
        normalized = RoutedImage(
            source=item.source,
            component=component,
            panel=item.panel,
            view=item.view,
            aoi_label=item.aoi_label,
            method=item.method,
            physical_component=physical_component,
            capture_channel=capture_channel,
        )
        previous = routed_by_source.get(item.source)
        if previous and previous.component.casefold() != component.casefold():
            rejected.append(
                UnresolvedImage(
                    item.source, "conflicting_xml_or_filename_component"
                )
            )
            routed_by_source.pop(item.source, None)
            continue
        routed_by_source[item.source] = normalized

    unresolved = [
        item
        for item in [*xml_unresolved, *filename_unresolved, *rejected]
        if item.source.suffix.casefold() != ".xml"
        or item.reason.startswith("xml_parse_error")
    ]
    # XML-routed files are resolved even if their filename does not match a fallback regex.
    unresolved = [
        item
        for item in unresolved
        if item.source.resolve() not in routed_by_source
    ]
    details = {
        "xml_files": len(xml_paths),
        "cad_files": [str(path) for path in cad_paths],
        "xml_routed": len(xml_routed),
        "filename_routed": len(filename_routed),
        "unselected_images": unselected,
        "ignored_capture_channel_images": ignored_capture_channels,
        "capture_channels": list(capture_channels),
    }
    return list(routed_by_source.values()), unresolved, details


def _copy_or_link(source: Path, destination: Path, action: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if action == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def _atomic_write_csv(
    path: Path, rows: list[dict[str, str]], fieldnames: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _unique_destination(base: Path, source: Path) -> Path:
    destination = base / source.name
    if not destination.exists():
        return destination
    token = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:12]
    return base / f"{token}__{source.name}"


def materialize_inference_batch(
    production: ProductionConfig,
    input_root: Path,
    product: str,
    date: str,
    routed: list[RoutedImage],
    unresolved: list[UnresolvedImage],
    fingerprint: str,
    details: dict[str, Any],
) -> IngestionResult:
    settings = production.ingestion
    batch_id = fingerprint[:12]
    final_root = (
        production.normalized_input_root / safe_part(product) / date / batch_id
    )
    if (
        final_root.is_dir()
        and (final_root / "ingestion_summary.json").is_file()
    ):
        components = discover_normalized_components(
            final_root, {item.component for item in routed}
        )
        summary = json.loads(
            (final_root / "ingestion_summary.json").read_text(encoding="utf-8")
        )
        summary["reused"] = True
        return IngestionResult(final_root, components, summary)

    staging = final_root.with_name(f".{batch_id}.{uuid.uuid4().hex}.staging")
    staging.mkdir(parents=True)
    manifest_rows: list[dict[str, str]] = []
    try:
        action = str(settings.get("file_action", "copy")).strip().lower()
        for item in routed:
            label = (
                item.aoi_label if item.aoi_label != "UNKNOWN" else "AOI_UNKNOWN"
            )
            base = (
                staging
                / safe_part(item.component)
                / safe_part(item.panel)
                / label
            )
            destination = _unique_destination(base, item.source)
            _copy_or_link(item.source, destination, action)
            manifest_rows.append(
                {
                    "component": item.component,
                    "physical_component": item.physical_component
                    or item.component,
                    "capture_channel": item.capture_channel,
                    "panel": item.panel,
                    "view": item.view,
                    "aoi_label": item.aoi_label,
                    "method": item.method,
                    "source": str(item.source),
                    "destination": str(destination.relative_to(staging)),
                }
            )

        quarantine_copied = 0
        if (
            unresolved
            and str(settings.get("unresolved_action", "quarantine")).lower()
            == "quarantine"
        ):
            quarantine_root = (
                production.ingestion_quarantine_root
                / safe_part(product)
                / date
                / batch_id
            )
            for item in unresolved:
                if not item.source.is_file():
                    continue
                reason_root = quarantine_root / safe_part(
                    item.reason.split(":", 1)[0]
                )
                destination = _unique_destination(reason_root, item.source)
                _copy_or_link(item.source, destination, action)
                quarantine_copied += 1

        counts = Counter(item.component for item in routed)
        summary: dict[str, Any] = {
            "schema_version": 1,
            "detected_layout": "raw_panel",
            "routing_method": "xml+filename"
            if details.get("xml_routed") and details.get("filename_routed")
            else "xml"
            if details.get("xml_routed")
            else "filename",
            "product": product,
            "production_date": date,
            "source_root": str(input_root),
            "normalized_root": str(final_root),
            "batch_fingerprint": fingerprint,
            "components": len(counts),
            "images_routed": len(routed),
            "unresolved_images": len(unresolved),
            "quarantine_copied": quarantine_copied,
            "component_image_counts": dict(sorted(counts.items())),
            **details,
            "created_at": datetime.now().astimezone().isoformat(),
        }
        with (staging / "ingestion_manifest.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(manifest_rows[0])
                if manifest_rows
                else [
                    "component",
                    "physical_component",
                    "capture_channel",
                    "panel",
                    "view",
                    "aoi_label",
                    "method",
                    "source",
                    "destination",
                ],
            )
            writer.writeheader()
            writer.writerows(manifest_rows)
        (staging / "ingestion_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        final_root.parent.mkdir(parents=True, exist_ok=True)
        staging.replace(final_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    components = discover_normalized_components(
        final_root, {item.component for item in routed}
    )
    return IngestionResult(final_root, components, summary)


def resolved_ingestion_settings(production: ProductionConfig) -> dict[str, Any]:
    settings = dict(production.ingestion)
    settings["cad_files"] = [
        str(
            path
            if path.is_absolute()
            else (production.config_path.parent / path).resolve()
        )
        for value in settings.get("cad_files") or []
        for path in [Path(str(value))]
    ]
    return settings


def prepare_inference_batch(
    production: ProductionConfig,
    input_root: Path,
    product: str,
    date: str,
    registered_components: set[str],
    selected: list[str] | None = None,
    *,
    dry_run: bool = False,
) -> IngestionResult:
    root = input_root.resolve()
    settings = resolved_ingestion_settings(production)
    mode = str(settings.get("mode", "auto")).strip().lower()
    capture_channels = production.channels_for(product)
    normalized = discover_normalized_components(
        root,
        registered_components,
        _expanded_selected(selected, capture_channels),
    )
    priority = settings.get("metadata_priority", ["xml", "folder", "filename"])
    if normalized and (
        mode == "already_normalized"
        or (mode == "auto" and "folder" in priority)
    ):
        return IngestionResult(
            root,
            normalized,
            {
                "schema_version": 1,
                "detected_layout": "already_normalized",
                "routing_method": "folder",
                "product": product,
                "production_date": date,
                "source_root": str(root),
                "normalized_root": str(root),
                "components": len(normalized),
                "images_routed": sum(
                    len(image_files(path)) for path in normalized.values()
                ),
                "unresolved_images": 0,
                "reused": True,
                "capture_channels": list(capture_channels),
            },
        )
    if mode == "already_normalized":
        raise RuntimeError(
            "ingestion.mode=already_normalized but no registered component folders were found"
        )

    routed, unresolved, details = route_raw_batch(
        root, settings, registered_components, selected, capture_channels
    )
    if not routed:
        raise RuntimeError(
            "ingestion could not route any image to a registered component"
        )
    if (
        unresolved
        and str(settings.get("unresolved_action", "quarantine")).lower()
        == "error"
    ):
        reasons = Counter(item.reason for item in unresolved)
        raise RuntimeError(
            f"ingestion has {len(unresolved)} unresolved images: {dict(reasons)}"
        )
    fingerprint = batch_fingerprint(root)
    if dry_run:
        grouped = sorted({item.component for item in routed})
        placeholders = {component: root / component for component in grouped}
        summary = {
            "schema_version": 1,
            "dry_run": True,
            "detected_layout": "raw_panel",
            "product": product,
            "production_date": date,
            "source_root": str(root),
            "components": len(grouped),
            "images_routed": len(routed),
            "unresolved_images": len(unresolved),
            "unresolved_reasons": dict(
                Counter(item.reason for item in unresolved)
            ),
            **details,
        }
        return IngestionResult(root, placeholders, summary)
    return materialize_inference_batch(
        production,
        root,
        product,
        date,
        routed,
        unresolved,
        fingerprint,
        details,
    )


def discover_training_folders(root: Path, product: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for ok_dir in sorted(
        candidate
        for candidate in root.rglob("*")
        if candidate.is_dir() and candidate.name.casefold() == "ok"
    ):
        relative = ok_dir.relative_to(root).parts
        if len(relative) == 2:
            component_dir = ok_dir.parent
        elif (
            len(relative) == 3 and relative[0].casefold() == product.casefold()
        ):
            component_dir = ok_dir.parent
        else:
            continue
        if not contains_images(ok_dir):
            continue
        component = component_dir.name
        if component in found and found[component] != component_dir.resolve():
            raise ValueError(
                f"multiple training folders found for component {component!r}"
            )
        found[component] = component_dir.resolve()
    return dict(sorted(found.items(), key=lambda item: item[0].casefold()))


def prepare_training_batch(
    production: ProductionConfig,
    input_root: Path,
    product: str,
    date: str,
    selected: list[str] | None = None,
    *,
    dry_run: bool = False,
    output_root: Path | None = None,
    cad_files: list[Path] | None = None,
    trusted_ok_batch: bool = False,
) -> IngestionResult:
    """Import only AOI/metadata-confirmed OK images into train/product/component/OK."""

    root = input_root.resolve()
    target_train_root = (
        output_root.resolve()
        if output_root is not None
        else production.train_root
    )
    existing = discover_training_folders(root, product)
    capture_channels = production.channels_for(product)
    if capture_channels != ("mixed",) and existing:
        channel_suffixes = tuple(f"__{channel}" for channel in capture_channels)
        existing = {
            component: folder
            for component, folder in existing.items()
            if component.casefold().endswith(channel_suffixes)
        }
    had_normalized_training = bool(existing)
    if selected:
        selected_lookup = {
            item.casefold()
            for item in _expanded_selected(selected, capture_channels) or []
        }
        existing = {
            component: path
            for component, path in existing.items()
            if component.casefold() in selected_lookup
        }
    if had_normalized_training and not existing:
        raise ValueError("selected components have no matching training folder")
    if existing:
        return IngestionResult(
            root,
            existing,
            {
                "schema_version": 1,
                "purpose": "train",
                "detected_layout": "already_normalized_training",
                "source_root": str(root),
                "components": len(existing),
                "images_routed": sum(
                    len(image_files(path / "OK")) for path in existing.values()
                ),
                "reused": True,
                "capture_channels": list(capture_channels),
            },
        )

    settings = resolved_ingestion_settings(production)
    if cad_files is not None:
        settings["cad_files"] = [str(path.resolve()) for path in cad_files]
    import_settings = production.training_import
    if bool(import_settings.get("require_cad", False)):
        settings["cad_validation"] = "required"
    routed, unresolved, details = route_raw_batch(
        root, settings, set(), selected, capture_channels
    )
    if (
        unresolved
        and str(settings.get("unresolved_action", "quarantine")).lower()
        == "error"
    ):
        reasons = Counter(item.reason for item in unresolved)
        raise RuntimeError(
            f"training ingestion has unresolved images: {dict(reasons)}"
        )
    assumed_ok = 0
    if trusted_ok_batch or bool(
        import_settings.get("xml_unlisted_images_are_ok", False)
    ):
        xml_paths = sorted(root.rglob("*.xml"))
        xml_panels = {_panel_from_path(path, root) for path in xml_paths}
        bad_xml_panels = {
            _panel_from_path(item.source, root)
            for item in unresolved
            if item.reason.startswith("xml_parse_error")
        }
        valid_xml_panels = xml_panels - bad_xml_panels
        unknown_panels = {
            item.panel for item in routed if item.aoi_label == "UNKNOWN"
        }
        missing_xml_panels = sorted(unknown_panels - valid_xml_panels)
        if (
            not trusted_ok_batch
            and missing_xml_panels
            and bool(import_settings.get("require_xml_for_every_panel", False))
        ):
            preview = ", ".join(missing_xml_panels[:5])
            raise RuntimeError(
                f"training import has {len(missing_xml_panels)} image panels without a "
                f"valid XML: {preview}"
            )
        normalized_routed: list[RoutedImage] = []
        for item in routed:
            assume_item_ok = item.aoi_label == "UNKNOWN" and (
                trusted_ok_batch or item.panel in valid_xml_panels
            )
            if assume_item_ok:
                normalized_routed.append(
                    replace(
                        item,
                        aoi_label="AOI_OK",
                        method=(
                            f"{item.method}+trusted_ok_batch"
                            if trusted_ok_batch
                            else f"{item.method}+xml_defect_complement"
                        ),
                    )
                )
                assumed_ok += 1
            else:
                normalized_routed.append(item)
        routed = normalized_routed
    training = [item for item in routed if item.aoi_label == "AOI_OK"]
    excluded_labels = Counter(
        item.aoi_label for item in routed if item.aoi_label != "AOI_OK"
    )
    if not training:
        raise RuntimeError(
            "training ingestion found no reliably labelled OK images"
        )
    fingerprint = batch_fingerprint(root)
    marker_root = (
        production.normalized_input_root
        / "_training_imports_v2"
        / hashlib.sha256(
            str(target_train_root).casefold().encode("utf-8")
        ).hexdigest()[:8]
        / safe_part(product)
        / date
    )
    marker = marker_root / f"{fingerprint[:12]}.json"
    manifest_path = (
        target_train_root
        / "_manifests"
        / "initial"
        / safe_part(product)
        / date
        / f"{fingerprint[:12]}.csv"
    )
    if marker.is_file():
        summary = json.loads(marker.read_text(encoding="utf-8"))
        summary["reused"] = True
        components = {
            component: target_train_root
            / safe_part(product)
            / safe_part(component)
            for component in sorted({item.component for item in training})
        }
        return IngestionResult(target_train_root, components, summary)

    summary = {
        "schema_version": 2,
        "purpose": "train",
        "training_layout": TRAINING_LAYOUT,
        "source_type": "initial",
        "dry_run": dry_run,
        "detected_layout": "raw_panel",
        "product": product,
        "production_date": date,
        "source_root": str(root),
        "train_root": str(target_train_root),
        "batch_fingerprint": fingerprint,
        "manifest_path": str(manifest_path),
        "components": len({item.component for item in training}),
        "images_routed": len(training),
        "xml_defect_complement_assumed_ok": assumed_ok,
        "trusted_ok_batch": trusted_ok_batch,
        "excluded_known_non_ok": dict(excluded_labels),
        "unresolved_images": len(unresolved),
        "unresolved_reasons": dict(Counter(item.reason for item in unresolved)),
        **details,
    }
    components = {
        component: target_train_root / safe_part(product) / safe_part(component)
        for component in sorted({item.component for item in training})
    }
    if dry_run:
        return IngestionResult(target_train_root, components, summary)

    action = str(settings.get("file_action", "copy")).strip().lower()
    copied = 0
    already_present = 0
    manifest_rows: list[dict[str, str]] = []
    for item in training:
        base = (
            target_train_root
            / safe_part(product)
            / safe_part(item.component)
            / "OK"
            / "initial"
            / date
        )
        source_token = hashlib.sha256(
            str(item.source).encode("utf-8")
        ).hexdigest()[:12]
        destination = base / f"{source_token}__{item.source.name}"
        if destination.is_file():
            status = "already_present"
            already_present += 1
        else:
            _copy_or_link(item.source, destination, action)
            status = "created"
            copied += 1
        manifest_rows.append(
            {
                "source_type": "initial",
                "product": product,
                "component": item.component,
                "physical_component": item.physical_component or item.component,
                "capture_channel": item.capture_channel,
                "production_date": date,
                "panel": item.panel,
                "view": item.view,
                "aoi_label": item.aoi_label,
                "method": item.method,
                "source_path": str(item.source),
                "destination_path": str(
                    destination.relative_to(target_train_root)
                ),
                "source_path_sha256": source_token,
                "materialization_status": status,
            }
        )
    quarantine_copied = 0
    if (
        unresolved
        and str(settings.get("unresolved_action", "quarantine")).lower()
        == "quarantine"
    ):
        quarantine_root = (
            production.ingestion_quarantine_root
            / safe_part(product)
            / date
            / fingerprint[:12]
            / "training"
        )
        for item in unresolved:
            if not item.source.is_file():
                continue
            reason_root = quarantine_root / safe_part(
                item.reason.split(":", 1)[0]
            )
            destination = _unique_destination(reason_root, item.source)
            _copy_or_link(item.source, destination, action)
            quarantine_copied += 1
    summary["copied_images"] = copied
    summary["already_present_images"] = already_present
    summary["quarantine_copied"] = quarantine_copied
    summary["created_at"] = datetime.now().astimezone().isoformat()
    _atomic_write_csv(manifest_path, manifest_rows, TRAINING_MANIFEST_FIELDS)
    marker_root.mkdir(parents=True, exist_ok=True)
    temporary = marker.with_name(f".{marker.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, marker)
    return IngestionResult(target_train_root, components, summary)


def registered_components(
    production: ProductionConfig, product: str
) -> set[str]:
    if not production.registry_path.is_file():
        return set()
    result: set[str] = set()
    for unit in (
        load_registry(production.registry_path).get("models", {}).values()
    ):
        identity = unit.get("identity") or {}
        if str(identity.get("product") or "").casefold() == product.casefold():
            component = str(identity.get("component") or "").strip()
            if component:
                result.add(component)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--product", default="")
    parser.add_argument("--production-date", default="")
    parser.add_argument("--component", action="append")
    parser.add_argument(
        "--purpose", choices=("inference", "train"), default="inference"
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    production = load_production_config(args.config)
    product = args.product.strip() or production.product
    date = (
        args.production_date.strip()
        or datetime.now().astimezone().date().isoformat()
    )
    if args.purpose == "train":
        result = prepare_training_batch(
            production,
            args.input,
            product,
            date,
            args.component,
            dry_run=args.dry_run,
        )
    else:
        result = prepare_inference_batch(
            production,
            args.input,
            product,
            date,
            registered_components(production, product),
            args.component,
            dry_run=args.dry_run,
        )
    print(json.dumps(result.summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
