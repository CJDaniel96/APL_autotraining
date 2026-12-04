"""APL XML ROI preprocessing: batch files and the same in-memory live crop API.

Only CompImage/Image coordinates are used. No label or defect Window selects ROI.
Requires Python >=3.10 and Pillow. Training/inference policies are not modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VERSION = "xml-roi-v1"


class RoiError(ValueError):
    """Caller should queue the image for review/retry instead of judging it."""


def _source_id(source_root: Path) -> str:
    return str(source_root.resolve()).replace("\\", "/").casefold()


def _image_key(value: str) -> str:
    text = value.replace("\\", "/")
    parts = text.split("/")
    markers = [i for i, part in enumerate(parts) if part.casefold() == "map"]
    if markers:
        text = "/".join(parts[markers[-1] + 1 :])
    text = text.strip("/")
    parts = text.split("/")
    if len(parts) != 5 or any(part in {"", ".", ".."} for part in parts):
        raise RoiError(
            "Image key must be date/station/product/panel/component_light.ext"
        )
    return text.casefold()


def _identity_from_key(key: str) -> tuple[str, str, str]:
    parts = key.split("/")
    stem = Path(parts[-1]).stem
    if "_" not in stem:
        raise RoiError("Image filename has no component/light separator")
    component, light = stem.rsplit("_", 1)
    return parts[2], component, light


def _roi(node: ET.Element) -> tuple[float, float, float, float]:
    try:
        box = tuple(float(node.attrib[key]) for key in ("X1", "Y1", "X2", "Y2"))
    except (KeyError, ValueError) as error:
        raise RoiError("Missing or nonnumeric CompImage/Image ROI") from error
    if not all(math.isfinite(value) for value in box):
        raise RoiError("Nonfinite ROI")
    if box[0] < 0 or box[1] < 0 or box[2] <= box[0] or box[3] <= box[1]:
        raise RoiError("Invalid ROI geometry")
    return box


@dataclass(frozen=True)
class CropOptions:
    margin_px: int = 0
    coordinate_mode: str = "exclusive"
    conflict_policy: str = "reject"
    merge_tolerance_px: float = 1.0

    def __post_init__(self):
        if self.margin_px < 0:
            raise ValueError("margin_px must be >=0")
        if self.coordinate_mode not in {"exclusive", "inclusive"}:
            raise ValueError("coordinate_mode must be exclusive or inclusive")
        if self.conflict_policy not in {"reject", "union"}:
            raise ValueError("conflict_policy must be reject or union")
        if (
            not math.isfinite(self.merge_tolerance_px)
            or self.merge_tolerance_px < 0
        ):
            raise ValueError("merge_tolerance_px must be finite and >=0")


@dataclass
class CropResult:
    image: Image.Image
    metadata: dict[str, Any]


class XmlRoiPreprocessor:
    """Persistent XML index + bounded shared dictionary cache.

    Live use: index_xml() when an XML arrives, then crop_image() for each frame.
    A frame can be PIL.Image, or crop_array() can accept a NumPy/OpenCV array.
    An absent/unusable ROI raises RoiError. The raw input is never modified.
    """

    def __init__(
        self,
        cache_path: str | Path,
        options: CropOptions | None = None,
        templates_path: str | Path | None = None,
        memory_cache_size: int = 4096,
    ):
        self.options = options or CropOptions()
        self.cache_path = Path(cache_path).resolve()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(
            self.cache_path, timeout=30, check_same_thread=False
        )
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS xml_files (
                source TEXT, xml_path TEXT, mtime_ns INTEGER, size INTEGER,
                PRIMARY KEY(source, xml_path));
            CREATE TABLE IF NOT EXISTS rois (
                source TEXT, image_key TEXT, xml_path TEXT, payload TEXT);
            CREATE INDEX IF NOT EXISTS roi_image ON rois(source,image_key);
            CREATE INDEX IF NOT EXISTS roi_xml ON rois(source,xml_path);
        """)
        self._db.commit()
        self._data_version = self._db.execute("PRAGMA data_version").fetchone()[
            0
        ]
        self._cache: OrderedDict[tuple[str, str], list[dict]] = OrderedDict()
        self._cache_size = max(1, int(memory_cache_size))
        self._templates = []
        if templates_path:
            payload = json.loads(
                Path(templates_path).read_text(encoding="utf-8-sig")
            )
            if payload.get("schema_version") != 1 or not isinstance(
                payload.get("templates"), list
            ):
                raise ValueError(
                    "Template file requires schema_version=1 and templates array"
                )
            self._templates = payload["templates"]

    def close(self):
        with self._lock:
            self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def index_xml(
        self,
        xml_path: str | Path,
        source_root: str | Path,
        *,
        commit: bool = True,
    ) -> bool:
        """Update one XML; returns False if size/mtime are unchanged.

        New content invalidates cached lookups, including previous missing keys.
        Geometry and metadata are indexed even if unusable, so fallback never
        silently hides a conflicting exact XML.
        """
        path = Path(xml_path).resolve()
        source_path = Path(source_root).resolve()
        if self.cache_path.is_relative_to(source_path):
            raise ValueError("Cache must be outside the original source_root")
        source = _source_id(source_path)
        stat = path.stat()
        with self._lock:
            old = self._db.execute(
                "SELECT mtime_ns,size FROM xml_files WHERE source=? AND xml_path=?",
                (source, str(path)),
            ).fetchone()
            if old == (stat.st_mtime_ns, stat.st_size):
                return False
            try:
                panel = ET.parse(path).getroot()
                after = path.stat()
                if (after.st_mtime_ns, after.st_size) != (
                    stat.st_mtime_ns,
                    stat.st_size,
                ):
                    raise RoiError(
                        "XML changed during parsing; retry after the producer finishes"
                    )
            except (OSError, ET.ParseError, RoiError):
                self._db.execute(
                    "DELETE FROM rois WHERE source=? AND xml_path=?",
                    (source, str(path)),
                )
                self._db.execute(
                    "DELETE FROM xml_files WHERE source=? AND xml_path=?",
                    (source, str(path)),
                )
                self._cache.clear()
                if commit:
                    self._db.commit()
                raise
            records = []
            for component in panel.iter("Component"):
                for node in component.findall("./CompImage/Image"):
                    raw = node.get("PicPath", "").strip()
                    if not raw:
                        continue
                    try:
                        key = _image_key(raw)
                    except RoiError:
                        continue
                    identity = {
                        "product": panel.get("cModel", "").strip(),
                        "type": component.get("Type", "").strip(),
                        "partno": component.get("PartNo", "").strip(),
                        "component": component.get("CompName", "").strip(),
                        "light": _identity_from_key(key)[2],
                        "camera": node.get("Camera", "").strip(),
                    }
                    payload = {
                        "identity": identity,
                        "xml": str(path),
                        "raw_picpath": raw,
                    }
                    try:
                        box = _roi(node)
                        angle = float(node.get("Angle", "0"))
                        if not math.isfinite(angle) or angle != 0:
                            raise RoiError(
                                "Nonzero/invalid Angle requires an explicit geometry adapter"
                            )
                        product, comp, light = _identity_from_key(key)
                        if (
                            product != identity["product"].casefold()
                            or comp != identity["component"].casefold()
                        ):
                            raise RoiError(
                                "XML identity conflicts with PicPath"
                            )
                        if not identity["type"]:
                            raise RoiError("XML Type is missing")
                        payload["roi"] = box
                    except (RoiError, ValueError) as error:
                        payload["error"] = str(error)
                    records.append(
                        (
                            source,
                            key,
                            str(path),
                            json.dumps(payload, ensure_ascii=False),
                        )
                    )
            self._db.execute(
                "DELETE FROM rois WHERE source=? AND xml_path=?",
                (source, str(path)),
            )
            self._db.executemany("INSERT INTO rois VALUES (?,?,?,?)", records)
            self._db.execute(
                "INSERT OR REPLACE INTO xml_files VALUES (?,?,?,?)",
                (source, str(path), stat.st_mtime_ns, stat.st_size),
            )
            self._cache.clear()
            if commit:
                self._db.commit()
            return True

    def build_index(self, source_root: str | Path) -> dict:
        """Incremental scan: parse only new/changed XML; remove deleted XML entries."""
        root = Path(source_root).resolve()
        if not (root / "MAP").is_dir():
            raise ValueError(
                "source_root must be a T1Post_XML directory containing MAP/"
            )
        source = _source_id(root)
        seen = set()
        parsed = unchanged = 0
        errors = []
        with self._lock:
            for directory, dirs, files in os.walk(root):
                dirs[:] = sorted(
                    name
                    for name in dirs
                    if name.casefold() not in {"map", "__pycache__", ".git"}
                )
                for name in sorted(files):
                    if Path(name).suffix.casefold() != ".xml":
                        continue
                    path = (Path(directory) / name).resolve()
                    seen.add(str(path))
                    try:
                        if self.index_xml(path, root, commit=False):
                            parsed += 1
                        else:
                            unchanged += 1
                    except (OSError, ET.ParseError, ValueError) as error:
                        # Do not retain stale geometry for a changed, malformed XML.
                        self._db.execute(
                            "DELETE FROM rois WHERE source=? AND xml_path=?",
                            (source, str(path)),
                        )
                        self._db.execute(
                            "DELETE FROM xml_files WHERE source=? AND xml_path=?",
                            (source, str(path)),
                        )
                        self._cache.clear()
                        errors.append({"xml": str(path), "error": str(error)})
                    if (parsed + unchanged + len(errors)) % 1000 == 0:
                        self._db.commit()
                    if (parsed + unchanged + len(errors)) % 10000 == 0:
                        print(
                            f"Index {root.name}: parsed={parsed} unchanged={unchanged}",
                            flush=True,
                        )
            old = self._db.execute(
                "SELECT xml_path FROM xml_files WHERE source=?", (source,)
            ).fetchall()
            removed = [row[0] for row in old if row[0] not in seen]
            for path in removed:
                self._db.execute(
                    "DELETE FROM rois WHERE source=? AND xml_path=?",
                    (source, path),
                )
                self._db.execute(
                    "DELETE FROM xml_files WHERE source=? AND xml_path=?",
                    (source, path),
                )
            if removed:
                self._cache.clear()
            self._db.commit()
        return {
            "source": str(root),
            "xml_parsed": parsed,
            "xml_unchanged": unchanged,
            "xml_removed": len(removed),
            "errors": errors,
        }

    def _lookup(self, source: str, key: str) -> list[dict]:
        cache_key = (source, key)
        with self._lock:
            data_version = self._db.execute("PRAGMA data_version").fetchone()[0]
            if data_version != self._data_version:
                self._cache.clear()
                self._data_version = data_version
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]
            values = [
                json.loads(row[0])
                for row in self._db.execute(
                    "SELECT payload FROM rois WHERE source=? AND image_key=? ORDER BY xml_path",
                    (source, key),
                )
            ]
            self._cache[cache_key] = values
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return values

    def resolve(
        self,
        image_path: str | Path,
        source_root: str | Path,
        image_size: tuple[int, int],
        *,
        expected: dict[str, str] | None = None,
        allow_template: bool = False,
    ) -> dict:
        key = _image_key(str(image_path))
        values = self._lookup(_source_id(Path(source_root)), key)
        if not values:
            if not allow_template:
                raise RoiError(
                    "No exact XML ROI; wait for XML or supply an approved template"
                )
            return self._resolve_template(key, image_size, expected)
        if any("error" in value for value in values):
            raise RoiError(
                "Unusable exact XML: "
                + "; ".join(
                    sorted({v["error"] for v in values if "error" in v})
                )
            )
        identities = {
            tuple(
                str(value["identity"].get(field, "")).casefold()
                for field in (
                    "product",
                    "type",
                    "partno",
                    "component",
                    "light",
                    "camera",
                )
            )
            for value in values
        }
        if len(identities) != 1:
            raise RoiError("Conflicting exact XML identities/camera")
        identity = values[0]["identity"]
        self._check_expected(
            identity,
            {
                k: v
                for k, v in (expected or {}).items()
                if k != "recipe_version"
            },
        )
        boxes = sorted({tuple(value["roi"]) for value in values})
        if len(boxes) > 1:
            delta = max(
                max(box[i] for box in boxes) - min(box[i] for box in boxes)
                for i in range(4)
            )
            if (
                self.options.conflict_policy != "union"
                or delta > self.options.merge_tolerance_px
            ):
                raise RoiError("Conflicting exact XML ROIs")
            box = (
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
            )
        else:
            box = boxes[0]
        return {
            "image_key": key,
            "identity": identity,
            "roi": box,
            "roi_source": "exact_xml",
            "xml_paths": sorted({value["xml"] for value in values}),
            "roi_variants": len(boxes),
        }

    @staticmethod
    def _check_expected(identity, expected):
        for field, value in (expected or {}).items():
            if field not in {
                "product",
                "type",
                "partno",
                "component",
                "light",
                "camera",
            }:
                raise RoiError(f"Unknown expected identity field: {field}")
            if str(identity.get(field, "")).casefold() != str(value).casefold():
                raise RoiError(f"Identity mismatch: {field}")

    def _resolve_template(self, key, image_size, expected):
        product, component, light = _identity_from_key(key)
        if (
            not expected
            or not expected.get("type")
            or not expected.get("recipe_version")
            or not expected.get("camera")
        ):
            raise RoiError(
                "Template fallback requires explicit type, camera and recipe_version"
            )
        candidates = []
        for template in self._templates:
            identity = template.get("identity", {})
            if (
                template.get("approved") is not True
                or tuple(template.get("image_size", [])) != image_size
            ):
                continue
            if str(template.get("recipe_version", "")) != str(
                expected["recipe_version"]
            ):
                continue
            if any(
                str(identity.get(field, "")).casefold() != value
                for field, value in (
                    ("product", product),
                    ("component", component),
                    ("light", light),
                )
            ):
                continue
            try:
                self._check_expected(
                    identity,
                    {
                        k: v
                        for k, v in expected.items()
                        if k != "recipe_version"
                    },
                )
                # Apply the same numeric checks to manually approved templates.
                box = _roi(
                    ET.Element(
                        "Image",
                        dict(
                            zip(
                                ("X1", "Y1", "X2", "Y2"),
                                map(str, template["roi"]),
                            )
                        ),
                    )
                )
            except (KeyError, RoiError):
                continue
            candidates.append(
                {
                    "image_key": key,
                    "identity": identity,
                    "roi": box,
                    "roi_source": "approved_template",
                    "xml_paths": [],
                    "template_id": template.get("id"),
                    "recipe_version": template["recipe_version"],
                }
            )
        if len(candidates) != 1:
            raise RoiError(
                "No unique approved template for identity/size/camera/recipe"
            )
        return candidates[0]

    def _pixel_box(self, roi, size):
        width, height = size
        x1, y1, x2, y2 = roi
        if self.options.coordinate_mode == "inclusive":
            x2 += 1
            y2 += 1
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            raise RoiError(f"ROI {roi} exceeds image size {size}")
        margin = self.options.margin_px
        box = (
            max(0, math.floor(x1) - margin),
            max(0, math.floor(y1) - margin),
            min(width, math.ceil(x2) + margin),
            min(height, math.ceil(y2) + margin),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            raise RoiError("Empty crop")
        return box

    def crop_image(
        self,
        image: Image.Image,
        image_path: str | Path,
        source_root: str | Path,
        *,
        expected: dict[str, str] | None = None,
        allow_template: bool = False,
    ) -> CropResult:
        """In-memory production API; does not resize, save files or modify image."""
        metadata = self.resolve(
            image_path,
            source_root,
            image.size,
            expected=expected,
            allow_template=allow_template,
        )
        box = self._pixel_box(metadata["roi"], image.size)
        metadata.update(
            pixel_box=box,
            original_size=image.size,
            crop_size=(box[2] - box[0], box[3] - box[1]),
            preprocessing_version=VERSION,
            options=asdict(self.options),
        )
        return CropResult(image.crop(box), metadata)

    def crop_file(
        self, image_path: str | Path, source_root: str | Path, **kwargs
    ) -> CropResult:
        with Image.open(image_path) as image:
            return self.crop_image(image, image_path, source_root, **kwargs)

    def crop_array(
        self, frame, image_path: str | Path, source_root: str | Path, **kwargs
    ):
        """OpenCV/NumPy API: returns (copied crop, metadata), preserves BGR/RGB order."""
        if getattr(frame, "ndim", 0) not in (2, 3):
            raise RoiError("Expected HxW or HxWxC image array")
        size = (int(frame.shape[1]), int(frame.shape[0]))
        metadata = self.resolve(image_path, source_root, size, **kwargs)
        box = self._pixel_box(metadata["roi"], size)
        x1, y1, x2, y2 = box
        metadata.update(
            pixel_box=box,
            original_size=size,
            crop_size=(x2 - x1, y2 - y1),
            preprocessing_version=VERSION,
            options=asdict(self.options),
        )
        return frame[y1:y2, x1:x2].copy(), metadata


def source_roots(path: Path) -> list[Path]:
    if (path / "MAP").is_dir():
        return [path.resolve()]
    result = []
    for directory, dirs, files in os.walk(path):
        if "MAP" in dirs and (Path(directory).name == "T1Post_XML"):
            result.append(Path(directory).resolve())
            dirs[:] = []
        else:
            dirs[:] = [
                d for d in dirs if d not in {"MAP", "__pycache__", ".git"}
            ]
    if not result:
        raise ValueError("No T1Post_XML/MAP source directories found")
    return sorted(result)


def _atomic_json(path: Path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def batch(args) -> int:
    source = args.source_root.resolve()
    roots = source_roots(source)
    output = args.output_root.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("output_root must be separate from source_root")
    output.mkdir(parents=True, exist_ok=True)
    options = CropOptions(
        args.margin_px,
        args.coordinate_mode,
        args.roi_conflict,
        args.merge_tolerance_px,
    )
    cache = args.cache or output / "xml_roi_index.sqlite3"
    counts = {"selected": 0, "cropped": 0, "resumed": 0, "pending": 0}
    targets_seen = set()
    indexes = []
    issues = output / "pending.csv"
    with (
        XmlRoiPreprocessor(cache, options) as processor,
        issues.open("w", newline="", encoding="utf-8-sig") as stream,
    ):
        writer = csv.DictWriter(stream, fieldnames=("image", "output", "error"))
        writer.writeheader()
        for root in roots:
            indexes.append(processor.build_index(root))
            prefix = root.relative_to(source) if root != source else Path(".")
            for directory, dirs, names in os.walk(root / "MAP"):
                dirs.sort()
                for name in sorted(names):
                    if args.limit and counts["selected"] >= args.limit:
                        break
                    path = Path(directory) / name
                    if path.suffix.casefold() not in IMAGE_EXTENSIONS:
                        continue
                    key = _image_key(str(path))
                    product, component, light = _identity_from_key(key)
                    if args.product and product not in {
                        p.casefold() for p in args.product
                    }:
                        continue
                    if args.light and light not in {
                        p.casefold() for p in args.light
                    }:
                        continue
                    counts["selected"] += 1
                    relative = path.relative_to(root / "MAP")
                    # PNG avoids a second JPEG compression, and preserves batch/panel identity.
                    target = (
                        output / prefix / "MAP" / relative.with_suffix(".png")
                    )
                    sidecar = target.with_suffix(target.suffix + ".roi.json")
                    try:
                        target_key = str(target).casefold()
                        if target_key in targets_seen:
                            raise RoiError(
                                "Two input files would produce the same output filename"
                            )
                        targets_seen.add(target_key)
                        source_stat = path.stat()
                        with Image.open(path) as image:
                            metadata = processor.resolve(path, root, image.size)
                            box = processor._pixel_box(
                                metadata["roi"], image.size
                            )
                            signature_payload = {
                                "source": str(path.resolve()),
                                "size": source_stat.st_size,
                                "mtime_ns": source_stat.st_mtime_ns,
                                "metadata": metadata,
                                "pixel_box": box,
                                "options": asdict(options),
                                "version": VERSION,
                            }
                            signature = hashlib.sha256(
                                json.dumps(
                                    signature_payload, sort_keys=True
                                ).encode()
                            ).hexdigest()
                            if (
                                target.exists()
                                and sidecar.exists()
                                and not args.overwrite
                            ):
                                saved = json.loads(
                                    sidecar.read_text(encoding="utf-8")
                                )
                                if (
                                    saved.get("signature") == signature
                                    and saved.get("output_sha256")
                                    == hashlib.sha256(
                                        target.read_bytes()
                                    ).hexdigest()
                                ):
                                    counts["resumed"] += 1
                                    continue
                                raise RoiError(
                                    "Existing output is stale/damaged; use --overwrite or another output_root"
                                )
                            if (
                                target.exists() or sidecar.exists()
                            ) and not args.overwrite:
                                raise RoiError(
                                    "Incomplete existing output; use --overwrite"
                                )
                            result = processor.crop_image(image, path, root)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            temporary = target.with_name(target.name + ".tmp")
                            result.image.save(temporary, format="PNG")
                            os.replace(temporary, target)
                            _atomic_json(
                                sidecar,
                                {
                                    "source_image": str(path),
                                    "source_stat": {
                                        "size": source_stat.st_size,
                                        "mtime_ns": source_stat.st_mtime_ns,
                                    },
                                    "output_image": str(target),
                                    "signature": signature,
                                    "output_sha256": hashlib.sha256(
                                        target.read_bytes()
                                    ).hexdigest(),
                                    **result.metadata,
                                },
                            )
                            counts["cropped"] += 1
                    except (OSError, ValueError) as error:
                        counts["pending"] += 1
                        writer.writerow(
                            {
                                "image": str(path),
                                "output": str(target),
                                "error": str(error),
                            }
                        )
                    if counts["selected"] % 1000 == 0:
                        print(json.dumps(counts), flush=True)
                    if args.limit and counts["selected"] >= args.limit:
                        break
                if args.limit and counts["selected"] >= args.limit:
                    break
            if args.limit and counts["selected"] >= args.limit:
                break
    report = {
        "mode": "batch",
        "preprocessing_version": VERSION,
        "source": str(source),
        "output": str(output),
        "options": asdict(options),
        "counts": counts,
        "indexes": indexes,
        "note": "Original images/XML and training/inference rules unchanged. Pending images are not silently copied uncropped.",
    }
    _atomic_json(output / "crop_summary.json", report)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return (
        1
        if counts["pending"] or any(index["errors"] for index in indexes)
        else 0
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="Build/update XML cache only")
    index.add_argument("--source-root", type=Path, required=True)
    index.add_argument("--cache", type=Path, required=True)
    crop = sub.add_parser(
        "batch", help="Batch crop to lossless PNG with resumable sidecars"
    )
    crop.add_argument("--source-root", type=Path, required=True)
    crop.add_argument("--output-root", type=Path, required=True)
    crop.add_argument("--cache", type=Path)
    crop.add_argument("--product", action="append")
    crop.add_argument("--light", action="append")
    crop.add_argument("--margin-px", type=int, default=0)
    crop.add_argument(
        "--coordinate-mode",
        choices=("exclusive", "inclusive"),
        default="exclusive",
    )
    crop.add_argument(
        "--roi-conflict", choices=("reject", "union"), default="reject"
    )
    crop.add_argument("--merge-tolerance-px", type=float, default=1.0)
    crop.add_argument(
        "--limit", type=int, help="Smoke-test only this many selected images"
    )
    crop.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.command == "batch":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be >=1")
        return batch(args)
    reports = []
    with XmlRoiPreprocessor(args.cache) as processor:
        for root in source_roots(args.source_root.resolve()):
            reports.append(processor.build_index(root))
    print(json.dumps(reports, ensure_ascii=True, indent=2))
    return 1 if any(report["errors"] for report in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
