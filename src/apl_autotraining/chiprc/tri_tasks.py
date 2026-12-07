"""Read the classifier's immutable CHIPRC task; never search other boards for images."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from apl_autotraining.chiprc import files


def within(path: Path, root: Path) -> Path:
    """Reject traversal, symlinks and junction escapes, including intermediate parents."""
    if not path.is_relative_to(root):
        raise ValueError(f"Task input escapes inbox: {path}")
    for part in (path, *path.parents):
        if part == root:
            break
        if part.is_symlink() or part.resolve() != part.absolute():
            raise ValueError(f"Task input uses a symlink/junction: {part}")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Resolved task input escapes inbox: {path}")
    return path


def validate_input(path: Path, root: Path, kind: str) -> None:
    within(path, root)
    parts = path.relative_to(root).parts
    if (
        len(parts) < 3
        or not re.fullmatch(r"[0-9a-f]{64}", parts[0])
        or parts[1] != ("MAP" if kind == "image" else "XML")
        or (kind != "image" and len(parts) != 3)
    ):
        raise ValueError(f"Unexpected TRI task input layout: {path}")


def input_xmls(root: Path) -> list[Path]:
    # Only job/XML/*.xml. Never recursively scan MAP or an archive tree.
    found = []
    for job in root.iterdir():
        if not re.fullmatch(r"[0-9a-f]{64}", job.name) or not job.is_dir():
            continue
        within(job, root)
        folder = job / "XML"
        if folder.is_dir():
            within(folder, root)
            found.extend(
                p
                for p in folder.iterdir()
                if p.suffix.lower() == ".xml" and p.is_file()
            )
    return sorted(found)


@dataclass
class Package:
    root: Path
    sidecar: Path
    owned: set[tuple[str, str]]
    images: dict[str, tuple[Path, str]]

    def paths(self, names: list[str]) -> dict[str, Path]:
        result = {}
        for name in names:
            if name not in self.images:
                raise ValueError(
                    f"Selected XML image is not assigned to CHIPRC: {name}"
                )
            path, expected = self.images[name]
            within(path, self.root)
            if files.digest(path) != expected:
                raise ValueError(
                    f"Image differs from the classifier snapshot: {path}"
                )
            result[name] = path
        return result


def load(
    source: Path, data: bytes, inbox: Path, allowed_types: frozenset[str]
) -> Package:
    validate_input(source, inbox, "xml")
    job = source.parent.parent
    sidecar = source.with_name(source.name + ".task.json")
    validate_input(sidecar, inbox, "task")
    task = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    if (
        task.get("schema") != 1
        or task.get("owner") != "chiprc"
        or task.get("phase") != "capture"
        or task.get("job_id") != job.name
        or task.get("source_name") != source.name
        or task.get("xml_sha256") != files.digest(source)
    ):
        raise ValueError(
            "TRI task owner/identity/XML hash does not match its delivery"
        )
    if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
        raise ValueError("DTD/entity declarations are not supported")
    xml = ET.fromstring(data)
    roster = {}
    for board in xml.findall("./{*}Board"):
        for node in board.findall("./{*}Component"):
            key = (str(int(board.get("imulti", "0"))), node.get("CompName", ""))
            if key in roster:
                raise ValueError("Duplicate XML component identity")
            roster[key] = node
    owned = set()
    images = {}
    seen = set()
    for comp in task["components"]:
        key = (str(int(comp["board"])), comp["component"])
        if key in seen or key not in roster:
            raise ValueError("Task component roster differs from XML")
        seen.add(key)
        node = roster[key]
        part_type = node.get("Type", "").strip()
        if part_type != comp["type"]:
            raise ValueError("Task Type differs from XML")
        expected_owner = "chiprc" if part_type in allowed_types else "nonchiprc"
        if comp["owner"] != expected_owner:
            raise ValueError(
                "Classifier Type routing differs from the CHIPRC BOM"
            )
        if comp["owner"] != "chiprc" or comp.get("excluded"):
            continue
        owned.add(key)
        image_nodes = node.findall("./{*}CompImage/{*}Image")
        for image in comp["images"]:
            matches = [
                n
                for n in image_nodes
                if image["picpath"]
                in [n.get(a) for a in ("PicPath", "PicPath1", "PicPath2")]
            ]
            if len(matches) != 1 or image["roi"] != {
                k: matches[0].get(k)
                for k in ("X1", "Y1", "X2", "Y2", "Angle", "Camera")
            }:
                raise ValueError("Task image/ROI differs from XML")
            parts = image["relative_path"].replace("\\", "/").split("/")
            if (
                not parts
                or parts[0] != "MAP"
                or any(p in ("", ".", "..") or ":" in p for p in parts)
            ):
                raise ValueError("Unsafe task image relative path")
            path = within(job.joinpath(*parts), job)
            name = files.image_basename(image["picpath"])
            if path.name != name:
                raise ValueError("Task image filename differs from XML")
            value = (path, image["sha256"])
            if name in images and images[name] != value:
                raise ValueError("Ambiguous same-name images inside one task")
            images[name] = value
    if seen != set(roster):
        raise ValueError(
            "Task does not preserve the complete XML component roster"
        )
    return Package(job, sidecar, owned, images)


def cleanup_empty_parents(manifest: list[dict], inbox: Path) -> None:
    # Only empty ancestors of this job's known files; no recursive deletion.
    folders = {
        p
        for item in manifest
        for p in Path(item["source"]).parents
        if p != inbox and p.is_relative_to(inbox)
    }
    for folder in sorted(folders, key=lambda p: len(p.parts), reverse=True):
        try:
            folder.rmdir()
        except (FileNotFoundError, OSError):
            pass
