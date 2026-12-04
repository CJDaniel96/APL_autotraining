"""Collect confirmed OK images before v10's existing initial-training entrypoint.

This tool owns only its output and sidecar state. It never imports the training
engine, changes AOI/RS sources, or uses AOI PASS as human ground truth.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time
import uuid
import xml.etree.ElementTree as ET


def boundary_settings(settings=None):
    settings = settings or {}
    return settings.get("adapter_config") or {
        "line_adapter": "ks",
        "rs_adapter": "bak",
    }


def boundaries(settings=None):
    deployment = str(Path(__file__).resolve().parents[2] / "deployment")
    if deployment not in sys.path:
        sys.path.insert(0, deployment)
    from line_adapter import load
    from rs_adapter import load as review

    value = boundary_settings(settings)
    return load(value), review(value)


VERSION = 1
PARSER_VERSION = 2
UUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
LIGHT = re.compile(r"_(side|top)\.(jpg|jpeg|png|bmp|tif|tiff)$", re.I)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def replace(source, destination):
    for attempt in range(10):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            if (
                getattr(exc, "winerror", None) not in {5, 32, 33}
                or attempt == 9
            ):
                raise
            time.sleep(min(0.2, 0.01 * 2**attempt))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(".j-" + uuid.uuid4().hex[:16] + ".tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def identity(value):
    value = str(value).strip()
    if (
        not value
        or value in {".", ".."}
        or value.endswith((".", " "))
        or any(c in value for c in '<>:"/\\|?*')
        or any(ord(c) < 32 for c in value)
        or re.fullmatch(
            r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", value
        )
    ):
        raise ValueError(f"Invalid Windows file identity: {value!r}")
    return value


def timestamp(value):
    value = value.strip()
    parsed = (
        datetime.strptime(value, "%Y%m%d%H%M%S")
        if re.fullmatch(r"\d{14}", value)
        else datetime.fromisoformat(value.replace("/", "-"))
    )
    if parsed.tzinfo or parsed.microsecond:
        raise ValueError("Capture time must be local time with whole seconds")
    return parsed.isoformat(sep=" ", timespec="seconds")


def decode(raw):
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "gb18030", "cp950"):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            pass
    raise ValueError("Unrecognized RS text encoding")


def parse_xml(raw):
    return boundaries()[0].parse_collection(raw)


def parse_rs(raw):
    return boundaries()[1].parse_collection(raw)


def file_stamp(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def read_stable(path):
    before = file_stamp(path)
    raw = path.read_bytes()
    if file_stamp(path) != before or len(raw) != before[0]:
        raise OSError(
            "File changed while being read; run collector again after transfer completes"
        )
    return raw, before


def load_settings(path):
    path = Path(path).resolve()
    value = load_json(path)

    def absolute(item):
        item = Path(item).expanduser()
        return (
            (path.parent / item).resolve()
            if not item.is_absolute()
            else item.resolve()
        )

    adapter_config = dict(value.get("adapter_config") or {})
    adapter_config.setdefault("line_adapter", value.get("line_adapter", "ks"))
    adapter_config.setdefault("rs_adapter", value.get("rs_adapter", "bak"))
    adapter_config.setdefault("aoi_source", value["aoi_source"])
    adapter_config.setdefault("xml_source", value.get("xml_source"))
    adapter_config.setdefault("rs_source", value["rs_source"])
    for key in ("aoi_source", "xml_source", "rs_source"):
        item = adapter_config.get(key)
        if item:
            adapter_config[key] = (
                [str(absolute(v)) for v in item]
                if isinstance(item, list)
                else str(absolute(item))
            )
    aoi = adapter_config.get("xml_source") or value["aoi_source"]
    aoi = aoi if isinstance(aoi, list) else [aoi]
    roots = list(dict.fromkeys(absolute(v) for v in aoi))
    rs_root, output = absolute(value["rs_source"]), absolute(
        value["output_root"]
    )
    views = value.get("view", "side")
    if views == "both":
        views = ["side", "top"]
    views = [views] if isinstance(views, str) else views
    boundaries({"adapter_config": adapter_config})
    from line_adapter import supported_views

    allowed = set(supported_views(adapter_config))
    if not isinstance(views, list) or not views or not set(views) <= allowed:
        raise ValueError(
            "Unsupported views for the selected AOI adapter: " + str(views)
        )
    grouping = value.get("grouping", "shared")
    if grouping not in {"shared", "per_board"}:
        raise ValueError('grouping must be "shared" or "per_board"')
    target = value.get("images_per_group", 7)
    if type(target) is not int or not 1 <= target <= 10000:
        raise ValueError("images_per_group must be a positive integer <= 10000")
    products = value.get("products", [])
    if not isinstance(products, list):
        raise ValueError("products must be a list; [] means all products")
    products = [identity(p) for p in products]
    station_map = value.get("station_map", {})
    if not isinstance(station_map, dict) or not all(
        isinstance(k, str) and isinstance(v, str)
        for k, v in station_map.items()
    ):
        raise ValueError(
            "station_map must map XML station names to RS station names"
        )
    state = output.parent / ("_" + output.name + "_collector")
    for source in roots + [rs_root]:
        if not source.is_dir():
            raise FileNotFoundError(
                "Source folder does not exist: " + str(source)
            )
        for owned in (output, state):
            if (
                owned == source
                or owned.is_relative_to(source)
                or source.is_relative_to(owned)
            ):
                raise ValueError(
                    "Sources and collector output/state must be separate: "
                    + str(source)
                )
    start, end = value.get("from_date"), value.get("to_date")
    if start:
        date.fromisoformat(start)
    if end:
        date.fromisoformat(end)
    if start and end and start > end:
        raise ValueError("from_date is after to_date")
    aoi_adapter, rs_adapter = boundaries({"adapter_config": adapter_config})
    rs_adapter.collection_options(adapter_config)
    canonical_rs = (
        "ks"
        if adapter_config["rs_adapter"] in {"bak", "legacy", "ks"}
        else adapter_config["rs_adapter"]
    )
    if canonical_rs == "ks":
        from rs_adapters.ks import options as review_options

        canonical_rs = "ks:" + review_options(adapter_config)[0]
    binding = dict(
        aoi=adapter_config["line_adapter"],
        rs=canonical_rs,
        aoi_schema=getattr(aoi_adapter, "collection_schema", 1),
        rs_schema=getattr(rs_adapter, "collection_schema", 1),
    )
    parser_signature = (
        PARSER_VERSION
        if binding == dict(aoi="ks", rs="ks:bak", aoi_schema=2, rs_schema=2)
        and not adapter_config.get("xml_source")
        else "v14:"
        + digest(
            [
                binding,
                adapter_config.get("xml_source"),
                adapter_config["aoi_source"],
            ]
        )
    )
    return dict(
        config=path,
        aoi_roots=roots,
        rs_root=rs_root,
        output=output,
        state=state,
        adapter_config=adapter_config,
        adapter_binding=binding,
        parser_signature=parser_signature,
        views=sorted(set(views)),
        grouping=grouping,
        target=target,
        products=products,
        start=start,
        end=end,
        station_map=station_map,
        source_scan=value.get("source_scan", {}),
    )


@contextmanager
def run_lock(state):
    state.mkdir(parents=True, exist_ok=True)
    path = state / "collector.lock"
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Another collector is using this output folder"
            ) from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


class InputCache:

    def __init__(self, state, settings=None):
        self.settings = settings or {}
        self.aoi, self.rs = boundaries(self.settings)
        self.parser_version = self.settings.get(
            "parser_signature", PARSER_VERSION
        )
        self.db = sqlite3.connect(state / "input_index.sqlite3")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS inputs(
            path TEXT PRIMARY KEY, kind TEXT, stamp TEXT, parser INTEGER, payload TEXT)"""
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS adapter_binding(key TEXT PRIMARY KEY,value TEXT)"
        )
        if self.settings.get("adapter_binding"):
            value = json.dumps(self.settings["adapter_binding"], sort_keys=True)
            old = self.db.execute(
                "SELECT value FROM adapter_binding WHERE key='collector'"
            ).fetchone()
            if old and old[0] != value:
                self.db.close()
                raise ValueError(
                    "Collector output belongs to different adapters; choose another output_root"
                )
            self.db.execute(
                "INSERT OR IGNORE INTO adapter_binding VALUES('collector',?)",
                (value,),
            )
        self.hits = 0

    def read(self, path, kind):
        path = path.resolve()
        stamp = json.dumps(file_stamp(path))
        cached = self.db.execute(
            "SELECT stamp,parser,payload FROM inputs WHERE path=? AND kind=?",
            (str(path), kind),
        ).fetchone()
        if cached and cached[:2] == (stamp, self.parser_version):
            self.hits += 1
            return json.loads(cached[2])
        raw, info = read_stable(path)
        adapter = self.aoi if kind == "xml" else self.rs
        parsed = adapter.parse_collection(
            raw, path, boundary_settings(self.settings)
        )
        parsed.update(path=str(path), sha256=sha(raw), stamp=info)
        self.db.execute(
            "INSERT OR REPLACE INTO inputs VALUES(?,?,?,?,?)",
            (
                str(path),
                kind,
                json.dumps(info),
                self.parser_version,
                json.dumps(parsed, ensure_ascii=False),
            ),
        )
        return parsed


def discovery_type():
    import importlib.util

    name = "_ks_incremental_discovery_v12"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("source_discovery.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].Discovery


def input_files(roots, suffix):
    seen = set()
    for root in roots:
        for folder, directories, files in os.walk(root, followlinks=False):
            directories.sort()
            directories[:] = [
                d for d in directories if not (Path(folder) / d).is_symlink()
            ]
            for name in sorted(files):
                if not name.lower().endswith(suffix):
                    continue
                path = (Path(folder) / name).resolve()
                if path not in seen:
                    seen.add(path)
                    yield path


def selected_record(record, settings):
    return (
        (not settings["products"] or record["product"] in settings["products"])
        and (not settings["start"] or record["time"][:10] >= settings["start"])
        and (not settings["end"] or record["time"][:10] <= settings["end"])
    )


def model_key(row, settings):
    name = row["base"]
    if settings["grouping"] == "per_board":
        name += "@" + row["board"]
    return name + "__" + row["light"]


def corroborates(xml, rs, settings):
    return boundaries(settings)[1].corroborates(xml, rs, settings)


def pairing_module():
    import importlib.util

    name = "_ks_shared_rs_pairing_v13_partial_v2"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[2] / "deployment/rs_pairing.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def fused_record(xml, records, settings):
    return boundaries(settings)[1].fused_record(xml, records, settings)


def join_records(xmls, records, settings, issues):
    return boundaries(settings)[1].collect_candidates(
        xmls, records, settings, issues
    )


def assert_evidence_current(row, validated):
    for name in ("xml", "rs"):
        path = Path(row[name])
        stamp = file_stamp(path)
        if validated.get((str(path), row[name + "_sha256"])) == stamp:
            continue
        raw, stamp = read_stable(path)
        if sha(raw) != row[name + "_sha256"]:
            raise ValueError(
                "XML/RS evidence changed; collect again: " + str(path)
            )
        validated[str(path), row[name + "_sha256"]] = stamp
    # A unique assignment can depend on an anchor in another RS fragment.
    # Verify every contributing source, not just the row's own TXT.
    for source in row.get("rs_pairing", {}).get("sources", []):
        path = Path(source["path"])
        stamp = file_stamp(path)
        if validated.get((str(path), source["sha256"])) == stamp:
            continue
        raw, stamp = read_stable(path)
        if sha(raw) != source["sha256"]:
            raise ValueError(
                "RS mapping evidence changed; collect again: " + str(path)
            )
        validated[str(path), source["sha256"]] = stamp


def read_image(row, validated, *, decode_image=True):
    assert_evidence_current(row, validated)
    raw, _stamp = read_stable(Path(row["source"]))
    if not raw:
        raise ValueError("Empty image")
    if decode_image:
        from PIL import Image

        with Image.open(BytesIO(raw)) as picture:
            picture.verify()
        with Image.open(BytesIO(raw)) as picture:
            picture.load()
    return raw, sha(raw)


def receipt_path(settings, product, group):
    return (
        settings["state"] / "groups" / (digest([product, group])[:24] + ".json")
    )


def verify_group(folder, receipt):
    expected = {row["filename"] for row in receipt["samples"]}
    if not folder.is_dir() or {p.name for p in folder.iterdir()} != expected:
        raise ValueError(
            "Published group is missing files or was externally changed: "
            + str(folder)
        )
    for sample in receipt["samples"]:
        if sha((folder / sample["filename"]).read_bytes()) != sample["sha256"]:
            raise ValueError(
                "Published OK image changed: "
                + str(folder / sample["filename"])
            )


def clean_stage(folder, settings):
    # Only remove this collector's temporary directory, never an input/output tree.
    folder = folder.resolve()
    root = (settings["state"] / "staging").resolve()
    if folder == root or not folder.is_relative_to(root):
        raise ValueError(
            "Temporary cleanup target escapes collector staging folder"
        )
    if folder.exists():
        shutil.rmtree(folder)


def publish_group(settings, product, group, samples, payloads):
    target = settings["output"] / product / group
    receipt_file = receipt_path(settings, product, group)
    if target.exists():
        raise FileExistsError(
            "Will not overwrite an existing group: " + str(target)
        )
    stage = settings["state"] / "staging" / uuid.uuid4().hex[:16]
    stage.mkdir(parents=True)
    receipt = dict(
        version=VERSION,
        status="PUBLISHING",
        product=product,
        group=group,
        grouping=settings["grouping"],
        target=settings["target"],
        samples=samples,
        directory=str(target),
        stage=str(stage),
    )
    try:
        for sample, raw in zip(samples, payloads):
            file = stage / sample["filename"]
            with file.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            if sha(file.read_bytes()) != sample["sha256"]:
                raise OSError("Copied-image checksum mismatch")
        verify_group(stage, receipt)
        # Both directories are siblings on the output volume. A group only becomes
        # visible to 01 after all N original images have been written and verified.
        atomic_json(receipt_file, receipt)
        target.parent.mkdir(parents=True, exist_ok=True)
        replace(stage, target)
        receipt.update(
            status="READY",
            published_at=datetime.now().isoformat(timespec="seconds"),
        )
        atomic_json(receipt_file, receipt)
    finally:
        if stage.exists():
            clean_stage(stage, settings)
    return receipt


def collect(settings, *, dry_run=False, max_groups=0):
    started = time.perf_counter()
    issues, groups, counters = [], [], Counter()
    profile = dict(
        version=VERSION,
        grouping=settings["grouping"],
        views=settings["views"],
        images_per_group=settings["target"],
    )
    owner = settings["state"] / "profile.json"
    if owner.exists():
        if load_json(owner) != profile:
            raise ValueError(
                "This output already uses different grouping/view/count settings. "
                "Choose a new output_root to change them; existing OK groups stay frozen."
            )
    else:
        if settings["output"].exists() and any(settings["output"].iterdir()):
            raise ValueError(
                "Output is not empty and has no collector ownership record; choose an empty output_root"
            )
        atomic_json(owner, profile)
    cache = InputCache(settings["state"], settings)
    records = {}
    try:
        for kind, roots, suffix in (
            (
                "xml",
                settings["aoi_roots"],
                boundaries(settings)[0].collection_suffix(
                    boundary_settings(settings)
                ),
            ),
            (
                "rs",
                [settings["rs_root"]],
                boundaries(settings)[1].collection_suffix(
                    boundary_settings(settings)
                ),
            ),
        ):
            # Keep cached earlier-day facts for incomplete groups and late RS joins.
            explicit_start = settings["start"]
            if kind == "rs" and not explicit_start and records.get("xml"):
                explicit_start = min(row["time"][:10] for row in records["xml"])
            if not explicit_start:
                dates = [
                    r.name
                    for r in settings["aoi_roots"]
                    if re.fullmatch(r"\d{8}", r.name)
                ]
                if dates:
                    explicit_start = (
                        datetime.strptime(min(dates), "%Y%m%d")
                        .date()
                        .isoformat()
                    )
            scan_options = dict(settings["source_scan"], reconcile_seconds=0)
            discovery = discovery_type()(
                settings["state"] / ("discover_" + kind),
                roots,
                suffix,
                scan_options,
                start=explicit_start,
                end=settings["end"],
            )
            try:
                for index, path in enumerate(discovery.scan(), 1):
                    try:
                        row = cache.read(path, kind)
                        discovery.finish(path)
                    except (
                        OSError,
                        ValueError,
                        KeyError,
                        ET.ParseError,
                    ) as exc:
                        cache.db.execute(
                            "DELETE FROM inputs WHERE path=?",
                            (str(path.resolve()),),
                        )
                        if isinstance(exc, OSError):
                            discovery.retry(path)
                        else:
                            discovery.finish(path, str(exc))
                        issues.append(
                            dict(
                                kind="INVALID_" + kind.upper(),
                                source=str(path),
                                error=str(exc),
                            )
                        )
                    if index % 500 == 0:
                        print(
                            f"[掃描] {kind.upper()} 新增／變動檔案已檢查 {index} 份",
                            flush=True,
                        )
                counters["discovery_" + kind + "_directories"] = (
                    discovery.visited_directories
                )
                counters["discovery_" + kind + "_checked_files"] = (
                    discovery.checked_files
                )
                for issue in discovery.issues():
                    issues.append(
                        dict(kind="QUARANTINED_" + kind.upper(), **issue)
                    )
            finally:
                discovery.close()
            items = []
            seen_xml = set()
            for name, payload in cache.db.execute(
                "SELECT path,payload FROM inputs WHERE kind=? ORDER BY path",
                (kind,),
            ):
                if not any(Path(name).is_relative_to(root) for root in roots):
                    continue
                row = json.loads(payload)
                cache.hits += 1
                if not selected_record(row, settings):
                    continue
                if kind == "xml" and row["sha256"] in seen_xml:
                    counters["duplicate_xml_copies"] += 1
                    continue
                seen_xml.add(row["sha256"])
                items.append(row)
            records[kind] = items
        cache.db.commit()
        counters["metadata_cache_hits"] = cache.hits
    finally:
        cache.db.close()
    candidates, joined_counts = join_records(
        records["xml"], records["rs"], settings, issues
    )
    counters.update(joined_counts)
    print(
        f"[配對] XML {counters['xmls']} 份，明確配對 {counters['matched_xml']} 份；"
        f"人工 OK {counters['ok_rows']} 筆、NG {counters['ng_rows']} 筆",
        flush=True,
    )
    keys = set(candidates)
    for path in sorted((settings["state"] / "groups").glob("*.json")):
        receipt = load_json(path)
        keys.add((receipt["product"], receipt["group"]))
    validated = {}
    for product, group in sorted(keys):
        if settings["products"] and product not in settings["products"]:
            continue
        rows = sorted(
            candidates.get((product, group), []),
            key=lambda r: (
                r["time"],
                r["carrier"],
                int(r["board"]),
                r["source"],
            ),
        )
        receipt_file = receipt_path(settings, product, group)
        existing = load_json(receipt_file) if receipt_file.exists() else None
        output_folder = settings["output"] / product / group
        negatives = set()
        for row in rows:
            if row["label"] != "NG":
                continue
            try:
                _raw, image_sha = read_image(row, validated, decode_image=False)
                negatives.add(image_sha)
            except (OSError, ValueError) as exc:
                issues.append(
                    dict(
                        kind="UNREADABLE_NG_IMAGE",
                        source=row["source"],
                        error=str(exc),
                    )
                )
        if existing and output_folder.exists():
            verify_group(output_folder, existing)
            if any(s["sha256"] in negatives for s in existing["samples"]):
                issues.append(
                    dict(
                        kind="PUBLISHED_LABEL_CONFLICT",
                        product=product,
                        group=group,
                        error="Previously exported OK content now has NG feedback; manual review required",
                    )
                )
                groups.append(
                    dict(
                        product=product,
                        group=group,
                        status="BLOCKED_LABEL_CONFLICT",
                    )
                )
                continue
            if existing["status"] != "READY" and not dry_run:
                for sample in existing["samples"]:
                    assert_evidence_current(sample, validated)
                existing["status"] = "READY"
                atomic_json(receipt_file, existing)
                counters["recovered_groups"] += 1
            counters["unchanged_groups"] += 1
            groups.append(
                dict(
                    product=product,
                    group=group,
                    status="READY_UNCHANGED",
                    images=len(existing["samples"]),
                    directory=str(output_folder),
                )
            )
            continue
        if existing and existing["status"] == "READY":
            raise ValueError(
                "A published OK group was removed; refusing to silently replace its samples: "
                + str(output_folder)
            )
        if existing and existing.get("stage"):
            clean_stage(Path(existing["stage"]), settings)
        samples, payloads, used, filenames = [], [], set(), set()
        for row in rows:
            if row["label"] != "OK":
                continue
            try:
                raw, image_sha = read_image(row, validated)
            except (OSError, ValueError) as exc:
                issues.append(
                    dict(
                        kind="UNREADABLE_OK_IMAGE",
                        source=row["source"],
                        error=str(exc),
                    )
                )
                continue
            if image_sha in negatives:
                counters["conflicting_content_skipped"] += 1
                issues.append(
                    dict(
                        kind="CONFLICTING_IMAGE_LABEL",
                        source=row["source"],
                        product=product,
                        group=group,
                        sha256=image_sha,
                    )
                )
                continue
            if image_sha in used:
                counters["duplicate_images_seen"] += 1
                continue
            used.add(image_sha)
            suffix = Path(row["source"]).suffix.lower()
            filename = boundaries(settings)[0].collection_filename(
                row, len(samples), image_sha
            )
            if filename.casefold() in filenames:
                raise ValueError(
                    "Image digest prefix collision; no group was overwritten"
                )
            filenames.add(filename.casefold())
            samples.append(
                dict(row, filename=filename, sha256=image_sha, bytes=len(raw))
            )
            payloads.append(raw)
            if len(samples) == settings["target"]:
                break
        group_status = "WAITING_IMAGES"
        if len(samples) == settings["target"]:
            if dry_run:
                group_status = "READY_TO_EXPORT"
            elif max_groups and counters["new_groups"] >= max_groups:
                group_status = "READY_RUN_LIMIT"
            else:
                for sample in samples:
                    assert_evidence_current(sample, validated)
                publish_group(settings, product, group, samples, payloads)
                counters["new_groups"] += 1
                counters["copied_images"] += len(samples)
                counters["copied_bytes"] += sum(s["bytes"] for s in samples)
                group_status = "READY_EXPORTED"
                print(
                    f"[已收滿] {product} / {group}：{len(samples)} 張",
                    flush=True,
                )
        groups.append(
            dict(
                product=product,
                group=group,
                status=group_status,
                verified_unique_images=len(samples),
                target=settings["target"],
                missing=max(0, settings["target"] - len(samples)),
                ok_candidate_images=sum(r["label"] == "OK" for r in rows),
            )
        )
    status_counts = dict(Counter(g["status"] for g in groups))
    blocked = status_counts.get("BLOCKED_LABEL_CONFLICT", 0)
    report = dict(
        tool="confirmed_ok_collector",
        version=VERSION,
        status="NEEDS_REVIEW" if blocked else "COMPLETED",
        dry_run=dry_run,
        generated_at=datetime.now().isoformat(timespec="seconds"),
        seconds=round(time.perf_counter() - started, 3),
        output_root=str(settings["output"]),
        state_root=str(settings["state"]),
        grouping=settings["grouping"],
        view=settings["views"],
        images_per_group=settings["target"],
        counters=dict(counters),
        group_status_counts=status_counts,
        issue_counts=dict(Counter(i["kind"] for i in issues)),
        groups=groups,
        issues=issues,
        source_files_modified=False,
        training_executed=False,
        note="Only exact product/time, corroborated BoardSN, mapped station and component type matches. "
        "Only RPASS + ErrCode2=00 is OK. Counts are per product/model group/light. "
        "Pending groups keep source references; original sources must remain available.",
    )
    atomic_json(settings["state"] / "reports" / "latest.json", report)
    available = sum(
        status_counts.get(status, 0)
        for status in ("READY_TO_EXPORT", "READY_RUN_LIMIT", "READY_EXPORTED")
    )
    if dry_run or max_groups:
        print(
            f"[可收滿] 本輪另有 {available} 組達到張數（包含本輪新輸出的群組）",
            flush=True,
        )
    print(
        f"[完成] 新輸出 {counters['new_groups']} 組、{counters['copied_images']} 張；"
        f"已收滿保留 {counters['unchanged_groups']} 組；"
        f"待補 {status_counts.get('WAITING_IMAGES', 0)} 組",
        flush=True,
    )
    if issues:
        print(
            "[略過] "
            + "；".join(
                f"{kind}={count}"
                for kind, count in report["issue_counts"].items()
            ),
            flush=True,
        )
    print(
        "[報告] " + str(settings["state"] / "reports" / "latest.json"),
        flush=True,
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("collector.json"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify candidates/report counts without exporting images",
    )
    parser.add_argument(
        "--max-groups",
        type=int,
        default=0,
        help="Limit newly exported groups this run; 0 means all",
    )
    args = parser.parse_args(argv)
    if args.max_groups < 0:
        parser.error("--max-groups must be >= 0")
    try:
        settings = load_settings(args.config)
        print(
            f"[設定] {settings['grouping']} / {','.join(settings['views'])} / 每組 {settings['target']} 張",
            flush=True,
        )
        print("[輸出] " + str(settings["output"]), flush=True)
        with run_lock(settings["state"]):
            report = collect(
                settings, dry_run=args.dry_run, max_groups=args.max_groups
            )
        return 2 if report["status"] == "NEEDS_REVIEW" else 0
    except KeyboardInterrupt:
        print("\n[中止] 已完成的 OK 群組保留；下次執行可接續。", flush=True)
        return 130
    except Exception as exc:
        print(
            f"[失敗] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
