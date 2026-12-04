"""Small boundary utilities; imports no model or inference engine."""

from pathlib import Path
from datetime import datetime
import hashlib
import importlib.util
import json
import re
import sys


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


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


def discovery_type():
    name = "_adapter_incremental_discovery_v14"
    if name not in sys.modules:
        path = (
            Path(__file__).resolve().parents[1]
            / "tools/ok_collector/source_discovery.py"
        )
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].Discovery
