"""Read registry snapshots under the caller's lock and record access failures.

Windows os.replace cannot replace an open destination, even with shared delete
access. The registry module coordinates all of its readers and writers. No
process is terminated and no file permissions are changed by diagnostics.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import threading


def read_registry_text(path: Path) -> str:
    """Caller holds registry_lock; read_text closes the file before returning."""
    return path.read_text(encoding="utf-8")


class _UniqueProcess(ctypes.Structure):
    _fields_ = [("pid", wintypes.DWORD), ("started", wintypes.FILETIME)]


class _ProcessInfo(ctypes.Structure):
    _fields_ = [
        ("process", _UniqueProcess),
        ("name", wintypes.WCHAR * 256),
        ("service", wintypes.WCHAR * 64),
        ("application_type", ctypes.c_int),
        ("status", wintypes.DWORD),
        ("session", wintypes.DWORD),
        ("restartable", wintypes.BOOL),
    ]


def processes_using_files(paths: list[Path]) -> dict:
    """Query Restart Manager. Empty results do not exclude a transient holder."""
    if os.name != "nt":
        return {"status": "not_windows", "processes": []}
    session = wintypes.DWORD()
    api = ctypes.WinDLL("rstrtmgr", use_last_error=True)
    api.RmStartSession.argtypes = [
        ctypes.POINTER(wintypes.DWORD),
        wintypes.DWORD,
        wintypes.LPWSTR,
    ]
    api.RmStartSession.restype = wintypes.DWORD
    api.RmRegisterResources.argtypes = [
        wintypes.DWORD,
        wintypes.UINT,
        ctypes.POINTER(wintypes.LPCWSTR),
        wintypes.UINT,
        ctypes.POINTER(_UniqueProcess),
        wintypes.UINT,
        ctypes.POINTER(wintypes.LPCWSTR),
    ]
    api.RmRegisterResources.restype = wintypes.DWORD
    api.RmGetList.argtypes = [
        wintypes.DWORD,
        ctypes.POINTER(wintypes.UINT),
        ctypes.POINTER(wintypes.UINT),
        ctypes.POINTER(_ProcessInfo),
        ctypes.POINTER(wintypes.DWORD),
    ]
    api.RmGetList.restype = wintypes.DWORD
    api.RmEndSession.argtypes = [wintypes.DWORD]
    api.RmEndSession.restype = wintypes.DWORD
    code = api.RmStartSession(
        ctypes.byref(session), 0, ctypes.create_unicode_buffer(33)
    )
    if code:
        return {
            "status": "query_failed",
            "stage": "start",
            "error_code": code,
            "processes": [],
        }
    try:
        filenames = [str(p.resolve()) for p in paths]
        names = (wintypes.LPCWSTR * len(filenames))(*filenames)
        code = api.RmRegisterResources(
            session, len(names), names, 0, None, 0, None
        )
        if code:
            return {
                "status": "query_failed",
                "stage": "register",
                "error_code": code,
                "processes": [],
            }
        needed, count, reason = (
            wintypes.UINT(),
            wintypes.UINT(),
            wintypes.DWORD(),
        )
        code = api.RmGetList(
            session,
            ctypes.byref(needed),
            ctypes.byref(count),
            None,
            ctypes.byref(reason),
        )
        for _ in range(3):
            if code != 234:
                break
            count.value = needed.value
            if not count.value or count.value > 4096:
                return {
                    "status": "query_failed",
                    "stage": "list_size",
                    "error_code": code,
                    "processes": [],
                }
            entries = (_ProcessInfo * count.value)()
            code = api.RmGetList(
                session,
                ctypes.byref(needed),
                ctypes.byref(count),
                entries,
                ctypes.byref(reason),
            )
            if code == 0:
                return {
                    "status": "queried",
                    "processes": [
                        {
                            "pid": p.process.pid,
                            "name": p.name,
                            "service": p.service,
                            "start_filetime": (
                                p.process.started.dwHighDateTime << 32
                            )
                            | p.process.started.dwLowDateTime,
                        }
                        for p in entries[: count.value]
                    ],
                    "reboot_reasons": reason.value,
                }
        return {
            "status": "queried" if code == 0 else "query_failed",
            "stage": "list",
            "error_code": code,
            "processes": [],
            "reboot_reasons": reason.value,
        }
    finally:
        api.RmEndSession(session)


def _file_state(path: Path) -> dict:
    try:
        stat = path.stat()
        attributes = getattr(stat, "st_file_attributes", None)
        return {
            "exists": True,
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "attributes": attributes,
            "read_only": bool(attributes & 1)
            if attributes is not None
            else None,
        }
    except FileNotFoundError:
        return {"exists": False}
    except OSError as error:
        return {
            "stat_error": str(error),
            "winerror": getattr(error, "winerror", None),
        }


def record_registry_access_event(
    source: Path,
    destination: Path,
    *,
    event: str,
    attempt: int,
    error: OSError | None = None,
    preserve_pending: bool = False,
) -> None:
    """Best effort evidence; a diagnostics failure never replaces the real error."""
    try:
        directory = destination.parent / "registry_access_diagnostics"
        directory.mkdir(parents=True, exist_ok=True)
        evidence = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "thread": threading.get_ident(),
            "event": event,
            "attempt": attempt,
            "source": str(source),
            "destination": str(destination),
            "source_state": _file_state(source),
            "destination_state": _file_state(destination),
            "winerror": getattr(error, "winerror", None),
            "errno": getattr(error, "errno", None),
            "error": str(error) if error else None,
        }
        lock = destination.with_suffix(destination.suffix + ".lock")
        try:
            evidence["lock_metadata"] = json.loads(
                lock.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as lock_error:
            evidence["lock_metadata_error"] = repr(lock_error)
        if error is not None:
            try:
                evidence["resource_users"] = processes_using_files(
                    [source, destination]
                )
            except Exception as diagnostic_error:
                evidence["resource_users"] = {
                    "status": "query_failed",
                    "error": repr(diagnostic_error),
                }
        if preserve_pending and source.is_file():
            pending = directory / (
                "pending_" + source.name.lstrip(".") + ".json"
            )
            try:
                shutil.copy2(source, pending)
                evidence["pending_registry_copy"] = str(pending)
            except OSError as copy_error:
                evidence["pending_copy_error"] = repr(copy_error)
        # A separate file per write attempt avoids interleaving across processes.
        log = directory / f"{source.name.lstrip('.')}.{attempt}.{event}.json"
        log.write_text(
            json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        logging.exception(
            "Could not record registry access diagnostics for %s", destination
        )
