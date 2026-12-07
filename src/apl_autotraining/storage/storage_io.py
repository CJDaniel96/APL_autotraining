"""Read live atomic metadata without preventing Windows replace/rename."""

import json
import os
from pathlib import Path


def text(path, *, errors='strict'):
    path = Path(path)
    if os.name != 'nt':
        return path.read_text(encoding='utf-8-sig', errors=errors)
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    handle = kernel.CreateFileW(
        str(path.resolve()), 0x80000000, 7, None, 3, 0x80, None
    )
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    with os.fdopen(fd, 'r', encoding='utf-8-sig', errors=errors) as stream:
        return stream.read()


def read(path, default=None):
    try:
        return json.loads(text(path))
    except FileNotFoundError:
        return default
