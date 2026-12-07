"""Windows delivery hints with periodic reconciliation; events are never authority."""

import os
import queue
import struct
import threading
from pathlib import Path


class DirectoryWatch:

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.changes = queue.Queue(maxsize=4096)
        self.reconcile = threading.Event()
        self.handle = None
        self.stopped = threading.Event()
        self.thread = None
        if os.name == 'nt' and self.root.is_dir():
            import ctypes
            from ctypes import wintypes

            self.api = ctypes.WinDLL('kernel32', use_last_error=True)
            self.api.CreateFileW.argtypes = [
                wintypes.LPCWSTR,
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.LPVOID,
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.HANDLE,
            ]
            self.api.CreateFileW.restype = wintypes.HANDLE
            self.api.ReadDirectoryChangesW.argtypes = [
                wintypes.HANDLE,
                wintypes.LPVOID,
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
                wintypes.LPVOID,
                wintypes.LPVOID,
            ]
            self.api.CloseHandle.argtypes = [wintypes.HANDLE]
            self.api.CancelIoEx.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
            self.handle = self.api.CreateFileW(
                str(self.root), 1, 7, None, 3, 0x02000000, None
            )
            if self.handle in (None, ctypes.c_void_p(-1).value):
                self.handle = None
            else:
                self.thread = threading.Thread(target=self._read, daemon=True)
                self.thread.start()

    def _read(self):
        import ctypes
        from ctypes import wintypes

        buffer = ctypes.create_string_buffer(65536)
        count = wintypes.DWORD()
        while not self.stopped.is_set():
            success = self.api.ReadDirectoryChangesW(
                self.handle,
                buffer,
                len(buffer),
                True,
                0x1 | 0x2 | 0x8 | 0x10,
                ctypes.byref(count),
                None,
                None,
            )
            if not success:
                if not self.stopped.is_set():
                    self.reconcile.set()
                return
            if count.value == 0:
                # Native buffer overflow loses hints, not files. Reconcile and
                # keep watching instead of silently leaving a dead watcher.
                self.reconcile.set()
                continue
            raw, offset = buffer.raw[: count.value], 0
            while offset + 12 <= len(raw):
                following, action, length = struct.unpack_from(
                    '<III', raw, offset
                )
                name = raw[offset + 12 : offset + 12 + length].decode(
                    'utf-16-le'
                )
                self._offer(self.root / name)
                if not following:
                    break
                offset += following

    @property
    def active(self):
        return (
            self.handle is not None
            and self.thread is not None
            and self.thread.is_alive()
        )

    def _offer(self, path):
        try:
            self.changes.put_nowait(path)
        except queue.Full:
            self.reconcile.set()

    def drain(self):
        overflow = self.reconcile.is_set()
        self.reconcile.clear()
        result = set()
        # A continuing producer must not prevent the receiver from doing work.
        for _ in range(self.changes.qsize()):
            try:
                result.add(self.changes.get_nowait())
            except queue.Empty:
                break
        return [None] if overflow or None in result else list(result)

    def close(self):
        self.stopped.set()
        if self.handle is not None:
            self.api.CancelIoEx(self.handle, None)
            self.api.CloseHandle(self.handle)
            self.handle = None
        if self.thread:
            self.thread.join(timeout=1)
