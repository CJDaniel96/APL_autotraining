"""Own a complete subprocess tree, including Windows training grandchildren."""

import os
import subprocess
import threading
from contextlib import nullcontext


class ManagedProcess:

    def __init__(self, command, *, cwd, env, log, memory_limit_mb=0):
        self._guard = threading.RLock()
        self.memory_limit_mb = int(memory_limit_mb)
        self.handle = None
        self.api = None
        # log=None inherits the owning BAT's console for a supervised RS child.
        # Existing training/inference callers retain their original file logging.
        with (
            open(log, 'a', encoding='utf-8')
            if log is not None
            else nullcontext(None)
        ) as stream:
            flags = (
                0x4000
                if os.name == 'nt'
                and env.get('KS_WORKLOAD_ROLE') == 'background'
                else 0
            )
            self.process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
        if os.name == 'nt':
            try:
                self._attach_job()
            except BaseException:
                self.process.terminate()
                self.process.wait(timeout=10)
                raise

    def _attach_job(self):
        import ctypes as c
        from ctypes import wintypes as w

        class Basic(c.Structure):
            _fields_ = [
                ('process_time', c.c_longlong),
                ('job_time', c.c_longlong),
                ('flags', w.DWORD),
                ('minimum', c.c_size_t),
                ('maximum', c.c_size_t),
                ('active', w.DWORD),
                ('affinity', c.c_size_t),
                ('priority', w.DWORD),
                ('scheduling', w.DWORD),
            ]

        class IO(c.Structure):
            _fields_ = [
                (name, c.c_ulonglong)
                for name in [
                    'read_ops',
                    'write_ops',
                    'other_ops',
                    'read_bytes',
                    'write_bytes',
                    'other_bytes',
                ]
            ]

        class Extended(c.Structure):
            _fields_ = [
                ('basic', Basic),
                ('io', IO),
                ('process_memory', c.c_size_t),
                ('job_memory', c.c_size_t),
                ('peak_process', c.c_size_t),
                ('peak_job', c.c_size_t),
            ]

        self.api = c.WinDLL('kernel32', use_last_error=True)
        self.api.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
        self.api.CreateJobObjectW.restype = w.HANDLE
        self.api.SetInformationJobObject.argtypes = [
            w.HANDLE,
            c.c_int,
            w.LPVOID,
            w.DWORD,
        ]
        self.api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        self.api.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
        self.api.CloseHandle.argtypes = [w.HANDLE]
        self.handle = self.api.CreateJobObjectW(None, None)
        info = Extended()
        info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if self.memory_limit_mb:
            info.basic.flags |= (
                0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY, entire update tree.
            )
            info.job_memory = self.memory_limit_mb * 1024 * 1024
        if (
            not self.handle
            or not self.api.SetInformationJobObject(
                self.handle, 9, c.byref(info), c.sizeof(info)
            )
            or not self.api.AssignProcessToJobObject(
                self.handle, w.HANDLE(int(self.process._handle))
            )
        ):
            error = c.get_last_error()
            self.close()
            raise OSError(error, 'Cannot own background process tree')

    def poll(self):
        return self.process.poll()

    def stop(self):
        with self._guard:
            if self.poll() is None:
                if self.handle:
                    self.api.TerminateJobObject(self.handle, 130)
                else:
                    self.process.terminate()
                self.process.wait(timeout=15)
            self.close()

    def close(self):
        with self._guard:
            if self.handle:
                self.api.CloseHandle(self.handle)
                self.handle = None
