"""Shared GPU execution by default; optional cooperative leases for explicit use."""

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid


class UpdateWindowExpired(RuntimeError):
    pass


def _expired():
    deadline = float(os.environ.get('KS_UPDATE_DEADLINE', '0'))
    if deadline and time.time() >= deadline:
        raise UpdateWindowExpired(
            'Update window ended; active model remains unchanged'
        )


def _backlogged(root):
    path = root.parent / 'state/work_queue.sqlite3'
    if not path.exists():
        return False
    try:
        with sqlite3.connect(
            f'file:{path.as_posix()}?mode=ro', uri=True, timeout=0.1
        ) as db:
            row = db.execute(
                "SELECT min(queued_at) FROM batches WHERE status='QUEUED'"
            ).fetchone()
        budget = float(os.environ.get('KS_BACKGROUND_MAX_QUEUE_SECONDS', '1'))
        return bool(
            row and row[0] is not None and time.time() - row[0] > budget
        )
    except sqlite3.Error:
        return True  # An uncertain live queue never gives background work priority.


@contextmanager
def gpu_lease():
    policy = os.environ.get('KS_GPU_POLICY', 'concurrent')
    if policy not in {'concurrent', 'cooperative'}:
        raise ValueError('KS_GPU_POLICY must be concurrent or cooperative')
    background = os.environ.get('KS_WORKLOAD_ROLE') == 'background'
    if background:
        _expired()
    # Driver-scheduled sharing: no execution mutex, foreground waiter markers,
    # or queue-age admission. This does not change any model invocation.
    if policy == 'concurrent':
        yield
        return
    configured = os.environ.get('KS_GPU_SCHEDULER_DIR')
    if not configured:
        yield
        return
    root = Path(configured)
    requests = root / 'requests'
    requests.mkdir(parents=True, exist_ok=True)
    marker = (
        requests
        / f'fg_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex}'
    )
    if not background:
        marker.write_text(str(time.time()), encoding='utf-8')
    lock = (root / 'execution.lock').open('a+b')
    if lock.seek(0, 2) == 0:
        lock.write(b'0')
        lock.flush()
    locked = False
    try:
        while True:
            if background:
                _expired()
                # Stale foreground waiters must not block recovery forever.
                waiting = False
                for p in requests.glob('fg_*'):
                    try:
                        if time.time() - p.stat().st_mtime < 120:
                            waiting = True
                    except FileNotFoundError:
                        pass
                if waiting or _backlogged(root):
                    time.sleep(0.05)
                    continue
            lock.seek(0)
            try:
                if os.name == 'nt':
                    import msvcrt

                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                time.sleep(0.01)
        if background:
            _expired()
        yield
    finally:
        if locked:
            lock.seek(0)
            if os.name == 'nt':
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        if not background:
            marker.unlink(missing_ok=True)


def guarded_extract(function):
    """Apply the selected execution policy without changing the wrapped calculation."""
    from functools import wraps

    @wraps(function)
    def call(*args, **kwargs):
        with gpu_lease():
            try:
                return function(*args, **kwargs)
            finally:
                # Training cannot retain large temporary allocations needed by serving.
                if os.environ.get('KS_WORKLOAD_ROLE') == 'background':
                    import sys

                    torch = sys.modules.get('torch')
                    if torch is not None and torch.cuda.is_available():
                        torch.cuda.empty_cache()

    return call
