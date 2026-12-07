"""Index immutable update history; poll only active or explicitly changed jobs."""

import json
import weakref
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import read

_listeners = weakref.WeakValueDictionary()


def changed(path):
    path = Path(path)
    listener = _listeners.get(str(path.parent.resolve()))
    if listener is None and path.name == 'job.json':
        listener = _listeners.get(str(path.parent.parent.resolve()))
    if listener is not None:
        listener.dirty.add(str(path.resolve()))


def active(job):
    return (
        job.get('status') in {'PREPARING', 'RUNNING', 'READY', 'PUBLISHING'}
        or job.get('status') in {'FAILED', 'INTERRUPTED'}
        and bool(job.get('recoverable'))
    )


class UpdateJobIndex:

    def __init__(self, context, root=None, *, flat=False):
        self.context = context
        self.root = Path(
            root or context.runtime / 'background_updates'
        ).resolve()
        self.flat = flat
        self.root.mkdir(parents=True, exist_ok=True)
        self.dirty = set()
        self.root_stamp = None
        self.unfinished = set()
        with self.db:
            self.db.executescript("""
              CREATE TABLE IF NOT EXISTS update_job_index(
                path TEXT PRIMARY KEY,root TEXT NOT NULL,product TEXT,status TEXT,
                active INTEGER NOT NULL,fingerprint TEXT,window TEXT,needs_feedback INTEGER NOT NULL,
                signature TEXT NOT NULL,payload TEXT NOT NULL);
              CREATE INDEX IF NOT EXISTS update_jobs_active ON update_job_index(root,active,path);
              CREATE INDEX IF NOT EXISTS update_jobs_failures ON update_job_index(root,fingerprint,status);
              CREATE INDEX IF NOT EXISTS update_jobs_window ON update_job_index(root,window,product);
              CREATE INDEX IF NOT EXISTS update_jobs_feedback ON update_job_index(root,needs_feedback);
            """)
        # A restart bridges a process exit between JSON commit and notification.
        # Stat old receipts once; unchanged historical JSON is not decoded again.
        for path in self.root.glob('*.json' if flat else '*/job.json'):
            self.refresh(path)
        self.root_stamp = self._stamp(self.root)
        _listeners[str(self.root)] = self

    @staticmethod
    def _stamp(path):
        value = path.stat()
        return json.dumps([value.st_mtime_ns, value.st_size, value.st_ino])

    @property
    def db(self):
        return self.context.queue.connect()

    def refresh(self, path):
        path = Path(path).resolve()
        key = str(path)
        if not (
            (self.flat and path.suffix == '.json' and path.parent == self.root)
            or (
                not self.flat
                and path.name == 'job.json'
                and path.parent.parent == self.root
            )
        ):
            raise ValueError('Update job index path outside owner')
        try:
            signature = self._stamp(path)
        except FileNotFoundError:
            self.unfinished.discard(key)
            return
        prior = self.db.execute(
            'SELECT signature FROM update_job_index WHERE path=?', (key,)
        ).fetchone()
        if prior and prior[0] == signature and key not in self.unfinished:
            return
        retry = False
        try:
            job = read(path)
        except (ValueError, TypeError):
            if not self.flat:
                raise
            job = (
                {}
            )  # Keep malformed requests pending for the existing error handler.
        except OSError as exc:
            from apl_autotraining.nonchiprc.deployment.common import (
                file_access_busy,
            )

            if not self.flat or not file_access_busy(exc):
                raise
            job = {}
            retry = True  # Existing request IO retry remains the authority.
        if not isinstance(job, dict):
            job = {}
        feedback = int(
            not self.flat
            and job.get('status') in {'PUBLISHED', 'CANDIDATE_READY'}
            and job.get('kind') != 'bootstrap'
            and bool(job.get('frozen_rows_path'))
        )
        if self.flat:
            from apl_autotraining.nonchiprc.training.update_requests import (
                TERMINAL,
            )

            is_active = job.get('status') not in TERMINAL
        else:
            is_active = active(job)
        if (
            feedback
            and self.db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='feedback_publications'"
            ).fetchone()
        ):
            feedback = int(
                not self.db.execute(
                    'SELECT 1 FROM feedback_publications WHERE job_id=?',
                    (job.get('id'),),
                ).fetchone()
            )
        with self.db:
            self.db.execute(
                """INSERT INTO update_job_index VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(path) DO UPDATE SET product=excluded.product,status=excluded.status,
                active=excluded.active,fingerprint=excluded.fingerprint,window=excluded.window,
                needs_feedback=excluded.needs_feedback,signature=excluded.signature,payload=excluded.payload""",
                (
                    key,
                    str(self.root),
                    job.get('product'),
                    job.get('status'),
                    int(is_active),
                    job.get('feedback_fingerprint'),
                    job.get('window'),
                    feedback,
                    signature,
                    json.dumps(job, ensure_ascii=False),
                ),
            )
        if retry:
            self.unfinished.add(key)
        else:
            self.unfinished.discard(key)

    def sync(self):
        pending, self.dirty = self.dirty, set()
        pending.update(self.unfinished)
        pending.update(
            row[0]
            for row in self.db.execute(
                'SELECT path FROM update_job_index WHERE root=? AND active=1',
                (str(self.root),),
            )
        )
        stamp = self._stamp(self.root)
        if stamp != self.root_stamp:
            # New directory discovery checks names, never reopens settled jobs.
            for directory in self.root.iterdir():
                if (
                    self.flat
                    and directory.is_file()
                    and directory.suffix == '.json'
                ):
                    if not self.db.execute(
                        'SELECT 1 FROM update_job_index WHERE path=?',
                        (str(directory),),
                    ).fetchone():
                        pending.add(str(directory))
                elif not self.flat and directory.is_dir():
                    name = str(directory / 'job.json')
                    if not self.db.execute(
                        'SELECT 1 FROM update_job_index WHERE path=?', (name,)
                    ).fetchone():
                        pending.add(name)
            self.root_stamp = stamp
        for path in sorted(pending):
            self.refresh(path)

    def jobs(
        self,
        *,
        active_only=False,
        status=None,
        fingerprint=None,
        pending_feedback=False,
        window=None,
    ):
        self.sync()
        where = ['root=?']
        values = [str(self.root)]
        if active_only:
            where.append('active=1')
        if status is not None:
            values.extend(status)
            where.append('status IN (' + ','.join('?' for _ in status) + ')')
        if fingerprint is not None:
            where.append('fingerprint=?')
            values.append(fingerprint)
        if window is not None:
            where.append('window=?')
            values.append(window)
        if pending_feedback:
            where.append('needs_feedback=1')
        return [
            (Path(path), json.loads(payload))
            for path, payload in self.db.execute(
                'SELECT path,payload FROM update_job_index WHERE '
                + ' AND '.join(where)
                + ' ORDER BY path',
                values,
            )
        ]

    def has_window(self, window, product):
        self.sync()
        return bool(
            self.db.execute(
                'SELECT 1 FROM update_job_index WHERE root=? AND window=? AND product=? LIMIT 1',
                (str(self.root), window, product),
            ).fetchone()
        )

    def feedback_checked(self, path):
        with self.db:
            self.db.execute(
                'UPDATE update_job_index SET needs_feedback=0 WHERE path=?',
                (str(Path(path).resolve()),),
            )

    def close(self):
        if _listeners.get(str(self.root)) is self:
            _listeners.pop(str(self.root), None)


def for_manager(context, manager):
    if not isinstance(getattr(manager, 'index', None), UpdateJobIndex):
        root = getattr(manager, 'root', None)
        if not isinstance(root, (str, Path)):
            root = None
        owner = getattr(context, '_owner', context)
        current = getattr(owner, '_update_job_index', None)
        if isinstance(current, UpdateJobIndex) and (
            root is None or current.root == Path(root).resolve()
        ):
            manager.index = current
        else:
            manager.index = UpdateJobIndex(owner, root)
            owner._update_job_index = manager.index
    return manager.index


def for_context(context):
    owner = getattr(context, '_owner', context)
    index = getattr(owner, '_update_job_index', None)
    if index is None:
        index = owner._update_job_index = UpdateJobIndex(owner)
    return index


def request_index(context, folder):
    owner = getattr(context, '_owner', context)
    if not hasattr(owner, '_request_indexes'):
        owner._request_indexes = {}
    key = str(Path(folder).resolve())
    if key not in owner._request_indexes:
        owner._request_indexes[key] = UpdateJobIndex(owner, folder, flat=True)
    return owner._request_indexes[key]
