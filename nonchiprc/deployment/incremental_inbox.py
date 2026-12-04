"""Durable, bounded directory discovery. Settled XML bytes are never polled.

Native events wake cold folders. Startup/overflow recovery checks directory
metadata in small pages, ahead of neither new events nor due deliveries.
"""

from line_adapter import document_source
from collections import OrderedDict
import json
import os
from pathlib import Path
import time

from light_policy import receiver_options, selected
from line_adapter import load as line_adapter
from common import file_access_busy


class IncrementalInbox:

    def __init__(self, context, *, clock=time.time):
        self.context, self.queue, self.clock = context, context.queue, clock
        self.adapter = line_adapter(context)
        self.root = document_source(context).resolve()
        self.options = receiver_options(context.settings)
        self.interval = float(
            context.settings.get('receiver_reconcile_seconds', 30)
        )
        self.iterators = OrderedDict()
        self.last_fallback = 0
        with self.queue.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS receive_directories(
                  path TEXT PRIMARY KEY, stamp TEXT, due REAL NOT NULL,
                  hot_until REAL NOT NULL, priority INTEGER NOT NULL DEFAULT 2);
                CREATE INDEX IF NOT EXISTS receive_directories_due ON receive_directories(due,priority,path);
                CREATE TABLE IF NOT EXISTS receive_events(
                  path TEXT PRIMARY KEY, priority INTEGER NOT NULL, observed REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS receive_events_order ON receive_events(priority,observed,path);
            """)
            key = json.dumps(selected(context.settings))
            previous = db.execute(
                "SELECT value FROM metadata WHERE key='receive_lights'"
            ).fetchone()
            if previous and previous[0] != key:
                db.execute(
                    """INSERT OR IGNORE INTO receive_events(path,priority,observed)
                              SELECT path,1,? FROM deliveries WHERE status='NO_VIEW' """,
                    (self.clock(),),
                )
            db.execute(
                "INSERT OR REPLACE INTO metadata VALUES('receive_lights',?)",
                (key,),
            )
        self.directory(self.root, priority=0)
        self.reconcile(
            restart=True
        )  # Catch input copied while the receiver was stopped.

    def directory(self, path, *, priority=1, force=False):
        path = Path(path).resolve()
        if path != self.root and not path.is_relative_to(self.root):
            return
        clock = self.clock()
        with self.queue.connect() as db:
            db.execute(
                """INSERT INTO receive_directories VALUES(?,NULL,0,?,?)
                ON CONFLICT(path) DO UPDATE SET due=0,priority=min(priority,excluded.priority),
                hot_until=max(hot_until,excluded.hot_until)""",
                (
                    str(path),
                    clock + self.options['receiver_active_seconds'],
                    priority,
                ),
            )
            if force:
                db.execute(
                    'UPDATE receive_directories SET stamp=NULL WHERE path=?',
                    (str(path),),
                )

    def event(self, path, *, priority=0):
        path = Path(path).resolve()
        if path.is_relative_to(self.root):
            with self.queue.connect() as db:
                db.execute(
                    """INSERT INTO receive_events VALUES(?,?,?) ON CONFLICT(path) DO UPDATE
                    SET priority=min(priority,excluded.priority),observed=min(observed,excluded.observed)""",
                    (str(path), priority, self.clock()),
                )

    def reconcile(self, *, restart=False):
        with self.queue.connect() as db:
            active = db.execute(
                "SELECT 1 FROM metadata WHERE key='receive_reconcile_cursor'"
            ).fetchone()
            if restart or not active:
                db.execute(
                    "INSERT OR REPLACE INTO metadata VALUES('receive_reconcile_cursor','')"
                )
                db.execute(
                    "DELETE FROM metadata WHERE key='receive_reconcile_again'"
                )
            else:
                db.execute(
                    "INSERT OR REPLACE INTO metadata VALUES('receive_reconcile_again','1')"
                )

    def _reconcile_page(self):
        with self.queue.connect() as db:
            cursor = db.execute(
                "SELECT value FROM metadata WHERE key='receive_reconcile_cursor'"
            ).fetchone()
            if cursor is None:
                return
            rows = db.execute(
                'SELECT path FROM receive_directories WHERE path>? ORDER BY path LIMIT ?',
                (cursor[0], self.options['receiver_directory_limit']),
            ).fetchall()
            for (path,) in rows:
                db.execute(
                    'UPDATE receive_directories SET due=0,priority=min(priority,1) WHERE path=?',
                    (path,),
                )
            if rows:
                db.execute(
                    "UPDATE metadata SET value=? WHERE key='receive_reconcile_cursor'",
                    (rows[-1][0],),
                )
            else:
                again = db.execute(
                    "SELECT 1 FROM metadata WHERE key='receive_reconcile_again'"
                ).fetchone()
                if again:
                    db.execute(
                        "UPDATE metadata SET value='' WHERE key='receive_reconcile_cursor'"
                    )
                    db.execute(
                        "DELETE FROM metadata WHERE key='receive_reconcile_again'"
                    )
                else:
                    db.execute(
                        "DELETE FROM metadata WHERE key='receive_reconcile_cursor'"
                    )

    def _schedule_next(self, path, stamp, hot_until, *, remaining=False):
        delay = (
            0
            if remaining
            else self.interval
            if path == str(self.root) or hot_until >= self.clock()
            else 1e30
        )
        with self.queue.connect() as db:
            db.execute(
                'UPDATE receive_directories SET stamp=?,due=?,priority=2 WHERE path=?',
                (stamp, self.clock() + delay, path),
            )

    def _scan_directory(self, path, old_stamp, hot_until, deadline):
        folder = Path(path)
        try:
            info = folder.stat()
            current = json.dumps([info.st_mtime_ns, info.st_ino])
            active = self.iterators.pop(path, None)
            if active is None:
                if old_stamp == current:
                    self._schedule_next(path, current, hot_until)
                    return
                active = (os.scandir(folder), current)
            entries, begin_stamp = active
            count = 0
            try:
                while count < 512 and time.monotonic() < deadline:
                    entry = next(entries)
                    count += 1
                    if entry.is_dir(follow_symlinks=False):
                        child = str(Path(entry.path).resolve())
                        with self.queue.connect() as db:
                            db.execute(
                                'INSERT OR IGNORE INTO receive_directories VALUES(?,NULL,0,?,1)',
                                (
                                    child,
                                    self.clock()
                                    + self.options['receiver_active_seconds'],
                                ),
                            )
                    elif self.adapter.is_acquisition_file(
                        entry.name
                    ) and entry.is_file(follow_symlinks=False):
                        # No XML stat/read or JSON decode for a durable settled path.
                        with self.queue.connect() as db:
                            row = db.execute(
                                'SELECT status FROM deliveries WHERE path=?',
                                (str(Path(entry.path).resolve()),),
                            ).fetchone()
                        if row is None or row[0] in {'LEGACY', 'RECEIVE_ERROR'}:
                            self.event(entry.path, priority=1)
            except StopIteration:
                entries.close()
                after = folder.stat()
                changed = (
                    json.dumps([after.st_mtime_ns, after.st_ino]) != begin_stamp
                )
                self._schedule_next(
                    path, begin_stamp, hot_until, remaining=changed
                )
                return
            self.iterators[path] = active
            self._schedule_next(path, old_stamp, hot_until, remaining=True)
            while len(self.iterators) > 8:
                _, (iterator, _) = self.iterators.popitem(last=False)
                iterator.close()  # Its persistent due=0 receipt permits restart.
        except (FileNotFoundError, NotADirectoryError):
            with self.queue.connect() as db:
                db.execute(
                    'DELETE FROM receive_directories WHERE path=?', (path,)
                )
        except OSError:
            # Keep temporary SMB/permission failures retryable; never forget inputs.
            with self.queue.connect() as db:
                db.execute(
                    'UPDATE receive_directories SET due=? WHERE path=?',
                    (self.clock() + self.interval, path),
                )

    def step(self, events=(), *, native_active=True):
        directories = set()
        for path in set(events):
            if path is None:
                self.reconcile()
                self.directory(self.root, priority=0)
                continue
            path = Path(path)
            try:
                is_directory = path.is_dir()
            except OSError as exc:
                if not file_access_busy(exc):
                    raise
                # Files can be moved/archived while native notifications are
                # drained. Retain XML work and wake only this event's parent;
                # a busy JPG must not terminate the resident receiver.
                if self.adapter.is_acquisition_file(path.name):
                    self.event(path)
                directories.add(path.parent)
                continue
            if is_directory:
                directories.add(path)
            elif self.adapter.is_acquisition_file(path.name):
                self.event(path)
            else:
                directories.add(path.parent)
        for path in directories:
            self.directory(path, priority=0, force=True)
        if (
            not native_active
            and self.clock() - self.last_fallback >= self.interval
        ):
            self.reconcile()
            self.directory(self.root, priority=0)
            self.last_fallback = self.clock()
        self._reconcile_page()
        deadline = (
            time.monotonic() + self.options['receiver_scan_budget_seconds']
        )
        with self.queue.connect() as db:
            rows = db.execute(
                """SELECT path,stamp,hot_until FROM receive_directories
                WHERE due<=? ORDER BY priority,due,path LIMIT ?""",
                (self.clock(), self.options['receiver_directory_limit']),
            ).fetchall()
        for path, stamp, hot in rows:
            if time.monotonic() >= deadline:
                break
            self._scan_directory(path, stamp, hot, deadline)
        limit = self.options['receiver_xml_limit']
        # Half the slots reserved for retries: neither continuous arrivals nor a
        # large incomplete backlog can starve the other queue.
        pending = self.queue.pending_deliveries(
            limit=max(1, limit // 2), due=True
        )
        with self.queue.connect() as db:
            new = [
                Path(r[0])
                for r in db.execute(
                    'SELECT path FROM receive_events ORDER BY priority,observed,path LIMIT ?',
                    (limit - len(pending),),
                )
            ]
        return list(dict.fromkeys(new + pending))

    def finish(self, paths):
        with self.queue.connect() as db:
            db.executemany(
                'DELETE FROM receive_events WHERE path=?',
                [(str(Path(p).resolve()),) for p in paths],
            )

    def close(self):
        for iterator, _ in self.iterators.values():
            iterator.close()
        self.iterators.clear()
