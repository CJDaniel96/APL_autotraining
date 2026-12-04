"""Durable, date-bounded discovery. Capture dates never determine RS labels."""

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import sqlite3
import time


class Discovery:

    def __init__(
        self,
        state,
        roots,
        suffix,
        options=None,
        *,
        clock=None,
        start=None,
        end=None,
    ):
        self.roots = [Path(p).resolve() for p in roots]
        self.suffix = suffix.lower()
        self.options = dict(options or {})
        self.clock = time.time() if clock is None else clock
        self.today = datetime.fromtimestamp(self.clock).date()
        self.lookback = int(self.options.get('lookback_days', 3))
        if not 1 <= self.lookback <= 366:
            raise ValueError('source_scan.lookback_days must be 1..366')
        state = Path(state)
        state.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(state / 'discovery.sqlite3', timeout=10)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, stamp TEXT, status TEXT, error TEXT);
          CREATE INDEX IF NOT EXISTS discovery_pending ON files(status);
          CREATE TABLE IF NOT EXISTS control(key TEXT PRIMARY KEY,value TEXT);
        """)
        signature = json.dumps(
            [list(map(str, self.roots)), self.suffix, self.options, start, end],
            sort_keys=True,
        )
        previous = self.db.execute(
            "SELECT value FROM control WHERE key='signature'"
        ).fetchone()
        self.reset = not previous or previous[0] != signature
        if self.reset:
            # Keep files: changing a date range must not duplicate already ingested RS.
            self.db.execute("DELETE FROM control WHERE key='last_scan'")
            self.db.execute(
                "INSERT OR REPLACE INTO control VALUES('signature',?)",
                (signature,),
            )
        old = self.db.execute(
            "SELECT value FROM control WHERE key='last_scan'"
        ).fetchone()
        explicit = self.options.get('start_date') or start
        if explicit:
            first = datetime.strptime(explicit, '%Y-%m-%d').date()
        else:
            # An explicitly selected historical date directory is an intentional replay.
            dated = [
                datetime.strptime(part, '%Y%m%d').date()
                for root in self.roots
                for part in [root.name]
                if re.fullmatch(r'\d{8}', part)
            ]
            first = (
                min(dated)
                if dated
                else self.today - timedelta(days=self.lookback - 1)
            )
        if old and not self.options.get('full_rescan', False):
            resume = datetime.strptime(old[0], '%Y-%m-%d').date() - timedelta(
                days=self.lookback - 1
            )
            first = max(first, resume) if explicit else resume
        self.first = first
        # RS generated after the selected capture interval must still be discovered.
        self.last = self.today
        if end:
            self.last = min(
                self.last,
                datetime.strptime(end, '%Y-%m-%d').date()
                + timedelta(days=self.lookback),
            )
        self.enabled = self.options.get('enabled', True)
        self.visited_directories = 0
        self.checked_files = 0

    def scan(self):
        interval = float(self.options.get('reconcile_seconds', 0))
        last = self.db.execute(
            "SELECT value FROM control WHERE key='last_discovery'"
        ).fetchone()
        if (
            last
            and not self.reset
            and 0 <= self.clock - float(last[0]) < interval
        ):
            return self.pending()

        def walk(folder):
            self.visited_directories += 1
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        continue
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        if self.enabled and re.fullmatch(r'\d{8}', entry.name):
                            try:
                                day = datetime.strptime(
                                    entry.name, '%Y%m%d'
                                ).date()
                            except ValueError:
                                continue
                            if not self.first <= day <= self.last:
                                continue
                        yield from walk(path)
                    elif entry.is_file(
                        follow_symlinks=False
                    ) and entry.name.lower().endswith(self.suffix):
                        self.checked_files += 1
                        info = entry.stat(follow_symlinks=False)
                        stamp = json.dumps(
                            [info.st_size, info.st_mtime_ns, info.st_ino]
                        )
                        name = str(path.resolve())
                        prior = self.db.execute(
                            'SELECT stamp FROM files WHERE path=?', (name,)
                        ).fetchone()
                        if not prior or prior[0] != stamp:
                            self.db.execute(
                                'INSERT OR REPLACE INTO files VALUES(?,?,?,NULL)',
                                (name, stamp, 'PENDING'),
                            )
                        yield None

        try:
            for root in self.roots:
                if not root.is_dir():
                    raise FileNotFoundError(
                        'Input source unavailable: ' + str(root)
                    )
                for _ in walk(root):
                    pass
            self.db.execute(
                "INSERT OR REPLACE INTO control VALUES('last_scan',?)",
                (self.today.isoformat(),),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO control VALUES('last_discovery',?)",
                (str(self.clock),),
            )
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        # Pending files can outlive the lookback: a partial file may finish much later.
        return self.pending()

    def pending(self):
        return [
            Path(row[0])
            for row in self.db.execute(
                "SELECT path FROM files WHERE status='PENDING' ORDER BY path"
            )
            if any(Path(row[0]).is_relative_to(root) for root in self.roots)
        ]

    def finish(self, path, error=None):
        self.db.execute(
            'UPDATE files SET status=?,error=? WHERE path=?',
            (
                'QUARANTINED' if error else 'COMMITTED',
                error,
                str(Path(path).resolve()),
            ),
        )
        self.db.commit()

    def retry(self, path):
        self.db.execute(
            "UPDATE files SET status='PENDING' WHERE path=?",
            (str(Path(path).resolve()),),
        )
        self.db.commit()

    def issues(self, limit=100):
        return [
            dict(source=path, error=error)
            for path, error in self.db.execute(
                "SELECT path,error FROM files WHERE status='QUARANTINED' ORDER BY path LIMIT ?",
                (limit,),
            )
        ]

    def close(self):
        self.db.close()
