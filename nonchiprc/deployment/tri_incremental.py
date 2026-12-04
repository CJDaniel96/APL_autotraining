"""Durable active queues and bounded recovery for TRI's external adapters.

Completed history is not a polling queue. Native directory hints feed active
work; recovery walks run once after startup/overflow and yield between entries.
"""

from collections import deque
import os
from pathlib import Path
import time

FILE_KINDS_BY_LANE = {
    'capture': ('capture',),
    'review': ('review',),
    'result': ('result', 'result:chiprc', 'result:nonchiprc'),
}


class WorkIndex:

    def __init__(self, db, clock, *, initialize=True):
        self.db, self.clock = db, clock
        if not initialize:
            return
        db.executescript("""
          CREATE TABLE IF NOT EXISTS tri_file_work(
            kind TEXT,path TEXT,due REAL,priority INTEGER,attempts INTEGER DEFAULT 0,
            revision INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(kind,path));
          CREATE INDEX IF NOT EXISTS tri_file_ready ON tri_file_work(priority,due);
          CREATE INDEX IF NOT EXISTS tri_file_lane_ready ON tri_file_work(kind,priority,due);
          CREATE TABLE IF NOT EXISTS tri_merge_work(job_id TEXT PRIMARY KEY,due REAL);
          CREATE INDEX IF NOT EXISTS tri_merge_ready ON tri_merge_work(due);
          CREATE TABLE IF NOT EXISTS tri_result_inputs(path TEXT PRIMARY KEY,signature TEXT);
          CREATE TABLE IF NOT EXISTS tri_image_waiters(
            image_path TEXT,capture_path TEXT,PRIMARY KEY(image_path,capture_path));
          CREATE INDEX IF NOT EXISTS tri_capture_waiters ON tri_image_waiters(capture_path);
          CREATE TABLE IF NOT EXISTS tri_review_waiters(
            job_id TEXT,path TEXT,PRIMARY KEY(job_id,path));
          CREATE INDEX IF NOT EXISTS tri_review_waiter_path ON tri_review_waiters(path);
          CREATE TABLE IF NOT EXISTS tri_result_waiters(
            job_id TEXT,path TEXT,PRIMARY KEY(job_id,path));
          CREATE INDEX IF NOT EXISTS tri_result_waiter_path ON tri_result_waiters(path);
          CREATE TABLE IF NOT EXISTS tri_input_notifications(
            kind TEXT,path TEXT,detail TEXT,PRIMARY KEY(kind,path));
          CREATE INDEX IF NOT EXISTS tri_deadlines ON jobs(deadline)
            WHERE deadline IS NOT NULL AND status IN ('DISPATCHED','WAITING_RESULTS');
          CREATE TABLE IF NOT EXISTS tri_job_counts(status TEXT PRIMARY KEY,count INTEGER NOT NULL);
          CREATE TABLE IF NOT EXISTS tri_control(key TEXT PRIMARY KEY,value TEXT);
        """)
        if 'revision' not in {
            row[1] for row in db.execute('PRAGMA table_info(tri_file_work)')
        }:
            db.execute(
                'ALTER TABLE tri_file_work ADD COLUMN revision INTEGER NOT NULL DEFAULT 0'
            )
        # One migration for old installations. Subsequent startup summaries read
        # a fixed number of counters, never GROUP BY the years-long jobs table.
        if not db.execute(
            "SELECT 1 FROM tri_control WHERE key='job_counts_v1'"
        ).fetchone():
            with db:
                db.execute('DELETE FROM tri_job_counts')
                db.execute(
                    'INSERT INTO tri_job_counts SELECT status,count(*) FROM jobs GROUP BY status'
                )
                db.execute(
                    "INSERT INTO tri_control VALUES('job_counts_v1','1')"
                )
        db.executescript("""
          CREATE TRIGGER IF NOT EXISTS tri_job_added AFTER INSERT ON jobs BEGIN
            INSERT INTO tri_job_counts VALUES(new.status,1)
            ON CONFLICT(status) DO UPDATE SET count=count+1;
          END;
          CREATE TRIGGER IF NOT EXISTS tri_job_removed AFTER DELETE ON jobs BEGIN
            UPDATE tri_job_counts SET count=count-1 WHERE status=old.status;
          END;
          CREATE TRIGGER IF NOT EXISTS tri_job_state AFTER UPDATE OF status ON jobs
          WHEN new.status!=old.status BEGIN
            UPDATE tri_job_counts SET count=count-1 WHERE status=old.status;
            INSERT INTO tri_job_counts VALUES(new.status,1)
            ON CONFLICT(status) DO UPDATE SET count=count+1;
          END;
        """)

    def offer(self, kind, path, *, priority=2):
        path = str(Path(path).resolve())
        with self.db:
            self.db.execute(
                """INSERT INTO tri_file_work(kind,path,due,priority,attempts) VALUES(?,?,?,?,0)
              ON CONFLICT(kind,path) DO UPDATE SET due=min(due,excluded.due),
                priority=max(priority,excluded.priority),attempts=0,revision=revision+1""",
                (kind, path, self.clock(), priority),
            )

    def next_file(self, lane=None):
        now = self.clock()
        for priority in (3, 2, 1, 0):
            if lane is None:
                row = self.db.execute(
                    """SELECT kind,path,attempts,revision FROM tri_file_work
                    WHERE priority=? AND due<=? ORDER BY due LIMIT 1""",
                    (priority, now),
                ).fetchone()
                if row:
                    return row
                continue
            # Each lookup can stop at the first indexed row for a single kind.
            candidates = []
            for kind in FILE_KINDS_BY_LANE[lane]:
                row = self.db.execute(
                    """SELECT kind,path,attempts,revision,due FROM tri_file_work
                    WHERE kind=? AND priority=? AND due<=? ORDER BY due LIMIT 1""",
                    (kind, priority, now),
                ).fetchone()
                if row:
                    candidates.append(row)
            if candidates:
                return min(candidates, key=lambda row: row[4])[:4]
        return None

    def finish(self, kind, path, *, revision=None):
        with self.db:
            if revision is None:
                self.db.execute(
                    'DELETE FROM tri_file_work WHERE kind=? AND path=?',
                    (kind, str(path)),
                )
            else:
                self.db.execute(
                    'DELETE FROM tri_file_work WHERE kind=? AND path=? AND revision=?',
                    (kind, str(path), revision),
                )

    def retry(self, kind, path, attempts, *, delay, maximum, revision=None):
        if attempts + 1 >= maximum:
            # Keep the input's WAITING/error receipt. A later file/image event,
            # capture arrival, or explicit recovery reactivates this exact file.
            self.finish(kind, path, revision=revision)
            return
        with self.db:
            sql = 'UPDATE tri_file_work SET due=?,priority=0,attempts=? WHERE kind=? AND path=?'
            values = (
                self.clock() + min(60, delay * 2**attempts),
                attempts + 1,
                kind,
                str(path),
            )
            if revision is not None:
                sql += ' AND revision=?'
                values += (revision,)
            self.db.execute(sql, values)

    def merge_ready(self, job):
        with self.db:
            self.db.execute(
                'INSERT OR IGNORE INTO tri_merge_work VALUES(?,?)',
                (job, self.clock()),
            )

    def wait_image(self, image, capture):
        with self.db:
            self.db.execute(
                'INSERT OR IGNORE INTO tri_image_waiters VALUES(?,?)',
                (
                    os.path.normcase(str(Path(image).resolve())),
                    str(Path(capture).resolve()),
                ),
            )

    def image_arrived(self, image):
        rows = self.db.execute(
            'SELECT capture_path FROM tri_image_waiters WHERE image_path=?',
            (os.path.normcase(str(Path(image).resolve())),),
        ).fetchall()
        for (capture,) in rows:
            self.offer('capture', capture)

    def capture_arrived(self, job):
        for (path,) in self.db.execute(
            'SELECT path FROM tri_review_waiters WHERE job_id=?', (job,)
        ).fetchall():
            self.offer('review', path)
        for (path,) in self.db.execute(
            'SELECT path FROM tri_result_waiters WHERE job_id=?', (job,)
        ).fetchall():
            self.offer('result', path, priority=3)


class Recovery:
    """Bounded-memory, cooperative directory recovery, not recurring full scans."""

    def __init__(self):
        self.walks = {}
        self.order = deque()
        self.checked_entries = 0
        self.errors = deque(maxlen=64)
        self.repeat = set()

    def schedule(self, kind, root, *, again=False):
        key = (kind, str(Path(root).resolve()))
        if key not in self.walks:
            self.walks[key] = self._walk(Path(root))
            self.order.append(key)
        elif again:
            self.repeat.add(key)

    def _walk(self, root):
        try:
            with os.scandir(root) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        yield None
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        yield None
                        yield from self._walk(Path(entry.path))
                    elif entry.name.lower().endswith('.xml'):
                        yield Path(entry.path)
                    else:
                        yield None
        except (FileNotFoundError, NotADirectoryError):
            return

    def step(self, offer, *, budget_ms=2, limit=128):
        deadline = time.perf_counter() + budget_ms / 1000
        count = 0
        while self.order and count < limit and time.perf_counter() < deadline:
            key = self.order.popleft()
            walk = self.walks[key]
            try:
                path = next(walk)
            except StopIteration:
                if key in self.repeat:
                    self.repeat.remove(key)
                    self.walks[key] = self._walk(Path(key[1]))
                    self.order.append(key)
                else:
                    del self.walks[key]
                continue
            except OSError as exc:
                self.errors.append((key[0], key[1], str(exc)))
                walk.close()
                del self.walks[key]
                continue
            self.order.append(key)
            count += 1
            self.checked_entries += 1
            if path is not None:
                try:
                    offer(key[0], path)
                except OSError as exc:
                    self.errors.append((key[0], key[1], str(exc)))
        return count

    def close(self):
        for walk in self.walks.values():
            walk.close()
        self.walks.clear()
        self.order.clear()
        self.repeat.clear()
