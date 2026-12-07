"""Durable, bounded completed-IO archival; inference/training snapshots stay in place."""

import hashlib
import json
import math
import shutil
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import atomic, read, sha


def options(config):
    value = dict(config.get('archive', {}))
    defaults = dict(
        enabled=False,
        root='archive/tri_completed',
        delay_seconds=30,
        files_per_tick=4,
        budget_ms=20,
        retry_seconds=10,
        max_attempts=6,
        chiprc_state_db='{data_root}/chiprc/runtime/jobs.sqlite3',
    )
    defaults.update(value)
    if type(defaults['enabled']) is not bool:
        raise ValueError('archive.enabled must be boolean')
    for key in ('delay_seconds', 'budget_ms', 'retry_seconds'):
        v = defaults[key]
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v < (0 if key == 'delay_seconds' else 0.01)
        ):
            raise ValueError('Invalid archive.' + key)
    for key in ('files_per_tick', 'max_attempts'):
        if type(defaults[key]) is not int or not 1 <= defaults[key] <= 256:
            raise ValueError('Invalid archive.' + key)
    return defaults


def archived_path(data, original, state=None):
    """Point lookup for existing readers; no archive-tree search and no database creation."""
    data = Path(data)
    if state is None:
        value = (
            read(data / 'engine/config/tri_integration.json', {})
            .get('paths', {})
            .get('state', 'tri/state')
        )
        value = str(value).replace('{data_root}', str(data))
        state = Path(value) if Path(value).is_absolute() else data / value
    dbfile = Path(state) / 'integration.sqlite3'
    if not dbfile.is_file():
        return None
    with closing(
        sqlite3.connect(
            dbfile.resolve().as_uri() + '?mode=ro', uri=True, timeout=5
        )
    ) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='tri_archived_sources'"
        ).fetchone():
            return None
        row = db.execute(
            'SELECT target,checksum FROM tri_archived_sources WHERE source=?',
            (str(Path(original).resolve()),),
        ).fetchone()
    if row and Path(row[0]).is_file() and sha(Path(row[0])) == row[1]:
        return Path(row[0])
    return None


class Archive:

    def __init__(self, owner, *, initialize=True):
        self.owner = owner
        self.db = owner.db
        self.clock = owner.clock
        self.options = options(owner.config)
        self.enabled = self.options['enabled']
        if not self.enabled:
            if initialize:
                with self.db:
                    self.db.execute(
                        'DROP TRIGGER IF EXISTS tri_archive_published'
                    )
            return
        self.root = owner.path(self.options['root'])
        hot = [
            *owner.paths.values(),
            *[p for branch in owner.branches.values() for p in branch.values()],
            owner.data / 'engine/runtime',
            owner.data / 'manual_review',
            owner.data / 'initial_ok',
            owner.data / 'chiprc',
        ]
        if any(
            self.root == p
            or self.root.is_relative_to(p)
            or p.is_relative_to(self.root)
            for p in hot
        ):
            raise ValueError(
                'Archive root must be separate from watched inputs/results, jobs, state and JSON output'
            )
        if initialize:
            self.db.executescript("""
              CREATE TABLE IF NOT EXISTS tri_archive_queue(job_id TEXT PRIMARY KEY,due REAL,attempts INTEGER DEFAULT 0,error TEXT);
              CREATE INDEX IF NOT EXISTS tri_archive_due ON tri_archive_queue(due) WHERE due IS NOT NULL;
              CREATE TABLE IF NOT EXISTS tri_archive_jobs(job_id TEXT PRIMARY KEY,status TEXT,manifest TEXT,updated REAL);
              CREATE TABLE IF NOT EXISTS tri_archive_resources(job_id TEXT,source TEXT,kind TEXT,root TEXT,checksum TEXT,
                PRIMARY KEY(job_id,source));
              CREATE INDEX IF NOT EXISTS tri_archive_source_claims ON tri_archive_resources(source,job_id);
              CREATE TABLE IF NOT EXISTS tri_archive_files(job_id TEXT,source TEXT,target TEXT,kind TEXT,root TEXT,
                checksum TEXT,status TEXT DEFAULT 'PENDING',PRIMARY KEY(job_id,source));
              CREATE INDEX IF NOT EXISTS tri_archive_file_work ON tri_archive_files(job_id,status,source);
              CREATE TABLE IF NOT EXISTS tri_archived_sources(source TEXT PRIMARY KEY,target TEXT,checksum TEXT);
              CREATE TRIGGER IF NOT EXISTS tri_archive_published AFTER UPDATE OF status ON jobs
                WHEN new.status='JSON_READY' AND old.status!='JSON_READY' BEGIN
                  INSERT OR IGNORE INTO tri_archive_queue(job_id,due) VALUES(new.job_id,0);
                  INSERT OR IGNORE INTO tri_archive_queue(job_id,due)
                    SELECT DISTINCT a.job_id,0 FROM tri_archive_resources a
                    JOIN tri_archive_resources b ON a.source=b.source
                    JOIN tri_archive_jobs j ON j.job_id=a.job_id
                    WHERE b.job_id=new.job_id AND j.status='WAITING_SHARED';
                  UPDATE tri_archive_queue SET due=0 WHERE job_id IN (
                    SELECT a.job_id FROM tri_archive_resources a
                    JOIN tri_archive_resources b ON a.source=b.source
                    JOIN tri_archive_jobs j ON j.job_id=a.job_id
                    WHERE b.job_id=new.job_id AND j.status='WAITING_SHARED');
                END;
            """)

    def record_capture(self, plan, source):
        if not self.enabled:
            return
        rows = [
            (
                plan['job_id'],
                str(source),
                'ingress',
                str(self.owner.paths['aoi_inbox']),
                sha(source),
            )
        ]
        for comp in plan['components']:
            for image in comp['images']:
                path = Path(image['source']).resolve()
                # Producer files outside our own inbox are read-only to this archiver.
                if path.is_relative_to(self.owner.paths['aoi_inbox']):
                    rows.append(
                        (
                            plan['job_id'],
                            str(path),
                            'ingress',
                            str(self.owner.paths['aoi_inbox']),
                            image['sha256'],
                        )
                    )
        with self.db:
            for row in rows:
                prior = self.db.execute(
                    'SELECT checksum FROM tri_archive_resources WHERE job_id=? AND source=?',
                    row[:2],
                ).fetchone()
                if prior and prior[0] != row[-1]:
                    raise ValueError('Archive capture identity was changed')
                self.db.execute(
                    'INSERT OR IGNORE INTO tri_archive_resources VALUES(?,?,?,?,?)',
                    row,
                )

    def publication_receipt(self, plan, payload, result_files):
        if not self.enabled:
            return
        folder = self.owner.paths['jobs'] / plan['job_id']
        # Snapshot before public delivery. Queue admission still requires the JSON_READY commit.
        atomic(folder / 'published.json', payload)
        atomic(
            folder / 'published_files.json',
            dict(at=self.clock(), results=result_files),
        )

    def published_snapshot(self, job, checksum):
        p = self.owner.paths['jobs'] / job / 'published.json'
        return p if p.is_file() and sha(p) == checksum else None

    def _safe(self, path, root):
        path = Path(path)
        root = Path(root).resolve()
        if (
            path == root
            or not path.is_absolute()
            or not path.is_relative_to(root)
        ):
            raise ValueError(
                'Archive source escapes its declared root: ' + str(path)
            )
        for part in (path, *path.parents):
            if part == root:
                break
            if part.is_symlink() or part.resolve() != part.absolute():
                raise ValueError(
                    'Archive source cannot use a symlink/junction: ' + str(path)
                )
        if not path.resolve().is_relative_to(root):
            raise ValueError('Resolved archive source escaped root')
        return path

    def _consumer_ready(self, plan):
        """Wait for the handoff commit, not just a result-file creation event."""
        self.retain_initial = False
        if 'nonchiprc' in plan['expected_owners']:
            xml = (
                self.owner.branches['nonchiprc']['aoi']
                / plan['job_id']
                / 'XML'
                / plan['source_name']
            )
            file = self.owner.data / 'engine/runtime/state/work_queue.sqlite3'
            if not file.is_file():
                return False
            with closing(
                sqlite3.connect(file.resolve().as_uri() + '?mode=ro', uri=True)
            ) as db:
                row = db.execute(
                    'SELECT payload,status FROM deliveries WHERE path=?',
                    (str(xml),),
                ).fetchone()
                if not row:
                    return False
                receipt = json.loads(row[0]).get('receipt', {})
                if row[1] == 'RECEIVED':
                    batch = db.execute(
                        'SELECT manifest,status,exported FROM batches WHERE batch_id=?',
                        (receipt.get('batch_id'),),
                    ).fetchone()
                    if not batch or batch[1] != 'COMPLETED' or not batch[2]:
                        return False
                    manifest = read(batch[0], {})
                    self.retain_initial = bool(manifest.get('skipped_images'))
                    folder = Path(batch[0]).parent
                    if not (folder / 'source.xml').is_file() or not manifest:
                        return False
                    if any(
                        not (folder / i['snapshot_relative']).is_file()
                        for i in manifest.get('images', [])
                    ):
                        return False
                elif row[1] not in {'SKIPPED_NO_MODEL', 'NO_VIEW'}:
                    return False
                else:
                    self.retain_initial = True
        if 'chiprc' in plan['expected_owners']:
            file = self.owner.path(self.options['chiprc_state_db'])
            if not file.is_file():
                return False
            xml = (
                self.owner.branches['chiprc']['aoi']
                / plan['job_id']
                / 'XML'
                / plan['source_name']
            )
            key = hashlib.sha256(
                f'{xml}\0{plan["xml_sha256"]}\0production'.encode()
            ).hexdigest()
            with closing(
                sqlite3.connect(file.resolve().as_uri() + '?mode=ro', uri=True)
            ) as db:
                row = db.execute(
                    'SELECT status FROM jobs WHERE id=?', (key,)
                ).fetchone()
            if not row or row[0] not in {'archiving', 'done'}:
                return False
        return True

    def _add(self, plan, source, kind, root, checksum):
        source = Path(source)
        if (
            not source.is_absolute()
            or source == root
            or not source.is_relative_to(root)
        ):
            raise ValueError('Archive source escapes its declared root')
        day = (
            plan['timestamp'][:4]
            + '-'
            + plan['timestamp'][4:6]
            + '-'
            + plan['timestamp'][6:8]
        )
        parts = (day, plan['job_id'], kind, *source.relative_to(root).parts)
        if any(
            not p or p in {'.', '..'} or ':' in p or '/' in p or '\\' in p
            for p in parts
        ):
            raise ValueError('Unsafe archive target path')
        target = self.root.joinpath(*parts)
        # Planning performs no filesystem walk while holding the SQLite write
        # transaction. Physical path/junction validation happens per moved file.
        self.db.execute(
            'INSERT OR IGNORE INTO tri_archive_files(job_id,source,target,kind,root,checksum) VALUES(?,?,?,?,?,?)',
            (
                plan['job_id'],
                str(source),
                str(target),
                kind,
                str(root),
                checksum,
            ),
        )

    def _prepare(self, plan, checksum):
        snapshot = self.published_snapshot(plan['job_id'], checksum)
        published = read(
            self.owner.paths['jobs'] / plan['job_id'] / 'published_files.json'
        )
        if snapshot is None or not published:
            raise ValueError(
                'Missing verified publication snapshot; preserve legacy data'
            )
        if self.clock() < published['at'] + self.options['delay_seconds']:
            return 'WAITING_DELAY'
        if not self._consumer_ready(plan):
            return 'WAITING_CONSUMER'
        job = plan['job_id']
        folder = (
            self.root
            / (
                plan['timestamp'][:4]
                + '-'
                + plan['timestamp'][4:6]
                + '-'
                + plan['timestamp'][6:8]
            )
            / job
        )
        folder.mkdir(parents=True, exist_ok=True)
        audit = folder / 'publication.json'
        if audit.exists() and sha(audit) != checksum:
            raise ValueError('Different archive JSON already exists')
        if not audit.exists():
            shutil.copy2(snapshot, audit)
        if sha(audit) != checksum:
            raise ValueError(
                'Archive publication snapshot differs from the delivered JSON'
            )
        with self.db:
            for source, kind, root, h in self.db.execute(
                'SELECT source,kind,root,checksum FROM tri_archive_resources WHERE job_id=?',
                (job,),
            ).fetchall():
                self._add(plan, source, kind, Path(root), h)
            if (
                'nonchiprc' in plan['expected_owners']
                and not self.retain_initial
            ):
                root = self.owner.branches['nonchiprc']['aoi']
                base = root / job
                xml = base / 'XML' / plan['source_name']
                self._add(plan, xml, 'nonchiprc_aoi', root, plan['xml_sha256'])
                task = xml.with_name(xml.name + '.task.json')
                if task.is_file():
                    task_meta = read(task)
                    if (
                        task_meta.get('job_id') != job
                        or task_meta.get('owner') != 'nonchiprc'
                    ):
                        raise ValueError('Branch task changed before archival')
                    self._add(plan, task, 'nonchiprc_aoi', root, sha(task))
                for comp in plan['components']:
                    if comp['owner'] == 'nonchiprc':
                        for image in comp['images']:
                            self._add(
                                plan,
                                base / image['relative_path'],
                                'nonchiprc_aoi',
                                root,
                                image['sha256'],
                            )
            for entry in published['results']:
                root = self.owner.branches[entry['owner']]['results']
                self._add(
                    plan,
                    entry['path'],
                    entry['owner'] + '_result',
                    root,
                    entry['sha256'],
                )
            self.db.execute(
                'INSERT OR REPLACE INTO tri_archive_jobs VALUES(?,?,?,?)',
                (job, 'MOVING', str(folder / 'manifest.json'), self.clock()),
            )
        if self.retain_initial:
            atomic(
                folder / 'retained_inputs.json',
                dict(
                    reason='INITIAL_OK_COLLECTION_MAY_NEED_UNMODELED_VIEWS',
                    path=str(self.owner.branches['nonchiprc']['aoi'] / job),
                ),
            )
        return 'READY'

    def _move(self, source, target, checksum, root):
        source = self._safe(Path(source), root)
        target = self._safe(Path(target), self.root)
        if target.exists() and sha(target) != checksum:
            raise ValueError(
                'Archive destination collision; nothing overwritten: '
                + str(target)
            )
        initial = None
        if source.exists():
            initial = source.stat()
            if sha(source) != checksum:
                raise ValueError(
                    'Source changed; retaining new producer data: '
                    + str(source)
                )
        copy_source = source
        if not source.exists() and not target.exists():
            prior = self.db.execute(
                'SELECT target,checksum FROM tri_archived_sources WHERE source=?',
                (str(source),),
            ).fetchone()
            if (
                not prior
                or prior[1] != checksum
                or not Path(prior[0]).is_file()
                or sha(Path(prior[0])) != checksum
            ):
                raise FileNotFoundError(
                    'Both original and archive are missing: ' + str(source)
                )
            copy_source = self._safe(Path(prior[0]), self.root)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(
                target.name + '.' + uuid.uuid4().hex + '.tmp'
            )
            try:
                shutil.copyfile(copy_source, temporary)
                if sha(temporary) != checksum:
                    raise ValueError('Archive copy changed; source retained')
                # Windows rename refuses overwrite. Archive has one owning lane.
                if target.exists():
                    if sha(target) != checksum:
                        raise ValueError(
                            'Archive destination changed during copy'
                        )
                else:
                    temporary.rename(target)
            finally:
                temporary.unlink(missing_ok=True)
        # Publish the fallback index BEFORE retiring the live file. A crash here
        # leaves both copies; restart verifies the archive and finishes the move.
        with self.db:
            self.db.execute(
                'INSERT OR REPLACE INTO tri_archived_sources VALUES(?,?,?)',
                (str(source), str(target), checksum),
            )
        if source.exists():
            latest = source.stat()
            if (
                initial is None
                or (latest.st_ino, latest.st_size, latest.st_mtime_ns)
                != (initial.st_ino, initial.st_size, initial.st_mtime_ns)
                or sha(source) != checksum
            ):
                raise ValueError(
                    'Producer replaced source during archival; new file retained'
                )
            source.unlink()
        parent = source.parent
        while parent != root and parent.is_relative_to(root):
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    def poll(self):
        if not self.enabled:
            return []
        # Bounded one-time migration; never scan old directories every tick.
        value = self.db.execute(
            "SELECT value FROM tri_control WHERE key='archive_seed_cursor'"
        ).fetchone()
        cursor = int(value[0]) if value else 0
        rows = self.db.execute(
            'SELECT rowid,job_id,status FROM jobs WHERE rowid>? ORDER BY rowid LIMIT 32',
            (cursor,),
        ).fetchall()
        if rows:
            with self.db:
                self.db.executemany(
                    'INSERT OR IGNORE INTO tri_archive_queue(job_id,due) VALUES(?,0)',
                    [(j,) for _, j, s in rows if s == 'JSON_READY'],
                )
                self.db.execute(
                    "INSERT OR REPLACE INTO tri_control VALUES('archive_seed_cursor',?)",
                    (str(rows[-1][0]),),
                )
        row = self.db.execute(
            'SELECT job_id,attempts FROM tri_archive_queue WHERE due<=? ORDER BY due LIMIT 1',
            (self.clock(),),
        ).fetchone()
        if not row:
            return []
        job, attempts = row
        try:
            record = self.db.execute(
                'SELECT status,plan,output,output_sha FROM jobs WHERE job_id=?',
                (job,),
            ).fetchone()
            if not record or record[0] != 'JSON_READY':
                with self.db:
                    self.db.execute(
                        'DELETE FROM tri_archive_queue WHERE job_id=?', (job,)
                    )
                return []
            plan = self.owner.load_plan(record[1])
            output = Path(record[2])
            if output.exists() and sha(output) != record[3]:
                raise ValueError(
                    'Published machine JSON changed; source data retained'
                )
            state = self.db.execute(
                'SELECT status FROM tri_archive_jobs WHERE job_id=?', (job,)
            ).fetchone()
            if not state or state[0] not in {'MOVING', 'WAITING_SHARED'}:
                ready = self._prepare(plan, record[3])
                if ready != 'READY':
                    with self.db:
                        self.db.execute(
                            'UPDATE tri_archive_queue SET due=? WHERE job_id=?',
                            (
                                self.clock()
                                + max(1, self.options['retry_seconds']),
                                job,
                            ),
                        )
                    return []
            deadline = time.perf_counter() + self.options['budget_ms'] / 1000
            count = 0
            for _ in range(self.options['files_per_tick']):
                file = self.db.execute(
                    "SELECT source,target,kind,root,checksum FROM tri_archive_files WHERE job_id=? AND status='PENDING' ORDER BY source LIMIT 1",
                    (job,),
                ).fetchone()
                if not file:
                    break
                source, target, kind, root, checksum = file
                with self.db:
                    # Serialize the decision to park with the publication trigger;
                    # a peer finishing in this window must not lose its wakeup.
                    self.db.execute(
                        'UPDATE tri_archive_queue SET due=due WHERE job_id=?',
                        (job,),
                    )
                    shared = self.db.execute(
                        """SELECT 1 FROM tri_archive_resources r JOIN jobs j ON j.job_id=r.job_id
                        WHERE r.source=? AND r.job_id!=? AND j.status!='JSON_READY' LIMIT 1""",
                        (source, job),
                    ).fetchone()
                    if shared:
                        self.db.execute(
                            "UPDATE tri_archive_jobs SET status='WAITING_SHARED' WHERE job_id=?",
                            (job,),
                        )
                        self.db.execute(
                            'UPDATE tri_archive_queue SET due=NULL WHERE job_id=?',
                            (job,),
                        )
                if shared:
                    return []
                self._move(source, target, checksum, Path(root))
                with self.db:
                    self.db.execute(
                        "UPDATE tri_archive_files SET status='DONE' WHERE job_id=? AND source=?",
                        (job, source),
                    )
                count += 1
                if time.perf_counter() >= deadline:
                    break
            pending = self.db.execute(
                "SELECT 1 FROM tri_archive_files WHERE job_id=? AND status='PENDING' LIMIT 1",
                (job,),
            ).fetchone()
            if pending:
                with self.db:
                    self.db.execute(
                        'UPDATE tri_archive_queue SET due=? WHERE job_id=?',
                        (self.clock(), job),
                    )
                return []
            row = self.db.execute(
                'SELECT manifest FROM tri_archive_jobs WHERE job_id=?', (job,)
            ).fetchone()
            files = [
                dict(source=s, target=t, kind=k, sha256=h)
                for s, t, k, h in self.db.execute(
                    'SELECT source,target,kind,checksum FROM tri_archive_files WHERE job_id=?',
                    (job,),
                )
            ]
            atomic(
                row[0],
                dict(
                    job_id=job,
                    status='ARCHIVED',
                    published_json=str(output),
                    files=files,
                    retained_initial_inputs=read(
                        Path(row[0]).parent / 'retained_inputs.json'
                    ),
                    retained='Models, runtime/batches, manual_review, feedback and training/calibration data stay in place',
                ),
            )
            with self.db:
                self.db.execute(
                    "UPDATE tri_archive_jobs SET status='DONE',updated=? WHERE job_id=?",
                    (self.clock(), job),
                )
                self.db.execute(
                    'DELETE FROM tri_archive_queue WHERE job_id=?', (job,)
                )
            return [
                dict(
                    status='ARCHIVED',
                    job_id=job,
                    files=len(files),
                    manifest=row[0],
                )
            ]
        except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
            with self.db:
                self.db.execute(
                    'UPDATE tri_archive_queue SET due=?,attempts=?,error=? WHERE job_id=?',
                    (
                        self.clock() + self.options['retry_seconds']
                        if attempts + 1 < self.options['max_attempts']
                        else None,
                        attempts + 1,
                        str(exc),
                        job,
                    ),
                )
            return [
                dict(
                    status='ARCHIVE_RETRY'
                    if attempts + 1 < self.options['max_attempts']
                    else 'ARCHIVE_ERROR',
                    job_id=job,
                    reason=str(exc),
                )
            ]
