"""25 owns automatic sample export and event-driven human-folder ingestion."""

import math
import time
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    LockBusy,
    atomic,
    now,
    singleton,
)
from apl_autotraining.nonchiprc.review.manual_review import ManualReview


def processing_options(settings):
    value = settings.get('manual_review', {}).get('processing', {})
    if not isinstance(value, dict):
        raise ValueError('manual_review.processing must be an object')
    maximum = value.get('max_jobs_per_kind', 1)
    budget = value.get('work_budget_ms', 100)
    if type(maximum) is not int or not 1 <= maximum <= 256:
        raise ValueError('max_jobs_per_kind must be an integer from 1 to 256')
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or not 1 <= budget <= 1000
    ):
        raise ValueError(
            'work_budget_ms must be a finite number from 1 to 1000'
        )
    return dict(max_jobs_per_kind=maximum, work_budget_ms=float(budget))


class FolderReceiver:

    def __init__(self, context, *, watch=None):
        self.options = processing_options(context.settings)
        self.context = context
        self.manual = ManualReview(context)
        self._next_kind = 'export'
        self.last_stats = {}
        from apl_autotraining.nonchiprc.receiving.directory_watch import (
            DirectoryWatch,
        )

        self.watch = watch or DirectoryWatch(self.manual.root)
        self.recover_after = ''
        self.recovering = True
        self.fallback_at = time.monotonic() + 30
        self.manual.recover()
        with context.queue.connect() as db:
            db.executescript("""
              CREATE TABLE IF NOT EXISTS manual_auto_exports(batch_id TEXT PRIMARY KEY,due REAL,attempts INTEGER DEFAULT 0,error TEXT,priority INTEGER DEFAULT 2);
              CREATE INDEX IF NOT EXISTS manual_export_due ON manual_auto_exports(due,batch_id);
              CREATE INDEX IF NOT EXISTS manual_completed_clock ON batches(status,acquired);
              CREATE TRIGGER IF NOT EXISTS manual_export_on_complete AFTER UPDATE OF status ON batches
                WHEN new.status='COMPLETED' AND old.status!='COMPLETED'
                BEGIN INSERT OR IGNORE INTO manual_auto_exports(batch_id,due,priority) VALUES(new.batch_id,0,3); END;
              CREATE TRIGGER IF NOT EXISTS manual_export_on_insert AFTER INSERT ON batches
                WHEN new.status='COMPLETED'
                BEGIN INSERT OR IGNORE INTO manual_auto_exports(batch_id,due,priority) VALUES(new.batch_id,0,3); END;
            """)
            db.execute(
                'CREATE INDEX IF NOT EXISTS manual_export_priority_due ON manual_auto_exports(priority DESC,due) WHERE due IS NOT NULL'
            )
        self.manual.db.execute(
            'CREATE INDEX IF NOT EXISTS manual_folder_priority_due ON folder_work(priority DESC,due) WHERE due IS NOT NULL'
        )

    def offer(self, batch, priority=3):
        if not self.manual.db.execute(
            'SELECT 1 FROM packets WHERE id=?', (batch,)
        ).fetchone():
            return
        with self.manual.db:
            self.manual.db.execute(
                """INSERT INTO folder_work(id,due,priority) VALUES(?,?,?)
            ON CONFLICT(id) DO UPDATE SET due=excluded.due,revision=revision+1,attempts=0,priority=excluded.priority""",
                (batch, time.time() + 0.4, priority),
            )

    def seed_exports(self):
        db = self.context.queue.connect()
        value = db.execute(
            "SELECT value FROM metadata WHERE key='manual_export_cursor'"
        ).fetchone()
        cursor = int(value[0]) if value else 0
        # Bounded restart repair for completions predating trigger installation.
        rows = db.execute(
            'SELECT rowid,batch_id,status FROM batches WHERE rowid>? ORDER BY rowid LIMIT 32',
            (cursor,),
        ).fetchall()
        if rows:
            with db:
                db.executemany(
                    'INSERT OR IGNORE INTO manual_auto_exports(batch_id,due,priority) VALUES(?,0,1)',
                    [
                        (batch,)
                        for _, batch, status in rows
                        if status == 'COMPLETED'
                    ],
                )
                db.execute(
                    "INSERT OR REPLACE INTO metadata VALUES('manual_export_cursor',?)",
                    (str(rows[-1][0]),),
                )

    def export_one(self, db, outcomes):
        job = db.execute(
            'SELECT batch_id,attempts FROM manual_auto_exports WHERE due<=? ORDER BY priority DESC,due LIMIT 1',
            (time.time(),),
        ).fetchone()
        if not job:
            return False
        batch, attempts = job
        try:
            result = self.manual.export_batch(batch)
            with db:
                db.execute(
                    'DELETE FROM manual_auto_exports WHERE batch_id=?', (batch,)
                )
            if result.get('batch'):
                self.offer(Path(result['batch']).name)
            outcomes.append(dict(service='manual_folders', **result))
        except (ValueError, OSError, KeyError) as exc:
            with db:
                db.execute(
                    'UPDATE manual_auto_exports SET due=?,attempts=?,error=? WHERE batch_id=?',
                    (
                        time.time() + 2**attempts if attempts < 3 else None,
                        attempts + 1,
                        str(exc),
                        batch,
                    ),
                )
            outcomes.append(
                dict(
                    status='MANUAL_EXPORT_ERROR', batch_id=batch, error=str(exc)
                )
            )
        return True

    def import_one(self, outcomes):
        row = self.manual.db.execute(
            'SELECT id,revision,attempts FROM folder_work WHERE due<=? ORDER BY priority DESC,due LIMIT 1',
            (time.time(),),
        ).fetchone()
        if not row:
            return False
        batch, revision, attempts = row
        try:
            result = self.manual.import_packet(self.manual.packet_path(batch))
            with self.manual.db:
                self.manual.db.execute(
                    'DELETE FROM folder_work WHERE id=? AND revision=?',
                    (batch, revision),
                )
            if result['feedback_records_inserted']:
                outcomes.append(dict(service='manual_folders', **result))
        except (ValueError, OSError, KeyError) as exc:
            with self.manual.db:
                self.manual.db.execute(
                    'UPDATE folder_work SET due=?,attempts=? WHERE id=? AND revision=?',
                    (
                        time.time() + 2**attempts if attempts < 3 else None,
                        attempts + 1,
                        batch,
                        revision,
                    ),
                )
            outcomes.append(
                dict(status='MANUAL_FOLDER_ERROR', batch=batch, error=str(exc))
            )
        return True

    def poll(self):
        outcomes = []
        try:
            lock = singleton(self.manual.state / 'operator.lock')
            lock.__enter__()
        except LockBusy:
            return outcomes
        try:
            self.seed_exports()
            if self.context.settings.get('aligned_replay'):
                from apl_autotraining.nonchiprc.review.historical_review_folders import (
                    Reference,
                )

                if not hasattr(self, 'reference'):
                    self.reference = Reference(self.context)
                day = self.reference.current_day()
                if day != getattr(self, 'review_day', None):
                    self.review_day = day
                    self.recover_after = ''
                    self.recovering = True
            for path in self.watch.drain():
                if path is None:
                    self.recover_after = ''
                    self.recovering = True
                    continue
                try:
                    parts = (
                        Path(path).resolve().relative_to(self.manual.root).parts
                    )
                except ValueError:
                    continue
                if self.manual.date_layout:
                    for batch in self.manual.date_layout.affected(path):
                        self.offer(batch)
                elif parts and parts[0].startswith('batch_'):
                    self.offer(parts[0])
            if not self.watch.active and time.monotonic() >= self.fallback_at:
                self.recover_after = ''
                self.recovering = True
                self.fallback_at = time.monotonic() + 30
            db = self.context.queue.connect()
            # Historical unfinished packets are checked only during bounded
            # restart/overflow repair, never rescanned every production cycle.
            if (
                self.recovering
                and not self.manual.db.execute(
                    'SELECT 1 FROM folder_work WHERE due IS NOT NULL LIMIT 1'
                ).fetchone()
            ):
                rows = self.manual.db.execute(
                    'SELECT id FROM open_packets WHERE id>? ORDER BY id LIMIT 16',
                    (self.recover_after,),
                ).fetchall()
                for (batch,) in rows:
                    self.offer(batch, priority=1)
                if rows:
                    self.recover_after = rows[-1][0]
                else:
                    self.recovering = False
            started = time.monotonic()
            deadline = started + self.options['work_budget_ms'] / 1000
            counts = {'export': 0, 'import': 0}
            maximum = self.options['max_jobs_per_kind']
            # Alternate queue kinds, rechecking priority before every atomic
            # packet. No threads, bulk truth insert, or historical image scans.
            while not sum(counts.values()) or time.monotonic() < deadline:
                preferred = self._next_kind
                worked = False
                for kind in (
                    preferred,
                    'import' if preferred == 'export' else 'export',
                ):
                    if counts[kind] >= maximum:
                        continue
                    found = (
                        self.export_one(db, outcomes)
                        if kind == 'export'
                        else self.import_one(outcomes)
                    )
                    if found:
                        counts[kind] += 1
                        self._next_kind = (
                            'import' if kind == 'export' else 'export'
                        )
                        worked = True
                        break
                if not worked:
                    break
            self.last_stats = dict(
                exports=counts['export'],
                imports=counts['import'],
                work_seconds=time.monotonic() - started,
                **self.options,
            )
            if outcomes:
                atomic(
                    self.context.state / 'manual_folder_status.json',
                    dict(
                        at=now(), outcomes=outcomes, processing=self.last_stats
                    ),
                )
                ui = getattr(self.context, '_status_console', None)
                if ui:
                    exported = [
                        r for r in outcomes if r['status'] == 'EXPORTED'
                    ]
                    imported = sum(
                        r['feedback_records_inserted']
                        for r in outcomes
                        if r['status'] == 'IMPORTED'
                    )
                    if exported:
                        folders = sorted(
                            {
                                p
                                for r in exported
                                for p in r.get('folders', [r['batch']])
                            }
                        )
                        suffix = (
                            f' 等 {len(folders)} 個資料夾'
                            if len(folders) > 2
                            else ''
                        )
                        ui.emit(
                            '人工待複判',
                            f"已輸出 {sum(r['images'] for r in exported)} 張："
                            + ', '.join(folders[:2])
                            + suffix,
                        )
                    if imported:
                        ui.emit('人工回流', f'已匯入 {imported} 張人工標籤')
                    for result in outcomes:
                        if result['status'].endswith('_ERROR'):
                            ui.emit('人工資料錯誤', result['error'])
            return outcomes
        finally:
            lock.__exit__(None, None, None)

    def close(self):
        self.watch.close()
        self.manual.close()
