"""Durable local work index. Immutable manifests and receipts remain recoverable."""

from pathlib import Path
import json
import os
import sqlite3
import time


class WorkQueue:

    def __init__(self, runtime):
        self.runtime = Path(runtime).resolve()
        self.path = self.runtime / 'state/work_queue.sqlite3'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = None
        self._pid = os.getpid()
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS batches(
                  batch_id TEXT PRIMARY KEY, product TEXT NOT NULL, acquired TEXT NOT NULL,
                  manifest TEXT NOT NULL, status TEXT NOT NULL, queued_at REAL NOT NULL,
                  retry_at REAL NOT NULL DEFAULT 0, detail TEXT);
                CREATE INDEX IF NOT EXISTS pending ON batches(status,retry_at,acquired,batch_id);
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);
                CREATE TABLE IF NOT EXISTS deliveries(path TEXT PRIMARY KEY,payload TEXT NOT NULL,pending INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS rs_records(record_id TEXT PRIMARY KEY,product TEXT NOT NULL,
                    received_at TEXT NOT NULL,payload TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS rs_product_time ON rs_records(product,received_at);
            """)
            columns = {
                r[1] for r in db.execute('PRAGMA table_info(deliveries)')
            }
            for name, definition in [
                ('status', "TEXT NOT NULL DEFAULT 'LEGACY'"),
                ('retry_at', 'REAL NOT NULL DEFAULT 0'),
            ]:
                if name not in columns:
                    db.execute(
                        'ALTER TABLE deliveries ADD COLUMN '
                        + name
                        + ' '
                        + definition
                    )
            db.execute(
                'CREATE INDEX IF NOT EXISTS delivery_due ON deliveries(pending,retry_at,path)'
            )
            batch_columns = {
                r[1] for r in db.execute('PRAGMA table_info(batches)')
            }
            if 'exported' not in batch_columns:
                db.execute(
                    'ALTER TABLE batches ADD COLUMN exported INTEGER NOT NULL DEFAULT 0'
                )
            db.execute(
                'CREATE INDEX IF NOT EXISTS batch_recovery ON batches(status,exported)'
            )
            db.execute(
                'CREATE TABLE IF NOT EXISTS batch_outbox(batch_id TEXT PRIMARY KEY,manifest TEXT NOT NULL)'
            )
            db.execute(
                """CREATE TRIGGER IF NOT EXISTS preserve_batch_index_delete AFTER DELETE ON batches
                BEGIN INSERT OR REPLACE INTO batch_outbox VALUES(old.batch_id,old.manifest); END"""
            )
            db.executescript("""
                CREATE INDEX IF NOT EXISTS batches_product_capture ON batches(product,acquired,status);
                CREATE INDEX IF NOT EXISTS batches_product_state_date ON batches(product,status,acquired);
                CREATE INDEX IF NOT EXISTS rs_capture_lookup ON rs_records(
                  product,json_extract(payload,'$.station'),json_extract(payload,'$.timestamp'));
                CREATE TABLE IF NOT EXISTS feedback_changes(batch_id TEXT PRIMARY KEY);
                CREATE TRIGGER IF NOT EXISTS feedback_batch_insert AFTER INSERT ON batches
                  BEGIN INSERT OR IGNORE INTO feedback_changes VALUES(new.batch_id); END;
                CREATE TRIGGER IF NOT EXISTS feedback_batch_update AFTER UPDATE OF status,manifest ON batches
                  WHEN new.status='COMPLETED' OR old.status='COMPLETED'
                  BEGIN INSERT OR IGNORE INTO feedback_changes VALUES(new.batch_id); END;
                CREATE TRIGGER IF NOT EXISTS feedback_batch_delete AFTER DELETE ON batches
                  BEGIN INSERT OR IGNORE INTO feedback_changes VALUES(old.batch_id); END;
                CREATE TRIGGER IF NOT EXISTS feedback_rs_insert AFTER INSERT ON rs_records
                  BEGIN INSERT OR IGNORE INTO feedback_changes SELECT batch_id FROM batches
                    WHERE product=new.product AND acquired=json_extract(new.payload,'$.timestamp')
                    AND status='COMPLETED'; END;
                CREATE TRIGGER IF NOT EXISTS feedback_rs_delete AFTER DELETE ON rs_records
                  BEGIN INSERT OR IGNORE INTO feedback_changes SELECT batch_id FROM batches
                    WHERE product=old.product AND acquired=json_extract(old.payload,'$.timestamp')
                    AND status='COMPLETED'; END;
                CREATE TRIGGER IF NOT EXISTS feedback_rs_update AFTER UPDATE ON rs_records
                  BEGIN INSERT OR IGNORE INTO feedback_changes SELECT batch_id FROM batches
                    WHERE status='COMPLETED' AND
                    ((product=old.product AND acquired=json_extract(old.payload,'$.timestamp')) OR
                     (product=new.product AND acquired=json_extract(new.payload,'$.timestamp'))); END;
            """)

    def connect(self):
        # A sqlite connection context commits/rolls back; it does not close.
        # Keep one connection per serial queue owner instead of repeatedly opening
        # WAL/SHM files and relying on cyclic garbage collection to release them.
        if os.getpid() != self._pid:
            self._connection = None
            self._pid = os.getpid()
        if self._connection is None:
            db = sqlite3.connect(self.path, timeout=30)
            try:
                db.execute('PRAGMA busy_timeout=30000')
                mode = db.execute('PRAGMA journal_mode').fetchone()[0]
                if mode.lower() != 'wal':
                    db.execute('PRAGMA journal_mode=WAL')
            except BaseException:
                db.close()
                raise
            self._connection = db
        return self._connection

    def close(self):
        db, self._connection = self._connection, None
        if db is not None:
            db.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def import_existing(self):
        with self.connect() as db:
            # Repair a receiver exit between staging-directory commit and enqueue,
            # including when a prior process already performed the initial import.
            migrate = not db.execute(
                "SELECT 1 FROM metadata WHERE key='v5_batch_index'"
            ).fetchone()
            paths = (
                (self.runtime / 'batches').glob('*/manifest.json')
                if migrate
                else (
                    Path(r[0])
                    for r in db.execute(
                        'SELECT manifest FROM batch_outbox'
                    ).fetchall()
                )
            )
            from storage_io import read

            for path in paths:
                if not path.is_file():
                    continue
                if db.execute(
                    'SELECT 1 FROM batches WHERE batch_id=?',
                    (path.parent.name,),
                ).fetchone():
                    db.execute(
                        'DELETE FROM batch_outbox WHERE batch_id=?',
                        (path.parent.name,),
                    )
                    continue
                meta = read(path)
                job = self.runtime / 'state/jobs' / (meta['batch_id'] + '.json')
                state = read(job, {})
                db.execute(
                    """INSERT OR IGNORE INTO batches
                    (batch_id,product,acquired,manifest,status,queued_at,retry_at,detail) VALUES(?,?,?,?,?,?,0,NULL)""",
                    (
                        meta['batch_id'],
                        meta['product'],
                        meta['timestamp'],
                        str(path.resolve()),
                        state.get('status', 'QUEUED'),
                        time.time(),
                    ),
                )
                db.execute(
                    'DELETE FROM batch_outbox WHERE batch_id=?',
                    (meta['batch_id'],),
                )
            db.execute("INSERT OR IGNORE INTO metadata VALUES('imported','1')")
            db.execute(
                "INSERT OR IGNORE INTO metadata VALUES('v5_batch_index','1')"
            )

    def prepare_enqueue(self, batch_id, path):
        with self.connect() as db:
            db.execute(
                'INSERT OR REPLACE INTO batch_outbox VALUES(?,?)',
                (batch_id, str(Path(path).resolve())),
            )

    def enqueue(self, meta, path):
        with self.connect() as db:
            inserted = db.execute(
                """INSERT OR IGNORE INTO batches
                       (batch_id,product,acquired,manifest,status,queued_at,retry_at,detail) VALUES(?,?,?,?,?,?,0,NULL)""",
                (
                    meta['batch_id'],
                    meta['product'],
                    meta['timestamp'],
                    str(Path(path).resolve()),
                    'QUEUED',
                    time.time(),
                ),
            ).rowcount
            db.execute(
                'DELETE FROM batch_outbox WHERE batch_id=?', (meta['batch_id'],)
            )
        return inserted

    def mark_exported(self, batch_id):
        with self.connect() as db:
            db.execute(
                'UPDATE batches SET exported=1 WHERE batch_id=?', (batch_id,)
            )

    def update_batch_status(
        self, batch_id, status, detail=None, retry_seconds=0
    ):
        with self.connect() as db:
            db.execute(
                'UPDATE batches SET status=?,detail=?,retry_at=? WHERE batch_id=?',
                (
                    status,
                    json.dumps(detail),
                    time.time() + retry_seconds if retry_seconds else 0,
                    batch_id,
                ),
            )

    def manifests(self, *, pending=False, product=None):
        where, values = [], []
        if pending:
            where.append(
                "status IN ('QUEUED','WAITING_MODELS') AND retry_at<=?"
            )
            values.append(time.time())
        if product:
            where.append('product=?')
            values.append(product)
        query = 'SELECT manifest FROM batches' + (
            ' WHERE ' + ' AND '.join(where) if where else ''
        )
        with self.connect() as db:
            rows = db.execute(
                query + ' ORDER BY acquired,batch_id', values
            ).fetchall()
        return [Path(row[0]) for row in rows]

    def wake_waiting_models(self, product):
        with self.connect() as db:
            db.execute(
                "UPDATE batches SET retry_at=0 WHERE product=? AND status='WAITING_MODELS'",
                (product,),
            )

    def products(self):
        with self.connect() as db:
            return [
                r[0]
                for r in db.execute(
                    'SELECT DISTINCT product FROM batches ORDER BY product'
                )
            ]

    def counts(self):
        with self.connect() as db:
            return dict(
                db.execute(
                    'SELECT status,count(*) FROM batches GROUP BY status'
                )
            )

    def has_revision(self, meta, batch_id):
        with self.connect() as db:
            rows = db.execute(
                'SELECT batch_id,manifest FROM batches WHERE product=? AND acquired=?',
                (meta['product'], meta['timestamp']),
            ).fetchall()
        return any(
            other != batch_id
            and json.loads(Path(path).read_text(encoding='utf-8-sig'))[
                'station'
            ]
            == meta['station']
            for other, path in rows
        )

    def delivery(self, path):
        with self.connect() as db:
            row = db.execute(
                'SELECT payload FROM deliveries WHERE path=?', (path,)
            ).fetchone()
        return json.loads(row[0]) if row else {}

    def put_delivery(self, path, payload):
        panel = payload.get('panel', {})
        receipt = payload.get('receipt', {})
        status = receipt.get('status', 'LEGACY')
        pending = (
            status.startswith('WAITING_')
            if receipt
            else bool(
                panel.get('signature')
                and not panel.get('batch_id')
                and not panel.get('skip_completed')
            )
        )
        encoded = json.dumps(payload, ensure_ascii=False)
        with self.connect() as db:
            db.execute(
                """INSERT INTO deliveries(path,payload,pending,status,retry_at) VALUES(?,?,?,?,?)
                ON CONFLICT(path) DO UPDATE SET payload=excluded.payload,pending=excluded.pending,
                status=excluded.status,retry_at=excluded.retry_at
                WHERE deliveries.payload!=excluded.payload OR deliveries.pending!=excluded.pending
                  OR deliveries.status!=excluded.status OR deliveries.retry_at!=excluded.retry_at""",
                (
                    path,
                    encoded,
                    int(pending),
                    status,
                    receipt.get('retry_at', 0),
                ),
            )

    def pending_deliveries(self, *, limit=None, due=False):
        with self.connect() as db:
            query = 'SELECT path FROM deliveries WHERE pending=1'
            args = []
            if due:
                query += ' AND retry_at<=?'
                args.append(time.time())
            query += ' ORDER BY retry_at,path'
            if limit is not None:
                query += ' LIMIT ?'
                args.append(limit)
            return [Path(r[0]) for r in db.execute(query, args)]

    def receiving_count(self):
        with self.connect() as db:
            return db.execute(
                'SELECT count(*) FROM deliveries WHERE pending=1'
            ).fetchone()[0]

    def insert_rs(self, records):
        with self.connect() as db:
            cursor = db.executemany(
                'INSERT OR IGNORE INTO rs_records VALUES(?,?,?,?)',
                [
                    (
                        r['record_id'],
                        r['product'],
                        r['received_at'],
                        json.dumps(r, ensure_ascii=False),
                    )
                    for r in records
                ],
            )
            inserted = (
                cursor.rowcount
            )  # Exclude durable notification-trigger writes.
        return inserted

    def rs_records(self, product=None, cutoff=None):
        where, values = [], []
        if product:
            where.append('product=?')
            values.append(product)
        if cutoff:
            where.append('received_at<=?')
            values.append(cutoff)
        query = 'SELECT record_id,payload FROM rs_records' + (
            ' WHERE ' + ' AND '.join(where) if where else ''
        )
        with self.connect() as db:
            return {
                key: json.loads(payload)
                for key, payload in db.execute(query, values)
            }

    def rs_count(self):
        with self.connect() as db:
            return db.execute('SELECT count(*) FROM rs_records').fetchone()[0]

    def has_ready(self):
        with self.connect() as db:
            return bool(
                db.execute(
                    "SELECT 1 FROM batches WHERE status='QUEUED' OR "
                    "(status='WAITING_MODELS' AND retry_at<=?) LIMIT 1",
                    (time.time(),),
                ).fetchone()
            )
