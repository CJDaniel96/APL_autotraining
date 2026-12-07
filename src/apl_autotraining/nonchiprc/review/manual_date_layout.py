"""Operator folders by capture date/product; packet provenance stays hidden."""

import csv
import json
import re
import shutil
import uuid
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from apl_autotraining.contracts.tri_contract import safe_child
from apl_autotraining.nonchiprc.deployment.common import sha

CLASSES = ('待分類', 'OK', 'NG', '無法判定')


class DateLayout:

    def __init__(self, manual):
        self.manual = manual
        self.root = manual.root
        self.state = manual.state
        self.db = manual.db
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS date_packets(id TEXT PRIMARY KEY);
          CREATE TABLE IF NOT EXISTS date_locations(
            sample_id TEXT PRIMARY KEY,packet TEXT NOT NULL,day TEXT NOT NULL,
            product TEXT NOT NULL,file TEXT NOT NULL,UNIQUE(day,product,file));
          CREATE INDEX IF NOT EXISTS date_scope ON date_locations(day,product,packet);
          CREATE INDEX IF NOT EXISTS date_packet ON date_locations(packet);
        """)

    def packet_path(self, batch):
        return safe_child(self.state / 'packets', batch)

    def group(self, item):
        return safe_child(
            self.root, item['production_date'] + '/' + item['product']
        )

    def dated(self, batch):
        return bool(
            self.db.execute(
                'SELECT 1 FROM date_packets WHERE id=?', (batch,)
            ).fetchone()
        )

    def filename(self, item):
        date.fromisoformat(item['production_date'])

        def clean(value, limit):
            value = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', '-', str(value)).strip(
                ' .'
            )
            return (value or 'NA')[:limit].rstrip(' .')

        stamp = clean(item['capture_time'], 20)
        # Capture timestamps normally use YYYYMMDDHHMMSS. Sorting groups the
        # same component/acquisition together across different light images.
        board = item.get('board_sn') or item['board']
        return (
            '__'.join(
                (
                    clean(item['physical_component'], 24),
                    stamp,
                    clean(board, 24),
                    clean(item['light'], 16),
                    item['sample_id'][:24],
                )
            )
            + Path(item['file']).suffix.lower()
        )

    def stage(self, batch, items, *, legacy=False):
        from apl_autotraining.nonchiprc.review.manual_review import FIELDS

        folder = self.state / (batch + '.staging')
        folder.mkdir()
        updated = []
        for raw in items:
            item = dict(raw)
            item['file'] = self.filename(item)
            if legacy:
                original = safe_child(
                    self.root / batch, raw['product'] + '/' + raw['component']
                )
                copies = [
                    (label, original / label / raw['file'])
                    for label in CLASSES
                    if (original / label / raw['file']).is_file()
                ]
                if len(copies) != 1:
                    raise ValueError(
                        'Legacy sample must have exactly one classification: '
                        + raw['sample_id']
                    )
                label, source = copies[0]
            else:
                label, source = '待分類', Path(item['source_image'])
            if sha(source) != item['image_sha256']:
                raise ValueError('Review image changed before date export')
            group = safe_child(
                folder, item['production_date'] + '/' + item['product']
            )
            target = group / label / item['file']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if sha(target) != item['image_sha256']:
                raise ValueError('Date review export hash mismatch')
            updated.append(item)
        manifest = folder / 'manifest.csv'
        with manifest.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(updated)
        return folder, updated, sha(manifest)

    def index(self, batch, items):
        self.db.execute('INSERT INTO date_packets VALUES(?)', (batch,))
        self.db.executemany(
            'INSERT INTO date_locations VALUES(?,?,?,?,?)',
            [
                (
                    i['sample_id'],
                    batch,
                    i['production_date'],
                    i['product'],
                    i['file'],
                )
                for i in items
            ],
        )

    def promote(self, batch, stage, items):
        # Provenance commits before any visible file. Recovery accepts a human
        # move that happened after an earlier partial promotion without resetting it.
        for item in items:
            group = self.group(item)
            for label in CLASSES:
                (group / label).mkdir(parents=True, exist_ok=True)
            found = [
                group / label / item['file']
                for label in CLASSES
                if (group / label / item['file']).is_file()
            ]
            if len(found) > 1:
                raise ValueError(
                    'Duplicate date-review classification: ' + item['sample_id']
                )
            if found:
                if sha(found[0]) != item['image_sha256']:
                    raise ValueError('Existing date review image changed')
                continue
            source_group = safe_child(
                stage, item['production_date'] + '/' + item['product']
            )
            copies = [
                (label, source_group / label / item['file'])
                for label in CLASSES
                if (source_group / label / item['file']).is_file()
            ]
            if len(copies) != 1:
                raise ValueError(
                    'Incomplete staged date-review image: ' + item['sample_id']
                )
            label, source = copies[0]
            if sha(source) != item['image_sha256']:
                raise ValueError('Staged date review image changed')
            source.rename(group / label / item['file'])
        target = self.packet_path(batch)
        target.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(target)
        self.archive_legacy(batch)

    def archive_legacy(self, batch):
        old = safe_child(self.root, batch)
        if old.exists():
            target = safe_child(self.state / 'legacy_packets', batch)
            target.parent.mkdir(parents=True, exist_ok=True)
            old.rename(target)

    def publish(self, items):
        unique = {
            i['sample_id']: i
            for i in items
            if not self.db.execute(
                'SELECT 1 FROM exported WHERE id=?', (i['sample_id'],)
            ).fetchone()
        }
        if not unique:
            return dict(status='NO_NEW_SAMPLES', images=0)
        batch = (
            'batch_'
            + datetime.now().strftime('%Y%m%d_%H%M%S')
            + '_'
            + uuid.uuid4().hex[:6]
        )
        stage, items, checksum = self.stage(batch, list(unique.values()))
        with self.db:
            self.db.execute(
                'INSERT INTO packets VALUES(?,?,?)',
                (batch, checksum, json.dumps(items, ensure_ascii=False)),
            )
            self.db.execute('INSERT INTO open_packets VALUES(?)', (batch,))
            self.db.executemany(
                'INSERT INTO exported VALUES(?,?)',
                [(i['sample_id'], batch) for i in items],
            )
            self.index(batch, items)
        self.promote(batch, stage, items)
        return dict(
            status='EXPORTED',
            batch=str(self.packet_path(batch)),
            images=len(items),
            folders=sorted({str(self.group(i)) for i in items}),
            buckets=dict(Counter(i['sampling_bucket'] for i in items)),
        )

    def recover(self):
        for stage in self.state.glob('batch_*.staging'):
            batch = stage.name[: -len('.staging')]
            if not self.dated(batch):
                continue
            row = self.db.execute(
                'SELECT manifest_sha,items FROM packets WHERE id=?', (batch,)
            ).fetchone()
            if sha(stage / 'manifest.csv') != row[0]:
                raise ValueError('Changed staged date manifest')
            self.promote(batch, stage, json.loads(row[1]))
        # One migration, under the operator lock. Never revisit years of migrated
        # metadata during normal resident polls or subsequent service restarts.
        if self.db.execute(
            "SELECT 1 FROM settings WHERE key='date_layout_migrated_v1'"
        ).fetchone():
            return
        while True:
            row = self.db.execute(
                'SELECT p.id,p.manifest_sha,p.items FROM packets p LEFT JOIN date_packets d ON d.id=p.id WHERE d.id IS NULL LIMIT 1'
            ).fetchone()
            if not row:
                break
            batch, checksum, raw = row
            old = safe_child(self.root, batch)
            if sha(old / 'manifest.csv') != checksum:
                raise ValueError('Changed legacy manifest; migration stopped')
            stage, items, checksum = self.stage(
                batch, json.loads(raw), legacy=True
            )
            with self.db:
                self.db.execute(
                    'UPDATE packets SET manifest_sha=?,items=? WHERE id=?',
                    (checksum, json.dumps(items, ensure_ascii=False), batch),
                )
                self.index(batch, items)
            self.promote(batch, stage, items)
        # A crash after promotion may leave the old visible folder unarchived.
        for old in self.root.glob('batch_*'):
            if old.is_dir() and self.dated(old.name):
                self.archive_legacy(old.name)
        with self.db:
            self.db.execute(
                "INSERT INTO settings VALUES('date_layout_migrated_v1','1')"
            )

    def affected(self, path):
        try:
            parts = Path(path).resolve().relative_to(self.root).parts
        except ValueError:
            return []
        if len(parts) != 4 or parts[2] not in CLASSES:
            return []
        # Point lookup on an event filename, independent of archived day count.
        return [
            row[0]
            for row in self.db.execute(
                'SELECT packet FROM date_locations WHERE day=? AND product=? AND file=?',
                (parts[0], parts[1], parts[3]),
            )
        ]

    def import_scope(self, path):
        try:
            parts = Path(path).resolve().relative_to(self.root).parts
        except ValueError:
            return None
        if len(parts) > 2 or (parts and parts[0].startswith('.')):
            return None
        if parts:
            try:
                date.fromisoformat(parts[0])
            except ValueError:
                return None
        sql = 'SELECT DISTINCT l.packet FROM date_locations l JOIN open_packets o ON o.id=l.packet'
        values = []
        if parts:
            sql += ' WHERE l.day=?'
            values.append(parts[0])
        if len(parts) == 2:
            sql += ' AND l.product=?'
            values.append(parts[1])
        batches = [r[0] for r in self.db.execute(sql, values)]
        results = [
            self.manual.import_packet(self.packet_path(batch))
            for batch in batches
        ]
        return dict(
            status='IMPORTED',
            folder=str(path),
            packets_checked=len(results),
            feedback_records_inserted=sum(
                r['feedback_records_inserted'] for r in results
            ),
        )
