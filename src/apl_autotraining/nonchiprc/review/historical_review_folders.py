"""Historical simulation supplies folder labels and dates, never bypasses import."""

import json
from datetime import date
from pathlib import Path

from apl_autotraining.contracts.tri_contract import safe_child
from apl_autotraining.nonchiprc.deployment.common import read, sha


class Reference:

    def __init__(self, context):
        self.context = context
        setting = context.settings['aligned_replay']
        self.holdout = setting['holdout_start']
        path = safe_child(
            context.settings['data_root'], setting['reviews_index']
        )
        if sha(path) != setting['reviews_index_sha256']:
            raise ValueError('Historical folder reference index changed')
        self.days = read(path)['days']
        self.rows = {}
        for entry in self.days.values():
            source = Path(entry['path'])
            if sha(source) != entry['sha256']:
                raise ValueError('Historical folder reference changed')
            for row in read(source)['records']:
                self.add(row)
        late = path.parent / 'withheld_reviews.json'
        for row in read(late, {}).get('records', []):
            if row['confirmed_at'][:10] < self.holdout:
                raise ValueError('Invalid withheld review date')
            self.add(row)

    def add(self, row):
        key = (row['capture_token'], row['physical_component'], row['light'])
        if key in self.rows and self.rows[key] != row:
            raise ValueError('Conflicting historical folder reference')
        self.rows[key] = row

    def lookup(self, item):
        row = self.rows.get(
            (item['capture_token'], item['physical_component'], item['light'])
        )
        if not row:
            raise ValueError(
                'Sample is outside the aligned historical manifest'
            )
        if (
            row['product'],
            row['type'],
            row['board'],
            row['expected_crop_sha256'],
            row['capture_xml_sha256'],
        ) != (
            item['product'],
            item['type'],
            str(item['board']),
            item['image_sha256'],
            item['source_xml_sha256'],
        ):
            raise ValueError(
                'Historical reference does not match the exported sample'
            )
        return row

    def current_day(self):
        db = self.context.queue.connect()
        value = db.execute(
            "SELECT value FROM metadata WHERE key='manual_replay_clock'"
        ).fetchone()
        stamp = db.execute(
            "SELECT max(acquired) FROM batches WHERE status='COMPLETED'"
        ).fetchone()[0]
        captured = f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}' if stamp else ''
        return max(captured, value[0] if value else '')

    def available(self, row):
        return (
            row['confirmed_at'][:10] < self.holdout
            and row['confirmed_at'][:10] <= self.current_day()
        )

    def simulate_folders(self, manual, day):
        date.fromisoformat(day)
        if day not in self.days or day >= self.holdout:
            raise ValueError('No eligible historical review day')
        db = self.context.queue.connect()
        existing = db.execute(
            "SELECT value FROM metadata WHERE key='manual_replay_clock'"
        ).fetchone()
        if existing and day < existing[0]:
            raise ValueError('Historical review clock cannot move backwards')
        # Only images actually selected/exported by the sampler are classified.
        changes = []
        for batch, raw in manual.db.execute(
            'SELECT p.id,p.items FROM packets p JOIN open_packets o ON o.id=p.id'
        ):
            for item in json.loads(raw):
                if item['phase'] != 'review':
                    continue
                row = self.lookup(item)
                if row['confirmed_at'][:10] != day:
                    continue
                group = safe_child(
                    manual.root / batch,
                    item['product'] + '/' + item['component'],
                )
                found = [
                    (label, group / label / item['file'])
                    for label in ('待分類', 'OK', 'NG', '無法判定')
                    if (group / label / item['file']).is_file()
                ]
                if len(found) != 1:
                    raise ValueError(
                        'Sample must exist in exactly one folder before simulation'
                    )
                label, path = found[0]
                if sha(path) != item['image_sha256']:
                    raise ValueError('Review sample changed')
                if label == '無法判定':
                    continue
                if label in {'OK', 'NG'} and label != row['label']:
                    raise ValueError(
                        'Manual folder label differs from historical reference; it was not overwritten'
                    )
                if label == '待分類':
                    changes.append((path, group / row['label'] / item['file']))
        for source, destination in changes:
            source.rename(destination)
        with db:
            db.execute(
                "INSERT OR REPLACE INTO metadata VALUES('manual_replay_clock',?)",
                (day,),
            )
        # Wake only open batches. 25 still validates/imports their real folders.
        import time

        with manual.db:
            for (batch,) in manual.db.execute(
                'SELECT id FROM open_packets'
            ).fetchall():
                manual.db.execute(
                    'INSERT INTO folder_work(id,due) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET due=excluded.due,revision=revision+1,attempts=0',
                    (batch, time.time()),
                )
        return dict(
            status='FOLDERS_CLASSIFIED',
            day=day,
            images_moved=len(changes),
            feedback_inserted_by_simulator=0,
            next_step='25 imports OK/NG folders using the normal folder receiver',
        )
