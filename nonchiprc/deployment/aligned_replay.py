"""Frozen-manifest admission and date-controlled historical human review release."""

from collections import defaultdict
from datetime import date
from pathlib import Path

from common import digest, read, sha
from tri_contract import safe_child


class Admission:

    def __init__(self, data, config):
        option = config.get('aligned_replay')
        self.captures = None
        if not option:
            return
        path = safe_child(data, option['guard'])
        if sha(path) != option['guard_sha256']:
            raise ValueError('Aligned replay guard changed')
        value = read(path)
        if value.get('schema') != 1:
            raise ValueError('Invalid aligned replay guard')
        self.captures = value['captures']

    def accepts(self, meta, raw):
        if self.captures is None:
            return True
        entry = self.captures.get(meta['delivery_id'])
        return bool(
            entry
            and __import__('hashlib').sha256(raw).hexdigest() == entry['sha256']
        )


class Reviews:

    def __init__(self, context):
        self.context = context
        setting = context.settings['aligned_replay']
        path = safe_child(
            context.settings['data_root'], setting['reviews_index']
        )
        if sha(path) != setting['reviews_index_sha256']:
            raise ValueError('Aligned review index changed')
        self.index = read(path)['days']
        self.holdout = setting['holdout_start']
        with context.queue.connect() as db:
            db.execute(
                'CREATE TABLE IF NOT EXISTS aligned_review_days(day TEXT PRIMARY KEY,sha256 TEXT,images INTEGER)'
            )

    def status(self):
        done = {
            r[0]
            for r in self.context.queue.connect().execute(
                'SELECT day FROM aligned_review_days'
            )
        }
        return dict(
            next_review_day=next(
                (day for day in sorted(self.index) if day not in done), None
            ),
            released_days=sorted(done),
            available_days=sorted(self.index),
        )

    def release(self, day):
        date.fromisoformat(day)
        if day >= self.holdout or day not in self.index:
            raise ValueError('No eligible historical reviews for this day')
        item = self.index[day]
        path = Path(item['path'])
        if sha(path) != item['sha256']:
            raise ValueError('Historical reviews changed')
        db = self.context.queue.connect()
        prior = db.execute(
            'SELECT sha256 FROM aligned_review_days WHERE day=?', (day,)
        ).fetchone()
        if prior:
            if prior[0] != item['sha256']:
                raise ValueError('Already-released historical reviews changed')
            return dict(
                status='ALREADY_RELEASED', day=day, images=item['images']
            )
        expected = self.status()['next_review_day']
        if day != expected:
            raise ValueError(
                'Release reviews in order; next day is ' + str(expected)
            )
        rows = read(path)['records']
        groups = defaultdict(list)
        for row in rows:
            if row['confirmed_at'][:10] != day or row['timestamp'][
                :8
            ] >= self.holdout.replace('-', ''):
                raise ValueError(
                    'Historical label date is outside the aligned experiment'
                )
            if row['label'] not in {'OK', 'NG'}:
                raise ValueError('Unsupported historical truth label')
            groups[
                (row['product'], row['timestamp'], row['capture_token'])
            ].append(row)
        records = []
        waiting = []
        for (product, stamp, token), items in groups.items():
            matches = db.execute(
                'SELECT manifest,status FROM batches WHERE product=? AND acquired=?',
                (product, stamp),
            ).fetchall()
            if len(matches) != 1 or matches[0][1] != 'COMPLETED':
                waiting.append((product, stamp))
                continue
            manifest = Path(matches[0][0])
            meta = read(manifest)
            if (
                meta['delivery_id'] != token
                or meta['xml_sha256'] != items[0]['capture_xml_sha256']
            ):
                raise ValueError(
                    'Historical review does not match the completed acquisition'
                )
            snapshot = manifest.parent / 'source.xml'
            if sha(snapshot) != meta['xml_sha256']:
                raise ValueError('Immutable acquisition XML changed')
            labels = []
            for row in items:
                images = [
                    i
                    for i in meta['images']
                    if i['physical_component'] == row['physical_component']
                    and str(i['board']) == row['board']
                    and i['light'] == row['light']
                    and i['type'] == row['type']
                ]
                if len(images) != 1:
                    raise ValueError(
                        'Historical review image is absent from inference'
                    )
                image = images[0]
                if (
                    image.get('crop_metadata', {}).get('raw_sha256')
                    != row['raw_sha256']
                ):
                    raise ValueError(
                        'Historical raw image differs from inference provenance'
                    )
                if image['sha256'] != row['expected_crop_sha256']:
                    raise ValueError(
                        'Aligned crop differs from the old experiment; inspect preprocessing before review'
                    )
                labels.append(
                    dict(
                        physical_component=row['physical_component'],
                        board=row['board'],
                        type=row['type'],
                        light=row['light'],
                        image_sha256=image['sha256'],
                        label=row['label'],
                    )
                )
            confirmations = {r['confirmed_at'] for r in items}
            if len(confirmations) != 1:
                raise ValueError(
                    'Capture has inconsistent historical confirmation times'
                )
            received = next(iter(confirmations))
            semantic = dict(
                product=product,
                station=meta['station'],
                timestamp=stamp,
                capture_token=token,
                labels=sorted(
                    labels, key=lambda x: (x['physical_component'], x['light'])
                ),
            )
            records.append(
                dict(
                    semantic,
                    record_id=digest(['aligned-human-v1', day, semantic]),
                    received_at=received,
                    reference_id='aligned-history/' + day + '/' + token,
                    label_mode='explicit',
                    label_source='HUMAN',
                    rs_adapter='apl_manual',
                    source=str(path),
                    raw_sha256=item['sha256'],
                )
            )
        if waiting:
            raise ValueError(
                f'{len(waiting)} captures are not completed; finish AOI/inference before releasing {day}: {waiting[:3]}'
            )
        # One commit exposes the complete day's labels to 25; no partial day can
        # schedule an update while this command is still validating other rows.
        inserted = self.context.queue.insert_rs(records)
        with db:
            db.execute(
                'INSERT INTO aligned_review_days VALUES(?,?,?)',
                (day, item['sha256'], len(rows)),
            )
        return dict(
            status='HISTORICAL_REVIEWS_RELEASED',
            day=day,
            images=len(rows),
            records_inserted=inserted,
            next_review_day=self.status()['next_review_day'],
        )
