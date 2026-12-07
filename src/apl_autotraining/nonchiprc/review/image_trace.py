"""Rebuildable, on-demand image lookup; never changes prediction/feedback state."""

import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import inside
from apl_autotraining.storage.storage_io import read


def refresh(root):
    root = Path(root).resolve()
    path = inside(root, root / 'runtime/storage/image_trace.sqlite3')
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    try:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS batches(batch_id TEXT PRIMARY KEY, signature TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS images(image_id TEXT PRIMARY KEY,batch_id TEXT NOT NULL,
                product TEXT NOT NULL,date TEXT NOT NULL,component TEXT NOT NULL,
                filename TEXT NOT NULL,sha256 TEXT NOT NULL,details TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS lookup ON images(product,date,component);
            CREATE INDEX IF NOT EXISTS image_sha ON images(sha256);
        """)
        rebuilt = 0
        for manifest in (root / 'runtime/batches').glob('*/manifest.json'):
            receipt = root / 'results' / (manifest.parent.name + '.json')
            stamp = (
                lambda p: (p.stat().st_size, p.stat().st_mtime_ns)
                if p.exists()
                else None
            )
            signature = json.dumps([stamp(manifest), stamp(receipt)])
            previous = db.execute(
                'SELECT signature FROM batches WHERE batch_id=?',
                (manifest.parent.name,),
            ).fetchone()
            if previous and previous[0] == signature:
                continue
            meta = read(manifest)
            saved = read(receipt, {})
            predictions = defaultdict(list)
            for prediction in saved.get('predictions', []):
                predictions[
                    (prediction['component'], prediction['image_sha256'])
                ].append(prediction)
            entries = []
            for image in meta['images']:
                snapshot = inside(
                    root, manifest.parent / image['snapshot_relative']
                )
                choices = predictions.get(
                    (image['component'], image['sha256']), []
                )
                selected = next(
                    (
                        r
                        for r in choices
                        if r.get('source_image_path')
                        and Path(r['source_image_path']).resolve() == snapshot
                    ),
                    choices[0] if len(choices) == 1 else None,
                )
                details = dict(
                    product=meta['product'],
                    production_date=meta['production_date'],
                    timestamp=meta['timestamp'],
                    station=meta['station'],
                    rs_station=meta['rs_station'],
                    component=image['component'],
                    physical_component=image['physical_component'],
                    board=image['board'],
                    filename=image['original_name'],
                    sha256=image['sha256'],
                    historical_image=str(snapshot),
                    original_source=image['source'],
                    original_xml=meta['xml'],
                    saved_xml=str(manifest.parent / 'source.xml'),
                    receipt=str(receipt),
                    batch_id=meta['batch_id'],
                    original_prediction=selected,
                )
                identity = hashlib.sha256(
                    (
                        meta['batch_id'] + '\0' + image['snapshot_relative']
                    ).encode()
                ).hexdigest()
                entries.append(
                    (
                        identity,
                        meta['batch_id'],
                        meta['product'],
                        meta['production_date'],
                        image['component'],
                        image['original_name'],
                        image['sha256'],
                        json.dumps(details, ensure_ascii=False),
                    )
                )
            if signature != json.dumps([stamp(manifest), stamp(receipt)]):
                continue  # A live receiver/worker is committing; refresh this batch next lookup.
            with db:
                db.execute(
                    'DELETE FROM images WHERE batch_id=?', (meta['batch_id'],)
                )
                db.executemany(
                    'INSERT INTO images VALUES(?,?,?,?,?,?,?,?)', entries
                )
                db.execute(
                    'INSERT OR REPLACE INTO batches VALUES(?,?)',
                    (meta['batch_id'], signature),
                )
            rebuilt += 1
        count = db.execute('SELECT COUNT(*) FROM images').fetchone()[0]
        return dict(index=str(path), images=count, refreshed_batches=rebuilt)
    finally:
        db.close()


def rs_evidence(root):
    database = Path(root) / 'runtime/state/work_queue.sqlite3'
    records = []
    if database.exists():
        db = sqlite3.connect(
            database.as_uri() + '?mode=ro', uri=True, timeout=10
        )
        try:
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rs_records'"
            ).fetchone():
                records = [
                    json.loads(r[0])
                    for r in db.execute('SELECT payload FROM rs_records')
                ]
        finally:
            db.close()
    else:
        records = list(
            read(Path(root) / 'runtime/state/rs_records.json', {}).values()
        )
    result = defaultdict(list)
    for row in records:
        result[(row['product'], row['station'], row['timestamp'])].append(row)
    return result


def find(
    root,
    *,
    product=None,
    date=None,
    component=None,
    name=None,
    sha256=None,
    limit=50,
    verify=False,
):
    root = Path(root).resolve()
    summary = refresh(root)
    clauses, values = [], []
    for key, value in [
        ('product', product),
        ('date', date),
        ('component', component),
        ('sha256', sha256),
    ]:
        if value:
            clauses.append(f'{key}=?')
            values.append(value)
    if name:
        clauses.append('instr(filename,?)>0')
        values.append(name)
    if not 1 <= int(limit) <= 10000:
        raise ValueError('limit must be between 1 and 10000')
    db = sqlite3.connect(summary['index'])
    try:
        query = 'SELECT details FROM images' + (
            ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        )
        matches = db.execute(
            query + ' ORDER BY date,filename,image_id LIMIT ?',
            values + [int(limit)],
        ).fetchall()
    finally:
        db.close()
    evidence = rs_evidence(root)
    results = []
    for (data,) in matches:
        row = json.loads(data)
        candidates = evidence.get(
            (row['product'], row['rs_station'], row['timestamp']), []
        )
        row['rs_records'] = candidates
        row['ground_truth'] = (
            'CONFLICT'
            if len(candidates) > 1
            else 'PENDING_RS'
            if not candidates
            else 'NG'
            if (row['physical_component'], row['board'])
            in {tuple(p) for p in candidates[0]['ng']}
            else 'OK'
        )
        path = Path(row['historical_image'])
        row['historical_image_exists'] = path.is_file()
        if verify:
            from apl_autotraining.nonchiprc.deployment.common import sha

            row['historical_image_checksum_matches'] = (
                path.is_file() and sha(path) == row['sha256']
            )
        results.append(row)
    return dict(
        status='COMPLETED',
        **summary,
        matches=results,
        note='Original prediction and current RS are displayed separately; no inference or update executed.',
    )
