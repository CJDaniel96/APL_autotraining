"""Publication-driven weight retention. No timer, image scans or GPU work.

Only .bicov payloads registered by this deployment are eligible. Catalogued
hard-link names are retired incrementally; unknown links fail closed. Registry,
threshold and provenance metadata are never edited by cleanup.
"""

import json
import math
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    LockBusy,
    inside,
    now,
    singleton,
)
from apl_autotraining.storage.storage_io import read


def options(context):
    raw = context.settings.get('model_retention', {})
    value = dict(enabled=False, max_files_per_pass=20, budget_seconds=2.0)
    value.update(raw)
    if type(value['enabled']) is not bool:
        raise ValueError('model_retention.enabled must be boolean')
    if (
        type(value['max_files_per_pass']) is not int
        or not 1 <= value['max_files_per_pass'] <= 100
    ):
        raise ValueError('model_retention.max_files_per_pass must be 1..100')
    if (
        not math.isfinite(float(value['budget_seconds']))
        or not 0 < float(value['budget_seconds']) <= 5
    ):
        raise ValueError('model_retention.budget_seconds must be >0 and <=5')
    return value


def connect(root):
    path = Path(root) / 'runtime/state/model_retention.sqlite3'
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=0.1)
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript("""
      CREATE TABLE IF NOT EXISTS publications(job TEXT PRIMARY KEY, product TEXT, at TEXT);
      CREATE TABLE IF NOT EXISTS rounds(product TEXT, component TEXT, number INTEGER,
        PRIMARY KEY(product,component));
      CREATE TABLE IF NOT EXISTS versions(key TEXT PRIMARY KEY, product TEXT, component TEXT,
        backend TEXT, version TEXT, baseline INTEGER, marked_round INTEGER, eligible INTEGER DEFAULT 0,
        checked REAL DEFAULT 0, status TEXT, metadata TEXT);
      CREATE INDEX IF NOT EXISTS version_component ON versions(product,component);
      CREATE INDEX IF NOT EXISTS version_eligible ON versions(eligible,checked);
      CREATE TABLE IF NOT EXISTS roots(path TEXT PRIMARY KEY, registry_stamp TEXT);
      CREATE TABLE IF NOT EXISTS links(path TEXT PRIMARY KEY, key TEXT, dev TEXT, ino TEXT,
        size INTEGER, mtime INTEGER, removed INTEGER DEFAULT 0);
      CREATE INDEX IF NOT EXISTS link_key ON links(key,removed);
      CREATE INDEX IF NOT EXISTS link_identity ON links(dev,ino,removed);
      CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, at TEXT, key TEXT, path TEXT,
        status TEXT, payload_bytes INTEGER, detail TEXT);
    """)
    return db


def key_for(product, component, backend, version):
    return json.dumps(
        [product, component, backend, version],
        ensure_ascii=False,
        separators=(',', ':'),
    )


def safe_weight(root, path):
    root = Path(root).resolve()
    path = Path(os.path.abspath(path))
    path.relative_to(root / 'runtime')
    resolved = path.resolve()
    resolved.relative_to(root / 'runtime')
    if path.suffix.lower() != '.bicov':
        raise ValueError('Retention only removes formal .bicov payloads')
    for node in [path, *path.parents]:
        if node == root:
            break
        if node.is_symlink() or (
            node.exists()
            and getattr(node.lstat(), 'st_file_attributes', 0) & 0x400
        ):
            raise ValueError('Retention refuses junctions or symbolic links')
    return path


def units(model_root, data=None):
    model_root = Path(model_root).resolve()
    data = (
        read(model_root / 'model_registry.json', {}) if data is None else data
    )
    for unit in data.get('models', {}).values():
        identity = unit['identity']
        for index, version in enumerate(unit.get('versions', [])):
            yield (
                key_for(
                    identity['product'],
                    identity['component'],
                    unit['backend'],
                    version['version_id'],
                ),
                unit,
                index,
                version,
                model_root / version['model_path'],
            )


def catalog_root(root, model_root):
    """Run once per snapshot/publication, using the existing registry; no tree scan."""
    with closing(connect(root)) as db, db:
        registry = Path(model_root).resolve() / 'model_registry.json'
        try:
            info = registry.stat()
        except FileNotFoundError:
            return
        stamp = json.dumps([info.st_size, info.st_mtime_ns, info.st_ino])
        previous = db.execute(
            'SELECT registry_stamp FROM roots WHERE path=?', (str(registry),)
        ).fetchone()
        if previous and previous[0] == stamp:
            return
        for key, unit, index, version, path in units(model_root):
            identity = unit['identity']
            db.execute(
                'INSERT OR IGNORE INTO versions(key,product,component,backend,version,baseline,metadata,status) VALUES(?,?,?,?,?,?,?,?)',
                (
                    key,
                    identity['product'],
                    identity['component'],
                    unit['backend'],
                    version['version_id'],
                    int(index == 0),
                    json.dumps(version, ensure_ascii=False),
                    'CATALOGUED'
                    if path.suffix.lower() == '.bicov'
                    else 'PRESERVED_UNSUPPORTED_FORMAT',
                ),
            )
            if path.suffix.lower() != '.bicov':
                continue  # Other backend artifact formats are preserved, never guessed.
            path = safe_weight(root, path)
            try:
                info = path.stat()
            except FileNotFoundError:
                continue  # A retired payload may already have been collected.
            db.execute(
                'INSERT OR REPLACE INTO links VALUES(?,?,?,?,?,?,0)',
                (
                    str(path),
                    key,
                    str(info.st_dev),
                    str(info.st_ino),
                    info.st_size,
                    info.st_mtime_ns,
                ),
            )
        db.execute(
            'INSERT OR REPLACE INTO roots VALUES(?,?)', (str(registry), stamp)
        )


def catalog_alias(root, source, target):
    """Register retention links created by the optional generation archive tool."""
    if Path(source).suffix.lower() != '.bicov':
        return
    if not (Path(root) / 'runtime/state/model_retention.sqlite3').exists():
        return
    with closing(connect(root)) as db, db:
        row = db.execute(
            'SELECT key FROM links WHERE path=?', (str(Path(source).resolve()),)
        ).fetchone()
        if row:
            target = safe_weight(root, target)
            info = target.stat()
            db.execute(
                'INSERT OR REPLACE INTO links VALUES(?,?,?,?,?,?,0)',
                (
                    str(target),
                    row[0],
                    str(info.st_dev),
                    str(info.st_ino),
                    info.st_size,
                    info.st_mtime_ns,
                ),
            )


def configs(context):
    paths = {context.root / 'config/production_ks.json'}
    paths.update((context.root / 'config/products').glob('*.json'))
    for spec in context.settings.get('products', {}).values():
        paths.add(
            inside(context.root, context.root / spec['production_config'])
        )
    paths.update((context.state / 'candidate_configs').glob('*.json'))
    from apl_autotraining.nonchiprc.training.update_job_index import (
        request_index,
    )

    for request_path, request in request_index(
        context, context.state / 'activation_requests'
    ).jobs(active_only=True):
        if request.get('status') in {'QUEUED', 'STARTED'}:
            paths.add(Path(request['config']))
    return paths


def model_root(config):
    raw = read(config)
    if raw is None:
        raise ValueError('Missing live/recovery configuration: ' + str(config))
    path = Path(raw['paths']['model_root'])
    return (
        path if path.is_absolute() else Path(config).parent / path
    ).resolve()


def protected(context, db, *, product=None):
    keys = set()
    prefixes = []
    owner = getattr(context, '_owner', context)
    cache = getattr(owner, '_retention_role_cache', None)
    if cache is None:
        cache = owner._retention_role_cache = {}

    def registry(path):
        registry_path = Path(path) / 'model_registry.json'
        try:
            info = registry_path.stat()
            stamp = (info.st_size, info.st_mtime_ns, info.st_ino)
        except FileNotFoundError:
            stamp = None
        previous = cache.get(str(registry_path))
        if previous and previous[0] == stamp:
            keys.update(previous[1])
            return
        data = read(registry_path, {})
        roles = set()
        for key, unit, index, version, _ in units(path, data):
            pending = {
                str(s.get('pending_candidate_version'))
                for s in data.get('adaptations', {}).values()
                if s.get('pending_candidate_version')
                and s.get('identity') == unit['identity']
            }
            if (
                index == 0
                or version['version_id']
                in {unit.get('active_version'), unit.get('candidate_version')}
                | pending
            ):
                roles.add(key)
        cache[str(registry_path)] = (stamp, roles)
        keys.update(roles)

    for config in configs(context):
        raw = read(config)
        if raw is None:
            raise ValueError(
                'Missing live product configuration: ' + str(config)
            )
        if product is None or raw.get('product') == product:
            registry(model_root(config))
    from apl_autotraining.nonchiprc.training.update_job_index import for_context

    for path, job in for_context(context).jobs(
        status=[
            'PREPARING',
            'RUNNING',
            'READY',
            'PUBLISHING',
            'INTERRUPTED',
            'FAILED',
        ]
    ):
        if product is not None and job.get('product') not in {None, product}:
            continue
        # Failed jobs retain recovery evidence, including manually recoverable work.
        if job['status'] in {
            'PREPARING',
            'RUNNING',
            'READY',
            'PUBLISHING',
            'INTERRUPTED',
            'FAILED',
        }:
            prefixes.append(
                str(inside(context.root, Path(job['directory']))) + os.sep
            )
            if job.get('base_model_root'):
                prefixes.append(
                    str(inside(context.root, Path(job['base_model_root'])))
                    + os.sep
                )
            for name in job.get('validation', {}).get('artifacts', {}):
                row = db.execute(
                    'SELECT key FROM links WHERE path=?',
                    (str(Path(name).resolve()),),
                ).fetchone()
                if row:
                    keys.add(row[0])
    queue = context.runtime / 'state/work_queue.sqlite3'
    if queue.exists():
        with closing(
            sqlite3.connect(queue.as_uri() + '?mode=ro', uri=True, timeout=0.1)
        ) as connection:
            query = "SELECT batch_id FROM batches WHERE status!='COMPLETED'"
            ids = [
                r[0]
                for r in connection.execute(
                    query + (' AND product=?' if product else ''),
                    (product,) if product else (),
                )
            ]
        for identifier in ids:
            saved = read(
                context.state / 'inference_context' / (identifier + '.json'), {}
            )
            if saved:
                path = inside(context.root, saved['config'])
                registry(model_root(path))
    return keys, prefixes


def publication(context, job):
    if not options(context)['enabled'] or job['status'] not in {
        'PUBLISHED',
        'CANDIDATE_READY',
    }:
        return
    started = time.perf_counter()
    from apl_autotraining.nonchiprc.deployment.common import atomic

    receipt = (
        context.state / 'model_retention_publications' / (job['id'] + '.json')
    )
    with closing(connect(context.root)) as db:
        seen = db.execute(
            'SELECT 1 FROM publications WHERE job=?', (job['id'],)
        ).fetchone()
    if seen:
        atomic(
            receipt,
            dict(
                status='CATALOGUED',
                job=job['id'],
                recovered_receipt=True,
                at=now(),
            ),
        )
        return
    root = (
        model_root(Path(job['stage_config']))
        if job.get('stage_config')
        else context.production().model_root
    )
    catalog_root(context.root, root)
    touched = job.get('feedback_components', [])
    with closing(connect(context.root)) as db, db:
        if db.execute(
            'SELECT 1 FROM publications WHERE job=?', (job['id'],)
        ).fetchone():
            return
        protected_keys, _ = protected(context, db, product=context.product)
        for component in touched:
            row = db.execute(
                'SELECT number FROM rounds WHERE product=? AND component=?',
                (context.product, component),
            ).fetchone()
            number = (row[0] if row else 0) + 1
            db.execute(
                'INSERT OR REPLACE INTO rounds VALUES(?,?,?)',
                (context.product, component, number),
            )
            for key, marked in db.execute(
                "SELECT key,marked_round FROM versions WHERE product=? AND component=? AND (status IS NULL OR status!='PRESERVED_UNSUPPORTED_FORMAT')",
                (context.product, component),
            ).fetchall():
                if key in protected_keys:
                    db.execute(
                        'UPDATE versions SET marked_round=NULL,eligible=0,status=? WHERE key=?',
                        ('PROTECTED', key),
                    )
                elif marked is None:
                    db.execute(
                        'UPDATE versions SET marked_round=?,eligible=0,status=? WHERE key=?',
                        (number, 'PENDING_NEXT_COMPONENT_UPDATE', key),
                    )
                elif marked < number:
                    db.execute(
                        'UPDATE versions SET eligible=1,status=? WHERE key=?',
                        ('ELIGIBLE', key),
                    )
        db.execute(
            'INSERT INTO publications VALUES(?,?,?)',
            (job['id'], context.product, now()),
        )
    atomic(
        receipt,
        dict(
            status='CATALOGUED',
            job=job['id'],
            components=touched,
            seconds=time.perf_counter() - started,
            at=now(),
        ),
    )


def drain(context):
    """One resumable maintenance slice at the handoff between update jobs.

    The two-second budget is cooperative, not a hard timeout for a single OS IO.
    A busy inference boundary is skipped; never wait for it or stop inference.
    """
    config = options(context)
    if (
        not config['enabled']
        or not (context.state / 'model_retention.sqlite3').exists()
    ):
        return None
    with closing(connect(context.root)) as db:
        if not db.execute(
            'SELECT 1 FROM versions WHERE eligible=1 LIMIT 1'
        ).fetchone():
            return None
    started = time.perf_counter()
    deadline = started + float(config['budget_seconds'])
    count = freed = checked = 0
    try:
        with (
            singleton(context.state / 'generation_boundary.lock'),
            closing(connect(context.root)) as db,
        ):
            selected = db.execute(
                'SELECT product FROM versions WHERE eligible=1 ORDER BY checked,key LIMIT 1'
            ).fetchone()
            if selected is None:
                return None
            product = selected[0]
            keys, prefixes = protected(context, db, product=product)
            pinned_ids = set()
            for key in keys:
                pinned_ids.update(
                    db.execute(
                        'SELECT dev,ino FROM links WHERE key=? AND removed=0',
                        (key,),
                    ).fetchall()
                )
            versions = db.execute(
                'SELECT key FROM versions WHERE eligible=1 AND product=? ORDER BY checked,key LIMIT ?',
                (product, config['max_files_per_pass']),
            ).fetchall()
            for (key,) in versions:
                if (
                    time.perf_counter() >= deadline
                    or checked >= config['max_files_per_pass']
                ):
                    break
                checked += 1
                db.execute(
                    'UPDATE versions SET checked=? WHERE key=?',
                    (time.time(), key),
                )
                if key in keys:
                    db.execute(
                        'UPDATE versions SET eligible=0,status=? WHERE key=?',
                        ('DEFERRED_REQUIRED_VERSION', key),
                    )
                    continue
                rows = db.execute(
                    'SELECT path,dev,ino,size,mtime FROM links WHERE key=? AND removed=0',
                    (key,),
                ).fetchall()
                deferred = None
                for name, dev, ino, size, mtime in rows:
                    if (
                        time.perf_counter() >= deadline
                        or count >= config['max_files_per_pass']
                    ):
                        break
                    if (dev, ino) in pinned_ids or any(
                        name.startswith(prefix) for prefix in prefixes
                    ):
                        deferred = 'DEFERRED_WORK_REFERENCE'
                        break
                    if db.execute(
                        'SELECT 1 FROM links l JOIN versions v ON l.key=v.key WHERE l.dev=? AND l.ino=? AND l.removed=0 AND v.product!=? LIMIT 1',
                        (dev, ino, product),
                    ).fetchone():
                        deferred = 'DEFERRED_CROSS_PRODUCT_LINK'
                        break
                    path = safe_weight(context.root, name)
                    try:
                        info = path.stat()
                    except FileNotFoundError:
                        db.execute(
                            'UPDATE links SET removed=1 WHERE path=?', (name,)
                        )
                        db.commit()
                        continue
                    if (
                        str(info.st_dev),
                        str(info.st_ino),
                        info.st_size,
                        info.st_mtime_ns,
                    ) != (dev, ino, size, mtime):
                        db.execute(
                            'INSERT INTO audit(at,key,path,status,detail) VALUES(?,?,?,?,?)',
                            (
                                now(),
                                key,
                                name,
                                'SKIPPED_CHANGED',
                                'Artifact identity changed',
                            ),
                        )
                        deferred = 'DEFERRED_CHANGED_ARTIFACT'
                        break
                    linked = db.execute(
                        'SELECT COUNT(*) FROM links WHERE dev=? AND ino=? AND removed=0',
                        (dev, ino),
                    ).fetchone()[0]
                    if info.st_nlink != linked:
                        # Unknown external links / interrupted catalog updates: retain all names.
                        db.execute(
                            'INSERT INTO audit(at,key,path,status,detail) VALUES(?,?,?,?,?)',
                            (
                                now(),
                                key,
                                name,
                                'SKIPPED_UNKNOWN_LINKS',
                                f'OS={info.st_nlink},catalog={linked}',
                            ),
                        )
                        deferred = 'DEFERRED_UNKNOWN_LINKS'
                        break
                    path.unlink()  # Exact absolute .bicov target revalidated above; no recursive deletion.
                    released = size if info.st_nlink == 1 else 0
                    freed += released
                    count += 1
                    db.execute(
                        'UPDATE links SET removed=1 WHERE path=?', (name,)
                    )
                    db.execute(
                        'INSERT INTO audit(at,key,path,status,payload_bytes) VALUES(?,?,?,?,?)',
                        (now(), key, name, 'REMOVED', released),
                    )
                    db.commit()  # Restart resumes per name, including a prior unlink-before-commit.
                remaining = db.execute(
                    'SELECT COUNT(*) FROM links WHERE key=? AND removed=0',
                    (key,),
                ).fetchone()[0]
                if not remaining:
                    db.execute(
                        'UPDATE versions SET eligible=0,status=? WHERE key=?',
                        ('WEIGHTS_CLEANED', key),
                    )
                elif deferred:
                    # Retry on this component's next publication, not every .5s.
                    db.execute(
                        'UPDATE versions SET eligible=0,status=? WHERE key=?',
                        (deferred, key),
                    )
            db.commit()
    except LockBusy:
        return None
    return dict(
        status='MODEL_RETENTION',
        removed_links=count,
        reclaimed_payload_bytes=freed,
        checked_versions=checked,
        seconds=time.perf_counter() - started,
        note='Payload bytes count only the final link removed; excludes filesystem metadata. Registry/threshold/RS/images unchanged.',
    )


def maintain(context, manager, *, evaluation_busy=False, events=()):
    if not options(context)['enabled']:
        return []
    if time.time() < getattr(context, '_retention_retry_after', 0):
        return []
    outcomes = []
    try:
        # Replay missed post-publication bookkeeping after a crash. Metadata only.
        paths = {
            Path(row['job'])
            for row in events
            if row.get('status') in {'PUBLISHED', 'CANDIDATE_READY'}
            and row.get('job')
        }
        if not getattr(context, '_retention_reconciled', False):
            from apl_autotraining.nonchiprc.training.update_job_index import (
                for_manager,
            )

            paths.update(
                path
                for path, job in for_manager(context, manager).jobs(
                    status=['PUBLISHED', 'CANDIDATE_READY']
                )
            )
        for job in sorted(
            (read(path) for path in paths),
            key=lambda row: (row.get('published_at', ''), row['id']),
        ):
            receipt = (
                context.state
                / 'model_retention_publications'
                / (job['id'] + '.json')
            )
            if (
                job['status'] in {'PUBLISHED', 'CANDIDATE_READY'}
                and not receipt.exists()
            ):
                publication(context.for_product(job['product']), job)
        context._retention_reconciled = True
        # Every completed update offers a bounded slice BEFORE the next job starts.
        # This does not require a long idle period or a day with no production.
        if not manager.processes and not evaluation_busy:
            from apl_autotraining.nonchiprc.training.update_job_index import (
                for_manager,
            )

            if not for_manager(context, manager).jobs(active_only=True):
                row = drain(context)
                if row and (row['removed_links'] or row['checked_versions']):
                    outcomes.append(row)
    except Exception as exc:
        context._retention_reconciled = False
        context._retention_retry_after = time.time() + 30
        outcomes.append(
            dict(
                status='MODEL_RETENTION_ERROR',
                error=f'{type(exc).__name__}: {exc}',
            )
        )
    return outcomes
