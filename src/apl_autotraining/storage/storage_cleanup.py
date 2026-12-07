"""Archive detached update generations, preserving every image/model payload.

Preview is read-only apart from its report. Apply requires the updater lock and
an XML boundary, rechecks all references and refuses stale or escaping paths.
No model-version pruning and no historical acquisition deletion occur here.
"""

import csv
import io
import json
import os
import shutil
import time
import uuid
import zipfile
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    inside,
    now,
    sha,
    singleton,
)
from apl_autotraining.storage.storage_io import read, text

PAYLOADS = {
    '.jpg',
    '.jpeg',
    '.png',
    '.bmp',
    '.tif',
    '.tiff',
    '.webp',
    '.bicov',
    '.pkl',
    '.pickle',
    '.npy',
    '.npz',
    '.pt',
    '.pth',
    '.bin',
    '.safetensors',
}
ACTIVE = {
    'PREPARING',
    'RUNNING',
    'READY',
    'PUBLISHING',
    'INTERRUPTED',
    'FAILED',
}


def safe_tree(root, directory):
    root = Path(root).resolve()
    directory = Path(directory)
    jobs = root / 'runtime/background_updates'
    if (
        not jobs.resolve().is_relative_to(root)
        or jobs.is_symlink()
        or (
            jobs.exists()
            and getattr(jobs.lstat(), 'st_file_attributes', 0) & 0x400
        )
    ):
        raise ValueError(
            'Cleanup job root escapes the deployment or is a junction'
        )
    if (
        directory.resolve().parent != jobs.resolve()
        or directory.parent.resolve() != jobs.resolve()
    ):
        raise ValueError(
            'Cleanup target must be a direct child of this deployment background_updates'
        )
    entries = [directory, *directory.rglob('*')]
    for path in entries:
        info = path.lstat()
        if path.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError(
                'Cleanup refuses symlinks and junctions: ' + str(path)
            )
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError('Cleanup entry escapes its generation')
    return [p for p in entries if p.is_file()]


def inventory(root, directory):
    files = safe_tree(root, directory)
    values = []
    for path in files:
        info = path.stat()
        values.append(
            (
                path.relative_to(directory).as_posix(),
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
            )
        )
    return files, digest(sorted(values))


def references(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from references(item)
    elif isinstance(value, list):
        for item in value:
            yield from references(item)
    elif isinstance(value, str):
        try:
            path = Path(value)
            if path.is_absolute():
                yield path.resolve()
        except (OSError, ValueError):
            pass


def protected_generations(root, jobs):
    base = root / 'runtime/background_updates'
    protected = {}

    def pin(path, reason):
        try:
            relative = path.resolve().relative_to(base.resolve())
        except ValueError:
            return
        if relative.parts:
            protected.setdefault(relative.parts[0], set()).add(reason)

    settings = read(root / 'config/deployment.json', {})
    configs = {root / 'config/production_ks.json'}
    configs.update((root / 'config/products').glob('*.json'))
    for spec in settings.get('products', {}).values():
        value = Path(spec['production_config'])
        configs.add(value if value.is_absolute() else root / value)
    configs.update((root / 'runtime/state/candidate_configs').glob('*.json'))
    for request_path in (root / 'runtime/state/activation_requests').glob(
        '*.json'
    ):
        request = read(request_path, {})
        if request.get('status') in {'QUEUED', 'STARTED'}:
            configs.add(Path(request['config']))
    scan = set()
    for config in configs:
        raw = read(config)
        if raw is None:
            raise ValueError(
                'Missing live product configuration: ' + str(config)
            )
        for value in raw.get('paths', {}).values():
            path = Path(value)
            path = (
                path if path.is_absolute() else config.parent / path
            ).resolve()
            pin(path, 'live product path')
            if path.is_relative_to(root) and path.is_dir():
                scan.add(path)
    # Protect transitive references in live registries, training manifests and pools.
    scanned = set()
    for directory in scan:
        for path in directory.rglob('*'):
            if (
                not path.is_file()
                or path.suffix.lower() not in {'.json', '.csv', '.jsonl'}
                or path in scanned
            ):
                continue
            scanned.add(path)
            if path.suffix.lower() == '.json':
                for value in references(read(path)):
                    pin(value, 'live metadata reference')
            elif path.suffix.lower() == '.csv':
                for row in csv.DictReader(io.StringIO(text(path))):
                    for value in references(row):
                        pin(value, 'live CSV reference')
            else:
                for line in text(path).splitlines():
                    if line.strip():
                        for value in references(json.loads(line)):
                            pin(value, 'live JSONL reference')
    groups = {}
    for identifier, job in jobs.items():
        if job.get('kind') == 'bootstrap':
            protected.setdefault(identifier, set()).add('initial baseline')
        if job.get('status') in ACTIVE:
            protected.setdefault(identifier, set()).add(
                'unfinished or recoverable job'
            )
            for value in references(job):
                pin(value, 'unfinished job reference')
        if job.get('status') == 'PUBLISHED':
            groups.setdefault(job['product'], []).append((identifier, job))
    for group in groups.values():
        group.sort(
            key=lambda pair: pair[1].get('published_at', ''), reverse=True
        )
        for identifier, _ in group[:2]:
            protected.setdefault(identifier, set()).add(
                'current/previous published generation'
            )
    database = root / 'runtime/state/work_queue.sqlite3'
    if database.exists():
        import sqlite3

        db = sqlite3.connect(
            database.as_uri() + '?mode=ro', uri=True, timeout=10
        )
        try:
            ids = [
                r[0]
                for r in db.execute(
                    "SELECT batch_id FROM batches WHERE status!='COMPLETED'"
                )
            ]
        finally:
            db.close()
        for identifier in ids:
            execution = (
                root
                / 'runtime/state/inference_context'
                / (identifier + '.json')
            )
            recovery = (
                root / 'config/inference_recovery' / (identifier + '.json')
            )
            for file in (execution, recovery):
                for value in references(read(file, {})):
                    pin(value, 'unfinished inference reference')
    return {k: sorted(v) for k, v in protected.items()}


def preview(root, *, retention_days=30, clock=None):
    root = Path(root).resolve()
    if type(retention_days) is not int or retention_days < 1:
        raise ValueError('retention_days must be a positive integer')
    clock = time.time() if clock is None else clock
    jobs = {
        p.parent.name: read(p)
        for p in (root / 'runtime/background_updates').glob('*/job.json')
    }
    protected = protected_generations(root, jobs)
    candidates = []
    skipped = []
    for identifier, job in jobs.items():
        if (
            job.get('status') not in {'PUBLISHED', 'CANDIDATE_READY'}
            or identifier in protected
        ):
            continue
        stamp = job.get('published_at')
        if not stamp:
            continue
        age = clock - datetime.fromisoformat(stamp).timestamp()
        if age < retention_days * 86400:
            continue
        directory = root / 'runtime/background_updates' / identifier
        try:
            files, fingerprint = inventory(root, directory)
        except (OSError, ValueError) as exc:
            skipped.append(dict(job=identifier, reason=str(exc)))
            continue
        payload = [p for p in files if p.suffix.lower() in PAYLOADS]
        candidates.append(
            dict(
                job=identifier,
                product=job['product'],
                directory=str(directory),
                fingerprint=fingerprint,
                files=len(files),
                age_days=round(age / 86400, 2),
                metadata_logical_bytes=sum(
                    p.stat().st_size for p in files if p not in payload
                ),
                preserved_payload_files=len(payload),
                note='All image/model payloads retained by hard links; metadata archived before removing the obsolete directory.',
            )
        )
    return dict(
        schema_version=1,
        root=str(root),
        at=now(),
        retention_days=retention_days,
        protected=protected,
        candidates=candidates,
        skipped=skipped,
        historical_images_deleted=False,
        model_versions_pruned=False,
        note='Metadata byte sums are not guaranteed physical recoverable space; archives also occupy space.',
    )


def apply(root, plan):
    root = Path(root).resolve()
    if Path(plan['root']).resolve() != root:
        raise ValueError('Cleanup plan belongs to another deployment')
    state = root / 'runtime/state'
    results = []
    # 10/20 can stay resident. Stop 25 for this maintenance operation; the OS lock
    # also rejects a still-running update child or a publisher using the boundary.
    with ExitStack() as guards:
        for name in [
            'storage_cleanup.lock',
            'update.process.lock',
            'generation_boundary.lock',
        ]:
            guards.enter_context(singleton(state / name))
        current = preview(root, retention_days=plan['retention_days'])
        eligible = {row['job']: row for row in current['candidates']}
        for requested in plan['candidates']:
            row = eligible.get(requested['job'])
            if row is None or row['fingerprint'] != requested['fingerprint']:
                results.append(
                    dict(
                        job=requested['job'],
                        status='SKIPPED_CHANGED_OR_REFERENCED',
                    )
                )
                continue
            directory = root / 'runtime/background_updates' / row['job']
            files, fingerprint = inventory(root, directory)
            if fingerprint != row['fingerprint']:
                raise ValueError('Generation changed during cleanup')
            archive_root = inside(root, root / 'runtime/storage_archives')
            archive_root.mkdir(parents=True, exist_ok=True)
            retained = inside(root, root / 'runtime/retained_payloads')
            retained.mkdir(parents=True, exist_ok=True)
            archive = archive_root / (
                row['job'] + '.' + uuid.uuid4().hex + '.zip'
            )
            temporary = archive.with_suffix('.zip.tmp')
            payload_map = []
            try:
                with zipfile.ZipFile(
                    temporary, 'w', compression=zipfile.ZIP_DEFLATED
                ) as output:
                    for path in files:
                        relative = path.relative_to(directory).as_posix()
                        if path.suffix.lower() in PAYLOADS:
                            info = path.stat()
                            target = retained / (
                                f'{info.st_dev:x}_{info.st_ino:x}'
                                + path.suffix.lower()
                            )
                            if target.exists():
                                if not os.path.samefile(path, target):
                                    raise ValueError(
                                        'Retained payload identity conflict'
                                    )
                            else:
                                os.link(
                                    path, target
                                )  # Fail closed: never delete before preservation succeeds.
                            if path.suffix.lower() == '.bicov':
                                from apl_autotraining.nonchiprc.registry.model_retention import (
                                    catalog_alias,
                                )

                                catalog_alias(root, path, target)
                            payload_map.append(
                                dict(
                                    original=relative,
                                    retained=str(target),
                                    bytes=info.st_size,
                                )
                            )
                        else:
                            output.write(path, relative)
                    output.writestr(
                        '_retained_payloads.json',
                        json.dumps(payload_map, ensure_ascii=False, indent=2),
                    )
                with zipfile.ZipFile(temporary) as check:
                    if check.testzip() is not None:
                        raise ValueError('Metadata archive verification failed')
                if inventory(root, directory)[1] != fingerprint:
                    raise ValueError('Generation changed while archiving')
                os.replace(temporary, archive)
                receipt = dict(
                    job=row['job'],
                    status='ARCHIVE_READY',
                    original=str(directory),
                    archive=str(archive),
                    archive_sha256=sha(archive),
                    payloads=payload_map,
                    at=now(),
                )
                receipt_path = archive.with_suffix('.receipt.json')
                atomic(receipt_path, receipt)
                safe_tree(
                    root, directory
                )  # Recheck the absolute target and every entry immediately before deletion.
                shutil.rmtree(directory)
                receipt['status'] = 'ARCHIVED'
                atomic(receipt_path, receipt)
                results.append(
                    dict(
                        job=row['job'],
                        status='ARCHIVED',
                        archive=str(archive),
                        payload_files_retained=len(payload_map),
                    )
                )
            finally:
                temporary.unlink(missing_ok=True)
    return dict(
        status='COMPLETED',
        results=results,
        historical_images_deleted=False,
        model_versions_pruned=False,
    )
