"""Read-only fixed OK identities. NG evaluation references remain update eligible."""

import hashlib
import json
from pathlib import Path

_CACHE = {}


def manifest(path, checksum):
    path = Path(path).resolve()
    info = path.stat()
    signature = str(path), checksum, info.st_size, info.st_mtime_ns
    if signature not in _CACHE:
        content = path.read_bytes()
        if not checksum or hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError('Fixed-test manifest checksum mismatch')
        value = json.loads(content.decode('utf-8-sig'))
        rows = value['images']
        identities = [(r['product'], r['component'], r['sha256']) for r in rows]
        if len(set(identities)) != len(identities) or any(
            r['truth_label'] not in {'OK', 'NG'} for r in rows
        ):
            raise ValueError('Ambiguous fixed-test identities/labels')
        _CACHE.clear()
        _CACHE[signature] = value
    return _CACHE[signature]


def excluded_keys(production):
    options = (getattr(production, 'raw', {}) or {}).get(
        'simulation_holdout'
    ) or {}
    if not options.get('enabled'):
        return frozenset()
    path = Path(options['manifest'])
    if not path.is_absolute():
        path = production.config_path.parent / path
    value = manifest(path, options['manifest_sha256'])
    return frozenset(
        (r['product'], r['component'], r['sha256'])
        for r in value['images']
        if r['truth_label'] == 'OK'
    )


def key(row):
    return (
        row['product'],
        row['component'],
        row.get('image_sha256', row.get('sha256', '')),
    )


def filter_reviews(production, product, component, rows):
    excluded = excluded_keys(production)
    return [
        r
        for r in rows
        if (product, component, r.content_sha256) not in excluded
    ]


def training_images_allowed(production):
    """Reject leakage if initial/retrain folders were manually populated."""
    excluded = excluded_keys(production)
    if not excluded or not production.train_root.is_dir():
        return
    from apl_autotraining.nonchiprc.inference.production_ingest import (
        IMAGE_SUFFIXES,
    )

    pairs = {key[:2] for key in excluded}
    for p in production.train_root.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        parts = p.relative_to(production.train_root).parts
        if len(parts) < 3:
            continue
        if (parts[0], parts[1]) not in pairs:
            continue
        identity = (
            parts[0],
            parts[1],
            hashlib.sha256(p.read_bytes()).hexdigest(),
        )
        if identity in excluded:
            raise ValueError(
                'Fixed OK holdout found in training data: ' + str(p)
            )
