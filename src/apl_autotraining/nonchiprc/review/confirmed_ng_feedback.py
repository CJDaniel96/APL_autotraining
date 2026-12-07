"""Carry confirmed NG knowledge across versions without carrying model scores.

Original review images and sampling provenance stay in their acquisition cycle.
Each current/candidate model scores these images independently. Publication uses
only scores matching its active version AND immutable artifact SHA256.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import uuid
from datetime import date
from pathlib import Path

from apl_autotraining.deployment import layout

IMAGE_SUFFIXES = {'.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff', '.webp'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('w', encoding='utf-8') as stream:
            json.dump(
                value, stream, ensure_ascii=False, indent=2, allow_nan=False
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def enabled(production):
    return (
        (getattr(production, 'raw', {}) or {}).get('continuous_update') or {}
    ).get('policy') == 'fastv9'


def component_ng_images(component_root):
    """Exact product/component only; hash-deduplicate carried and late reviews."""
    root = Path(component_root)
    if not root.is_dir():
        return {}
    roots = [
        root / 'NG'
    ]  # Historical layout without an explicit initial cycle.
    roots.extend(
        p / 'NG'
        for p in sorted(root.iterdir())
        if p.is_dir() and p.name not in {'OK', 'NG'}
    )
    images = {}
    for label_root in roots:
        if not label_root.is_dir():
            continue
        for path in sorted(label_root.rglob('*')):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                if not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError('Confirmed NG path escapes its component')
                images.setdefault(sha(path), path.resolve())
    return images


def known_ng_images(production, product=None):
    from apl_autotraining.nonchiprc.review.fixed_holdout import excluded_keys

    excluded = excluded_keys(production)
    result = {}
    root = production.review_root
    if not root.is_dir():
        return result
    for p in sorted(root.iterdir()):
        if not p.is_dir() or (product is not None and p.name != product):
            continue
        for component in sorted(p.iterdir()):
            if component.is_dir():
                for image_hash, path in component_ng_images(component).items():
                    key = p.name, component.name, image_hash
                    if key not in excluded:
                        result[key] = path
    return result


def remember_expected_ng(production, labels_path, review_date, product=None):
    """Freeze trusted known NG independently of whether a queue import missed one."""
    selected = date.fromisoformat(review_date)
    from apl_autotraining.nonchiprc.review.fixed_holdout import excluded_keys

    excluded = excluded_keys(production)
    labels, expected = {}, {}
    path = production.calibration_root / 'known_ng_expected.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        for row in previous.get('items', []):
            if (
                product is None or row['product'] == product
            ) and date.fromisoformat(row['review_date']) <= selected:
                key = row['product'], row['component'], row['image_sha256']
                if key in excluded:
                    continue
                labels[key] = 'NG'
                expected[key] = row
    with Path(labels_path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if product is not None and row['product'] != product:
                continue
            acquired = date.fromisoformat(row['production_date'])
            reviewed = date.fromisoformat(row['review_date'])
            if reviewed < acquired:
                raise ValueError('Confirmed review precedes production')
            if reviewed > selected:
                continue
            label = row['ground_truth'].strip().upper()
            if (
                label not in {'OK', 'NG'}
                or row['label_source'] not in {'RS', 'HUMAN'}
                or not row['reference_id']
            ):
                raise ValueError(
                    'Known-NG validation requires trusted RS/HUMAN labels'
                )
            key = row['product'], row['component'], row['sha256'].lower()
            if key in excluded:
                continue
            if key in labels and labels[key] != label:
                raise ValueError(
                    'Conflicting confirmed labels across production dates'
                )
            labels[key] = label
            if label == 'NG':
                expected[key] = dict(
                    product=key[0],
                    component=key[1],
                    image_sha256=key[2],
                    production_date=row['production_date'],
                    review_date=row['review_date'],
                    label_source=row['label_source'],
                    reference_id=row['reference_id'],
                )
    images = known_ng_images(production, product)
    if any(labels.get(key) == 'OK' for key in images):
        raise ValueError('Confirmed OK conflicts with an existing confirmed NG')
    write_json(
        path,
        dict(
            schema_version=1,
            review_date=review_date,
            product=product,
            items=list(expected.values()),
        ),
    )
    return path


def audit_active_known_ng(production, product=None, *, save=False):
    """Re-evaluate current thresholds with scores from the exact active artifacts."""
    from apl_autotraining.nonchiprc.registry.production_registry import (
        load_registry,
    )

    images = known_ng_images(production, product)
    expected_path = production.calibration_root / 'known_ng_expected.json'
    expected = (
        json.loads(expected_path.read_text(encoding='utf-8'))
        if expected_path.exists()
        else {}
    )
    keys = set(images)
    from apl_autotraining.nonchiprc.review.fixed_holdout import excluded_keys

    excluded = excluded_keys(production)
    keys.update(
        (r['product'], r['component'], r['image_sha256'])
        for r in expected.get('items', [])
        if (product is None or r['product'] == product)
        and (r['product'], r['component'], r['image_sha256']) not in excluded
    )
    registry = load_registry(production.registry_path)
    active = {}
    for unit in registry['models'].values():
        identity = unit['identity']
        if product is not None and identity['product'] != product:
            continue
        version = next(
            (
                v
                for v in unit['versions']
                if v['version_id'] == unit['active_version']
            ),
            None,
        )
        if version is not None:
            active[identity['product'], identity['component']] = (
                unit['backend'],
                version,
            )
    scores = {}
    pool_path = production.calibration_root / 'confirmed_score_pool.csv'
    if pool_path.exists():
        with pool_path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['product'], row['component'], row['image_sha256']
                current = active.get(key[:2])
                if (
                    key not in keys
                    or current is None
                    or row['confirm_label'] != 'NG'
                ):
                    continue
                backend, version = current
                if (
                    row['backend'] != backend
                    or row['model_version'] != version['version_id']
                    or row['model_sha256'] != version.get('model_sha256')
                    or not row['model_sha256']
                ):
                    continue
                score = float(row['score'])
                if not math.isfinite(score):
                    raise ValueError('Nonfinite known-NG score')
                # Conservative if repeated evidence has slightly different floating scores.
                scores[key] = min(score, scores.get(key, score))
    require_zero = (
        production.raw.get('threshold', {}).get('apply_mode')
        == 'zero_underkill'
    )
    from apl_autotraining.nonchiprc.inference.sample_waiting import (
        valid_waiting,
    )

    waits = valid_waiting(production, registry)
    waiting_identities = {(r['product'], r['component']) for r in waits}
    rows, refresh = [], set()
    for key in sorted(keys):
        row = dict(product=key[0], component=key[1], image_sha256=key[2])
        current = active.get(key[:2])
        if key not in images:
            row.update(status='MISSING_CONFIRMED_IMAGE')
        elif current is None:
            row.update(status='MISSING_ACTIVE_MODEL')
        else:
            backend, version = current
            row.update(
                backend=backend,
                model_version=version['version_id'],
                model_sha256=version.get('model_sha256'),
                threshold=version.get('deployment_threshold'),
            )
            if row['threshold'] is None or not math.isfinite(
                float(row['threshold'])
            ):
                row.update(status='INVALID_THRESHOLD')
            elif key not in scores:
                row.update(status='MISSING_CURRENT_VERSION_SCORE')
                refresh.add(key[:2])
            else:
                row.update(
                    score=scores[key],
                    decision='NG'
                    if scores[key] >= float(row['threshold'])
                    else 'OK',
                )
                row['status'] = (
                    'PASS'
                    if row['decision'] == 'NG' or not require_zero
                    else 'KNOWN_NG_MISSED'
                )
                if (
                    row['status'] == 'KNOWN_NG_MISSED'
                    and key[:2] in waiting_identities
                ):
                    row['status'] = 'WAITING_SAMPLES'
                elif row['status'] != 'PASS':
                    refresh.add(key[:2])
        rows.append(row)
    issues = [
        row for row in rows if row['status'] not in {'PASS', 'WAITING_SAMPLES'}
    ]
    report = dict(
        schema_version=1,
        status='BLOCKED' if issues else 'WAITING_SAMPLES' if waits else 'PASS',
        require_zero_underkill=require_zero,
        known_ng_count=len(rows),
        caught_ng=sum(row.get('decision') == 'NG' for row in rows),
        missed_ng=sum(row.get('decision') == 'OK' for row in rows),
        issues=issues,
        predictions=rows,
        waiting_components=waits,
        waiting_ng=sum(row['status'] == 'WAITING_SAMPLES' for row in rows),
        refresh_components=[list(key) for key in sorted(refresh)],
        registry_sha256=sha(production.registry_path),
        expected_sha256=sha(expected_path) if expected_path.exists() else None,
        pool_sha256=sha(pool_path) if pool_path.exists() else None,
    )
    if save:
        write_json(
            production.calibration_root / 'known_ng_validation.json', report
        )
    return report


def require_known_ng_pass(report):
    if report['status'] != 'PASS' and not (
        report['status'] == 'WAITING_SAMPLES'
        and report.get('waiting_components')
        and not report.get('issues')
    ):
        details = ', '.join(
            f"{r['product']}/{r['component']}:{r['status']}"
            for r in report['issues'][:5]
        )
        raise ValueError('Known NG publication validation blocked: ' + details)


def finalize_known_ng(production, config, labels, review_date, product=None):
    """After promotion, fill any late-feedback gap against the FINAL active model."""
    remember_expected_ng(production, labels, review_date, product)
    from apl_autotraining.nonchiprc.inference.sample_waiting import (
        defer_insufficient,
    )

    defer_insufficient(production)
    report = audit_active_known_ng(production, product, save=True)
    invalid = [
        r
        for r in report['issues']
        if r['status']
        not in {'MISSING_CURRENT_VERSION_SCORE', 'KNOWN_NG_MISSED'}
    ]
    if invalid:
        require_known_ng_pass(report)
    grouped = {}
    for name, component in report['refresh_components']:
        grouped.setdefault(name, []).append(component)
    for name, components in grouped.items():
        for offset in range(0, len(components), 100):
            command = [
                sys.executable,
                '-B',
                '-m',
                'apl_autotraining.nonchiprc.training.threshold_calibrator_multimodel',
                '--config',
                str(Path(config).resolve()),
                '--model-role',
                'active',
                '--product',
                name,
                '--run-id',
                'known_ng_' + uuid.uuid4().hex[:16],
            ]
            for component in components[offset : offset + 100]:
                command.extend(['--component', component])
            subprocess.run(
                command, cwd=layout.engine_root() / 'autotraining', check=True
            )
    defer_insufficient(production)
    report = audit_active_known_ng(production, product, save=True)
    require_known_ng_pass(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--confirmed-labels', type=Path)
    parser.add_argument('--review-date')
    parser.add_argument('--product')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    from apl_autotraining.nonchiprc.inference.production_config import (
        load_production_config,
    )

    production = load_production_config(args.config)
    if args.verify_only:
        report = audit_active_known_ng(production, args.product, save=True)
        require_known_ng_pass(report)
    else:
        if args.confirmed_labels is None or args.review_date is None:
            parser.error(
                'provide --confirmed-labels and --review-date, or --verify-only'
            )
        report = finalize_known_ng(
            production,
            args.config,
            args.confirmed_labels,
            args.review_date,
            args.product,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
