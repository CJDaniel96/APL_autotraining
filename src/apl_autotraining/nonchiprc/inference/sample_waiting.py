"""Defer insufficient component evidence while keeping its prior serving parameters."""

import csv
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

_JSON_CACHE = {}
_POOL_CACHE = {}


def stamp(path):
    st = Path(path).stat()
    return st.st_size, st.st_mtime_ns, st.st_ino


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')
    ).hexdigest()


def read(path, default=None):
    path = Path(path)
    try:
        current = stamp(path)
    except FileNotFoundError:
        return default
    key = str(path.resolve())
    cached = _JSON_CACHE.get(key)
    if cached and cached[0] == current:
        return cached[1]
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if len(_JSON_CACHE) > 128:
        _JSON_CACHE.clear()
    _JSON_CACHE[key] = (current, value)
    return value


def baseline_path(production):
    return production.calibration_root / 'sample_waiting_baseline.json'


def capture_baseline(production, review_date, *, registry=None):
    from apl_autotraining.nonchiprc.registry.production_registry import (
        load_registry,
    )
    from apl_autotraining.nonchiprc.review.confirmed_ng_feedback import (
        write_json,
    )

    write_json(
        baseline_path(production),
        dict(
            schema_version=1,
            review_date=review_date,
            registry=deepcopy(
                registry
                if registry is not None
                else load_registry(production.registry_path)
            ),
        ),
    )


def active(unit):
    return next(
        v for v in unit['versions'] if v['version_id'] == unit['active_version']
    )


def serving(unit):
    v = active(unit)
    return dict(
        backend=unit['backend'],
        model_version=v['version_id'],
        model_sha256=v.get('model_sha256'),
        threshold=v.get('deployment_threshold'),
        review_cycle=v.get('review_cycle') or 'initial',
    )


def load_pool(production):
    path = production.calibration_root / 'confirmed_score_pool.csv'
    if not path.exists():
        return []
    current = stamp(path)
    key = str(path.resolve())
    cached = _POOL_CACHE.get(key)
    if cached and cached[0] == current:
        return cached[1]
    with path.open(encoding='utf-8-sig', newline='') as stream:
        value = list(csv.DictReader(stream))
    if len(_POOL_CACHE) > 16:
        _POOL_CACHE.clear()
    _POOL_CACHE[key] = (current, value)
    return value


def evidence(production, unit, pool):
    """Same held-out filtering as calibration; no DINO imports or new scores."""
    from apl_autotraining.nonchiprc.inference.calibration_evidence import (
        held_out_rows,
    )
    from apl_autotraining.nonchiprc.review.confirmed_ng_feedback import (
        IMAGE_SUFFIXES,
        component_ng_images,
        sha,
    )
    from apl_autotraining.nonchiprc.review.fixed_holdout import excluded_keys

    ident = unit['identity']
    version = active(unit)
    identity = (ident['product'], ident['component'])
    excluded = excluded_keys(production)
    rows = [
        r
        for r in pool
        if (r.get('product'), r.get('component')) == identity
        and r.get('backend') == unit['backend']
        and r.get('model_version') == version['version_id']
        and r.get('model_sha256') == version.get('model_sha256')
        and bool(r.get('model_sha256'))
        and (*identity, r.get('image_sha256')) not in excluded
    ]
    exclude = production.raw.get('threshold', {}).get(
        'exclude_training_images', False
    )
    retained, _, error = held_out_rows(
        rows, version, production.registry_path, exclude_training=exclude
    )
    if error:
        raise ValueError(error)
    trained = set()
    if exclude:
        manifest = Path(version['training_manifest_path'])
        if not manifest.is_absolute():
            manifest = production.registry_path.parent / manifest
        trained = {r['sha256'] for r in read(manifest)['support_images']}
    folder = production.review_root / identity[0] / identity[1]
    images = {('NG', h) for h in component_ng_images(folder)}
    for path in (
        folder / (version.get('review_cycle') or 'initial') / 'OK'
    ).rglob('*'):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            path.resolve().relative_to(folder.resolve())
            images.add(('OK', sha(path)))
    images = {
        key
        for key in images
        if key[1] not in trained and (*identity, key[1]) not in excluded
    }
    samples = {(r['confirm_label'], r['image_sha256']) for r in retained}
    # Missing scores or conflicting images are data errors, not sample shortages.
    labels = {}
    for label, h in images:
        if h in labels and labels[h] != label:
            raise ValueError('calibration_label_conflict')
        labels[h] = label
    settings = production.raw.get('threshold', {})
    ok = sum(label == 'OK' for label, h in samples)
    ng = sum(label == 'NG' for label, h in samples)
    required_ok = int(
        settings.get('min_apply_ok', 1)
        if ng
        else settings.get('min_apply_ok_only', 1)
    )
    required_ng = int(settings.get('min_apply_ng', 1)) if ng else 0
    missed_ng = 0
    if ng and settings.get('apply_mode') == 'zero_underkill':
        threshold = float(version['deployment_threshold'])
        if not math.isfinite(threshold):
            raise ValueError('invalid_serving_threshold')
        missed_ng = sum(
            r['confirm_label'] == 'NG' and float(r['score']) < threshold
            for r in retained
        )
    # A known miss must reach calibration/audit, never a WAITING_SAMPLES
    # exemption. Evidence still has to be complete and version-matched.
    insufficient = (ok < required_ok or ng < required_ng) and not missed_ng
    return dict(
        ok_count=ok,
        ng_count=ng,
        required_ok=required_ok,
        required_ng=required_ng,
        known_ng_missed=missed_ng,
        complete=samples == images,
        insufficient=insufficient,
        token=digest(
            dict(serving=serving(unit), images=sorted(images), policy=settings)
        ),
    )


def valid_waiting(production, registry=None, *, pool=None, records=None):
    from apl_autotraining.nonchiprc.registry.production_registry import (
        load_registry,
    )

    registry = (
        registry
        if registry is not None
        else load_registry(production.registry_path)
    )
    baseline = (
        read(baseline_path(production), {})
        .get('registry', {})
        .get('models', {})
    )
    saved = (
        records
        if records is not None
        else read(production.calibration_root / 'waiting_samples.json', {}).get(
            'components', []
        )
    )
    if not saved:
        return []
    pool = load_pool(production) if pool is None else pool
    result = []
    for row in saved:
        unit = registry['models'].get(row.get('routing_key'))
        before = baseline.get(row.get('routing_key'))
        if not unit or not before:
            continue
        if serving(unit) != row.get('preserved') or serving(before) != row.get(
            'preserved'
        ):
            continue
        try:
            state = evidence(production, unit, pool)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if (
            state['complete']
            and state['insufficient']
            and state['token'] == row.get('evidence_token')
        ):
            result.append(
                dict(
                    row,
                    **{
                        k: state[k]
                        for k in [
                            'ok_count',
                            'ng_count',
                            'required_ok',
                            'required_ng',
                        ]
                    },
                )
            )
    return result


def unchanged_waiting(production, product, component, backend, version):
    # Used by the workflow before it attempts another calibration or retrain.
    from apl_autotraining.nonchiprc.registry.production_registry import (
        load_registry,
    )

    if getattr(production, 'calibration_root', None) is None:
        return False
    saved = read(production.calibration_root / 'waiting_samples.json', {}).get(
        'components', []
    )
    saved = [
        r
        for r in saved
        if r['product'] == product and r['component'] == component
    ]
    if not saved:
        return False
    registry = load_registry(production.registry_path)
    return any(
        r['product'] == product
        and r['component'] == component
        and r['preserved']['backend'] == backend
        and r['preserved']['model_version'] == version['version_id']
        for r in valid_waiting(production, registry, records=saved)
    )


def defer_insufficient(production):
    """Only genuine cardinality failures can restore a captured prior component."""
    from apl_autotraining.nonchiprc.registry.production_registry import (
        load_registry,
    )
    from apl_autotraining.nonchiprc.review.confirmed_ng_feedback import (
        write_json,
    )

    baseline = read(baseline_path(production), {}).get('registry')
    if not baseline:
        return []  # Older standalone verification stays strict.
    registry = load_registry(production.registry_path)
    pool = load_pool(production)
    path = production.calibration_root / 'threshold_candidates.csv'
    candidates = []
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as stream:
            candidates = list(csv.DictReader(stream))
    previous = valid_waiting(production, registry, pool=pool)
    waiting = {r['routing_key']: r for r in previous}
    changed = False
    for key, unit in list(registry['models'].items()):
        version = active(unit)
        identity = unit['identity']
        before = baseline.get('models', {}).get(key)
        if before is None:
            continue
        attempted = any(
            r.get('product') == identity['product']
            and r.get('component') == identity['component']
            and r.get('backend') == unit['backend']
            and r.get('model_version') == version['version_id']
            and (
                r.get('apply_blocked_reason', '').startswith(
                    ('ok_count_lt_', 'ng_count_lt_')
                )
            )
            and not r.get('evidence_error')
            for r in candidates
        )
        if not attempted:
            continue
        try:
            state = evidence(production, unit, pool)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not (state['complete'] and state['insufficient']):
            continue
        # A stale cardinality-blocked candidate must not undo a successful
        # correction by restoring the baseline that missed confirmed NG.
        try:
            before_state = evidence(production, before, pool)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if before_state['known_ng_missed']:
            continue
        if unit != before:
            registry['models'][key] = deepcopy(before)
            changed = True
            adaptations = registry.setdefault('adaptations', {})
            for name, value in list(adaptations.items()):
                if value.get('identity') == identity:
                    adaptations.pop(name)
            for name, value in baseline.get('adaptations', {}).items():
                if value.get('identity') == identity:
                    adaptations[name] = deepcopy(value)
        try:
            state = evidence(production, before, pool)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if state['complete'] and state['insufficient']:
            waiting[key] = dict(
                status='WAITING_SAMPLES',
                routing_key=key,
                **identity,
                preserved=serving(before),
                evidence_token=state['token'],
                **{
                    k: state[k]
                    for k in [
                        'ok_count',
                        'ng_count',
                        'required_ok',
                        'required_ng',
                    ]
                },
            )
    if changed:
        write_json(production.registry_path, registry)
    # Drop a resolved record instead of carrying a stale exemption forward.
    write_json(
        production.calibration_root / 'waiting_samples.json',
        dict(schema_version=1, components=list(waiting.values())),
    )
    return valid_waiting(production, registry, pool=pool)
