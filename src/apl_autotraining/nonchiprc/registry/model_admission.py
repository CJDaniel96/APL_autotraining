"""Freeze component admission at first receipt, using published model metadata only."""

import math
from pathlib import Path

from apl_autotraining.storage.storage_io import read


def policy(context):
    value = context.settings.get('unmodeled_policy', 'wait')
    if value not in {'wait', 'skip_at_receive'}:
        raise ValueError('unmodeled_policy must be wait or skip_at_receive')
    return value


def stamp(path):
    try:
        value = Path(path).stat()
        return value.st_size, value.st_mtime_ns, value.st_ino
    except FileNotFoundError:
        return None


def available(context, product):
    owner = getattr(context, '_owner', context)
    cache = getattr(owner, '_model_admission_cache', None)
    if cache is None:
        cache = owner._model_admission_cache = {}
    config = context.for_product(product).config
    config_stamp = stamp(config)
    previous = cache.get(product)
    if previous and previous['config_stamp'] == config_stamp:
        if stamp(previous['registry']) == previous['registry_stamp']:
            return previous['components']
    raw = read(config)
    if not raw or raw.get('product') != product:
        raise ValueError('Invalid published product configuration')
    model_root = Path(raw['paths']['model_root'])
    if not model_root.is_absolute():
        model_root = config.parent / model_root
    model_root = model_root.resolve()
    model_root.relative_to(context.root)
    registry = model_root / 'model_registry.json'
    registry_stamp = stamp(registry)
    data = read(registry, {})
    components = set()
    for unit in data.get('models', {}).values():
        identity = unit.get('identity', {})
        if identity.get('product') != product:
            raise ValueError('Published registry contains another product')
        active_id = unit.get('active_version')
        if not active_id:
            continue
        version = next(
            (
                v
                for v in unit.get('versions', [])
                if v['version_id'] == active_id
            ),
            None,
        )
        if version is None:
            raise ValueError('Published active model version is missing')
        artifact = (model_root / version['model_path']).resolve()
        artifact.relative_to(model_root)
        if not artifact.is_file():
            raise FileNotFoundError(
                'Published model artifact is missing: ' + str(artifact)
            )
        # Initial OOF models intentionally stay CALIBRATING while already serving
        # with a finite deployment threshold. READY is a lifecycle gate, not an
        # inference admission gate. Preserve the production runner's semantics.
        threshold = version.get('deployment_threshold')
        if threshold is None or not math.isfinite(float(threshold)):
            raise ValueError(
                'Published model has an invalid deployment threshold'
            )
        components.add(identity['component'])
    if stamp(config) != config_stamp or stamp(registry) != registry_stamp:
        # Publication is atomic, but two separate metadata reads may straddle it.
        cache.pop(product, None)
        raise ValueError(
            'Model publication changed during admission; retry receipt'
        )
    cache[product] = dict(
        config_stamp=config_stamp,
        registry=registry,
        registry_stamp=registry_stamp,
        components=components,
    )
    return components


def route(context, meta, previous, xml_stamp):
    saved = previous.get('model_admission')
    acquisition = [meta['product'], meta['station'], meta['timestamp']]
    if saved and saved.get('acquisition') == acquisition:
        return saved
    known = available(context, meta['product'])
    return dict(
        xml_stamp=xml_stamp,
        acquisition=acquisition,
        accepted=sorted({r['component'] for r in meta['images']} & known),
        skipped=[
            dict(row, status='SKIPPED_NO_MODEL')
            for row in meta['images']
            if row['component'] not in known
        ],
    )
