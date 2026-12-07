"""One deployment-level light selection, independent models and frozen engine IO."""

import copy
import math
from dataclasses import replace
from pathlib import Path


def selected(settings):
    from apl_autotraining.nonchiprc.receiving.line_adapter import (
        supported_views,
    )

    allowed = supported_views(settings)
    value = settings.get('view', allowed[0])
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not values:
        raise ValueError(
            'view must be an adapter light name or a nonempty array of light names'
        )
    result = []
    for item in values:
        if not isinstance(item, str) or item.strip().lower() not in allowed:
            raise ValueError(
                f"Unsupported view {item!r}; available lights: {', '.join(allowed)}"
            )
        light = item.strip().lower()
        if light not in result:
            result.append(light)
    return tuple(sorted(result))


def effective(production, settings):
    lights = selected(settings)
    from apl_autotraining.nonchiprc.inference.calibration_options import (
        options as runtime_options,
    )

    configured = settings.get(
        'calibration_runtime', production.raw.get('calibration_runtime')
    )
    runtime = runtime_options(configured) if configured is not None else None
    configured_backbone = settings.get('backbone')
    if configured_backbone is None:
        backbone = production.backbone
    else:
        if (
            not isinstance(configured_backbone, str)
            or not configured_backbone.strip()
        ):
            raise ValueError(
                'deployment backbone must be a nonempty absolute path'
            )
        backbone = Path(configured_backbone)
        if not backbone.is_absolute():
            raise ValueError('deployment backbone must be an absolute path')
        backbone = backbone.resolve()
    if (
        production.channels_for(production.product) == lights
        and production.raw.get('calibration_runtime') == runtime
        and production.backbone == backbone
    ):
        return production
    raw = copy.deepcopy(production.raw)
    raw.setdefault('capture_channels', {})[production.product] = list(lights)
    if runtime is not None:
        raw['calibration_runtime'] = runtime
    raw['paths']['backbone'] = str(backbone)
    channels = dict(production.capture_channels)
    channels[production.product.casefold()] = lights
    return replace(
        production, raw=raw, capture_channels=channels, backbone=backbone
    )


def engine_config(context):
    """Never rewrite a concurrently published config just to change light filters."""
    from apl_autotraining.nonchiprc.deployment.common import (
        atomic,
        digest,
        read,
    )

    production = context.production()
    original = read(context.config)
    if (
        original.get('capture_channels')
        == production.raw.get('capture_channels')
        and original.get('calibration_runtime')
        == production.raw.get('calibration_runtime')
        and original['paths'].get('backbone')
        == production.raw['paths'].get('backbone')
    ):
        return context.config
    raw = absolute_config(context, production.raw)
    destination = (
        context.runtime / 'effective_configs' / (digest(raw) + '.json')
    )
    if not destination.exists():
        atomic(destination, raw)
    return destination


def absolute_config(context, original):
    from apl_autotraining.nonchiprc.inference.production_config import (
        _resolve_path,
    )

    raw = copy.deepcopy(original)
    for key, value in raw['paths'].items():
        raw['paths'][key] = str(_resolve_path(context.config, value, key))
    if raw.get('experiment_root'):
        raw['experiment_root'] = str(
            _resolve_path(
                context.config, raw['experiment_root'], 'experiment_root'
            )
        )
    monitor = raw.get('ng_monitor') or {}
    if monitor.get('output_root'):
        monitor['output_root'] = str(
            _resolve_path(
                context.config, monitor['output_root'], 'ng_monitor.output_root'
            )
        )
    ingestion = raw.get('ingestion') or {}
    if ingestion.get('cad_files'):
        ingestion['cad_files'] = [
            str(_resolve_path(context.config, p, 'cad_files'))
            for p in ingestion['cad_files']
        ]
    return raw


def receiver_options(settings):
    result = {}
    for key, default in [
        ('receiver_incomplete_timeout_seconds', 300),
        ('receiver_scan_budget_seconds', 1),
        ('receiver_active_seconds', 300),
    ]:
        value = settings.get(key, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(key + ' must be a positive number')
        result[key] = float(value)
    for key, default in [
        ('receiver_xml_limit', 64),
        ('receiver_directory_limit', 64),
    ]:
        value = settings.get(key, default)
        if type(value) is not int or value <= 0:
            raise ValueError(key + ' must be a positive integer')
        result[key] = value
    return result
