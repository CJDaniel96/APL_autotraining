"""Lightweight calibration execution settings; no numerical policy changes."""

import math


def options(value=None):
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError('calibration_runtime must be an object')
    result = dict(
        enabled=False,
        tokens_only=True,
        cpu_gpu_overlap=True,
        feature_cache_mb=16384,
        min_free_disk_mb=2048,
    )
    unknown = set(value) - set(result)
    if unknown:
        raise ValueError(
            'Unknown calibration_runtime fields: ' + ', '.join(sorted(unknown))
        )
    result.update(value)
    for key in ('enabled', 'tokens_only', 'cpu_gpu_overlap'):
        if type(result[key]) is not bool:
            raise ValueError(
                'calibration_runtime.' + key + ' must be true or false'
            )
    for key in ('feature_cache_mb', 'min_free_disk_mb'):
        number = result[key]
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(number)
            or number < 0
        ):
            raise ValueError(
                'calibration_runtime.'
                + key
                + ' must be a finite non-negative number'
            )
    return result
