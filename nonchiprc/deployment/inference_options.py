"""Validated switches for the result-preserving resident inference pipeline."""


def options(settings):
    value = settings.get('inference_optimizations', {})
    if not isinstance(value, dict):
        raise ValueError('inference_optimizations must be an object')
    result = {}
    for name in ('stop_at_last_feature_layer', 'prefetch_model_and_scores'):
        enabled = value.get(name, True)
        if type(enabled) is not bool:
            raise ValueError(
                'inference_optimizations.' + name + ' must be boolean'
            )
        result[name] = enabled
    return result
