"""Combine frozen per-light evidence without inventing a model prediction."""

LEGACY = 'all_views_required'
AVAILABLE = 'available_models_v1'


def validate(value):
    if value not in {LEGACY, AVAILABLE}:
        raise ValueError('Unsupported APL result policy: ' + str(value))
    return value


def configured(settings):
    return validate(
        settings.get('line_adapter_options', {})
        .get('apl', {})
        .get('result_policy', LEGACY)
    )


def combine(expected, rows, policy=LEGACY):
    validate(policy)
    expected = set(expected)
    actual = {r['light']: r for r in rows}
    if len(actual) != len(rows):
        raise ValueError('Duplicate component light results')
    used = sorted(k for k, r in actual.items() if r['status'] == 'SCORED')
    ignored = sorted(k for k, r in actual.items() if r['status'] == 'NO_MODEL')
    coverage = (
        'FULL'
        if expected and len(used) == len(expected)
        else 'PARTIAL'
        if used
        else 'NONE'
    )
    result = dict(
        decision='',
        covered=False,
        coverage=coverage,
        reason='INCOMPLETE_RESULT',
        used_lights=used,
        unmodeled_lights=ignored,
        expected_lights=sorted(expected),
    )
    if not expected:
        result['reason'] = 'NO_SELECTED_LIGHT'
        return result
    if set(actual) != expected:
        return result
    if any(r['status'] not in {'SCORED', 'NO_MODEL'} for r in rows):
        return result
    if any(
        r['status'] == 'SCORED' and r.get('decision') not in {'OK', 'NG'}
        for r in rows
    ):
        return result
    if ignored and policy == LEGACY:
        result['reason'] = 'NO_MODEL'
        return result
    if not used:
        result.update(decision='NG', reason='NO_MODEL')
        return result
    decision = (
        'NG' if any(actual[k]['decision'] == 'NG' for k in used) else 'OK'
    )
    result.update(
        decision=decision,
        covered=True,
        reason='MODEL_NG' if decision == 'NG' else 'MODEL_OK',
    )
    return result
