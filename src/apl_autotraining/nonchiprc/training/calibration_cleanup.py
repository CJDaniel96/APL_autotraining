"""A small durable cleanup queue, independent of model retention or publication."""

from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    inside,
    now,
    read,
)


def register(context, job):
    directory = inside(context.root, job['directory'])
    if not directory.is_relative_to(context.runtime / 'background_updates'):
        raise ValueError(
            'Calibration cache owner is outside the update workspace'
        )
    cache = directory / 'runtime/cache/calibration_tokens'
    path = (
        context.state
        / 'calibration_cache_gc'
        / (digest(str(directory)) + '.json')
    )
    atomic(
        path, dict(directory=str(directory), cache=str(cache), created_at=now())
    )
    return path


def sweep(context, *, active=(), only=None):
    from apl_autotraining.nonchiprc.inference.calibration_features import (
        cleanup,
    )

    protected = {Path(p).resolve() for p in active}
    paths = (
        [Path(only)]
        if only
        else (context.state / 'calibration_cache_gc').glob('*.json')
    )
    for path in paths:
        try:
            value = read(path)
            if not value:
                continue
            directory = inside(context.root, value['directory'])
            if directory in protected:
                continue
            if cleanup(value['cache'], directory):
                path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass  # Disposable-cache IO cannot fail or delay a model publication.
        break  # One bounded chunk per updater poll; never scan old products.
