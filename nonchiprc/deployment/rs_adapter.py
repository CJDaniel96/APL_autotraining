"""Select review parsing/pairing independently of AOI and model algorithms."""

import importlib
import re

ALIASES = {'bak': 'ks', 'legacy': 'ks'}
REQUIRED = (
    'scan',
    'input_suffix',
    'waiting_files',
    'parse_collection',
    'collection_suffix',
    'collection_options',
    'collect_candidates',
    'accepted',
    'truth',
)


class Boundary:

    def __init__(self, module, settings):
        self.module, self.settings = module, settings

    def __getattr__(self, name):
        return getattr(self.module, name)

    def parse_collection(self, raw, path=None, settings=None):
        return self.module.parse_collection(
            raw, path, settings or self.settings
        )


def load(context_or_settings):
    settings = getattr(context_or_settings, 'settings', context_or_settings)
    name = settings.get('rs_adapter', 'legacy')
    if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name):
        raise ValueError('rs_adapter must name deployment/rs_adapters/*.py')
    target = ALIASES.get(name, name)
    try:
        adapter = importlib.import_module('rs_adapters.' + target)
    except ModuleNotFoundError as exc:
        if exc.name == 'rs_adapters.' + target:
            raise ValueError('Unknown RS adapter: ' + name) from exc
        raise
    missing = [
        key for key in REQUIRED if not callable(getattr(adapter, key, None))
    ]
    if missing:
        raise ValueError(f'Incomplete RS adapter {name}: {missing}')
    validator = getattr(adapter, 'validate', None)
    if validator:
        validator(settings)
    return Boundary(adapter, settings)


def for_evidence(meta, records):
    names = {
        ALIASES.get(
            r.get('rs_adapter', 'legacy'), r.get('rs_adapter', 'legacy')
        )
        for r in records
    }
    selected = meta.get('rs_adapter')
    if selected:
        selected = ALIASES.get(selected, selected)
        if names - {selected}:
            raise ValueError('Mixed review boundaries for one acquisition')
    elif len(names) > 1:
        raise ValueError('Mixed review boundaries for one acquisition')
    else:
        selected = next(iter(names), 'ks')
    return load(
        dict(
            rs_adapter=selected,
            rs_adapter_options=meta.get('rs_adapter_options', {}),
        )
    )
