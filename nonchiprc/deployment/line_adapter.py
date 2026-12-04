"""Select an AOI boundary; no model math or review syntax lives here."""

import importlib
import re


class NoViewReferences(ValueError):

    def __init__(self, meta, views):
        self.meta, self.views = meta, views
        super().__init__('No XML-referenced ' + '/'.join(views) + ' images')


REQUIRED = (
    'source_pattern',
    'is_acquisition_file',
    'discover',
    'inspect_initial',
    'parse_panel',
    'review_identity',
    'parse_collection',
    'collection_suffix',
    'collection_filename',
    'export_completed',
    'export_skipped',
    'output_enabled',
    'output_complete',
    'result_components',
    'result_names',
    'result_delivery_id',
    'read_publication',
)


class Boundary:

    def __init__(self, module, owner):
        self.module, self.owner = module, owner
        self.settings = getattr(owner, 'settings', owner)

    def __getattr__(self, name):
        return getattr(self.module, name)

    def configured(self):
        result = dict(self.settings)
        if hasattr(self.owner, 'source'):
            for key in ('aoi_source', 'xml_source'):
                if result.get(key):
                    result[key] = str(self.owner.source(key))
        return result

    def freeze_boundary(self, meta):
        if meta is not None:
            name = self.settings.get('line_adapter', 'ks')
            review = self.settings.get('rs_adapter', 'legacy')
            # Existing KS manifests and their fingerprints remain byte-equivalent.
            if name != 'ks':
                meta['line_adapter'] = name
                meta['line_adapter_options'] = self.settings.get(
                    'line_adapter_options', {}
                )
            if review not in {'ks', 'bak', 'legacy'}:
                meta['rs_adapter'] = review
                meta['rs_adapter_options'] = self.settings.get(
                    'rs_adapter_options', {}
                )
        return meta

    def parse_panel(
        self, path, product=None, views=('side',), grouping='shared'
    ):
        configured = getattr(self.module, 'parse_panel_configured', None)
        try:
            result = (
                configured(path, product, views, grouping, self.configured())
                if configured
                else self.module.parse_panel(path, product, views, grouping)
            )
        except NoViewReferences as exc:
            self.freeze_boundary(exc.meta)
            raise
        return self.freeze_boundary(result)


def load(context_or_settings):
    settings = getattr(context_or_settings, 'settings', context_or_settings)
    name = settings.get('line_adapter', 'ks')
    if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name):
        raise ValueError('line_adapter must name deployment/adapters/*.py')
    try:
        adapter = importlib.import_module('adapters.' + name)
    except ModuleNotFoundError as exc:
        if exc.name == 'adapters.' + name:
            raise ValueError('Unknown AOI adapter: ' + name) from exc
        raise
    missing = [key for key in REQUIRED if not hasattr(adapter, key)]
    if missing:
        raise ValueError(f'Incomplete AOI adapter {name}: {missing}')
    if (
        not isinstance(adapter.source_pattern, str)
        or not adapter.source_pattern
    ):
        raise ValueError('Invalid AOI source_pattern: ' + name)
    if any(
        not callable(getattr(adapter, key))
        for key in REQUIRED
        if key != 'source_pattern'
    ):
        raise ValueError('Non-callable AOI boundary hook: ' + name)
    return Boundary(adapter, context_or_settings)


def for_meta(meta):
    return load(
        {
            'line_adapter': meta.get('line_adapter', 'ks'),
            'line_adapter_options': meta.get('line_adapter_options', {}),
        }
    )


def supported_views(context_or_settings):
    """Adapters declare optical names; existing adapters retain side/top."""
    adapter = load(context_or_settings)
    value = getattr(adapter, 'supported_views', ('side', 'top'))
    if (
        not isinstance(value, (tuple, list))
        or not value
        or any(
            not isinstance(v, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', v)
            for v in value
        )
        or len(set(value)) != len(value)
    ):
        raise ValueError('AOI adapter has invalid supported_views')
    return tuple(value)


def document_source(context):
    return context.source(
        'xml_source' if context.settings.get('xml_source') else 'aoi_source'
    )


def collector_configuration(settings, input_path):
    options = settings.get('ok_collector', {})
    config = dict(settings)
    for name in ('aoi_source', 'rs_source'):
        config[name] = input_path(options.get(name, settings[name]))
    xml = options.get('xml_source', settings.get('xml_source'))
    config['xml_source'] = input_path(xml) if xml else None
    from rs_adapter import load as review

    rs_options = review(config).collection_options(config)
    return config, options.get('station_map', rs_options.get('station_map', {}))
