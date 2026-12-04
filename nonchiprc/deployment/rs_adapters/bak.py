"""Compatibility name for existing rs_adapter=bak JSON and imports."""

from rs_adapters import ks

parser = ks.parser
scan = ks.scan_bak


def _settings(settings):
    return (
        settings
        if settings.get('rs_adapter') == 'ks'
        else dict(settings, rs_adapter='bak')
    )


def normalize(raw, source, received_at, settings):
    return ks.normalize(raw, source, received_at, _settings(settings))


def validate(settings):
    return ks.validate(_settings(settings))


def input_suffix(settings):
    return '_panel.txt'
