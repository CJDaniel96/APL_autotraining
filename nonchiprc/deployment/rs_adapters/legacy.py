"""Compatibility name for existing rs_adapter=legacy JSON."""

from rs_adapters import ks

scan = ks.scan_legacy


def input_suffix(settings):
    return '.txt'
