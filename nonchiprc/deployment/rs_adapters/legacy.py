"""Compatibility name for existing rs_adapter=legacy JSON."""
from rs_adapters.ks import scan_legacy as scan

def input_suffix(settings):
    return '.txt'
