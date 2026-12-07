"""Admission of captures listed in a frozen replay manifest."""

import hashlib

from apl_autotraining.contracts.tri_contract import safe_child
from apl_autotraining.nonchiprc.deployment.common import read, sha


class Admission:

    def __init__(self, data, config):
        option = config.get('aligned_replay')
        self.captures = None
        if not option:
            return
        path = safe_child(data, option['guard'])
        if sha(path) != option['guard_sha256']:
            raise ValueError('Aligned replay guard changed')
        value = read(path)
        if value.get('schema') != 1:
            raise ValueError('Invalid aligned replay guard')
        self.captures = value['captures']

    def accepts(self, meta, raw):
        if self.captures is None:
            return True
        entry = self.captures.get(meta['delivery_id'])
        return bool(
            entry and hashlib.sha256(raw).hexdigest() == entry['sha256']
        )
