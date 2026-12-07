"""Bounded read-only detector cache; thresholds are supplied separately per batch."""

from collections import OrderedDict
from pathlib import Path

import numpy as np

from apl_autotraining.nonchiprc.inference.memory_budget import available_bytes


def array_bytes(value, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        if isinstance(value.base, np.ndarray):
            return array_bytes(value.base, seen)
        return value.nbytes
    if isinstance(value, dict):
        return sum(array_bytes(x, seen) for x in value.values())
    if isinstance(value, (list, tuple)):
        return sum(array_bytes(x, seen) for x in value)
    if hasattr(value, '__dict__'):
        return array_bytes(vars(value), seen)
    return 0


class DetectorCache:

    def __init__(
        self,
        max_bytes=256 * 1024 * 1024,
        loader=None,
        reserve_bytes=4 * 1024**3,
    ):
        self.max_bytes = max(0, int(max_bytes))
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = 0
        self.loader = loader
        self.reserve_bytes = reserve_bytes

    def trim_pressure(self):
        changed = False
        while self.entries and available_bytes() < self.reserve_bytes:
            self.bytes -= self.entries.popitem(last=False)[1][1]
            changed = True
        if changed:
            import gc

            gc.collect()

    def get(self, path):
        self.trim_pressure()
        path = Path(path).resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][0]
        self.misses += 1
        if self.loader is None:
            from apl_autotraining.nonchiprc.models.bicov_v23.runtime import (
                BiCovDeploymentModel,
            )

            model = BiCovDeploymentModel(path)
        else:
            model = self.loader(path)
        size = array_bytes(model)
        # Changed artifacts cannot retain a stale entry under the same path.
        for old in list(self.entries):
            if old[0] == str(path):
                self.bytes -= self.entries.pop(old)[1]
        if (
            self.max_bytes
            and size <= self.max_bytes
            and available_bytes() >= self.reserve_bytes
        ):
            while self.entries and self.bytes + size > self.max_bytes:
                self.bytes -= self.entries.popitem(last=False)[1][1]
            self.entries[key] = (model, size)
            self.bytes += size
        return model

    def clear(self):
        self.entries.clear()
        self.bytes = 0
