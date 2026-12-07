"""Wall-clock accounting only; never changes scores, batches or model decisions."""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter


class StageTimer:

    def __init__(self):
        self.seconds = {}

    @contextmanager
    def measure(self, name):
        start = perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = (
                self.seconds.get(name, 0.0) + perf_counter() - start
            )


def rates(count, seconds):
    """Aggregate throughput, not individual image latency or board cycle time."""
    return {
        "mean_ms_per_image": 1000.0 * seconds / count if count else None,
        "images_per_second": count / seconds if count and seconds > 0 else None,
    }
