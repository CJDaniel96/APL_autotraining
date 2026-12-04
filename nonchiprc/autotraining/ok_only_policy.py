"""OK-only calibration. Empirical error budgets are not NG guarantees."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

import numpy as np

MODE = "ok_only_overkill_budget"


def tiered_budget_rate(
    count: int,
    tiers: Mapping[str, float] | None,
    default_rate: float = 0.10,
) -> float:
    """Select the OK-only budget by eligible held-out OK count.

    The v6 profile uses <=20: 10%, 21..50: 5%, and >50: 2%.
    A missing tier configuration retains the v5 uniform-rate behavior.
    """
    if count < 0:
        raise ValueError("eligible OK count cannot be negative")
    if tiers is None:
        rate = default_rate
    else:
        keys = {"up_to_20", "up_to_50", "above_50"}
        if not isinstance(tiers, Mapping) or set(tiers) != keys:
            raise ValueError(
                f"OK-only budget tiers must have keys {sorted(keys)}"
            )
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in tiers.values()
        ):
            raise ValueError("OK-only budget tier rates must be numeric")
        rate = (
            tiers["up_to_20"]
            if count <= 20
            else tiers["up_to_50"]
            if count <= 50
            else tiers["above_50"]
        )
        for value in tiers.values():
            if not math.isfinite(value) or not 0.0 <= value < 1.0:
                raise ValueError("OK-only budget tier rates must be in [0, 1)")
    if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
        raise ValueError("OK-only budget rate must be in [0, 1)")
    return float(rate)


def budget_threshold(
    scores: Iterable[float], rate: float = 0.10
) -> tuple[float | None, int]:
    """Smallest float64 threshold allowing floor(n*rate) observed false alarms.

    Runtime classifies score >= threshold as NG. Move just above the retained
    order statistic; using the statistic itself incorrectly rejects its ties.
    This does NOT bound future production overkill or underkill.
    """
    if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
        raise ValueError("OK-only overkill budget must be finite and in [0, 1)")
    values = np.sort(np.asarray(list(scores), dtype=np.float64))
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("OK-only calibration scores must be finite scalars")
    count = int(values.size)
    allowed = math.floor(count * rate)
    if not count:
        return None, allowed
    threshold = float(np.nextafter(values[count - allowed - 1], np.inf))
    if not math.isfinite(threshold):
        raise ValueError("OK-only boundary has no finite higher threshold")
    return threshold, allowed
