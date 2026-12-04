"""Position-aware one-to-one matching used by reverse coverage."""

from __future__ import annotations

from typing import Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except (
    ImportError
) as exc:  # pragma: no cover - exercised only on incomplete envs
    linear_sum_assignment = None
    _SCIPY_IMPORT_ERROR = exc
else:
    _SCIPY_IMPORT_ERROR = None


def l2_normalize(x: np.ndarray, epsilon: float = 1.0e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, epsilon)


def grid_coordinates(height: int, width: int) -> np.ndarray:
    """Return H*W coordinates in [-1, 1], ordered like flattened HWC tokens."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack((yy, xx), axis=-1).reshape(-1, 2)


def build_cost_matrix(
    prototypes: np.ndarray,
    prototype_positions: np.ndarray,
    prototype_position_variances: np.ndarray,
    query_tokens: np.ndarray,
    query_positions: np.ndarray,
    position_weight: float,
    position_variance_floor: float,
    max_spatial_cost: float,
) -> np.ndarray:
    """Cosine appearance cost plus uncertainty-aware position cost."""
    prototypes = l2_normalize(prototypes)
    query_tokens = l2_normalize(query_tokens)
    feature_cost = np.clip(1.0 - prototypes @ query_tokens.T, 0.0, 2.0)

    delta = prototype_positions[:, None, :] - query_positions[None, :, :]
    denominator = (
        prototype_position_variances[:, None, :] + position_variance_floor
    )
    spatial_cost = np.mean(np.square(delta) / denominator, axis=-1)
    spatial_cost = np.clip(spatial_cost, 0.0, max_spatial_cost)
    return (feature_cost + position_weight * spatial_cost).astype(np.float32)


def one_to_one_match(
    cost_matrix: np.ndarray,
    requiredness: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assign each normal prototype to a unique query token.

    The rectangular Hungarian assignment prevents one visually plausible query
    patch from explaining several expected components at the same time.
    """
    if linear_sum_assignment is None:
        raise RuntimeError(
            "BiCov-SubspaceAD requires scipy for exact one-to-one matching"
        ) from _SCIPY_IMPORT_ERROR

    cost = np.asarray(cost_matrix, dtype=np.float32)
    weights = np.asarray(requiredness, dtype=np.float32).reshape(-1)
    if cost.ndim != 2:
        raise ValueError("cost_matrix must have shape [K, T]")
    if weights.shape[0] != cost.shape[0]:
        raise ValueError("requiredness length must equal K")
    if cost.shape[0] > cost.shape[1]:
        raise ValueError(
            "query must contain at least as many tokens as prototypes"
        )

    # All prototypes are assigned. Weighting only resolves competition for the
    # same query patch in favour of prototypes that recur across normal images.
    assignment_cost = cost * (0.5 + weights[:, None])
    rows, cols = linear_sum_assignment(assignment_cost)
    order = np.argsort(rows)
    cols = cols[order].astype(np.int64, copy=False)
    matched_cost = cost[np.arange(cost.shape[0]), cols]
    return matched_cost.astype(np.float32), cols


def scatter_expected_evidence(
    evidence: np.ndarray,
    prototype_positions: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Scatter missing evidence onto the expected component locations."""
    output = np.zeros((height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)
    y = np.rint((prototype_positions[:, 0] + 1.0) * 0.5 * (height - 1)).astype(
        int
    )
    x = np.rint((prototype_positions[:, 1] + 1.0) * 0.5 * (width - 1)).astype(
        int
    )
    y = np.clip(y, 0, height - 1)
    x = np.clip(x, 0, width - 1)
    np.add.at(output, (y, x), np.asarray(evidence, dtype=np.float32))
    np.add.at(counts, (y, x), 1.0)
    return output / np.maximum(counts, 1.0)
