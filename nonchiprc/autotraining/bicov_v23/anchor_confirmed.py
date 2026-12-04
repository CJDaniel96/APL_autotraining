"""Anchor-Confirmed BiCov v2.

This module keeps the proven BiCov v1 reverse-coverage score and adds a small,
normal-only spatial confirmation head.  Its image-level correction is a fixed
bounded agreement residual: BiCov reverse excess multiplied by calibrated
spatial missing-anchor confidence.  Consequently, neither branch can change
the v1 decision by itself.

The design has four invariants.

1. Global SubspaceAD and the BiCov v1 prototype bank remain unchanged.
2. If either reverse or anchor excess is zero, the score is exactly BiCov v1.
3. One fixed configuration is used for every dataset and support count.
4. Only normal support tokens/saliency are used to fit and calibrate the head.

The caller supplies ``reverse_ratio`` from a fitted BiCov v1 model.  Keeping
that dependency outside this file makes the new artifact small and lets old v1
artifacts remain the single source of truth for reverse coverage.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class AnchorConfirmedConfig:
    """Fixed-capacity configuration shared across datasets and shot counts."""

    projection_dim: int = 64
    context_size: int = 3
    variance_shrinkage: float = 0.90
    variance_floor: float = 1.0e-4
    position_tolerance: int = 0

    ring_inner: int = 1
    ring_outer: int = 3
    saliency_temperature: float = 0.15

    normal_quantile: float = 0.95
    local_reference_floor_fraction: float = 0.25
    coherence_size: int = 3
    image_top_fraction: float = 0.01

    rescue_gain: float = 1.0
    v1_gate_temperature: float = 1.0
    epsilon: float = 1.0e-6
    random_seed: int = 3407

    def validate(self) -> None:
        if self.projection_dim <= 0:
            raise ValueError("projection_dim must be positive")
        if self.context_size <= 0 or self.context_size % 2 == 0:
            raise ValueError("context_size must be a positive odd integer")
        if not 0.0 <= self.variance_shrinkage <= 1.0:
            raise ValueError("variance_shrinkage must be in [0, 1]")
        if self.variance_floor <= 0.0:
            raise ValueError("variance_floor must be positive")
        if self.position_tolerance < 0:
            raise ValueError("position_tolerance must be non-negative")
        if self.ring_inner < 0 or self.ring_outer <= self.ring_inner:
            raise ValueError("ring_outer must be greater than ring_inner >= 0")
        if self.saliency_temperature <= 0.0:
            raise ValueError("saliency_temperature must be positive")
        if not 0.5 <= self.normal_quantile < 1.0:
            raise ValueError("normal_quantile must be in [0.5, 1)")
        if not 0.0 < self.local_reference_floor_fraction <= 1.0:
            raise ValueError("local_reference_floor_fraction must be in (0, 1]")
        if self.coherence_size <= 0 or self.coherence_size % 2 == 0:
            raise ValueError("coherence_size must be a positive odd integer")
        if not 0.0 < self.image_top_fraction <= 1.0:
            raise ValueError("image_top_fraction must be in (0, 1]")
        if self.rescue_gain < 0.0:
            raise ValueError("rescue_gain must be non-negative")
        if self.v1_gate_temperature <= 0.0:
            raise ValueError("v1_gate_temperature must be positive")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, object]) -> "AnchorConfirmedConfig":
        known = cls.__dataclass_fields__.keys()
        return cls(**{key: values[key] for key in known if key in values})


@dataclass
class AnchorConfirmedResult:
    anchor_score: float
    anchor_ratio: float
    anchor_excess: float
    confirmation: float
    confirmation_map: np.ndarray
    position_map: np.ndarray
    absence_map: np.ndarray
    global_ratio: Optional[float] = None
    reverse_ratio: Optional[float] = None
    reverse_excess: Optional[float] = None
    v1_gate: Optional[float] = None
    agreement_product: Optional[float] = None
    confirmed_rescue: Optional[float] = None
    base_v1_score: Optional[float] = None
    fused_score: Optional[float] = None


def _validate_tokens(tokens: np.ndarray) -> np.ndarray:
    values = np.asarray(tokens, dtype=np.float32)
    if values.ndim != 4:
        raise ValueError("tokens must have shape [N,H,W,D]")
    if min(values.shape) <= 0:
        raise ValueError("tokens cannot contain an empty dimension")
    if not np.all(np.isfinite(values)):
        raise ValueError("tokens contain NaN or infinite values")
    return values


def _apply_context(tokens: np.ndarray, size: int) -> np.ndarray:
    values = np.asarray(tokens, dtype=np.float32)
    if size == 1:
        return values
    radius = size // 2
    padded = np.pad(
        values,
        ((0, 0), (radius, radius), (radius, radius), (0, 0)),
        mode="edge",
    )
    result = np.zeros_like(values, dtype=np.float32)
    for dy in range(size):
        for dx in range(size):
            result += padded[
                :, dy : dy + values.shape[1], dx : dx + values.shape[2]
            ]
    return result / float(size * size)


def _box_mean(maps: np.ndarray, size: int) -> np.ndarray:
    values = np.asarray(maps, dtype=np.float32)
    squeeze = values.ndim == 2
    if squeeze:
        values = values[None, ...]
    if values.ndim != 3:
        raise ValueError("maps must have shape [N,H,W] or [H,W]")
    if size == 1:
        result = values.copy()
    else:
        radius = size // 2
        padded = np.pad(
            values, ((0, 0), (radius, radius), (radius, radius)), mode="edge"
        )
        result = np.zeros_like(values, dtype=np.float32)
        for dy in range(size):
            for dx in range(size):
                result += padded[
                    :, dy : dy + values.shape[1], dx : dx + values.shape[2]
                ]
        result /= float(size * size)
    return result[0] if squeeze else result


def _ring_offsets(inner: int, outer: int) -> Sequence[Tuple[int, int]]:
    return [
        (dy, dx)
        for dy in range(-outer, outer + 1)
        for dx in range(-outer, outer + 1)
        if inner < max(abs(dy), abs(dx)) <= outer
    ]


def _normalise_saliency(
    saliency: np.ndarray, shape: Tuple[int, int, int]
) -> np.ndarray:
    values = np.asarray(saliency, dtype=np.float32)
    if values.shape != shape:
        raise ValueError(
            f"saliency must have shape {shape}, got {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("saliency contains NaN or infinite values")
    flat = values.reshape(values.shape[0], -1)
    minimum = np.min(flat, axis=1)[:, None, None]
    maximum = np.max(flat, axis=1)[:, None, None]
    return (values - minimum) / np.maximum(maximum - minimum, 1.0e-6)


def _pseudo_absence_statistics(
    tokens: np.ndarray,
    saliency: np.ndarray,
    config: AnchorConfirmedConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build position-conditioned local substrate hypotheses from normal data."""

    n, height, width, channels = tokens.shape
    outer = config.ring_outer
    token_pad = np.pad(
        tokens,
        ((0, 0), (outer, outer), (outer, outer), (0, 0)),
        mode="edge",
    )
    saliency_pad = np.pad(
        saliency,
        ((0, 0), (outer, outer), (outer, outer)),
        mode="edge",
    )
    sum_w = np.zeros((height, width), dtype=np.float64)
    sum_wx = np.zeros((height, width, channels), dtype=np.float64)
    sum_wx2 = np.zeros_like(sum_wx)
    for dy, dx in _ring_offsets(config.ring_inner, config.ring_outer):
        y0 = outer + dy
        x0 = outer + dx
        neighbour = token_pad[:, y0 : y0 + height, x0 : x0 + width]
        neighbour_saliency = saliency_pad[:, y0 : y0 + height, x0 : x0 + width]
        weights = np.exp(
            -neighbour_saliency / config.saliency_temperature
        ).astype(np.float32)
        sum_w += np.sum(weights, axis=0, dtype=np.float64)
        weighted = weights[..., None] * neighbour
        sum_wx += np.sum(weighted, axis=0, dtype=np.float64)
        sum_wx2 += np.sum(weighted * neighbour, axis=0, dtype=np.float64)
    denominator = np.maximum(sum_w[..., None], config.epsilon)
    mean = sum_wx / denominator
    variance = np.maximum(sum_wx2 / denominator - mean * mean, 0.0)
    return (
        mean.astype(np.float32),
        variance.astype(np.float32),
        sum_w.astype(np.float32),
    )


def _robust_local_reference(
    maps: np.ndarray,
    quantile: float,
    floor_fraction: float,
    epsilon: float,
) -> np.ndarray:
    values = np.asarray(maps, dtype=np.float32)
    local = np.quantile(values, quantile, axis=0)
    global_reference = float(np.quantile(values, quantile))
    floor = max(global_reference * floor_fraction, epsilon)
    return np.maximum(local, floor).astype(np.float32)


def _top_mean(values: np.ndarray, fraction: float) -> float:
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    count = max(1, int(np.ceil(flat.size * fraction)))
    if count >= flat.size:
        return float(np.mean(flat))
    selected = np.partition(flat, flat.size - count)[-count:]
    return float(np.mean(selected))


def _position_distances(
    tokens: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    tolerance: int,
    floor: float,
) -> np.ndarray:
    variance = np.maximum(np.asarray(variance, dtype=np.float32), floor)

    def distance(
        candidate_mean: np.ndarray, candidate_variance: np.ndarray
    ) -> np.ndarray:
        diff = tokens - candidate_mean[None, ...]
        return np.sqrt(
            np.mean((diff * diff) / candidate_variance[None, ...], axis=-1)
        ).astype(np.float32)

    if tolerance == 0:
        return distance(mean, variance)
    height, width, _ = mean.shape
    mean_pad = np.pad(
        mean,
        ((tolerance, tolerance), (tolerance, tolerance), (0, 0)),
        mode="edge",
    )
    variance_pad = np.pad(
        variance,
        ((tolerance, tolerance), (tolerance, tolerance), (0, 0)),
        mode="edge",
    )
    best = None
    for dy in range(2 * tolerance + 1):
        for dx in range(2 * tolerance + 1):
            current = distance(
                mean_pad[dy : dy + height, dx : dx + width],
                variance_pad[dy : dy + height, dx : dx + width],
            )
            best = current if best is None else np.minimum(best, current)
    assert best is not None
    return best.astype(np.float32)


def _absence_evidence(
    tokens: np.ndarray,
    present_mean: np.ndarray,
    present_variance: np.ndarray,
    absence_mean: np.ndarray,
    absence_variance: np.ndarray,
    requiredness: np.ndarray,
    floor: float,
) -> np.ndarray:
    present_variance = np.maximum(present_variance, floor)
    absence_variance = np.maximum(absence_variance, floor)
    present_diff = tokens - present_mean[None, ...]
    absence_diff = tokens - absence_mean[None, ...]
    present_nll = 0.5 * np.mean(
        np.log(present_variance[None, ...])
        + (present_diff * present_diff) / present_variance[None, ...],
        axis=-1,
    )
    absence_nll = 0.5 * np.mean(
        np.log(absence_variance[None, ...])
        + (absence_diff * absence_diff) / absence_variance[None, ...],
        axis=-1,
    )
    return (
        np.maximum(present_nll - absence_nll, 0.0) * requiredness[None, ...]
    ).astype(np.float32)


def _cross_fitted_calibration_maps(
    projected: np.ndarray,
    global_variance: np.ndarray,
    absence_mean: np.ndarray,
    absence_variance: np.ndarray,
    requiredness: np.ndarray,
    config: AnchorConfirmedConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score every normal support against statistics that exclude itself.

    Using the fitted samples to both estimate a position prototype and calibrate
    its residual produces an optimistically small reference, especially at
    4-shot.  Deleted (leave-one-support-out) means and variances make calibration
    predictive without reserving validation images or changing the rule by shot
    count.  The final model is still fitted once on all normal supports.
    """

    values = np.asarray(projected, dtype=np.float32)
    n_images, height, width, _ = values.shape
    if n_images == 1:
        mean = values[0]
        variance = np.broadcast_to(
            np.maximum(global_variance, config.variance_floor), mean.shape
        ).astype(np.float32)
        position = _position_distances(
            values,
            mean,
            variance,
            config.position_tolerance,
            config.variance_floor,
        )
        absence = _absence_evidence(
            values,
            mean,
            variance,
            absence_mean,
            absence_variance,
            requiredness,
            config.variance_floor,
        )
        return position, absence

    total = np.sum(values, axis=0, dtype=np.float64)
    total_square = np.sum(
        np.asarray(values, dtype=np.float64) ** 2, axis=0, dtype=np.float64
    )
    count = n_images - 1
    position_maps = np.empty((n_images, height, width), dtype=np.float32)
    absence_maps = np.empty_like(position_maps)
    alpha = config.variance_shrinkage
    global_variance = np.asarray(global_variance, dtype=np.float64)

    for index in range(n_images):
        held_out = np.asarray(values[index], dtype=np.float64)
        deleted_sum = total - held_out
        deleted_mean = deleted_sum / float(count)
        if count > 1:
            deleted_square = total_square - held_out * held_out
            deleted_ss = deleted_square - deleted_sum * deleted_sum / float(
                count
            )
            deleted_variance = np.maximum(deleted_ss / float(count - 1), 0.0)
        else:
            deleted_variance = np.zeros_like(deleted_mean)
        deleted_variance = np.maximum(
            alpha * deleted_variance
            + (1.0 - alpha) * global_variance[None, None, :],
            config.variance_floor,
        ).astype(np.float32)
        deleted_mean = deleted_mean.astype(np.float32)
        position_maps[index] = _position_distances(
            values[index : index + 1],
            deleted_mean,
            deleted_variance,
            config.position_tolerance,
            config.variance_floor,
        )[0]
        absence_maps[index] = _absence_evidence(
            values[index : index + 1],
            deleted_mean,
            deleted_variance,
            absence_mean,
            absence_variance,
            requiredness,
            config.variance_floor,
        )[0]
    return position_maps, absence_maps


class AnchorConfirmedBiCovV2:
    """Compact spatial confirmation head composed with an unchanged BiCov v1."""

    ARTIFACT_VERSION = "anchor_confirmed_bicov_v2.2"

    def __init__(self, config: Optional[AnchorConfirmedConfig] = None) -> None:
        self.config = config or AnchorConfirmedConfig()
        self.config.validate()
        self.channel_indices: Optional[np.ndarray] = None
        self.present_mean: Optional[np.ndarray] = None
        self.present_variance: Optional[np.ndarray] = None
        self.absence_mean: Optional[np.ndarray] = None
        self.absence_variance: Optional[np.ndarray] = None
        self.requiredness: Optional[np.ndarray] = None
        self.position_reference: Optional[np.ndarray] = None
        self.absence_reference: Optional[np.ndarray] = None
        self.confirmation_reference: Optional[float] = None
        self.grid_height: Optional[int] = None
        self.grid_width: Optional[int] = None
        self.feature_dim: Optional[int] = None

    @property
    def is_fitted(self) -> bool:
        return self.present_mean is not None

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("AnchorConfirmedBiCovV2 is not fitted")

    def _project(self, tokens: np.ndarray) -> np.ndarray:
        self._require_fitted()
        assert self.channel_indices is not None and self.feature_dim is not None
        values = np.asarray(tokens, dtype=np.float32)
        if values.shape[-1] != self.feature_dim:
            raise ValueError(
                f"feature dimension must be {self.feature_dim}, got {values.shape[-1]}"
            )
        return values[..., self.channel_indices]

    def fit(
        self,
        normal_tokens: np.ndarray,
        normal_saliency: Optional[np.ndarray] = None,
    ) -> "AnchorConfirmedBiCovV2":
        """Fit compact position/pseudo-absence statistics using normal data only."""

        tokens = _validate_tokens(normal_tokens)
        n_images, height, width, feature_dim = tokens.shape
        projection_dim = min(self.config.projection_dim, feature_dim)
        contextual = _apply_context(tokens, self.config.context_size)
        if normal_saliency is None:
            saliency = np.ones((n_images, height, width), dtype=np.float32)
        else:
            saliency = _normalise_saliency(
                normal_saliency, (n_images, height, width)
            )

        present_mean_full = np.mean(contextual, axis=0, dtype=np.float64)
        if n_images > 1:
            present_variance_full = np.var(
                contextual, axis=0, ddof=1, dtype=np.float64
            )
        else:
            present_variance_full = np.zeros_like(present_mean_full)
        flat = contextual.reshape(-1, contextual.shape[-1])
        global_variance_full = np.var(
            flat, axis=0, ddof=1 if flat.shape[0] > 1 else 0, dtype=np.float64
        )
        alpha = self.config.variance_shrinkage
        present_variance_full = (
            alpha * present_variance_full
            + (1.0 - alpha) * global_variance_full[None, None, :]
        )

        absence_mean_full, absence_variance_full, _ = (
            _pseudo_absence_statistics(contextual, saliency, self.config)
        )
        absence_variance_full = (
            alpha * absence_variance_full
            + (1.0 - alpha) * global_variance_full[None, None, :]
        )
        # Select channels using only normal data.  High scores identify feature
        # dimensions for which an expected local appearance is consistently
        # distinguishable from its low-saliency ring substrate.  This is more
        # appropriate for missing-part confirmation than random channels while
        # preserving a fixed 64-D capacity for every dataset and shot count.
        pooled_full = np.maximum(
            0.5 * (present_variance_full + absence_variance_full),
            self.config.variance_floor,
        )
        channel_separation = np.mean(
            ((present_mean_full - absence_mean_full) ** 2) / pooled_full,
            axis=(0, 1),
        )
        # Stable mergesort gives deterministic index-order tie breaking.
        ranked = np.argsort(-channel_separation, kind="stable")
        channel_indices = np.sort(ranked[:projection_dim]).astype(np.int32)
        projected = contextual[..., channel_indices]
        present_mean = present_mean_full[..., channel_indices]
        present_variance = present_variance_full[..., channel_indices]
        absence_mean = absence_mean_full[..., channel_indices]
        absence_variance = absence_variance_full[..., channel_indices]
        present_variance = np.maximum(
            present_variance, self.config.variance_floor
        ).astype(np.float32)
        absence_variance = np.maximum(
            absence_variance, self.config.variance_floor
        ).astype(np.float32)
        present_mean = present_mean.astype(np.float32)
        absence_mean = absence_mean.astype(np.float32)

        pooled_variance = np.maximum(
            0.5 * (present_variance + absence_variance),
            self.config.variance_floor,
        )
        separation = np.sqrt(
            np.mean(
                ((present_mean - absence_mean) ** 2) / pooled_variance,
                axis=-1,
            )
        )
        positive = separation[separation > 0.0]
        scale = (
            float(np.quantile(positive, 0.90))
            if positive.size
            else self.config.epsilon
        )
        requiredness = np.clip(
            separation / max(scale, self.config.epsilon), 0.0, 1.0
        ).astype(np.float32)

        # Calibrate on held-out normal predictions rather than in-sample
        # residuals.  This removes the severe small-shot optimism while keeping
        # one fixed training rule for 1-shot, 4-shot and full-shot protocols.
        position_maps, absence_maps = _cross_fitted_calibration_maps(
            projected,
            global_variance_full[channel_indices],
            absence_mean,
            absence_variance,
            requiredness,
            self.config,
        )
        position_reference = _robust_local_reference(
            position_maps,
            self.config.normal_quantile,
            self.config.local_reference_floor_fraction,
            self.config.epsilon,
        )
        absence_reference = _robust_local_reference(
            absence_maps,
            self.config.normal_quantile,
            self.config.local_reference_floor_fraction,
            self.config.epsilon,
        )
        confirmation_maps = self._confirmation_maps_from_components(
            position_maps,
            absence_maps,
            position_reference,
            absence_reference,
        )
        normal_scores = np.asarray(
            [
                _top_mean(value, self.config.image_top_fraction)
                for value in confirmation_maps
            ],
            dtype=np.float32,
        )
        confirmation_reference = max(
            float(np.quantile(normal_scores, self.config.normal_quantile)),
            self.config.epsilon,
        )

        self.channel_indices = channel_indices
        self.present_mean = present_mean
        self.present_variance = present_variance
        self.absence_mean = absence_mean.astype(np.float32)
        self.absence_variance = absence_variance
        self.requiredness = requiredness
        self.position_reference = position_reference
        self.absence_reference = absence_reference
        self.confirmation_reference = confirmation_reference
        self.grid_height = int(height)
        self.grid_width = int(width)
        self.feature_dim = int(feature_dim)
        return self

    def _confirmation_maps_from_components(
        self,
        position_maps: np.ndarray,
        absence_maps: np.ndarray,
        position_reference: np.ndarray,
        absence_reference: np.ndarray,
    ) -> np.ndarray:
        position_ratio = np.asarray(
            position_maps, dtype=np.float32
        ) / np.maximum(position_reference[None, ...], self.config.epsilon)
        absence_ratio = np.asarray(absence_maps, dtype=np.float32) / np.maximum(
            absence_reference[None, ...], self.config.epsilon
        )
        joint = np.minimum(position_ratio, absence_ratio)
        local_support = _box_mean(joint, self.config.coherence_size)
        return np.sqrt(np.maximum(joint * local_support, 0.0)).astype(
            np.float32
        )

    def _score_anchor(self, query_tokens: np.ndarray) -> AnchorConfirmedResult:
        self._require_fitted()
        assert self.present_mean is not None
        assert self.present_variance is not None
        assert self.absence_mean is not None
        assert self.absence_variance is not None
        assert self.requiredness is not None
        assert self.position_reference is not None
        assert self.absence_reference is not None
        assert self.confirmation_reference is not None
        assert self.grid_height is not None and self.grid_width is not None

        query = np.asarray(query_tokens, dtype=np.float32)
        expected = (self.grid_height, self.grid_width, self.feature_dim)
        if query.shape != expected:
            raise ValueError(
                f"query_tokens shape must be {expected}, got {query.shape}"
            )
        projected = _apply_context(
            self._project(query[None, ...]), self.config.context_size
        )
        position = _position_distances(
            projected,
            self.present_mean,
            self.present_variance,
            self.config.position_tolerance,
            self.config.variance_floor,
        )
        absence = _absence_evidence(
            projected,
            self.present_mean,
            self.present_variance,
            self.absence_mean,
            self.absence_variance,
            self.requiredness,
            self.config.variance_floor,
        )
        confirmation_map = self._confirmation_maps_from_components(
            position,
            absence,
            self.position_reference,
            self.absence_reference,
        )[0]
        anchor_score = _top_mean(
            confirmation_map, self.config.image_top_fraction
        )
        anchor_ratio = anchor_score / max(
            self.confirmation_reference, self.config.epsilon
        )
        anchor_excess = max(float(anchor_ratio) - 1.0, 0.0)
        confirmation = anchor_excess / (1.0 + anchor_excess)
        return AnchorConfirmedResult(
            anchor_score=float(anchor_score),
            anchor_ratio=float(anchor_ratio),
            anchor_excess=float(anchor_excess),
            confirmation=float(confirmation),
            confirmation_map=confirmation_map.astype(np.float32),
            position_map=position[0].astype(np.float32),
            absence_map=absence[0].astype(np.float32),
        )

    def fuse_evidence(
        self,
        global_ratio: float,
        reverse_ratio: float,
        anchor_excess: float,
    ) -> Tuple[float, float, float, float, float, float]:
        """Fuse two calibrated excesses using a bounded agreement residual.

        Returns reverse excess, v1 gate, agreement product, confirmed rescue,
        v1 score and final score.  Bounding the anchor branch prevents its
        scale from overwhelming the unchanged BiCov v1 structural score.
        """

        global_ratio = max(float(global_ratio), 0.0)
        reverse_excess = max(float(reverse_ratio) - 1.0, 0.0)
        anchor_excess = max(float(anchor_excess), 0.0)
        v1_gate = float(np.exp(-global_ratio / self.config.v1_gate_temperature))
        base_v1_score = float(
            global_ratio + self.config.rescue_gain * v1_gate * reverse_excess
        )
        anchor_confidence = float(anchor_excess / (1.0 + anchor_excess))
        agreement_product = float(anchor_confidence * reverse_excess)
        confirmed_rescue = agreement_product
        fused_score = float(base_v1_score + confirmed_rescue)
        return (
            reverse_excess,
            v1_gate,
            agreement_product,
            confirmed_rescue,
            base_v1_score,
            fused_score,
        )

    def score(
        self,
        query_tokens: np.ndarray,
        reverse_ratio: Optional[float] = None,
        global_score: Optional[float] = None,
        global_reference: Optional[float] = None,
    ) -> AnchorConfirmedResult:
        result = self._score_anchor(query_tokens)
        if reverse_ratio is None and global_score is None:
            return result
        if (
            reverse_ratio is None
            or global_score is None
            or global_reference is None
        ):
            raise ValueError(
                "reverse_ratio, global_score and global_reference must be supplied together"
            )
        global_ratio = max(
            float(global_score)
            / max(float(global_reference), self.config.epsilon),
            0.0,
        )
        (
            reverse_excess,
            v1_gate,
            agreement_product,
            confirmed_rescue,
            base_v1_score,
            fused_score,
        ) = self.fuse_evidence(
            global_ratio, reverse_ratio, result.anchor_excess
        )
        result.global_ratio = float(global_ratio)
        result.reverse_ratio = float(reverse_ratio)
        result.reverse_excess = float(reverse_excess)
        result.v1_gate = float(v1_gate)
        result.agreement_product = float(agreement_product)
        result.confirmed_rescue = float(confirmed_rescue)
        result.base_v1_score = float(base_v1_score)
        result.fused_score = float(fused_score)
        return result

    def score_batch(
        self,
        query_tokens: np.ndarray,
        reverse_ratios: Optional[Sequence[float]] = None,
        global_scores: Optional[Sequence[float]] = None,
        global_reference: Optional[float] = None,
    ) -> Sequence[AnchorConfirmedResult]:
        queries = _validate_tokens(query_tokens)
        if reverse_ratios is None and global_scores is None:
            return [self.score(query) for query in queries]
        if reverse_ratios is None or global_scores is None:
            raise ValueError(
                "reverse_ratios and global_scores must be supplied together"
            )
        if len(reverse_ratios) != len(queries) or len(global_scores) != len(
            queries
        ):
            raise ValueError(
                "score array lengths must equal query batch length"
            )
        return [
            self.score(query, reverse_ratio, global_score, global_reference)
            for query, reverse_ratio, global_score in zip(
                queries, reverse_ratios, global_scores
            )
        ]

    def metadata(self) -> Dict[str, object]:
        self._require_fitted()
        assert self.channel_indices is not None
        return {
            "method": "anchor_confirmed_bicov_v2",
            "artifact_version": self.ARTIFACT_VERSION,
            "config": self.config.to_dict(),
            "grid_shape": [self.grid_height, self.grid_width],
            "feature_dim": self.feature_dim,
            "selected_feature_dim": int(self.channel_indices.size),
            "confirmation_reference": self.confirmation_reference,
            "normal_calibration": "leave-one-support-out predictive residuals",
            "fusion": (
                "BiCov_v1(G, reverse_ratio) + "
                "bounded_anchor_confidence * max(reverse_ratio-1,0)"
            ),
            "fallback": (
                "zero anchor excess or zero reverse excess is exactly BiCov v1"
            ),
        }

    def save(self, path: Path | str) -> None:
        self._require_fitted()
        assert self.channel_indices is not None
        assert self.present_mean is not None
        assert self.present_variance is not None
        assert self.absence_mean is not None
        assert self.absence_variance is not None
        assert self.requiredness is not None
        assert self.position_reference is not None
        assert self.absence_reference is not None
        assert self.confirmation_reference is not None
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            version=np.asarray(self.ARTIFACT_VERSION),
            config_json=np.asarray(
                json.dumps(self.config.to_dict(), sort_keys=True)
            ),
            channel_indices=self.channel_indices.astype(np.int32),
            present_mean=self.present_mean.astype(np.float32),
            present_variance=self.present_variance.astype(np.float32),
            absence_mean=self.absence_mean.astype(np.float32),
            absence_variance=self.absence_variance.astype(np.float32),
            requiredness=self.requiredness.astype(np.float32),
            position_reference=self.position_reference.astype(np.float32),
            absence_reference=self.absence_reference.astype(np.float32),
            confirmation_reference=np.asarray(
                self.confirmation_reference, dtype=np.float32
            ),
            grid_height=np.asarray(self.grid_height, dtype=np.int32),
            grid_width=np.asarray(self.grid_width, dtype=np.int32),
            feature_dim=np.asarray(self.feature_dim, dtype=np.int32),
        )

    @classmethod
    def load(cls, path: Path | str) -> "AnchorConfirmedBiCovV2":
        with np.load(Path(path), allow_pickle=False) as arrays:
            version = str(np.asarray(arrays["version"]).item())
            if version != cls.ARTIFACT_VERSION:
                raise ValueError(
                    f"unsupported artifact version {version!r}; "
                    f"expected {cls.ARTIFACT_VERSION!r}"
                )
            config = AnchorConfirmedConfig.from_dict(
                json.loads(str(np.asarray(arrays["config_json"]).item()))
            )
            model = cls(config)
            model.channel_indices = arrays["channel_indices"].astype(np.int32)
            model.present_mean = arrays["present_mean"].astype(np.float32)
            model.present_variance = arrays["present_variance"].astype(
                np.float32
            )
            model.absence_mean = arrays["absence_mean"].astype(np.float32)
            model.absence_variance = arrays["absence_variance"].astype(
                np.float32
            )
            model.requiredness = arrays["requiredness"].astype(np.float32)
            model.position_reference = arrays["position_reference"].astype(
                np.float32
            )
            model.absence_reference = arrays["absence_reference"].astype(
                np.float32
            )
            model.confirmation_reference = float(
                np.asarray(arrays["confirmation_reference"]).item()
            )
            model.grid_height = int(np.asarray(arrays["grid_height"]).item())
            model.grid_width = int(np.asarray(arrays["grid_width"]).item())
            model.feature_dim = int(np.asarray(arrays["feature_dim"]).item())
        return model


def fuse_anchor_confirmed_map_v2_2_reference(
    global_map: np.ndarray,
    reverse_map: np.ndarray,
    confirmation_map: np.ndarray,
    result: AnchorConfirmedResult,
    global_reference: float,
    reverse_map_reference: float,
    confirmation_reference: float,
    config: AnchorConfirmedConfig,
) -> np.ndarray:
    """Dense-map counterpart of the fallback-preserving image fusion.

    The first two terms reproduce the old v1 map.  The third term localizes the
    fixed bounded-agreement correction and is scaled so its top region equals
    the additional image-level confirmed rescue.
    """

    if (
        result.v1_gate is None
        or result.reverse_excess is None
        or result.confirmed_rescue is None
    ):
        raise ValueError("result must include fused v1/anchor evidence")
    global_ratio_map = np.asarray(global_map, dtype=np.float32) / max(
        float(global_reference), config.epsilon
    )
    reverse_residual = np.maximum(
        np.asarray(reverse_map, dtype=np.float32)
        / max(float(reverse_map_reference), config.epsilon)
        - 1.0,
        0.0,
    )
    base_v1_map = (
        global_ratio_map
        + config.rescue_gain * float(result.v1_gate) * reverse_residual
    )

    confirmation_excess = np.maximum(
        np.asarray(confirmation_map, dtype=np.float32)
        / max(float(confirmation_reference), config.epsilon)
        - 1.0,
        0.0,
    )
    # Match the bounded image-level confidence before spatial normalization.
    # Without this bound, one interpolated pixel can dominate the heatmap even
    # when a coherent missing-component region was correctly identified.
    local_confidence = confirmation_excess / (1.0 + confirmation_excess)
    shape_scale = _top_mean(local_confidence, config.image_top_fraction)
    if shape_scale <= config.epsilon or result.confirmed_rescue <= 0.0:
        return base_v1_map.astype(np.float32)
    shape = local_confidence / shape_scale
    extra_amplitude = float(result.confirmed_rescue)
    return (base_v1_map + extra_amplitude * shape).astype(np.float32)


def fuse_anchor_confirmed_map(
    global_map: np.ndarray,
    reverse_map: np.ndarray,
    confirmation_map: np.ndarray,
    result: AnchorConfirmedResult,
    global_reference: float,
    reverse_map_reference: float,
    confirmation_reference: float,
    config: AnchorConfirmedConfig,
) -> np.ndarray:
    """BiCov v2.3 score-preserving dense localization fusion.

    Image-level scoring remains entirely owned by ``fuse_evidence``.  This
    function only changes where already-confirmed missing-component evidence
    is represented in the dense output.

    The v2.2 map adds the scalar confirmed rescue to the anchor shape.  That is
    deliberately conservative, but a narrow Global/Reverse peak can then hide
    a coherent missing-component region.  V2.3 instead performs calibrated
    agreement-gated max fusion:

    * Global + Reverse remains the immutable base map.
    * Reverse and Anchor must both exceed their normal-only references; zero
      agreement therefore falls back exactly to the v1 base map.
    * The Anchor map is expressed as a ratio to its normal-only reference, just
      like the Global map is expressed as a ratio to its own normal reference.
    * The already-frozen image-level ``confirmed_rescue`` is clipped to [0, 1]
      and used only as an agreement gate for the Anchor excess.
    * A pixel is promoted only when the gated Anchor branch is stronger than
      the immutable Global/Reverse base map; existing values are never reduced.

    This introduces no dataset-, category-, or shot-specific switch and no new
    tunable coefficient.  It also cannot change ``result.fused_score``.
    """

    if (
        result.v1_gate is None
        or result.reverse_excess is None
        or result.confirmed_rescue is None
        or result.fused_score is None
    ):
        raise ValueError("result must include fused v1/anchor evidence")

    global_ratio_map = np.asarray(global_map, dtype=np.float32) / max(
        float(global_reference), config.epsilon
    )
    reverse_residual = np.maximum(
        np.asarray(reverse_map, dtype=np.float32)
        / max(float(reverse_map_reference), config.epsilon)
        - 1.0,
        0.0,
    )
    base_v1_map = (
        global_ratio_map
        + config.rescue_gain * float(result.v1_gate) * reverse_residual
    ).astype(np.float32)

    anchor_ratio_map = np.asarray(confirmation_map, dtype=np.float32) / max(
        float(confirmation_reference), config.epsilon
    )
    anchor_excess_map = np.maximum(anchor_ratio_map - 1.0, 0.0)
    agreement_weight = float(np.clip(result.confirmed_rescue, 0.0, 1.0))
    if agreement_weight <= config.epsilon or not np.any(
        anchor_excess_map > 0.0
    ):
        return base_v1_map

    confirmed_anchor_map = 1.0 + agreement_weight * anchor_excess_map
    promoted = np.where(
        anchor_excess_map > 0.0,
        np.maximum(base_v1_map, confirmed_anchor_map),
        base_v1_map,
    )
    return promoted.astype(np.float32)


def _synthetic_self_test() -> None:
    rng = np.random.default_rng(7)
    n_images, height, width, feature_dim = 8, 12, 12, 96
    background = rng.normal(0.0, 0.08, size=(feature_dim,)).astype(np.float32)
    component = background.copy()
    component[:24] += 1.5
    normal = np.empty((n_images, height, width, feature_dim), dtype=np.float32)
    saliency = np.full((n_images, height, width), 0.05, dtype=np.float32)
    for index in range(n_images):
        normal[index] = background + rng.normal(
            0.0, 0.03, size=(height, width, feature_dim)
        )
        normal[index, 4:8, 4:8] = component + rng.normal(
            0.0, 0.03, size=(4, 4, feature_dim)
        )
        saliency[index, 4:8, 4:8] = 1.0

    model = AnchorConfirmedBiCovV2(
        AnchorConfirmedConfig(projection_dim=48, context_size=1)
    ).fit(normal, saliency)
    good = normal[0].copy()
    missing = good.copy()
    missing[4:8, 4:8] = background
    good_result = model.score(
        good, reverse_ratio=1.02, global_score=1.0, global_reference=1.0
    )
    missing_result = model.score(
        missing, reverse_ratio=2.0, global_score=1.2, global_reference=1.0
    )
    if missing_result.anchor_ratio <= good_result.anchor_ratio:
        raise AssertionError(
            "synthetic missing part did not increase anchor ratio"
        )
    _, _, _, _, base, fallback = model.fuse_evidence(1.3, 1.7, 0.0)
    if not np.isclose(base, fallback, atol=1.0e-12, rtol=0.0):
        raise AssertionError(
            "zero confirmation does not exactly recover BiCov v1"
        )
    _, _, _, _, base, fallback = model.fuse_evidence(1.3, 1.0, 9.0)
    if not np.isclose(base, fallback, atol=1.0e-12, rtol=0.0):
        raise AssertionError(
            "zero reverse excess does not exactly recover BiCov v1"
        )
    if (
        missing_result.fused_score is None
        or missing_result.base_v1_score is None
    ):
        raise AssertionError("missing fused scores were not populated")
    if missing_result.fused_score <= missing_result.base_v1_score:
        raise AssertionError("confirmed missing evidence did not add rescue")

    artifact = Path(__file__).with_name("_anchor_confirmed_self_test.npz")
    try:
        model.save(artifact)
        restored = AnchorConfirmedBiCovV2.load(artifact)
        restored_result = restored.score(
            missing, reverse_ratio=2.0, global_score=1.2, global_reference=1.0
        )
        if not np.isclose(
            missing_result.fused_score,
            restored_result.fused_score,
            atol=1.0e-6,
        ):
            raise AssertionError("save/load changed the fused score")
    finally:
        artifact.unlink(missing_ok=True)
    print(
        "Anchor-Confirmed BiCov v2 self-test passed: "
        f"good anchor={good_result.anchor_ratio:.4f}, "
        f"missing anchor={missing_result.anchor_ratio:.4f}"
    )


if __name__ == "__main__":
    _synthetic_self_test()
