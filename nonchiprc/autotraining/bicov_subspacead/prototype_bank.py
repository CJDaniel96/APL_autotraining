"""Fixed-size expected-feature bank for reverse missing-component coverage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .config import BiCovConfig
from .matching import (
    build_cost_matrix,
    grid_coordinates,
    l2_normalize,
    one_to_one_match,
    scatter_expected_evidence,
)


def _validate_tokens(tokens: np.ndarray) -> np.ndarray:
    array = np.asarray(tokens, dtype=np.float32)
    if array.ndim != 4:
        raise ValueError("tokens must have shape [N, H, W, D]")
    if min(array.shape) <= 0:
        raise ValueError("tokens cannot contain an empty dimension")
    if not np.all(np.isfinite(array)):
        raise ValueError("tokens contain NaN or infinite values")
    return l2_normalize(array)


def _even_indices(length: int, count: int) -> np.ndarray:
    if count >= length:
        return np.arange(length, dtype=np.int64)
    return np.unique(np.linspace(0, length - 1, count, dtype=np.int64))


def _balanced_candidates(
    tokens: np.ndarray,
    coordinates: np.ndarray,
    budget: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample the same maximum quota from each normal image.

    The rule is identical for 4-shot and full-shot.  It prevents full-shot
    categories from making the model larger or allowing repeated backgrounds to
    dominate the expected-component bank.
    """
    n_images, height, width, feature_dim = tokens.shape
    flat = tokens.reshape(n_images, height * width, feature_dim)
    quota = max(1, int(np.ceil(budget / n_images)))
    feature_parts = []
    coordinate_parts = []
    for image_tokens in flat:
        selected = _even_indices(
            image_tokens.shape[0], min(quota, image_tokens.shape[0])
        )
        feature_parts.append(image_tokens[selected])
        coordinate_parts.append(coordinates[selected])
    features = np.concatenate(feature_parts, axis=0)
    positions = np.concatenate(coordinate_parts, axis=0)
    if features.shape[0] > budget:
        selected = _even_indices(features.shape[0], budget)
        features = features[selected]
        positions = positions[selected]
    return features, positions


def _farthest_first(features: np.ndarray, count: int) -> np.ndarray:
    """Deterministic cosine k-center initialization."""
    count = min(count, features.shape[0])
    mean_feature = l2_normalize(features.mean(axis=0, keepdims=True))[0]
    first = int(np.argmin(features @ mean_feature))
    selected = np.empty(count, dtype=np.int64)
    selected[0] = first
    min_distance = 1.0 - features @ features[first]
    for index in range(1, count):
        next_index = int(np.argmax(min_distance))
        selected[index] = next_index
        distance = 1.0 - features @ features[next_index]
        min_distance = np.minimum(min_distance, distance)
        min_distance[selected[: index + 1]] = -1.0
    return selected


def _refine_prototypes(
    candidates: np.ndarray,
    seeds: np.ndarray,
    steps: int,
) -> np.ndarray:
    prototypes = l2_normalize(seeds)
    for _ in range(steps):
        assignment = np.argmax(candidates @ prototypes.T, axis=1)
        updated = np.zeros_like(prototypes)
        counts = np.bincount(assignment, minlength=prototypes.shape[0])
        np.add.at(updated, assignment, candidates)
        nonempty = counts > 0
        updated[nonempty] /= counts[nonempty, None]
        updated[~nonempty] = prototypes[~nonempty]
        prototypes = l2_normalize(updated)
    return prototypes


def _weighted_top_mean(
    values: np.ndarray,
    weights: np.ndarray,
    top_fraction: float,
    epsilon: float,
) -> float:
    count = max(1, int(np.ceil(values.shape[0] * top_fraction)))
    priority = values * weights
    selected = np.argpartition(priority, -count)[-count:]
    return float(
        np.sum(values[selected] * weights[selected])
        / max(float(np.sum(weights[selected])), epsilon)
    )


@dataclass
class CoverageOutput:
    raw_missing_score: float
    calibrated_missing_score: float
    reverse_ratio: float
    anomaly_map: np.ndarray
    matched_costs: np.ndarray
    matched_query_indices: np.ndarray


@dataclass
class PrototypeBank:
    prototypes: np.ndarray
    positions: np.ndarray
    position_variances: np.ndarray
    requiredness: np.ndarray
    normal_cost_reference: np.ndarray
    image_score_reference: float
    grid_height: int
    grid_width: int

    @property
    def feature_dim(self) -> int:
        return int(self.prototypes.shape[1])

    @property
    def prototype_count(self) -> int:
        return int(self.prototypes.shape[0])

    def as_arrays(self) -> Dict[str, np.ndarray]:
        return {
            "prototypes": self.prototypes.astype(np.float32),
            "positions": self.positions.astype(np.float32),
            "position_variances": self.position_variances.astype(np.float32),
            "requiredness": self.requiredness.astype(np.float32),
            "normal_cost_reference": self.normal_cost_reference.astype(
                np.float32
            ),
            "image_score_reference": np.asarray(
                self.image_score_reference, dtype=np.float32
            ),
            "grid_height": np.asarray(self.grid_height, dtype=np.int32),
            "grid_width": np.asarray(self.grid_width, dtype=np.int32),
        }

    @classmethod
    def from_arrays(cls, arrays: Dict[str, np.ndarray]) -> "PrototypeBank":
        return cls(
            prototypes=np.asarray(arrays["prototypes"], dtype=np.float32),
            positions=np.asarray(arrays["positions"], dtype=np.float32),
            position_variances=np.asarray(
                arrays["position_variances"], dtype=np.float32
            ),
            requiredness=np.asarray(arrays["requiredness"], dtype=np.float32),
            normal_cost_reference=np.asarray(
                arrays["normal_cost_reference"], dtype=np.float32
            ),
            image_score_reference=float(
                np.asarray(arrays["image_score_reference"])
            ),
            grid_height=int(np.asarray(arrays["grid_height"])),
            grid_width=int(np.asarray(arrays["grid_width"])),
        )

    def _costs_for_image(
        self,
        tokens: np.ndarray,
        config: BiCovConfig,
    ) -> Tuple[np.ndarray, np.ndarray]:
        query = np.asarray(tokens, dtype=np.float32)
        if query.shape != (self.grid_height, self.grid_width, self.feature_dim):
            raise ValueError(
                "query token shape must equal training grid and feature dimension: "
                f"expected {(self.grid_height, self.grid_width, self.feature_dim)}, "
                f"got {query.shape}"
            )
        query = l2_normalize(
            query.reshape(-1, self.feature_dim), config.epsilon
        )
        query_positions = grid_coordinates(self.grid_height, self.grid_width)
        cost = build_cost_matrix(
            self.prototypes,
            self.positions,
            self.position_variances,
            query,
            query_positions,
            config.position_weight,
            config.position_variance_floor,
            config.max_spatial_cost,
        )
        return one_to_one_match(cost, self.requiredness)

    def score(self, tokens: np.ndarray, config: BiCovConfig) -> CoverageOutput:
        matched_costs, matched_indices = self._costs_for_image(tokens, config)
        reference = np.maximum(self.normal_cost_reference, config.epsilon)
        cost_ratio = matched_costs / reference
        excess = np.maximum(cost_ratio - 1.0, 0.0)
        raw_score = _weighted_top_mean(
            matched_costs,
            self.requiredness,
            config.top_fraction,
            config.epsilon,
        )
        calibrated_score = 1.0 + _weighted_top_mean(
            excess, self.requiredness, config.top_fraction, config.epsilon
        )
        reverse_ratio = calibrated_score / max(
            self.image_score_reference, config.epsilon
        )
        anomaly_map = scatter_expected_evidence(
            excess * self.requiredness,
            self.positions,
            self.grid_height,
            self.grid_width,
        )
        return CoverageOutput(
            raw_missing_score=raw_score,
            calibrated_missing_score=calibrated_score,
            reverse_ratio=float(reverse_ratio),
            anomaly_map=anomaly_map,
            matched_costs=matched_costs,
            matched_query_indices=matched_indices,
        )


def fit_prototype_bank(
    tokens: np.ndarray, config: BiCovConfig
) -> PrototypeBank:
    config.validate()
    normal_tokens = _validate_tokens(tokens)
    n_images, height, width, feature_dim = normal_tokens.shape
    token_count = height * width
    if config.prototype_count > token_count:
        raise ValueError(
            f"prototype_count ({config.prototype_count}) cannot exceed tokens/image "
            f"({token_count})"
        )

    coordinates = grid_coordinates(height, width)
    candidate_features, candidate_positions = _balanced_candidates(
        normal_tokens, coordinates, config.candidate_budget
    )
    selected = _farthest_first(candidate_features, config.prototype_count)
    prototypes = _refine_prototypes(
        candidate_features,
        candidate_features[selected],
        config.refinement_steps,
    )

    candidate_assignment = np.argmax(candidate_features @ prototypes.T, axis=1)
    positions = np.zeros((prototypes.shape[0], 2), dtype=np.float32)
    position_variances = np.zeros_like(positions)
    for prototype_index in range(prototypes.shape[0]):
        mask = candidate_assignment == prototype_index
        if np.any(mask):
            positions[prototype_index] = candidate_positions[mask].mean(axis=0)
            position_variances[prototype_index] = candidate_positions[mask].var(
                axis=0
            )
        else:
            positions[prototype_index] = candidate_positions[
                selected[prototype_index]
            ]
            position_variances[prototype_index] = 1.0

    # First pass estimates how consistently each prototype is present across
    # normal images.  A fixed image budget keeps full-shot fitting bounded.
    calibration_indices = _even_indices(
        n_images, min(n_images, config.calibration_image_budget)
    )
    provisional_requiredness = np.ones(prototypes.shape[0], dtype=np.float32)
    coverage_costs = []
    for image_index in calibration_indices:
        query = normal_tokens[image_index].reshape(token_count, feature_dim)
        cost = build_cost_matrix(
            prototypes,
            positions,
            position_variances,
            query,
            coordinates,
            config.position_weight,
            config.position_variance_floor,
            config.max_spatial_cost,
        )
        matched, _ = one_to_one_match(cost, provisional_requiredness)
        coverage_costs.append(matched)
    coverage_costs = np.stack(coverage_costs, axis=0)

    upper_cost = np.quantile(coverage_costs, 0.75, axis=0)
    cost_iqr = np.quantile(coverage_costs, 0.75, axis=0) - np.quantile(
        coverage_costs, 0.25, axis=0
    )
    scale = max(float(np.median(upper_cost)), config.epsilon)
    recurrence = 1.0 / (1.0 + upper_cost / scale)
    stability = 1.0 / (1.0 + cost_iqr / scale)
    requiredness = recurrence * stability
    requiredness /= max(float(np.max(requiredness)), config.epsilon)
    requiredness = np.clip(requiredness, config.requiredness_floor, 1.0).astype(
        np.float32
    )

    # Second pass uses recurrence weights when prototypes compete for a patch.
    coverage_costs = []
    for image_index in calibration_indices:
        query = normal_tokens[image_index].reshape(token_count, feature_dim)
        cost = build_cost_matrix(
            prototypes,
            positions,
            position_variances,
            query,
            coordinates,
            config.position_weight,
            config.position_variance_floor,
            config.max_spatial_cost,
        )
        matched, _ = one_to_one_match(cost, requiredness)
        coverage_costs.append(matched)
    coverage_costs = np.stack(coverage_costs, axis=0)

    normal_reference = np.quantile(
        coverage_costs, config.normal_quantile, axis=0
    ).astype(np.float32)
    global_floor = max(
        float(np.median(normal_reference)) * 0.05, config.epsilon
    )
    normal_reference = np.maximum(normal_reference, global_floor)

    image_scores = []
    for costs in coverage_costs:
        excess = np.maximum(costs / normal_reference - 1.0, 0.0)
        image_scores.append(
            1.0
            + _weighted_top_mean(
                excess,
                requiredness,
                config.top_fraction,
                config.epsilon,
            )
        )
    image_reference = max(
        float(np.quantile(image_scores, config.normal_quantile)), config.epsilon
    )

    return PrototypeBank(
        prototypes=prototypes.astype(np.float32),
        positions=positions,
        position_variances=position_variances,
        requiredness=requiredness,
        normal_cost_reference=normal_reference,
        image_score_reference=image_reference,
        grid_height=height,
        grid_width=width,
    )
