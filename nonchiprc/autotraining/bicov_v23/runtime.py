"""Artifact-only runtime for a packed BiCov model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


from .anchor_confirmed import (
    AnchorConfirmedBiCovV2,
    AnchorConfirmedConfig,
    fuse_anchor_confirmed_map,
    fuse_anchor_confirmed_map_v2_2_reference,
)
from subspacead.post_process.scoring import (
    calculate_anomaly_scores,
    post_process_map,
)

BUNDLE_FORMAT = "bicov_deployment_bundle"
BUNDLE_VERSION = 1


def _scalar(value: np.ndarray) -> Any:
    return np.asarray(value).item()


def _l2_normalize(value: np.ndarray, epsilon: float) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.maximum(norm, epsilon)


def _grid_coordinates(height: int, width: int) -> np.ndarray:
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack((yy, xx), axis=-1).reshape(-1, 2)


def _top_fraction_mean(value: np.ndarray, fraction: float) -> float:
    flat = np.asarray(value, dtype=np.float32).reshape(-1)
    count = max(1, int(np.ceil(flat.size * fraction)))
    return float(np.mean(np.partition(flat, -count)[-count:]))


def _weighted_top_mean(
    values: np.ndarray,
    weights: np.ndarray,
    fraction: float,
    epsilon: float,
) -> float:
    count = max(1, int(np.ceil(values.shape[0] * fraction)))
    selected = np.argpartition(values * weights, -count)[-count:]
    return float(
        np.sum(values[selected] * weights[selected])
        / max(float(np.sum(weights[selected])), epsilon)
    )


@dataclass
class ReverseResult:
    reverse_ratio: float
    anomaly_map: np.ndarray


class ReverseCoverageRuntime:

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.config = json.loads(str(_scalar(arrays["config_json"])))
        self.prototypes = np.asarray(arrays["prototypes"], dtype=np.float32)
        self.positions = np.asarray(arrays["positions"], dtype=np.float32)
        self.position_variances = np.asarray(
            arrays["position_variances"], dtype=np.float32
        )
        self.requiredness = np.asarray(arrays["requiredness"], dtype=np.float32)
        self.normal_cost_reference = np.asarray(
            arrays["normal_cost_reference"], dtype=np.float32
        )
        self.image_score_reference = float(
            _scalar(arrays["image_score_reference"])
        )
        self.grid_height = int(_scalar(arrays["grid_height"]))
        self.grid_width = int(_scalar(arrays["grid_width"]))

    def score(self, query_tokens: np.ndarray) -> ReverseResult:
        config = self.config
        epsilon = float(config["epsilon"])
        expected = (
            self.grid_height,
            self.grid_width,
            int(self.prototypes.shape[1]),
        )
        query = np.asarray(query_tokens, dtype=np.float32)
        if query.shape != expected:
            raise ValueError(
                f"token shape mismatch: expected {expected}, got {query.shape}"
            )
        query = _l2_normalize(query.reshape(-1, expected[-1]), epsilon)
        prototypes = _l2_normalize(self.prototypes, epsilon)
        feature_cost = np.clip(1.0 - prototypes @ query.T, 0.0, 2.0)
        query_positions = _grid_coordinates(self.grid_height, self.grid_width)
        delta = self.positions[:, None, :] - query_positions[None, :, :]
        denominator = self.position_variances[:, None, :] + float(
            config["position_variance_floor"]
        )
        spatial_cost = np.mean(np.square(delta) / denominator, axis=-1)
        spatial_cost = np.clip(
            spatial_cost, 0.0, float(config["max_spatial_cost"])
        )
        cost = (
            feature_cost + float(config["position_weight"]) * spatial_cost
        ).astype(np.float32)
        rows, columns = linear_sum_assignment(
            cost * (0.5 + self.requiredness[:, None])
        )
        order = np.argsort(rows)
        columns = columns[order]
        matched = cost[np.arange(cost.shape[0]), columns]
        excess = np.maximum(
            matched / np.maximum(self.normal_cost_reference, epsilon) - 1.0,
            0.0,
        )
        calibrated = 1.0 + _weighted_top_mean(
            excess,
            self.requiredness,
            float(config["top_fraction"]),
            epsilon,
        )
        reverse_ratio = calibrated / max(self.image_score_reference, epsilon)
        anomaly_map = np.zeros(
            (self.grid_height, self.grid_width), dtype=np.float32
        )
        counts = np.zeros_like(anomaly_map)
        y = np.rint(
            (self.positions[:, 0] + 1.0) * 0.5 * (self.grid_height - 1)
        ).astype(int)
        x = np.rint(
            (self.positions[:, 1] + 1.0) * 0.5 * (self.grid_width - 1)
        ).astype(int)
        y = np.clip(y, 0, self.grid_height - 1)
        x = np.clip(x, 0, self.grid_width - 1)
        np.add.at(anomaly_map, (y, x), excess * self.requiredness)
        np.add.at(counts, (y, x), 1.0)
        anomaly_map /= np.maximum(counts, 1.0)
        return ReverseResult(float(reverse_ratio), anomaly_map)


class BiCovDeploymentModel:
    """Loads and scores one ``.bicov`` file without support images."""

    def __init__(self, model_path: Path | str) -> None:
        self.model_path = Path(model_path).resolve()
        with np.load(self.model_path, allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
        self.manifest = json.loads(str(_scalar(arrays.pop("manifest_json"))))
        if self.manifest.get("format") != BUNDLE_FORMAT:
            raise ValueError("not a BiCov deployment bundle")
        if int(self.manifest.get("version", -1)) != BUNDLE_VERSION:
            raise ValueError("unsupported BiCov deployment bundle version")

        self.preprocessing = dict(self.manifest["preprocessing"])
        self._validate_preprocessing()
        self.global_reference = float(self.manifest["global_reference"])
        self.subspace_only = (
            self.manifest.get("training_backend") == "subspacead"
        )
        self.reverse_map_reference = (
            None
            if self.subspace_only
            else float(self.manifest["reverse_map_reference"])
        )
        threshold = self.manifest.get("decision_threshold")
        self.decision_threshold = (
            None if threshold is None else float(threshold)
        )

        self.pca_params = {
            key: arrays[f"global_pca__{key}"]
            for key in self.manifest["global_pca_keys"]
        }
        for key, value in list(self.pca_params.items()):
            if np.asarray(value).ndim == 0:
                self.pca_params[key] = _scalar(value)

        if self.subspace_only:
            if self.manifest.get("reverse_keys") or self.manifest.get(
                "anchor_keys"
            ):
                raise ValueError("PCA-only bundle must not declare BiCov heads")
            if self.manifest.get("score_fields") != ["global_ratio"]:
                raise ValueError("PCA-only bundle has invalid score fields")
            self.global_ratio_epsilon = float(
                self.manifest["global_ratio_epsilon"]
            )
            if (
                not np.isfinite(self.global_ratio_epsilon)
                or self.global_ratio_epsilon <= 0
            ):
                raise ValueError("invalid global_ratio epsilon")
            self.reverse_model = None
            self.anchor_model = None
            return
        reverse_arrays = {
            key: arrays[f"reverse__{key}"]
            for key in self.manifest["reverse_keys"]
        }
        self.reverse_model = ReverseCoverageRuntime(reverse_arrays)
        self.anchor_model = self._load_anchor(
            {
                key: arrays[f"anchor__{key}"]
                for key in self.manifest["anchor_keys"]
            }
        )
        self.global_ratio_epsilon = self.anchor_model.config.epsilon

    def global_ratio(self, global_score: float) -> float:
        """The same ratio formula for old complete and new PCA-only artifacts."""
        return max(
            float(global_score)
            / max(float(self.global_reference), self.global_ratio_epsilon),
            0.0,
        )

    def _validate_preprocessing(self) -> None:
        config = self.preprocessing
        if config.get("patch_size") is not None:
            raise ValueError("formal BiCov inference requires patch_size=None")
        if config.get("bg_mask_method") not in (None, "none"):
            raise ValueError("this runtime does not support a background mask")
        if bool(config.get("use_specular_filter", False)):
            raise ValueError(
                "this runtime does not support the specular filter"
            )

    @staticmethod
    def _load_anchor(arrays: dict[str, np.ndarray]) -> AnchorConfirmedBiCovV2:
        expected_version = AnchorConfirmedBiCovV2.ARTIFACT_VERSION
        version = str(_scalar(arrays["version"]))
        if version != expected_version:
            raise ValueError(
                f"anchor version mismatch: {version!r} != {expected_version!r}"
            )
        config = AnchorConfirmedConfig.from_dict(
            json.loads(str(_scalar(arrays["config_json"])))
        )
        model = AnchorConfirmedBiCovV2(config)
        model.channel_indices = arrays["channel_indices"].astype(np.int32)
        model.present_mean = arrays["present_mean"].astype(np.float32)
        model.present_variance = arrays["present_variance"].astype(np.float32)
        model.absence_mean = arrays["absence_mean"].astype(np.float32)
        model.absence_variance = arrays["absence_variance"].astype(np.float32)
        model.requiredness = arrays["requiredness"].astype(np.float32)
        model.position_reference = arrays["position_reference"].astype(
            np.float32
        )
        model.absence_reference = arrays["absence_reference"].astype(np.float32)
        model.confirmation_reference = float(
            _scalar(arrays["confirmation_reference"])
        )
        model.grid_height = int(_scalar(arrays["grid_height"]))
        model.grid_width = int(_scalar(arrays["grid_width"]))
        model.feature_dim = int(_scalar(arrays["feature_dim"]))
        return model

    @property
    def extractor_args(self) -> SimpleNamespace:
        return SimpleNamespace(**self.preprocessing)

    def global_maps_and_scores(
        self, tokens: np.ndarray
    ) -> tuple[list[np.ndarray], list[float]]:
        values = np.asarray(tokens, dtype=np.float32)
        count, height, width, channels = values.shape
        expected_grid = tuple(int(v) for v in self.manifest["grid_shape"])
        if (height, width) != expected_grid:
            raise ValueError(
                f"DINO grid mismatch: expected {expected_grid}, got {(height, width)}"
            )
        if channels != int(self.manifest["feature_dim"]):
            raise ValueError("DINO feature dimension does not match the model")
        flat = calculate_anomaly_scores(
            values.reshape(count * height * width, channels),
            self.pca_params,
            str(self.preprocessing.get("score_method", "reconstruction")),
            int(self.preprocessing.get("drop_k", 0)),
        )
        patch_maps = np.asarray(flat).reshape(count, height, width)
        image_res = int(self.preprocessing["image_res"])
        maps = [post_process_map(value, image_res) for value in patch_maps]
        method = str(self.preprocessing.get("img_score_agg", "mtop1p"))
        scores = [self._image_score(value, method) for value in maps]
        return maps, scores

    @staticmethod
    def _image_score(anomaly_map: np.ndarray, method: str) -> float:
        if method == "max":
            return float(np.max(anomaly_map))
        if method == "p99":
            return float(np.percentile(anomaly_map, 99))
        if method == "mtop5":
            return float(np.mean(np.sort(anomaly_map.reshape(-1))[-5:]))
        if method == "mtop1p":
            return _top_fraction_mean(anomaly_map, 0.01)
        if method == "mean":
            return float(np.mean(anomaly_map))
        raise ValueError(f"unsupported image score aggregation: {method}")

    @staticmethod
    def _resize_branch_map(
        value: np.ndarray, shape: tuple[int, int]
    ) -> np.ndarray:
        height, width = int(shape[0]), int(shape[1])
        resized = cv2.resize(
            np.asarray(value, dtype=np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        return cv2.GaussianBlur(resized, (3, 3), 4.0).astype(np.float32)

    def score(
        self,
        query_tokens: np.ndarray,
        global_map: np.ndarray,
        global_score: float,
        map_version: str = "v2.3",
        decision_threshold: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        if self.subspace_only:
            raise ValueError(
                "SubspaceAD-only bundle cannot provide BiCov decision_score; use global_ratio"
            )
        reverse = self.reverse_model.score(query_tokens)
        result = self.anchor_model.score(
            query_tokens,
            reverse_ratio=reverse.reverse_ratio,
            global_score=global_score,
            global_reference=self.global_reference,
        )
        reverse_map = self._resize_branch_map(
            reverse.anomaly_map, global_map.shape
        )
        confirmation_map = self._resize_branch_map(
            result.confirmation_map, global_map.shape
        )
        position_map = self._resize_branch_map(
            result.position_map, global_map.shape
        )
        absence_map = self._resize_branch_map(
            result.absence_map, global_map.shape
        )
        fusion = (
            fuse_anchor_confirmed_map
            if map_version == "v2.3"
            else fuse_anchor_confirmed_map_v2_2_reference
        )
        fused_map = fusion(
            global_map,
            reverse_map,
            confirmation_map,
            result,
            self.global_reference,
            self.reverse_map_reference,
            float(self.anchor_model.confirmation_reference),
            self.anchor_model.config,
        )
        threshold = (
            self.decision_threshold
            if decision_threshold is None
            else float(decision_threshold)
        )
        decision = (
            None if threshold is None else bool(result.fused_score >= threshold)
        )
        row = {
            "global_score": float(global_score),
            "global_ratio": float(result.global_ratio),
            "reverse_ratio": float(result.reverse_ratio),
            "anchor_score": float(result.anchor_score),
            "anchor_ratio": float(result.anchor_ratio),
            "anchor_excess": float(result.anchor_excess),
            "confirmation": float(result.confirmation),
            "v1_gate": float(result.v1_gate),
            "confirmed_rescue": float(result.confirmed_rescue),
            "base_v1_score": float(result.base_v1_score),
            "decision_score": float(result.fused_score),
            "decision_threshold": threshold,
            "is_anomaly": decision,
            "decision": None
            if decision is None
            else ("NG" if decision else "OK"),
            "map_version": map_version,
        }
        maps = {
            "global": np.asarray(global_map, dtype=np.float32),
            "reverse": reverse_map,
            "anchor": confirmation_map,
            "position": position_map,
            "absence": absence_map,
            "fused": np.asarray(fused_map, dtype=np.float32),
        }
        return row, maps
