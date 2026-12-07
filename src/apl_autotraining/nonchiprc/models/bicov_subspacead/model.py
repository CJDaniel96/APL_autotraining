"""Public model API and baseline-preserving score fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from apl_autotraining.nonchiprc.models.bicov_subspacead.config import (
    BiCovConfig,
)
from apl_autotraining.nonchiprc.models.bicov_subspacead.prototype_bank import (
    CoverageOutput,
    PrototypeBank,
    fit_prototype_bank,
)


@dataclass
class BiCovResult:
    raw_missing_score: float
    calibrated_missing_score: float
    reverse_ratio: float
    anomaly_map: np.ndarray
    global_ratio: Optional[float] = None
    fused_score: Optional[float] = None


class BiCovSubspaceAD:
    """Reverse-coverage branch attached to an unchanged Global SubspaceAD.

    BiCov does not retrain or enlarge the original SubspaceAD branch.  It stores
    only a fixed-size normal prototype bank and adds a bounded, conditionally
    gated rescue when expected normal content is absent.
    """

    def __init__(self, config: Optional[BiCovConfig] = None) -> None:
        self.config = config or BiCovConfig()
        self.config.validate()
        self.bank: Optional[PrototypeBank] = None
        self.global_reference: Optional[float] = None

    @property
    def is_fitted(self) -> bool:
        return self.bank is not None

    def fit(
        self,
        normal_tokens: np.ndarray,
        normal_global_scores: Optional[Sequence[float]] = None,
    ) -> "BiCovSubspaceAD":
        self.bank = fit_prototype_bank(normal_tokens, self.config)
        if normal_global_scores is not None:
            scores = np.asarray(normal_global_scores, dtype=np.float32).reshape(
                -1
            )
            if scores.size == 0 or not np.all(np.isfinite(scores)):
                raise ValueError(
                    "normal_global_scores must be finite and non-empty"
                )
            self.global_reference = max(
                float(np.quantile(scores, self.config.normal_quantile)),
                self.config.epsilon,
            )
        return self

    def _require_bank(self) -> PrototypeBank:
        if self.bank is None:
            raise RuntimeError("model is not fitted")
        return self.bank

    def fuse_ratios(self, global_ratio: float, reverse_ratio: float) -> float:
        """One fixed fusion law for few-shot, full-shot, and every dataset.

        Reverse coverage can only add evidence above its normal reference.  Its
        influence decays for samples already confidently detected by the global
        branch, which limits changes to structural-defect rankings.
        """
        global_ratio = max(float(global_ratio), 0.0)
        reverse_excess = max(float(reverse_ratio) - 1.0, 0.0)
        gate = np.exp(-global_ratio / self.config.rescue_gate_temperature)
        return float(
            global_ratio + self.config.rescue_gain * gate * reverse_excess
        )

    def score(
        self,
        query_tokens: np.ndarray,
        global_score: Optional[float] = None,
        global_reference: Optional[float] = None,
    ) -> BiCovResult:
        coverage: CoverageOutput = self._require_bank().score(
            query_tokens, self.config
        )
        result = BiCovResult(
            raw_missing_score=coverage.raw_missing_score,
            calibrated_missing_score=coverage.calibrated_missing_score,
            reverse_ratio=coverage.reverse_ratio,
            anomaly_map=coverage.anomaly_map,
        )
        if global_score is not None:
            reference = global_reference or self.global_reference
            if reference is None:
                raise ValueError(
                    "global_reference is required unless normal_global_scores "
                    "were supplied during fit"
                )
            result.global_ratio = float(global_score) / max(
                float(reference), self.config.epsilon
            )
            result.fused_score = self.fuse_ratios(
                result.global_ratio, result.reverse_ratio
            )
        return result

    def score_batch(
        self,
        query_tokens: np.ndarray,
        global_scores: Optional[Sequence[float]] = None,
        global_reference: Optional[float] = None,
    ) -> List[BiCovResult]:
        queries = np.asarray(query_tokens, dtype=np.float32)
        if queries.ndim != 4:
            raise ValueError("query_tokens must have shape [N, H, W, D]")
        if global_scores is None:
            score_values: List[Optional[float]] = [None] * queries.shape[0]
        else:
            scores = np.asarray(global_scores, dtype=np.float32).reshape(-1)
            if scores.shape[0] != queries.shape[0]:
                raise ValueError("global_scores length must equal query count")
            score_values = [float(value) for value in scores]
        return [
            self.score(query, score, global_reference)
            for query, score in zip(queries, score_values)
        ]

    def save(self, path: Path | str) -> None:
        from apl_autotraining.nonchiprc.models.bicov_subspacead.artifact import (
            save_model,
        )

        save_model(self, path)

    @classmethod
    def load(cls, path: Path | str) -> "BiCovSubspaceAD":
        from apl_autotraining.nonchiprc.models.bicov_subspacead.artifact import (
            load_model,
        )

        return load_model(path)
