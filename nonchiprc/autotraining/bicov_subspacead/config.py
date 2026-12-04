"""Configuration shared by every dataset and every support-shot setting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class BiCovConfig:
    """Fixed-capacity configuration for BiCov-SubspaceAD.

    These defaults are deliberately independent of dataset name and support-set
    size.  Full-shot data changes the evidence used to estimate the bank, not
    the architecture, number of prototypes, or fusion rule.
    """

    prototype_count: int = 128
    candidate_budget: int = 2048
    calibration_image_budget: int = 64
    refinement_steps: int = 1

    position_weight: float = 0.08
    position_variance_floor: float = 0.05
    max_spatial_cost: float = 4.0

    normal_quantile: float = 0.95
    top_fraction: float = 0.10
    requiredness_floor: float = 0.05

    rescue_gain: float = 1.0
    rescue_gate_temperature: float = 1.0
    epsilon: float = 1.0e-6
    random_seed: int = 3407

    def validate(self) -> None:
        if self.prototype_count <= 0:
            raise ValueError("prototype_count must be positive")
        if self.candidate_budget < self.prototype_count:
            raise ValueError("candidate_budget must be >= prototype_count")
        if self.calibration_image_budget <= 0:
            raise ValueError("calibration_image_budget must be positive")
        if self.refinement_steps < 0:
            raise ValueError("refinement_steps must be non-negative")
        if not 0.5 <= self.normal_quantile < 1.0:
            raise ValueError("normal_quantile must be in [0.5, 1.0)")
        if not 0.0 < self.top_fraction <= 1.0:
            raise ValueError("top_fraction must be in (0, 1]")
        if self.position_weight < 0.0:
            raise ValueError("position_weight must be non-negative")
        if self.rescue_gate_temperature <= 0.0:
            raise ValueError("rescue_gate_temperature must be positive")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "BiCovConfig":
        known = cls.__dataclass_fields__.keys()
        return cls(**{key: values[key] for key in known if key in values})

