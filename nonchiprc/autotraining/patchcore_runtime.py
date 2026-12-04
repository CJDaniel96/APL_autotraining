"""Trusted runtime adapter for registry-managed Anomalib PatchCore Torch exports."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _field(prediction: Any, names: tuple[str, ...]) -> Any:
    if isinstance(prediction, dict):
        for name in names:
            if name in prediction:
                return prediction[name]
        return None
    for name in names:
        if hasattr(prediction, name):
            return getattr(prediction, name)
    return None


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _score(prediction: Any) -> float:
    value = _field(prediction, ("pred_score", "score", "anomaly_score"))
    if value is None:
        raise ValueError(
            "PatchCore prediction does not contain an anomaly score"
        )
    array = _numpy(value).reshape(-1)
    if array.size != 1 or not np.isfinite(array[0]):
        raise ValueError(f"invalid PatchCore anomaly score: {array}")
    return float(array[0])


def _map(prediction: Any) -> np.ndarray:
    value = _field(prediction, ("anomaly_map", "heatmap"))
    if value is None:
        raise ValueError("PatchCore prediction does not contain an anomaly map")
    array = _numpy(value)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise ValueError(
            f"invalid PatchCore anomaly map shape/content: {array.shape}"
        )
    return array.astype(np.float32, copy=False)


@dataclass(frozen=True)
class PatchCorePrediction:
    score: float
    anomaly_map: np.ndarray


class PatchCoreRuntime:
    """Load only trusted, locally trained or explicitly imported `.pt` artifacts."""

    def __init__(
        self, model_path: Path | str, device: str = "auto", trust: bool = False
    ):
        if not trust:
            raise PermissionError(
                "PatchCore Torch exports use Python pickle; load only a trusted model"
            )
        path = Path(model_path).resolve()
        if path.suffix.lower() != ".pt" or not path.is_file():
            raise ValueError(
                f"PatchCore artifact must be an existing .pt file: {path}"
            )
        os.environ["TRUST_REMOTE_CODE"] = "1"
        from anomalib.deploy import TorchInferencer

        self.model_path = path
        self.inferencer = TorchInferencer(path=path, device=device)

    def predict(self, image_path: Path | str) -> PatchCorePrediction:
        prediction = self.inferencer.predict(
            image=str(Path(image_path).resolve())
        )
        return PatchCorePrediction(_score(prediction), _map(prediction))
