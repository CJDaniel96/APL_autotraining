"""Portable, pickle-free NPZ persistence for BiCov-SubspaceAD."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from apl_autotraining.nonchiprc.models.bicov_subspacead.config import (
    BiCovConfig,
)
from apl_autotraining.nonchiprc.models.bicov_subspacead.prototype_bank import (
    PrototypeBank,
)

ARTIFACT_VERSION = 1


def save_model(model, path: Path | str) -> None:
    if model.bank is None:
        raise RuntimeError("cannot save an unfitted model")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    arrays = model.bank.as_arrays()
    arrays.update(
        {
            "artifact_version": np.asarray(ARTIFACT_VERSION, dtype=np.int32),
            "config_json": np.asarray(
                json.dumps(model.config.to_dict(), sort_keys=True),
                dtype=np.str_,
            ),
            "global_reference": np.asarray(
                np.nan
                if model.global_reference is None
                else model.global_reference,
                dtype=np.float32,
            ),
        }
    )
    np.savez_compressed(destination, **arrays)


def load_model(path: Path | str):
    from apl_autotraining.nonchiprc.models.bicov_subspacead.model import (
        BiCovSubspaceAD,
    )

    source = Path(path)
    with np.load(source, allow_pickle=False) as archive:
        version = int(np.asarray(archive["artifact_version"]))
        if version != ARTIFACT_VERSION:
            raise ValueError(
                f"unsupported BiCov artifact version {version}; "
                f"expected {ARTIFACT_VERSION}"
            )
        config = BiCovConfig.from_dict(json.loads(str(archive["config_json"])))
        bank_keys = {
            "prototypes",
            "positions",
            "position_variances",
            "requiredness",
            "normal_cost_reference",
            "image_score_reference",
            "grid_height",
            "grid_width",
        }
        bank_arrays: Dict[str, np.ndarray] = {
            key: np.asarray(archive[key]) for key in bank_keys
        }
        global_reference = float(np.asarray(archive["global_reference"]))

    model = BiCovSubspaceAD(config)
    model.bank = PrototypeBank.from_arrays(bank_arrays)
    model.global_reference = (
        None if np.isnan(global_reference) else global_reference
    )
    return model
