"""Fast synthetic smoke test; it does not run any benchmark dataset."""

from __future__ import annotations

import numpy as np

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.models.bicov_subspacead.config import (
    BiCovConfig,
)
from apl_autotraining.nonchiprc.models.bicov_subspacead.model import (
    BiCovSubspaceAD,
)


def main() -> None:
    rng = np.random.default_rng(17)
    height = width = 4
    feature_dim = height * width
    basis = np.eye(feature_dim, dtype=np.float32).reshape(
        height, width, feature_dim
    )
    support = np.stack(
        [basis + 0.015 * rng.standard_normal(basis.shape) for _ in range(8)],
        axis=0,
    ).astype(np.float32)

    config = BiCovConfig(
        prototype_count=16,
        candidate_budget=128,
        calibration_image_budget=8,
        position_weight=0.08,
    )
    model = BiCovSubspaceAD(config).fit(
        support, normal_global_scores=np.linspace(0.04, 0.08, 8)
    )
    normal_query = basis + 0.015 * rng.standard_normal(basis.shape)
    missing_query = normal_query.copy()
    missing_query[1, 2] = missing_query[0, 0]

    normal = model.score(normal_query, global_score=0.05)
    missing = model.score(missing_query, global_score=0.05)
    assert missing.reverse_ratio > normal.reverse_ratio, (
        normal.reverse_ratio,
        missing.reverse_ratio,
    )
    assert model.bank is not None and model.bank.prototype_count == 16

    # Write into an existing directory.  Some managed Windows environments
    # assign unusable ACLs to directories created by tempfile.mkdtemp().
    test_root = layout.engine_root() / "autotraining/tests"
    test_root.mkdir(parents=True, exist_ok=True)
    artifact = test_root / ".bicov_reverse_self_test.npz"
    try:
        model.save(artifact)
        restored = BiCovSubspaceAD.load(artifact)
        restored_missing = restored.score(missing_query, global_score=0.05)
        np.testing.assert_allclose(
            restored_missing.fused_score, missing.fused_score, rtol=1.0e-6
        )
    finally:
        artifact.unlink(missing_ok=True)
    print(
        "BiCov smoke test passed: "
        f"normal reverse={normal.reverse_ratio:.4f}, "
        f"missing reverse={missing.reverse_ratio:.4f}"
    )


if __name__ == "__main__":
    main()
