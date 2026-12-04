"""Fit a BiCov reverse-coverage artifact from normal DINO tokens."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bicov_subspacead import BiCovConfig, BiCovSubspaceAD
from bicov_subspacead.io_utils import load_token_npz


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit BiCov-SubspaceAD normal bank"
    )
    parser.add_argument("--support-npz", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tokens, _, global_scores = load_token_npz(args.support_npz)
    model = BiCovSubspaceAD(BiCovConfig()).fit(tokens, global_scores)
    model.save(args.output)
    bank = model.bank
    assert bank is not None
    artifact_size = Path(args.output).stat().st_size / (1024.0 * 1024.0)
    print(
        f"saved BiCov artifact: K={bank.prototype_count}, D={bank.feature_dim}, "
        f"grid={bank.grid_height}x{bank.grid_width}, size={artifact_size:.3f} MiB"
    )


if __name__ == "__main__":
    main()
