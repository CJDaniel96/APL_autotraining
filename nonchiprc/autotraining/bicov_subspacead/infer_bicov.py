"""Run reverse coverage and optionally fuse original SubspaceAD scores."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bicov_subspacead import BiCovSubspaceAD
from bicov_subspacead.io_utils import load_token_npz


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer with BiCov-SubspaceAD")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--query-npz", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-maps", default="")
    parser.add_argument("--global-reference", type=float, default=None)
    args = parser.parse_args()

    model = BiCovSubspaceAD.load(args.artifact)
    tokens, paths, global_scores = load_token_npz(args.query_npz)
    results = model.score_batch(tokens, global_scores, args.global_reference)

    destination = Path(args.output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "path",
                "raw_missing_score",
                "calibrated_missing_score",
                "reverse_ratio",
                "global_ratio",
                "fused_score",
            ],
        )
        writer.writeheader()
        for path, result in zip(paths, results):
            writer.writerow(
                {
                    "path": path,
                    "raw_missing_score": result.raw_missing_score,
                    "calibrated_missing_score": result.calibrated_missing_score,
                    "reverse_ratio": result.reverse_ratio,
                    "global_ratio": result.global_ratio,
                    "fused_score": result.fused_score,
                }
            )

    if args.output_maps:
        maps = np.stack([result.anomaly_map for result in results], axis=0)
        output_maps = Path(args.output_maps)
        output_maps.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_maps, maps=maps, paths=np.asarray(paths, dtype=np.str_)
        )
    print(f"wrote {len(results)} results to {destination}")


if __name__ == "__main__":
    main()
