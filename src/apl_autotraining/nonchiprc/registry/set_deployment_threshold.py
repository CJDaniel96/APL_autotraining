"""Update the production threshold of one active model without rewriting .bicov."""

# 人工直接指定正式 Threshold (選用)

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apl_autotraining.nonchiprc.registry.production_registry import (
    identity_dict,
    set_deployment_threshold,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--product", required=True)
    parser.add_argument("--component", required=True)
    parser.add_argument("--backend", default="bicov_v2_3")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument(
        "--source", required=True, help="Calibration provenance"
    )
    args = parser.parse_args()
    identity = identity_dict(args.product, args.component)
    version = set_deployment_threshold(
        args.registry.resolve(),
        identity,
        args.threshold,
        args.source,
        backend=args.backend,
    )
    print(json.dumps(version, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
