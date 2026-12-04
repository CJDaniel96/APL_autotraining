"""Advance every Threshold-READY Active model toward version-specific Stable.

The runner is safe to schedule after ``retrain_workflow.py``. It asks the
AutoFinetune bridge to prepare Stable input for each eligible component and
builds/promotes only when the bridge reports ``FINAL_READY``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--product")
    parser.add_argument("--component")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args()


def eligible_active_versions(
    registry: dict[str, Any], product: str = "", component: str = ""
) -> list[tuple[str, str, str, str]]:
    wanted_product = product.strip().casefold()
    wanted_component = component.strip().casefold()
    output: list[tuple[str, str, str, str]] = []
    for unit in registry.get("models", {}).values():
        identity = unit.get("identity") or {}
        current_product = str(identity.get("product") or "")
        current_component = str(identity.get("component") or "")
        backend = str(unit.get("backend") or "").lower()
        if wanted_product and current_product.casefold() != wanted_product:
            continue
        if (
            wanted_component
            and current_component.casefold() != wanted_component
        ):
            continue
        active_id = str(unit.get("active_version") or "")
        version = next(
            (
                row
                for row in unit.get("versions") or []
                if str(row.get("version_id") or "") == active_id
            ),
            None,
        )
        if version is None:
            continue
        if str(version.get("threshold_status") or "").upper() != "READY":
            continue
        if str(version.get("stable_status") or "").upper() == "READY":
            continue
        output.append((current_product, current_component, backend, active_id))
    return sorted(
        output, key=lambda row: (row[0].casefold(), row[1].casefold(), row[2])
    )


def parse_bridge_json(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise RuntimeError("AutoFinetune bridge returned no JSON")
    return json.loads(text)


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            {
                "status": "DISABLED",
                "reason": "fast_v8 is AutoTraining-only; AutoFinetune Stable is disabled",
                "config": str(args.config),
                "dry_run": args.dry_run,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
