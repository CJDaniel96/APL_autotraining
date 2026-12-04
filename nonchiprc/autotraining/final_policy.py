"""Versioned policy for newly generated production-like simulations.

Historical configurations without policy_profile remain reproducible.
Configurations declaring this profile must match every locked rule, so a
copied JSON cannot silently reintroduce an older threshold policy.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

PROFILE_NAME = "production_fast_v6_ok_budget_tiered"

LOCKED_RULES: dict[str, dict[str, Any]] = {
    "training": {
        "initial_threshold_split": 8,
        "bulk_threshold_mode": "3fold",
    },
    "review_sampling": {
        "max_per_run": 3000,
        "max_per_component": 20,
    },
    "threshold": {
        "apply_mode": "min_total_error",
        "quantile": 0.995,
        "underkill_limit": 0.005,
        "min_apply_ok": 3,
        "min_apply_ok_only": 5,
        "ok_only_mode": "ok_only_overkill_budget",
        "ok_only_max_overkill_rate": 0.10,
        "ok_only_budget_tiers": {
            "up_to_20": 0.10,
            "up_to_50": 0.05,
            "above_50": 0.02,
        },
        "exclude_training_images": True,
        "min_apply_ng": 1,
        "first_apply_unlimited": True,
        "max_relative_change": None,
    },
    "retraining": {
        "hard_ok_train_ratio": 0.8,
        "second_round_min_confirmed_ok": 10,
        "second_round_overkill_threshold": 0.30,
        "max_adaptation_rounds": 2,
    },
    "model_promotion": {
        "metric": "balanced_accuracy",
        "min_improvement": 0.02,
        "min_compare_ok": 3,
        "min_compare_ok_only": 3,
        "min_compare_ng": 1,
        "max_underkill_rate_increase": 0.02,
    },
    "lifecycle": {
        "threshold_ready_min_applies": 2,
        "threshold_ready_consecutive_rounds": 2,
        "threshold_ready_relative_tolerance": 0.02,
        "threshold_ready_min_balanced_accuracy": 0.75,
        "threshold_ready_min_ok_only": 10,
        "threshold_ready_max_ok_only_overkill_rate": 0.10,
    },
}


def apply_final_policy(config: dict[str, Any]) -> dict[str, Any]:
    """Apply the final profile to a new configuration in place."""
    config["policy_profile"] = PROFILE_NAME
    for section, rules in LOCKED_RULES.items():
        values = config.setdefault(section, {})
        if not isinstance(values, dict):
            raise TypeError(f"{section} must be a JSON object")
        values.update(
            {key: copy.deepcopy(expected) for key, expected in rules.items()}
        )
    if (config.get("continuous_update") or {}).get("policy") == "fastv9":
        config["retraining"]["max_adaptation_rounds"] = 0
    return config


def validate_final_policy(config: dict[str, Any]) -> None:
    """Fail closed when a config claims the final profile but drifts from it."""
    profile = config.get("policy_profile")
    if profile is None:
        return
    if profile != PROFILE_NAME:
        raise ValueError(f"unsupported policy_profile: {profile!r}")
    for section, rules in LOCKED_RULES.items():
        values = config.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"{PROFILE_NAME} requires {section} object")
        for key, expected in rules.items():
            # Fastv9 exposes these choices in JSON; all other profile rules stay locked.
            if (
                (config.get("continuous_update") or {}).get("policy")
                == "fastv9"
                and section == "threshold"
                and key == "apply_mode"
            ):
                if values.get(key) not in {"min_total_error", "zero_underkill"}:
                    raise ValueError(
                        "fastv9 threshold.apply_mode must be min_total_error or zero_underkill"
                    )
                continue
            if (
                section == "retraining"
                and key == "max_adaptation_rounds"
                and (config.get("continuous_update") or {}).get("policy")
                == "fastv9"
            ):
                expected = 0
            if section == "training" and key == "initial_threshold_split":
                if values.get(key) not in (7, 8):
                    raise ValueError(
                        f"{PROFILE_NAME} requires {section}.{key} to be 7 or 8; "
                        f"got {values.get(key, '<missing>')!r}"
                    )
                continue
            if key not in values or values[key] != expected:
                raise ValueError(
                    f"{PROFILE_NAME} requires {section}.{key}={expected!r}; "
                    f"got {values.get(key, '<missing>')!r}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check the final simulation policy"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or config.get("policy_profile") != PROFILE_NAME
    ):
        raise ValueError(
            f"config is not marked as {PROFILE_NAME}; use a newly generated final config"
        )
    validate_final_policy(config)
    print(f"Final policy OK: {args.config.resolve()} ({PROFILE_NAME})")


if __name__ == "__main__":
    main()
