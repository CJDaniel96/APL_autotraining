"""Enforce AutoTraining-only operation, including configurations copied from V7."""

from __future__ import annotations

from typing import Any


def disable_autofinetune(raw: dict[str, Any]) -> None:
    integration = raw.get("integration")
    if integration is None:
        integration = {}
        raw["integration"] = integration
    if not isinstance(integration, dict):
        raise TypeError("production config integration must be a JSON object")
    integration.update(
        history_archive_enabled=False,
        daily_archive_enabled=False,
        auto_stable_enabled=False,
        _mode="autotraining_only_fast_v8",
    )
    integration.pop("bridge_script", None)
    integration.pop("bridge_config", None)
    generation = raw.get("product_config_generation")
    if isinstance(generation, dict):
        generation["generate_integration_config"] = False
