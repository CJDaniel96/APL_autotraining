"""Read the TRI status configuration shared by the operator tools."""

import json
import pathlib
from typing import Any

BUNDLE_ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_tri_status(
    bundle_root: pathlib.Path,
) -> tuple[pathlib.Path, dict[str, Any]]:
    """Return the TRI database path and the settings used to resolve it."""
    config_root = bundle_root / "nonchiprc/config"
    deployment_settings = json.loads(
        (config_root / "deployment.json").read_text(encoding="utf-8-sig")
    )
    integration_settings = json.loads(
        (config_root / "tri_integration.json").read_text(encoding="utf-8-sig")
    )
    data_root = pathlib.Path(deployment_settings["data_root"])
    state_directory = integration_settings["paths"]["state"].replace(
        "{data_root}", str(data_root)
    )
    return (
        data_root / state_directory / "integration.sqlite3",
        integration_settings,
    )
