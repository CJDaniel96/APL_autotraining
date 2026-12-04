"""Apply deployment settings to a Windows production bundle."""

import argparse
import dataclasses
import json
import pathlib
import sys
from typing import Any

BUNDLE_ROOT = pathlib.Path(__file__).resolve().parents[1]


@dataclasses.dataclass(frozen=True)
class SitePaths:
    """Resolved paths shared by the production processes."""

    data_root: pathlib.Path
    python_executable: pathlib.Path
    backbone: pathlib.Path
    initial_ok_root: pathlib.Path
    manual_review_root: pathlib.Path
    aoi_inbox: pathlib.Path
    json_output: pathlib.Path


def _resolve_path(
    bundle_root: pathlib.Path, value: str, data_root: pathlib.Path | None = None
) -> pathlib.Path:
    value = str(value).replace("{bundle_root}", str(bundle_root))
    if data_root is not None:
        value = value.replace("{data_root}", str(data_root))
    return (bundle_root / value).resolve()


def resolve_site_paths(
    bundle_root: pathlib.Path,
    site_settings: dict[str, Any],
    python_override: pathlib.Path | None = None,
) -> SitePaths:
    """Resolve the paths from the station configuration and CLI override."""
    data_root = _resolve_path(bundle_root, site_settings["data_root"])
    python_executable = (
        python_override.resolve()
        if python_override
        else _resolve_path(bundle_root, site_settings["python"], data_root)
    )
    return SitePaths(
        data_root=data_root,
        python_executable=python_executable,
        backbone=_resolve_path(
            bundle_root, site_settings["backbone"], data_root
        ),
        initial_ok_root=_resolve_path(
            bundle_root, site_settings["initial_ok_root"], data_root
        ),
        manual_review_root=_resolve_path(
            bundle_root, site_settings["manual_review_root"], data_root
        ),
        aoi_inbox=_resolve_path(
            bundle_root, site_settings["aoi_inbox"], data_root
        ),
        json_output=_resolve_path(
            bundle_root, site_settings["json_output"], data_root
        ),
    )


def _validate_paths(
    bundle_root: pathlib.Path,
    paths: SitePaths,
    previous_data_root: pathlib.Path,
) -> None:
    nonchiprc_root = bundle_root / "nonchiprc"
    if (
        paths.data_root == bundle_root
        or paths.data_root.is_relative_to(nonchiprc_root)
        or nonchiprc_root.is_relative_to(paths.data_root)
    ):
        raise ValueError(
            "data_root must be separate from the nonchiprc program folder"
        )
    if previous_data_root != paths.data_root and any(
        (paths.data_root / "engine/runtime").glob("**/model_registry.json")
    ):
        raise ValueError(
            "Existing production model state needs a separate migration."
        )
    if not paths.python_executable.is_file():
        raise FileNotFoundError(
            "Install the environment first, or set deployment_site.json python "
            f"to a valid executable: {paths.python_executable}"
        )
    for filename in (
        "model.safetensors",
        "config.json",
        "preprocessor_config.json",
    ):
        if not (paths.backbone / filename).is_file():
            raise FileNotFoundError(
                f"Missing {paths.backbone / filename}. Run 00_Download_Backbone.bat "
                "for the default backbone or copy the required file into this "
                "directory."
            )


def _chiprc_settings(
    settings: dict[str, Any], site_settings: dict[str, Any], paths: SitePaths
) -> dict[str, Any]:
    relative_paths = {
        "xml_input": "tri/branches/chiprc/aoi",
        "image_input": "tri/branches/chiprc/aoi",
        "xml_output": "tri/results/chiprc",
        "archive_dir": "chiprc/archive",
        "state_db": "chiprc/runtime/jobs.sqlite3",
        "log_dir": "chiprc/logs",
    }
    settings["paths"].update(
        {
            key: str(paths.data_root / relative)
            for key, relative in relative_paths.items()
        }
    )
    settings["review"]["output_dir"] = str(paths.data_root / "chiprc/review")
    settings["http"].update(
        host=site_settings.get("chiprc_host", "127.0.0.1"),
        port=int(site_settings.get("chiprc_port", 8011)),
    )
    return settings


def configure_site(
    bundle_root: pathlib.Path, python_override: pathlib.Path | None = None
) -> dict[str, str]:
    """Validate the site and atomically replace each affected configuration."""
    sys.path.insert(0, str(bundle_root / "nonchiprc/tools"))
    try:
        import data_root_bootstrap
    finally:
        sys.path.pop(0)

    site_settings = data_root_bootstrap.load(
        bundle_root / "deployment_site.json"
    )
    paths = resolve_site_paths(bundle_root, site_settings, python_override)
    config_root = bundle_root / "nonchiprc/config"
    deployment_path = config_root / "deployment.json"
    deployment_settings = data_root_bootstrap.load(deployment_path)
    _validate_paths(
        bundle_root,
        paths,
        pathlib.Path(deployment_settings["data_root"]).resolve(),
    )
    if data_root_bootstrap.active_entries(paths.data_root):
        raise ValueError(
            "Close 01/02/10/20/23/25 before applying site settings"
        )

    deployment_settings.update(
        data_root=str(paths.data_root),
        python=str(paths.python_executable),
        backbone=str(paths.backbone),
        initial_ok_root=str(paths.initial_ok_root),
    )
    deployment_settings["manual_review"]["root"] = str(paths.manual_review_root)
    deployment_settings["ok_collector"]["output_root"] = str(
        paths.initial_ok_root
    )
    updates = {deployment_path: deployment_settings}
    for config_name in ("production_ks.json", "product_template.json"):
        config_path = config_root / config_name
        settings = data_root_bootstrap.load(config_path)
        settings["paths"]["backbone"] = str(paths.backbone)
        updates[config_path] = settings
    for config_path in (paths.data_root / "engine/config").glob("**/*.json"):
        settings = data_root_bootstrap.load(config_path)
        if "backbone" in settings.get("paths", {}):
            settings["paths"]["backbone"] = str(paths.backbone)
            updates[config_path] = settings

    tri_path = config_root / "tri_integration.json"
    tri_settings = data_root_bootstrap.load(tri_path)
    tri_settings["paths"].update(
        aoi_inbox=str(paths.aoi_inbox), json_output=str(paths.json_output)
    )
    updates[tri_path] = tri_settings
    chiprc_path = bundle_root / "chiprc/config.json"
    updates[chiprc_path] = _chiprc_settings(
        data_root_bootstrap.load(chiprc_path), site_settings, paths
    )
    updates[bundle_root / "runtimes.json"] = {
        "chiprc_python": str(paths.python_executable)
    }

    for directory in (
        paths.data_root,
        paths.initial_ok_root,
        paths.manual_review_root,
        paths.aoi_inbox,
        paths.json_output,
        paths.data_root / "tri/branches/chiprc/aoi",
        paths.data_root / "tri/results/chiprc",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    for config_path, settings in updates.items():
        data_root_bootstrap.atomic_json(config_path, settings)

    result = dict(
        data_root=str(paths.data_root),
        python=str(paths.python_executable),
        aoi_inbox=str(paths.aoi_inbox),
        json_output=str(paths.json_output),
    )
    data_root_bootstrap.atomic_json(
        bundle_root / "SITE_CONFIGURED.json",
        dict(
            bundle_root=str(bundle_root),
            backbone=str(paths.backbone),
            mode="production_no_replay_guards",
            **result,
        ),
    )
    return dict(status="CONFIGURED", **result)


def main(argv: list[str] | None = None) -> None:
    """Run the site setup command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=pathlib.Path)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            configure_site(BUNDLE_ROOT, args.python),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
