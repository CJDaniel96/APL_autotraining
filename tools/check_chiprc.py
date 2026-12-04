"""Check prerequisites and load CHIPRC weights without consuming AOI input."""

import importlib.util
import json
import pathlib
import sys
from typing import Any

BUNDLE_ROOT = pathlib.Path(__file__).resolve().parents[1]


def check_chiprc(bundle_root: pathlib.Path) -> dict[str, Any]:
    """Inspect the deployed configuration and its configured detector."""
    sys.path.insert(0, str(bundle_root / "chiprc"))
    try:
        from aoi_service import bom
        from aoi_service import config as service_config

        config = service_config.load_config(bundle_root / "chiprc/config.json")
        modules = (
            "pydantic",
            "PIL",
            "numpy",
            "cv2",
            "torch",
            "ultralytics",
            "fastapi",
            "uvicorn",
        )
        missing_modules = [
            name for name in modules if importlib.util.find_spec(name) is None
        ]
        routes = json.loads(
            (bundle_root / "nonchiprc/config/type_routes.json").read_text(
                encoding="utf-8-sig"
            )
        )
        bom_matches = bom.load_bom(config.paths.bom_list) == {
            type_code
            for type_code, owner in routes["types"].items()
            if owner == "chiprc"
        }
        model_exists = config.inference.model.is_file()
        model_error = None
        model_details = None
        if not missing_modules and bom_matches and model_exists:
            try:
                from aoi_service import inference

                predictor = inference.Predictor(config)
                model_details = dict(
                    task=predictor.model.task,
                    class_names=predictor.names,
                    ok_label=config.inference.ok_label,
                    ok_class_id=predictor.ok_id,
                )
            except Exception as error:
                model_error = f"{type(error).__name__}: {error}"
    finally:
        # Importing aoi_service inserts its vendor package ahead of chiprc.
        sys.path.remove(str(bundle_root / "chiprc"))

    model_ok = model_details is not None
    return dict(
        python=sys.executable,
        python_version=sys.version.split()[0],
        missing_modules=missing_modules,
        bom_matches_classifier=bom_matches,
        model=str(config.inference.model),
        model_exists=model_exists,
        chiprc_inbox=str(config.paths.xml_input),
        chiprc_results=str(config.paths.xml_output),
        model_load_and_ok_class_valid=model_ok,
        model_error=model_error,
        model_details=model_details,
        inference_started=False,
        status="READY" if model_ok else "NOT_READY",
    )


def main() -> int:
    """Print detector validation status and return its existing exit code."""
    status = check_chiprc(BUNDLE_ROOT)
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if not status["model_exists"]:
        print(
            f'Missing CHIPRC weights. Copy the OBB model to {status["model"]} '
            "or set chiprc/config.json inference.model."
        )
    return 0 if status["status"] == "READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
