"""Check prerequisites and load weights; never predict an image or consume an XML."""
from pathlib import Path
import importlib.util
import json
import sys

bundle = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(bundle/'chiprc'))
from aoi_service.config import load_config
from aoi_service.bom import load_bom

config = load_config(bundle/'chiprc/config.json')
modules = ['pydantic', 'PIL', 'numpy', 'cv2', 'torch', 'ultralytics', 'fastapi', 'uvicorn']
missing = [m for m in modules if importlib.util.find_spec(m) is None]
rules = json.loads((bundle/'nonchiprc/config/type_routes.json').read_text(encoding='utf-8-sig'))
bom_ok = load_bom(config.paths.bom_list) == {t for t,o in rules['types'].items() if o=='chiprc'}
weight_exists = config.inference.model.is_file()
model_ok = False
model_error = None
model_details = None
if not missing and bom_ok and weight_exists:
    try:
        from aoi_service.inference import Predictor
        model = Predictor(config)
        model_ok = True
        model_details = dict(task=model.model.task, class_names=model.names,
                             ok_label=config.inference.ok_label, ok_class_id=model.ok_id)
    except Exception as exc:
        model_error = f'{type(exc).__name__}: {exc}'
print(json.dumps(dict(python=sys.executable, python_version=sys.version.split()[0],
    missing_modules=missing, bom_matches_classifier=bom_ok,
    model=str(config.inference.model), model_exists=weight_exists,
    chiprc_inbox=str(config.paths.xml_input), chiprc_results=str(config.paths.xml_output),
    model_load_and_ok_class_valid=model_ok, model_error=model_error,
    model_details=model_details,
    inference_started=False,
    status='READY' if model_ok else 'NOT_READY'), ensure_ascii=False, indent=2))
if not weight_exists:
    print(f'Missing CHIPRC weights. Copy the OBB model to {config.inference.model} or set chiprc/config.json inference.model.')
raise SystemExit(0 if model_ok else 2)
