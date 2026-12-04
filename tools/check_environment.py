"""Check the shared runtime and its local model assets; never consume AOI input."""

from pathlib import Path
import argparse
import importlib
import json
import sys

B = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-cpu', action='store_true')
    parser.add_argument('--load-models', action='store_true')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('Use the 64-bit Python 3.12 environment')
    import struct

    if struct.calcsize('P') != 8:
        raise RuntimeError('64-bit Python is required')
    import numpy
    import torch
    import torchvision

    for package in (
        'cv2',
        'transformers',
        'fastapi',
        'uvicorn',
        'pydantic',
        'psutil',
        'polars',
    ):
        importlib.import_module(package)
    supported = {
        ('2.5.1+cu121', '0.20.1+cu121'),
        ('2.7.1+cu128', '0.22.1+cu128'),
    }
    if (
        torch.__version__,
        torchvision.__version__,
    ) not in supported or numpy.__version__ != '2.2.6':
        raise RuntimeError(
            'Use the bundled cu121 baseline or the supplied cu128 upgrade, with numpy 2.2.6'
        )
    available = torch.cuda.is_available()
    if not available and not args.allow_cpu:
        raise RuntimeError(
            'CUDA is unavailable. Check the NVIDIA GPU/driver; environment installed but GPU acceptance has not passed.'
        )
    if available:
        if (
            torch.cuda.get_device_capability()[0] >= 10
            and torch.__version__ == '2.5.1+cu121'
        ):
            raise RuntimeError(
                'Blackwell requires PyTorch with CUDA 12.8. Run uv sync --locked.'
            )
        x = torch.ones((8, 8), device='cuda')
        assert float((x @ x).sum().item()) == 512
    sys.path.insert(0, str(B / 'chiprc'))
    from aoi_service.config import load_config
    import ultralytics

    if (
        not Path(ultralytics.__file__)
        .resolve()
        .is_relative_to(B / 'chiprc/vendor')
    ):
        raise RuntimeError('The bundled YOLO26 package was not loaded')
    config = load_config(B / 'chiprc/config.json')
    if args.load_models:
        if not config.inference.model.is_file():
            raise FileNotFoundError(
                f'Missing CHIPRC weights. Copy the OBB model to {config.inference.model}.'
            )
        from aoi_service.inference import Predictor

        predictor = Predictor(config)
        assert predictor.names[predictor.ok_id] == 'ChipRC'
        sys.path[:0] = [
            str(B / 'nonchiprc/autotraining'),
            str(B / 'nonchiprc/deployment'),
        ]
        from subspacead.core.extractor import FeatureExtractor

        settings = json.loads(
            (B / 'nonchiprc/config/deployment.json').read_text(
                encoding='utf-8-sig'
            )
        )
        extractor = FeatureExtractor(settings['backbone'])
        del extractor, predictor
    print(
        json.dumps(
            dict(
                status='ENVIRONMENT_READY',
                python=sys.executable,
                python_version=sys.version.split()[0],
                cuda_available=available,
                gpu=torch.cuda.get_device_name(0) if available else None,
                torch=torch.__version__,
                torchvision=torchvision.__version__,
                numpy=numpy.__version__,
                cuda_runtime=torch.version.cuda,
                cuda_architectures=torch.cuda.get_arch_list()
                if available
                else [],
                ultralytics=ultralytics.__version__,
                ultralytics_source=ultralytics.__file__,
                model_load_checked=args.load_models,
                inference_or_training_executed=False,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
