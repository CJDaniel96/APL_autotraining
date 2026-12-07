"""Check the shared runtime and its local model assets; never consume AOI input."""

import argparse
import importlib
import json
import sys

from apl_autotraining.deployment import layout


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
    if (
        torch.__version__,
        torchvision.__version__,
        torch.version.cuda,
        numpy.__version__,
    ) != ('2.7.1+cu128', '0.22.1+cu128', '12.8', '2.2.6'):
        raise RuntimeError(
            'Run uv sync --locked to install PyTorch 2.7.1, TorchVision 0.22.1, CUDA 12.8, and NumPy 2.2.6.'
        )
    available = torch.cuda.is_available()
    if not available and not args.allow_cpu:
        raise RuntimeError(
            'CUDA is unavailable. Check the NVIDIA GPU/driver; environment installed but GPU acceptance has not passed.'
        )
    if available:
        x = torch.ones((8, 8), device='cuda')
        assert float((x @ x).sum().item()) == 512
    from apl_autotraining.chiprc.config import load_config
    from apl_autotraining.chiprc.inference import load_yolo

    bundle = layout.bundle_root()
    ultralytics = load_yolo(bundle)
    config = load_config(bundle / 'chiprc/config.json')
    if args.load_models:
        if not config.inference.model.is_file():
            raise FileNotFoundError(
                f'Missing CHIPRC weights. Copy the OBB model to {config.inference.model}.'
            )
        from apl_autotraining.chiprc.inference import Predictor

        predictor = Predictor(config)
        assert predictor.names[predictor.ok_id] == 'ChipRC'
        from apl_autotraining.nonchiprc.models.subspacead.core.extractor import (
            FeatureExtractor,
        )

        settings = json.loads(
            (bundle / 'nonchiprc/config/deployment.json').read_text(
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
