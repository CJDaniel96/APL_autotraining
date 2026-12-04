"""DINOv2 patch-token extractor compatible with the autofinetune project."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

from .io_utils import save_token_npz

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(input_dir: Path, recursive: bool = True) -> List[Path]:
    iterator: Iterable[Path] = (
        input_dir.rglob("*") if recursive else input_dir.iterdir()
    )
    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def infer_register_model_name(model_name: str, weights_path: str) -> str:
    name = model_name or "dinov2_vitb14"
    if "reg" not in name.lower() and "reg4" in Path(weights_path).name.lower():
        return f"{name}_reg"
    return name


def load_dinov2(
    repo: str,
    model_name: str,
    device,
    local_repo: bool = False,
    weights_path: str = "",
):
    import torch

    model_name = infer_register_model_name(model_name, weights_path)
    kwargs = {}
    if weights_path:
        weights = Path(weights_path)
        if not weights.exists():
            raise FileNotFoundError(f"weights_path not found: {weights}")
        kwargs.update(weights=str(weights.resolve()), pretrained=True)
    if local_repo:
        model = torch.hub.load(repo, model_name, source="local", **kwargs)
    else:
        model = torch.hub.load(repo, model_name, **kwargs)
    return model.eval().to(device)


def _build_transform(image_size: int):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(
                image_size, interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def extract_patch_tokens(
    image_paths: Sequence[Path],
    model,
    device,
    image_size: int = 224,
    batch_size: int = 8,
) -> np.ndarray:
    import torch
    from PIL import Image

    transform = _build_transform(image_size)
    outputs = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        images = []
        for path in batch_paths:
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        batch = torch.stack(images, dim=0).to(device)
        with torch.inference_mode():
            features = model.forward_features(batch)
            if (
                not isinstance(features, dict)
                or "x_norm_patchtokens" not in features
            ):
                raise RuntimeError(
                    "DINOv2 forward_features did not return x_norm_patchtokens"
                )
            patch_tokens = features["x_norm_patchtokens"]
        token_count = int(patch_tokens.shape[1])
        side = int(round(token_count**0.5))
        if side * side != token_count:
            raise ValueError(
                f"only square DINO token grids are supported; got {token_count} tokens"
            )
        outputs.append(
            patch_tokens.detach()
            .cpu()
            .float()
            .numpy()
            .reshape(-1, side, side, patch_tokens.shape[-1])
        )
    if not outputs:
        raise ValueError("no images were supplied")
    return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract DINOv2 patch tokens for BiCov"
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo", default="facebookresearch/dinov2")
    parser.add_argument("--model-name", default="dinov2_vitb14")
    parser.add_argument("--weights-path", default="")
    parser.add_argument("--local-repo", action="store_true")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-recursive", action="store_true")
    args = parser.parse_args()

    import torch

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    paths = list_images(Path(args.input_dir), recursive=not args.no_recursive)
    if not paths:
        raise RuntimeError(f"no images found under {args.input_dir}")
    model = load_dinov2(
        repo=args.repo,
        model_name=args.model_name,
        device=device,
        local_repo=args.local_repo,
        weights_path=args.weights_path,
    )
    tokens = extract_patch_tokens(
        paths, model, device, args.image_size, args.batch_size
    )
    save_token_npz(args.output, tokens, [str(path) for path in paths])
    print(
        f"saved {tokens.shape[0]} images with token shape {tokens.shape[1:]} to {args.output}"
    )


if __name__ == "__main__":
    main()
