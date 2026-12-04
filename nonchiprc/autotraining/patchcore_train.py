"""Train and export the established Anomalib 2.5 PatchCore production profile."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from patchcore_runtime import PatchCoreRuntime

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def list_images(path: Path) -> list[Path]:
    return sorted(
        item.resolve()
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def pseudo_ok(
    paths: list[Path], output: Path, count: int, seed: int
) -> list[Path]:
    rng = random.Random(seed + 100003)
    np_rng = np.random.default_rng(seed + 100003)
    output.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for index in range(count):
        source = paths[index % len(paths)]
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        image = ImageEnhance.Brightness(image).enhance(
            1.0 + rng.uniform(-0.08, 0.08)
        )
        image = ImageEnhance.Contrast(image).enhance(
            1.0 + rng.uniform(-0.08, 0.08)
        )
        array = np.asarray(image, dtype=np.float32)
        array += np_rng.normal(0.0, 1.5, size=array.shape).astype(np.float32)
        image = Image.fromarray(
            np.clip(array, 0.0, 255.0).astype(np.uint8), "RGB"
        )
        if rng.random() < 0.25:
            image = image.filter(ImageFilter.GaussianBlur(radius=0.35))
        destination = output / f"pseudo_{index:04d}.png"
        image.save(destination)
        generated.append(destination)
    return generated


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.resolve().read_text(encoding="utf-8"))
    train_dir = Path(config["train_dir"]).resolve()
    output = Path(config["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / str(config.get("model_name", "model.pt"))
    images = list_images(train_dir)
    if not images:
        raise RuntimeError(f"no OK images found: {train_dir}")

    seed = int(config.get("seed", 42))
    rng = random.Random(seed)
    shuffled = list(images)
    rng.shuffle(shuffled)
    # Anomalib 2.5 rejects every non-ASCII path in its Folder validator.  Keep
    # its transient dataset/run/export tree under the ASCII Windows temp path,
    # then copy the portable result back to the user-selected version folder.
    temporary_workspace = tempfile.TemporaryDirectory(prefix="aoi_patchcore_")
    workspace = Path(temporary_workspace.name).resolve()
    dataset_root = workspace / "dataset"
    training_root = dataset_root / "train" / "good"
    validation_root = dataset_root / "validation" / "good"
    if len(images) < 10:
        training_images = shuffled
        validation_images: list[Path] = []
        threshold_policy = "pseudo_ok_max"
        confidence = "provisional"
    else:
        validation_count = max(2, int(round(len(images) * 0.2)))
        validation_count = min(validation_count, len(images) - 1)
        validation_images = shuffled[:validation_count]
        training_images = shuffled[validation_count:]
        threshold_policy = "heldout_ok_max"
        confidence = "production_initial"

    for index, source in enumerate(training_images):
        link_or_copy(source, training_root / f"{index:05d}_{source.name}")
    if validation_images:
        for index, source in enumerate(validation_images):
            link_or_copy(source, validation_root / f"{index:05d}_{source.name}")
        threshold_images = list_images(validation_root)
    else:
        threshold_images = pseudo_ok(
            images,
            validation_root,
            int(config.get("pseudo_count", 32)),
            seed,
        )

    import torch
    from anomalib.data import Folder
    from anomalib.data.utils import TestSplitMode, ValSplitMode
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from anomalib.pre_processing import PreProcessor
    from patchcore_transforms import AspectRatioPadNormalize

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    image_size = int(config.get("image_size", 256))
    datamodule = Folder(
        name=str(config.get("profile", "aoi_component")),
        root=dataset_root,
        normal_dir="train/good",
        abnormal_dir=None,
        normal_test_dir=None,
        extensions=tuple(sorted(IMAGE_EXTENSIONS)),
        train_batch_size=int(config.get("batch_size", 4)),
        eval_batch_size=int(config.get("batch_size", 4)),
        num_workers=int(config.get("num_workers", 0)),
        test_split_mode=TestSplitMode.NONE,
        val_split_mode=ValSplitMode.NONE,
        seed=seed,
    )
    model = Patchcore(
        backbone=str(config.get("patchcore_backbone", "wide_resnet50_2")),
        layers=tuple(config.get("patchcore_layers", ["layer2", "layer3"])),
        pre_trained=True,
        coreset_sampling_ratio=float(config.get("coreset_sampling_ratio", 0.1)),
        num_neighbors=int(config.get("num_neighbors", 9)),
        pre_processor=PreProcessor(
            transform=AspectRatioPadNormalize(image_size)
        ),
    )
    engine = Engine(
        max_epochs=1,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        default_root_dir=workspace / "anomalib_run",
        logger=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )
    engine.fit(model=model, datamodule=datamodule)
    exported = engine.export(
        model=model,
        export_type=ExportType.TORCH,
        export_root=workspace / "patchcore_export",
        model_file_name="model",
        input_size=(image_size, image_size),
        datamodule=datamodule,
    )
    if exported is None:
        raise RuntimeError("PatchCore export did not return a model path")
    exported_path = Path(exported).resolve()
    if exported_path != model_path.resolve():
        shutil.copy2(exported_path, model_path)

    runtime = PatchCoreRuntime(model_path, device="auto", trust=True)
    validation_scores = [
        runtime.predict(path).score for path in threshold_images
    ]
    if not validation_scores or not all(
        math.isfinite(value) for value in validation_scores
    ):
        raise RuntimeError(
            "PatchCore initial calibration produced no finite scores"
        )
    decision_threshold = float(np.nextafter(max(validation_scores), math.inf))
    manifest = {
        "format": "aoi.patchcore.training_manifest",
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact_format": "anomalib_patchcore_torch_export",
        "anomalib_version": "2.5.0",
        "method": "PatchCore",
        "support_count": len(images),
        "support_images": [
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in images
        ],
        "training_count": len(training_images),
        "calibration_count": len(threshold_images),
        "patchcore_backbone": str(
            config.get("patchcore_backbone", "wide_resnet50_2")
        ),
        "patchcore_layers": list(
            config.get("patchcore_layers", ["layer2", "layer3"])
        ),
        "image_size": image_size,
        "coreset_sampling_ratio": float(
            config.get("coreset_sampling_ratio", 0.1)
        ),
        "num_neighbors": int(config.get("num_neighbors", 9)),
        "decision_threshold": decision_threshold,
        "decision_threshold_source": threshold_policy,
        "decision_threshold_metadata": {
            "policy": threshold_policy,
            "confidence": confidence,
            "score_count": len(validation_scores),
            "score_min": min(validation_scores),
            "score_max": max(validation_scores),
        },
        "model_path": str(model_path),
    }
    (output / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    temporary_workspace.cleanup()


if __name__ == "__main__":
    main()
