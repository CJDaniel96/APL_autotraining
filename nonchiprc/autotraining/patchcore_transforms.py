"""Aspect-ratio-preserving preprocessing used by the production PatchCore model."""

from __future__ import annotations

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional


class AspectRatioPadNormalize(torch.nn.Module):

    def __init__(
        self,
        size: int,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        self.size = int(size)
        self.mean = mean
        self.std = std

    def _resize_pad(self, value, *, is_mask: bool):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            height, width = value.shape[-2:]
        else:
            width, height = value.size
        scale = self.size / float(max(width, height))
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        value = functional.resize(
            value,
            [new_height, new_width],
            interpolation=(
                InterpolationMode.NEAREST
                if is_mask
                else InterpolationMode.BILINEAR
            ),
            antialias=False if is_mask else True,
        )
        pad_width = self.size - new_width
        pad_height = self.size - new_height
        left = pad_width // 2
        top = pad_height // 2
        return functional.pad(
            value,
            [left, top, pad_width - left, pad_height - top],
            fill=0,
        )

    def _prepare_image(self, image):
        image = functional.to_image(image)
        image = functional.to_dtype(image, torch.float32, scale=True)
        return functional.normalize(image, mean=self.mean, std=self.std)

    def forward(self, *inputs):
        if not inputs:
            return ()
        image = self._prepare_image(self._resize_pad(inputs[0], is_mask=False))
        if len(inputs) == 1:
            return image
        outputs = [image]
        outputs.extend(
            None if value is None else self._resize_pad(value, is_mask=True)
            for value in inputs[1:]
        )
        return tuple(outputs)
