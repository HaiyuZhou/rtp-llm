"""Inkling2 image preprocessing (40px grid with -1 padding and checkerboard alpha)."""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from typing import Union

import numpy as np
import torch
from PIL import Image

IMAGE_MARKER_ID = 200005
IMAGE_PLACEHOLDER = "<|content_image|>"
IMAGE_PAD_ID = 200054
PATCH_SIZE = 40

ImageInput = Union[bytes, bytearray, memoryview, Image.Image, np.ndarray]


def _composite_on_checkerboard(rgba: np.ndarray) -> np.ndarray:
    rgba = rgba.astype(np.uint16)
    height, width, _ = rgba.shape
    y, x = np.ogrid[:height, :width]
    background = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    alpha = rgba[:, :, 3:4]
    blended = rgba[:, :, :3] * alpha + background[:, :, None] * (255 - alpha) + 127
    return (blended // 255).astype(np.uint8)


def _pil_to_rgb(image: Image.Image) -> np.ndarray:
    if not getattr(image, "has_transparency_data", False) and image.mode not in (
        "RGBA",
        "LA",
        "PA",
    ):
        return np.array(image.convert("RGB"), dtype=np.uint8)
    return _composite_on_checkerboard(np.array(image.convert("RGBA")))


def decode_image(image: ImageInput) -> np.ndarray:
    """Decode an image to HWC uint8 RGB, compositing alpha on an 8px checkerboard."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        data = bytes(image)
        if data.startswith(b"\xff\xd8") and not data.endswith(b"\xff\xd9"):
            data += b"\xff\xd9"
        with Image.open(io.BytesIO(data)) as pil:
            pil.load()
            return _pil_to_rgb(pil)
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    return _pil_to_rgb(image)


class Inkling2ImageProcessor:
    """Pad each image to a 40-pixel grid and emit `[sum(rows*cols), 40, 40, 3]` bf16 patches."""

    def __init__(self, patch_size: int = PATCH_SIZE) -> None:
        self.patch_size = int(patch_size)

    def get_grid(self, width: int, height: int) -> tuple[int, int]:
        return math.ceil(height / self.patch_size), math.ceil(width / self.patch_size)

    def preprocess(self, images: Sequence[ImageInput]) -> dict[str, torch.Tensor]:
        ps = self.patch_size
        decoded = [torch.from_numpy(decode_image(image)) for image in images]
        grids = [self.get_grid(pixels.shape[1], pixels.shape[0]) for pixels in decoded]
        out = torch.empty(
            (sum(rows * cols for rows, cols in grids), ps, ps, 3),
            dtype=torch.bfloat16,
        )
        start = 0
        for pixels, (rows, cols) in zip(decoded, grids):
            height, width, _ = pixels.shape
            if (height, width) != (rows * ps, cols * ps):
                padded = pixels.new_full(
                    (rows * ps, cols * ps, 3), -1, dtype=torch.bfloat16
                )
                padded[:height, :width] = pixels
                pixels = padded
            cells = pixels.view(rows, ps, cols, ps, 3)
            out[start : start + rows * cols].view(rows, cols, ps, ps, 3).copy_(
                cells.permute(0, 2, 1, 3, 4)
            )
            start += rows * cols
        return {
            "vision_pixels": out,
            "vision_grid_thw": torch.tensor(
                [[1, rows, cols] for rows, cols in grids], dtype=torch.int64
            ),
        }
