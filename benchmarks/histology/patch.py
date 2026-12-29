"""Deterministic V8 real-image adaptation; no synthetic tissue generation."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

BACKGROUND_RGB = (245, 245, 245)


def ensure_rgb(array: np.ndarray) -> tuple[np.ndarray, bool]:
    x = np.asarray(array)
    converted = False
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=2); converted = True
    elif x.ndim == 3 and x.shape[2] == 1:
        x = np.repeat(x, 3, axis=2); converted = True
    elif x.ndim == 3 and x.shape[2] >= 3:
        x = x[..., :3]
    else:
        raise ValueError("UNSUPPORTED_IMAGE_SHAPE")
    if x.dtype != np.uint8:
        if np.issubdtype(x.dtype, np.integer):
            info = np.iinfo(x.dtype); x = np.rint(x.astype(np.float64) * 255.0 / info.max)
        else:
            if not np.isfinite(x).all(): raise ValueError("NONFINITE_IMAGE")
            lo, hi = float(x.min()), float(x.max())
            x = x * 255.0 if lo >= 0 and hi <= 1 else x
        x = np.clip(x, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(x), converted


def padded_crop_array(image: np.ndarray, center_x: float, center_y: float, size: int,
                      fill: tuple[int, int, int] = BACKGROUND_RGB) -> tuple[np.ndarray, float]:
    image, _ = ensure_rgb(image)
    size = int(size)
    if size < 2: raise ValueError("INVALID_CROP_SIZE")
    cx, cy = int(np.rint(center_x)), int(np.rint(center_y))
    left, top = cx - size // 2, cy - size // 2
    right, bottom = left + size, top + size
    out = np.empty((size, size, 3), dtype=np.uint8); out[...] = np.asarray(fill, np.uint8)
    sx0, sy0, sx1, sy1 = max(0, left), max(0, top), min(image.shape[1], right), min(image.shape[0], bottom)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = image[sy0:sy1, sx0:sx1]
        observed = (sx1 - sx0) * (sy1 - sy0)
    else:
        observed = 0
    return out, 1.0 - observed / float(size * size)


def padded_crop_pil(image: Image.Image, center_x: float, center_y: float, size: int,
                    fill: tuple[int, int, int] = BACKGROUND_RGB) -> tuple[Image.Image, float]:
    rgb = image.convert("RGB")
    size = int(size); cx, cy = int(np.rint(center_x)), int(np.rint(center_y))
    left, top = cx - size // 2, cy - size // 2
    right, bottom = left + size, top + size
    out = Image.new("RGB", (size, size), fill)
    sx0, sy0, sx1, sy1 = max(0, left), max(0, top), min(rgb.width, right), min(rgb.height, bottom)
    if sx1 > sx0 and sy1 > sy0:
        out.paste(rgb.crop((sx0, sy0, sx1, sy1)), (sx0 - left, sy0 - top))
        observed = (sx1 - sx0) * (sy1 - sy0)
    else: observed = 0
    return out, 1.0 - observed / float(size * size)


def cached_center_crop(path: str | Path, size: int) -> tuple[Image.Image, float]:
    with Image.open(path) as source:
        rgb = source.convert("RGB"); return padded_crop_pil(rgb, (rgb.width - 1) / 2, (rgb.height - 1) / 2, size)

