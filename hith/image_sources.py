#!/usr/bin/env python3
"""Fork-safe lazy readers for raster files and OME-Zarr with versioned padding semantics."""
from __future__ import annotations

import os
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


class _ZarrV2RGB:
    """Minimal local Zarr-v2 window reader; avoids recursive store discovery."""

    def __init__(self, root: Path):
        from numcodecs import get_codec
        self.root = root
        meta = json.loads((root / ".zarray").read_text(encoding="utf-8"))
        self.shape = tuple(map(int, meta["shape"]))
        self.chunks = tuple(map(int, meta["chunks"]))
        self.dtype = np.dtype(meta["dtype"])
        self.fill_value = int(meta.get("fill_value") or 0)
        self.codec = get_codec(meta["compressor"]) if meta.get("compressor") else None
        self.cache: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self.cache_limit = 24
        if meta.get("dimension_separator") != "/" or meta.get("order") != "C":
            raise RuntimeError(f"unsupported local Zarr-v2 layout: {root}")

    def window(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        result = np.full((y1 - y0, x1 - x0, 3), self.fill_value, dtype=self.dtype)
        cy, cx = self.chunks[-2:]
        for channel in range(3):
            for yi in range(y0 // cy, (y1 - 1) // cy + 1):
                for xi in range(x0 // cx, (x1 - 1) // cx + 1):
                    path = self.root / "0" / str(channel) / "0" / str(yi) / str(xi)
                    key = (channel, yi, xi)
                    plane = self.cache.get(key)
                    if plane is None:
                        if not path.is_file():
                            continue
                        raw = path.read_bytes()
                        decoded = self.codec.decode(raw) if self.codec else raw
                        chunk = np.frombuffer(decoded, dtype=self.dtype).reshape(self.chunks)
                        plane = chunk[0, 0, 0]
                        self.cache[key] = plane
                        self.cache.move_to_end(key)
                        while len(self.cache) > self.cache_limit:
                            self.cache.popitem(last=False)
                    else:
                        self.cache.move_to_end(key)
                    chunk_x0, chunk_y0 = xi * cx, yi * cy
                    ix0, ix1 = max(x0, chunk_x0), min(x1, chunk_x0 + cx)
                    iy0, iy1 = max(y0, chunk_y0), min(y1, chunk_y0 + cy)
                    result[iy0-y0:iy1-y0, ix0-x0:ix1-x0, channel] = plane[
                        iy0-chunk_y0:iy1-chunk_y0, ix0-chunk_x0:ix1-chunk_x0
                    ]
        return result


def _pad(array: np.ndarray, left: int, top: int, right: int, bottom: int, policy: str) -> np.ndarray:
    if not any((left, top, right, bottom)):
        return array
    pads = ((top, bottom), (left, right), (0, 0))
    if policy == "reflect":
        if array.shape[0] < 2 or array.shape[1] < 2:
            raise RuntimeError(f"reflect padding requires a nonempty 2D source window, got {array.shape}")
        return np.pad(array, pads, mode="reflect")
    fill = 255 if "white" in policy.lower() else 0
    return np.pad(array, pads, mode="constant", constant_values=fill)


class ImageSource:
    """Read level-0 RGB windows without ever materializing a full RGB patch corpus."""

    def __init__(self, path: Path, width: int, height: int, padding_policy: str):
        self.path = str(path)
        self.width = int(width)
        self.height = int(height)
        self.padding_policy = str(padding_policy)
        self._pid = -1
        self._handle: Any = None
        if path.is_dir() and path.name.endswith(".zarr"):
            self.backend = "ome-zarr"
        else:
            try:
                import openslide
                probe = openslide.OpenSlide(self.path)
                observed = tuple(map(int, probe.dimensions))
                probe.close()
                if observed != (self.width, self.height):
                    raise RuntimeError(f"source dimension mismatch: registry={(self.width, self.height)}, openslide={observed}")
                self.backend = "openslide"
            except RuntimeError:
                raise
            except Exception:
                with Image.open(self.path) as probe:
                    observed = tuple(map(int, probe.size))
                if observed != (self.width, self.height):
                    raise RuntimeError(f"source dimension mismatch: registry={(self.width, self.height)}, pillow={observed}")
                self.backend = "pillow"

    def _open(self) -> Any:
        if self._pid == os.getpid() and self._handle is not None:
            return self._handle
        self.close()
        if self.backend == "ome-zarr":
            self._handle = _ZarrV2RGB(Path(self.path) / "0/0")
            shape = tuple(map(int, self._handle.shape))
            if shape[-2:] != (self.height, self.width) or shape[:3] != (1, 3, 1):
                raise RuntimeError(f"unsupported OME-Zarr level-0 contract: {self.path}: {shape}")
        elif self.backend == "openslide":
            import openslide
            self._handle = openslide.OpenSlide(self.path)
        else:
            self._handle = Image.open(self.path)
        self._pid = os.getpid()
        return self._handle

    def _window(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        handle = self._open()
        if self.backend == "ome-zarr":
            return handle.window(x0, y0, x1, y1)
        if self.backend == "openslide":
            return np.asarray(handle.read_region((x0, y0), 0, (x1 - x0, y1 - y0)).convert("RGB"))
        return np.asarray(handle.crop((x0, y0, x1, y1)).convert("RGB"))

    def crop(self, center_x: float, center_y: float, size: int, output_size: int = 224) -> Image.Image:
        size = int(size)
        left = int(np.floor(float(center_x) - size / 2))
        top = int(np.floor(float(center_y) - size / 2))
        right, bottom = left + size, top + size
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(self.width, right), min(self.height, bottom)
        if x1 <= x0 or y1 <= y0:
            if self.padding_policy == "reflect":
                raise RuntimeError(f"reflect crop is wholly outside source bounds: center=({center_x},{center_y}), size={size}")
            fill = 255 if "white" in self.padding_policy.lower() else 0
            image = Image.new("RGB", (size, size), (fill, fill, fill))
            return image if size == output_size else image.resize((output_size, output_size), Image.Resampling.BICUBIC)
        array = self._window(x0, y0, x1, y1)
        if array.ndim != 3 or array.shape[-1] not in (3, 4):
            raise RuntimeError(f"source window is not RGB-compatible: {array.shape}")
        array = np.asarray(array[..., :3], dtype=np.uint8)
        array = _pad(array, x0 - left, y0 - top, right - x1, bottom - y1, self.padding_policy)
        if array.shape[:2] != (size, size):
            raise RuntimeError(f"padded crop shape mismatch: {array.shape}, expected {(size, size, 3)}")
        image = Image.fromarray(array, mode="RGB")
        return image if size == output_size else image.resize((output_size, output_size), Image.Resampling.BICUBIC)

    def close(self) -> None:
        if self._handle is not None and hasattr(self._handle, "close"):
            try:
                self._handle.close()
            except Exception:
                pass
        self._handle = None
        self._pid = -1


class ScaleIndexDataset:
    def __init__(self, index_path: Path, source: ImageSource, output_size: int = 224):
        import pandas as pd
        self.index = pd.read_parquet(index_path, columns=["spot_or_cell_id", "center_x", "center_y", "source_crop_px"])
        self.records = list(self.index.itertuples(index=False, name=None))
        self.source = source
        self.output_size = int(output_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        import torch
        from torchvision.transforms.functional import pil_to_tensor
        spot, x, y, size = self.records[index]
        tensor = pil_to_tensor(self.source.crop(float(x), float(y), int(size), self.output_size)).float().div_(255)
        mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
        std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
        return (tensor - mean) / std, str(spot)
