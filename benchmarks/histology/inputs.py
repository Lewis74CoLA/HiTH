"""Deterministic V8 image adapters shared by the three frozen model workers."""
from __future__ import annotations

import random
import hashlib
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from .patch import padded_crop_array, padded_crop_pil


V8_PATCH_CACHE = Path(__import__("os").environ.get("HITH_PATCH_CACHE","patch_cache"))


def v8_cache_path(path: str) -> Path:
    key = hashlib.sha256(str(path).encode()).hexdigest()[:32]
    return V8_PATCH_CACHE / key[:2] / (key + ".jpg")


def _cached_patch(path: str, crop_pixels: int) -> tuple[Image.Image, float]:
    """Use a real registered patch; pad if requested footprint exceeds its field."""
    source_path = Path(path)
    if not source_path.is_file():
        source_path = v8_cache_path(path)
    with Image.open(source_path) as source:
        source = source.convert("RGB")
        w, h = source.size
        return padded_crop_pil(source, w // 2, h // 2, crop_pixels)


class RelaxedHIPIDataset:
    """Mixin replacing only HIPI image construction; targets/masks remain frozen."""

    def _v8_patch(self, index: int) -> Image.Image:
        section_index = int(self.section_index[index])
        section = self.sections[section_index]
        x, y = np.rint(self.coords[index]).astype(int)
        size = int(section["crop_pixels"])
        if self.patch_paths[index]:
            return _cached_patch(str(self.patch_paths[index]), size)[0]
        return padded_crop_pil(self._image(section_index), x, y, size)[0]

    def __getitem__(self, index):
        patch = self._v8_patch(index)
        image = TF.pil_to_tensor(patch)
        image = TF.resize(image, [256, 256], antialias=True)
        if self.train:
            if torch.rand(()) < .5:
                image = TF.hflip(image)
            if torch.rand(()) < .5:
                image = TF.vflip(image)
            image = torch.rot90(image, int(torch.randint(0, 4, ()).item()), (1, 2))
            if self.randstain is None:
                from RandStainNA.randstainna import RandStainNA
                self.randstain = RandStainNA(
                    yaml_file=self.stain_config,
                    std_hyper=-0.3, probability=1.0, distribution="normal", is_train=True,
                )
            augmented = self.randstain(TF.to_pil_image(image))
            if isinstance(augmented, np.ndarray):
                augmented = Image.fromarray(np.clip(augmented, 0, 255).astype(np.uint8))
            image = TF.pil_to_tensor(augmented)
        image = TF.normalize(image.float().div_(255), [.5] * 3, [.5] * 3)
        return image, {k: torch.from_numpy(v[index]) for k, v in self.targets.items()}, {
            k: torch.from_numpy(v[index]) for k, v in self.masks.items()
        }


class RelaxedHistoDataset:
    """Mixin for fixed-background, boundary-tolerant HistoPlexer spot fields."""

    def __getitem__(self, index):
        section_index = int(self.arrays[self.split + "_section_index"][index])
        section = self.sections[section_index]
        crop_pixels = int(round(256.0 / float(section["nominal_mpp"])))
        paths_key = self.split + "_patch_paths"
        path = str(self.arrays[paths_key][index]) if paths_key in self.arrays else ""
        if path:
            patch = np.asarray(_cached_patch(path, crop_pixels)[0])
        else:
            image = self._image(section_index)
            x, y = np.rint(self.arrays[self.split + "_coords"][index]).astype(int)
            patch, _ = padded_crop_array(image, x, y, crop_pixels)
        patch = np.asarray(
            Image.fromarray(patch, mode="RGB").resize((1024, 1024), resample=Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1)
        if self.augment:
            code = random.randrange(8)
            if code & 1:
                tensor = torch.flip(tensor, (-1,))
            if code & 2:
                tensor = torch.flip(tensor, (-2,))
            if code & 4:
                tensor = torch.rot90(tensor, 1, (-2, -1))
        return {
            "image": tensor,
            "target": torch.from_numpy(self.targets[index].copy()),
            "mask": torch.from_numpy(self.masks[index].copy()),
            "index": index,
        }


class RelaxedMIPMixin:
    """Mixin for MIPHEI fixed padding while preserving author normalization."""

    patch_paths: np.ndarray

    def _read_registered_patch(self, item: int) -> np.ndarray:
        
        section_index = int(self.section_index[item])
        section = self.sections[section_index]
        crop_pixels = int(round(112.0 / float(section["nominal_mpp"])))
        path = str(self.patch_paths[item]) if len(self.patch_paths) else ""
        if path:
            patch = np.asarray(_cached_patch(path, crop_pixels)[0])
        else:
            slide = self._slide(section_index)
            x, y = np.rint(self.coords[item]).astype(int)
            left, top = x - crop_pixels // 2, y - crop_pixels // 2
            x0, y0 = max(left, 0), max(top, 0)
            x1, y1 = min(left + crop_pixels, slide.width), min(top + crop_pixels, slide.height)
            patch = np.full((crop_pixels, crop_pixels, 3), 245, np.uint8)
            if x1 > x0 and y1 > y0:
                real = slide.crop(x0, y0, x1 - x0, y1 - y0).numpy()[..., :3]
                if real.ndim == 2:
                    real = np.repeat(real[..., None], 3, axis=2)
                elif real.shape[2] == 1:
                    real = np.repeat(real, 3, axis=2)
                patch[y0 - top:y1 - top, x0 - left:x1 - left] = real
        return resize_rgb_bilinear_antialias(patch, 224)

from torch.nn import functional as F

def resize_rgb_bilinear_antialias(image: np.ndarray, pixels: int = 224) -> np.ndarray:
    x = np.asarray(image)
    if x.ndim != 3 or x.shape[2] not in {3, 4} or x.dtype != np.uint8:
        raise ValueError("UINT8_RGB_OR_RGBA_REQUIRED")
    if x.shape[2] == 4:
        if not np.all(x[..., 3] == 255):
            raise ValueError("NONOPAQUE_ALPHA_REJECTED")
        x = x[..., :3]
    tensor = torch.from_numpy(np.array(x,copy=True,order="C")).permute(2, 0, 1)[None].float()
    output = F.interpolate(
        tensor, size=(pixels, pixels), mode="bilinear", align_corners=False, antialias=True
    )
    return output[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
def normalize_pid(p):
    return "".join(ch for ch in str(p).upper() if ch.isalnum())

def empty_alignment(shape):
    return np.full(shape,np.nan,np.float32)

def align_image(d,model,keys,pr,m,sections):
    index={name:j for j,name in enumerate(d.keys)}
    if len(index)!=len(d.keys):raise ValueError("DUPLICATE_IMAGE_OBSERVATION")
    pindex={normalize_pid(p):j for j,p in enumerate(d.proteins)}
    if len(pindex)!=len(d.proteins):raise ValueError("IMAGE_PROTEIN_ALIAS_COLLISION")
    pairs=[(i,index[k]) for i,k in enumerate(keys) if k in index]
    pp=[(i,pindex[normalize_pid(p)]) for i,p in enumerate(pr) if normalize_pid(p) in pindex]
    target=empty_alignment(m.shape);pred=empty_alignment(m.shape)
    support=np.zeros(m.shape,bool)
    if not pairs or not pp:
        return target,pred,support,0,0
    a,b=np.array(pairs).T;c,e=np.array(pp).T
    ai,bi=np.ix_(a,c),np.ix_(b,e)
    target[ai]=d.truth[bi];pred[ai]=d.predictions[model][bi];support[ai]=d.mask[bi]
    return target,pred,support,len(pairs),len(pp)

