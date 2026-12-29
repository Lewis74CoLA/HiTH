"""Independent Stage1 dense-to-spot contract; contains no HistoPlexer source."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class NonnegativeAffineAdapter:
    """T-only reversible adapter for the original generator's ReLU output."""

    shift: np.ndarray
    scale: np.ndarray
    supported: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, mask: np.ndarray) -> "NonnegativeAffineAdapter":
        values = np.asarray(values, dtype=np.float64)
        mask = np.asarray(mask, dtype=bool) & np.isfinite(values)
        if values.ndim != 2 or mask.shape != values.shape:
            raise ValueError("TARGET_OR_MASK_SHAPE_INVALID")
        supported = mask.any(axis=0)
        if not supported.any():
            raise ValueError("NO_SUPPORTED_TRAINING_TARGETS")
        minimum = np.zeros(values.shape[1], dtype=np.float64)
        scale = np.ones(values.shape[1], dtype=np.float64)
        for index in np.flatnonzero(supported):
            observed = values[mask[:, index], index]
            minimum[index] = float(observed.min())
            candidate = float(observed.std())
            scale[index] = candidate if np.isfinite(candidate) and candidate > 1e-8 else 1.0
        shift = np.maximum(0.0, -minimum)
        return cls(shift=shift, scale=scale, supported=supported)

    def transform_numpy(self, values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(values, dtype=np.float64)
        valid = np.asarray(mask, dtype=bool) & np.isfinite(values) & self.supported[None, :]
        output = np.full(values.shape, np.nan, dtype=np.float32)
        transformed = (values + self.shift[None, :]) / self.scale[None, :]
        output[valid] = transformed[valid].astype(np.float32)
        return output, valid

    def inverse_numpy(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        return (values * self.scale[None, :] - self.shift[None, :]).astype(np.float32)


def circular_weights(height: int, width: int, radius_um: float, field_um: float = 256.0) -> torch.Tensor:
    if min(height, width) <= 0 or radius_um <= 0 or field_um <= 0:
        raise ValueError("INVALID_SPATIAL_CONTRACT")
    yy = (torch.arange(height, dtype=torch.float32) + 0.5 - height / 2.0) * (field_um / height)
    xx = (torch.arange(width, dtype=torch.float32) + 0.5 - width / 2.0) * (field_um / width)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
    weights = ((grid_x.square() + grid_y.square()) <= float(radius_um) ** 2).to(torch.float32)
    if not bool(weights.any()):
        raise ValueError("EMPTY_SPOT_FOOTPRINT")
    return weights / weights.sum()


def aggregate_dense(dense: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if dense.ndim != 4 or weights.ndim != 2 or tuple(dense.shape[-2:]) != tuple(weights.shape):
        raise ValueError("DENSE_OR_WEIGHT_SHAPE_INVALID")
    return (dense * weights.to(device=dense.device, dtype=dense.dtype)[None, None]).sum(dim=(-2, -1))


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError("PREDICTION_TARGET_MASK_SHAPE_MISMATCH")
    valid = mask.bool() & torch.isfinite(target) & torch.isfinite(prediction)
    if not bool(valid.any()):
        raise ValueError("NO_VALID_SPOT_TARGET_SUPPORT")
    error = prediction[valid] - target[valid]
    return error.square().mean()


def multiscale_spot_loss(
    outputs: Sequence[torch.Tensor],
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    radius_um: float = 27.5,
    field_um: float = 256.0,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    if not outputs:
        raise ValueError("NO_DENSE_OUTPUTS")
    losses = []
    for output in outputs:
        weights = circular_weights(output.shape[-2], output.shape[-1], radius_um, field_um)
        losses.append(masked_mse(aggregate_dense(output, weights), target, mask))
    return torch.stack(losses).mean(), losses

