"""T-only monotone adapter between Stage1 scalar transforms and MIPHEI Tanh output."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class BoundedTargetAdapter:
    """Per-protein reversible tanh adapter fitted only on valid T values.

    ``scale`` maps the largest absolute finite training value to
    ``fit_fraction`` of the mathematical tanh range.  There is no target
    clipping.  The model's official Tanh output is multiplied by ``bound``
    before loss/inverse, so predictions remain in the adapter's open domain.
    """

    scale: np.ndarray
    supported: np.ndarray
    bound: float = 0.9
    fit_fraction: float = 0.95

    @classmethod
    def fit(
        cls,
        train_values: np.ndarray,
        train_mask: np.ndarray,
        *,
        bound: float = 0.9,
        fit_fraction: float = 0.95,
    ) -> "BoundedTargetAdapter":
        values = np.asarray(train_values, dtype=np.float64)
        mask = np.asarray(train_mask, dtype=bool)
        if values.ndim != 2 or values.shape != mask.shape:
            raise ValueError("TARGET_MASK_SHAPE_MISMATCH")
        if not (0 < bound < 1) or not (0 < fit_fraction < 1):
            raise ValueError("INVALID_BOUNDED_ADAPTER_CONSTANT")
        support = mask & np.isfinite(values)
        supported = support.any(axis=0)
        maximum = np.zeros(values.shape[1], dtype=np.float64)
        for index in np.flatnonzero(supported):
            maximum[index] = np.max(np.abs(values[support[:, index], index]))
        supported &= maximum > 0
        scale = np.ones(values.shape[1], dtype=np.float64)
        scale[supported] = maximum[supported] / np.arctanh(fit_fraction)
        return cls(scale=scale, supported=supported, bound=bound, fit_fraction=fit_fraction)

    def transform_numpy(self, values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(values, dtype=np.float64)
        mask = np.asarray(mask, dtype=bool)
        if values.ndim != 2 or values.shape != mask.shape or values.shape[1] != len(self.scale):
            raise ValueError("TARGET_AXIS_MISMATCH")
        valid = mask & np.isfinite(values) & self.supported[None, :]
        output = np.full(values.shape, np.nan, dtype=np.float32)
        expanded_scale = self.scale[None, :]
        calculated = self.bound * np.tanh(values / expanded_scale)
        output[valid] = calculated[valid].astype(np.float32)
        return output, valid

    def inverse_numpy(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.scale):
            raise ValueError("PREDICTION_AXIS_MISMATCH")
        ratio = values / self.bound
        if np.any(np.isfinite(ratio) & (np.abs(ratio) >= 1)):
            raise ValueError("PREDICTION_OUTSIDE_BOUNDED_ADAPTER_DOMAIN")
        return (np.arctanh(ratio) * self.scale[None, :]).astype(np.float32)

    def model_to_bounded(self, raw_tanh_prediction: torch.Tensor) -> torch.Tensor:
        if not raw_tanh_prediction.is_floating_point():
            raise ValueError("FLOAT_PREDICTION_REQUIRED")
        return raw_tanh_prediction * self.bound

    def receipt(self, train_values: np.ndarray, train_mask: np.ndarray) -> dict[str, object]:
        transformed, valid = self.transform_numpy(train_values, train_mask)
        restored = self.inverse_numpy(transformed)
        source = np.asarray(train_values, dtype=np.float32)
        error = np.abs(restored[valid] - source[valid])
        relative = error / np.maximum(np.abs(source[valid]), 1e-6)
        saturation = np.abs(transformed[valid]) >= self.bound * self.fit_fraction * (1 - 1e-6)
        return {
            "kind": "T_ONLY_PER_PROTEIN_MONOTONE_TANH_BOUNDED_HEAD_ADAPTER",
            "bound": self.bound,
            "fit_fraction": self.fit_fraction,
            "fit_statistic": "PER_PROTEIN_MAX_ABS_VALID_T",
            "target_clipping_performed": False,
            "supported_proteins": int(self.supported.sum()),
            "supported_mask": self.supported.tolist(),
            "scale": self.scale.tolist(),
            "valid_train_values": int(valid.sum()),
            "saturation_rate_at_or_above_fit_fraction": float(saturation.mean()) if len(saturation) else 0.0,
            "max_abs_roundtrip_error": float(error.max()) if len(error) else 0.0,
            "max_relative_roundtrip_error": float(relative.max()) if len(relative) else 0.0,
            "inverse_order": "BOUNDED_ADAPTER_INVERSE_THEN_UPSTREAM_TRACK_INVERSE_EXACTLY_ONCE",
        }


def inverse_variance_marker_weights(
    bounded_train_values: np.ndarray,
    bounded_train_mask: np.ndarray,
) -> np.ndarray:
    """Author-release 1/std^2 protein weights, normalized to minimum one, T only."""
    values = np.asarray(bounded_train_values, dtype=np.float64)
    mask = np.asarray(bounded_train_mask, dtype=bool)
    if values.ndim != 2 or values.shape != mask.shape:
        raise ValueError("TARGET_MASK_SHAPE_MISMATCH")
    std = np.full(values.shape[1], np.nan, dtype=np.float64)
    for index in range(values.shape[1]):
        valid = mask[:, index] & np.isfinite(values[:, index])
        if valid.sum() >= 2:
            std[index] = np.std(values[valid, index], ddof=0)
    if np.any(~np.isfinite(std) | (std <= 0)):
        raise ValueError("UNSUPPORTED_OR_ZERO_VARIANCE_PROTEIN")
    weights = 1.0 / np.square(std)
    weights /= weights.min()
    if not np.isfinite(weights).all():
        raise ValueError("NONFINITE_MARKER_WEIGHT")
    return weights.astype(np.float32)
