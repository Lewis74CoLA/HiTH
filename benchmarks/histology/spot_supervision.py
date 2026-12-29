"""Authorized Stage1 weak supervision for the unmodified MIPHEI dense generator.

This module is deliberately outside the author repository.  It never expands a
spot target into a pixel image.  A dense prediction is reduced over the
registered physical spot footprint and only that reduced value is compared to
the measured spot abundance.
"""
from __future__ import annotations

import torch


def circular_physical_footprint(
    height: int,
    width: int,
    *,
    field_um: float = 112.0,
    spot_diameter_um: float = 55.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return a centered boolean footprint in physical coordinates.

    Pixel centres are used, so the construction is deterministic for even and
    odd output sizes.  The Stage1 default is a nominal 55 um Visium spot inside
    the approved 112 um MIPHEI field of view.
    """
    if height < 2 or width < 2:
        raise ValueError("INVALID_DENSE_GRID")
    if not (field_um > 0 and 0 < spot_diameter_um <= field_um):
        raise ValueError("INVALID_PHYSICAL_FOOTPRINT")
    y_um = (torch.arange(height, dtype=torch.float32, device=device) + 0.5)
    y_um = (y_um / height - 0.5) * field_um
    x_um = (torch.arange(width, dtype=torch.float32, device=device) + 0.5)
    x_um = (x_um / width - 0.5) * field_um
    yy, xx = torch.meshgrid(y_um, x_um, indexing="ij")
    mask = xx.square() + yy.square() <= (spot_diameter_um / 2.0) ** 2
    if not bool(mask.any()):
        raise ValueError("EMPTY_SPOT_FOOTPRINT")
    return mask


def aggregate_dense_to_spots(dense: torch.Tensor, footprint: torch.Tensor) -> torch.Tensor:
    """Average BCHW dense predictions over one registered footprint per patch."""
    if dense.ndim != 4 or not dense.is_floating_point():
        raise ValueError("DENSE_PREDICTION_MUST_BE_FLOAT_BCHW")
    if footprint.ndim == 2:
        footprint = footprint.unsqueeze(0).expand(dense.shape[0], -1, -1)
    expected = (dense.shape[0], dense.shape[2], dense.shape[3])
    if tuple(footprint.shape) != expected:
        raise ValueError("FOOTPRINT_SHAPE_MISMATCH")
    weights = footprint.to(device=dense.device, dtype=dense.dtype)
    denominator = weights.sum(dim=(1, 2))
    if bool(torch.any(denominator <= 0)):
        raise ValueError("EMPTY_SPOT_FOOTPRINT")
    return (dense * weights[:, None]).sum(dim=(2, 3)) / denominator[:, None]


def masked_marker_weighted_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    marker_weights: torch.Tensor,
) -> torch.Tensor:
    """MSE on measured spot/protein entries only; missing labels are never zero-filled."""
    if prediction.ndim != 2 or prediction.shape != target.shape or target.shape != valid.shape:
        raise ValueError("SPOT_TARGET_SHAPE_MISMATCH")
    if marker_weights.shape != (prediction.shape[1],):
        raise ValueError("MARKER_WEIGHT_AXIS_MISMATCH")
    if not marker_weights.is_floating_point() or not bool(torch.isfinite(marker_weights).all()):
        raise ValueError("NONFINITE_MARKER_WEIGHT")
    if bool(torch.any(marker_weights <= 0)):
        raise ValueError("NONPOSITIVE_MARKER_WEIGHT")
    support = valid.bool() & torch.isfinite(prediction) & torch.isfinite(target)
    if not bool(support.any()):
        raise ValueError("NO_VALID_SPOT_TARGETS")
    squared = (prediction - torch.where(support, target, prediction)).square()
    weighted = squared * marker_weights[None, :]
    return weighted[support].mean()


def assert_training_roles(roles: list[str]) -> None:
    unexpected = sorted(set(roles) - {"train", "validation"})
    if unexpected:
        raise ValueError(f"E_ROLE_EXPOSED_TO_TRAINING:{unexpected}")
