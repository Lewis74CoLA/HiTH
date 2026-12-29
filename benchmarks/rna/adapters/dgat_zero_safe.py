"""Zero-library-safe wrapper around the frozen DGAT adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse

from . import dgat as base


DGATConfig = base.DGATConfig
DEFAULT_CONFIG = base.DEFAULT_CONFIG
ZERO_LIBRARY_POLICY = "normalize_total_zero_rows_remain_zero_v1"


def _normalize_log1p_zero_safe(matrix: sparse.csr_matrix, target_sum: float) -> sparse.csr_matrix:
    matrix = base._as_csr(matrix)
    libraries = np.asarray(matrix.sum(axis=1)).reshape(-1).astype(np.float64)
    if not np.isfinite(libraries).all() or np.any(libraries < 0):
        raise ValueError("RNA contains invalid libraries")
    scale = np.zeros(libraries.shape, dtype=np.float64)
    positive = libraries > 0
    scale[positive] = float(target_sum) / libraries[positive]
    result = sparse.diags(scale).dot(matrix.astype(np.float64, copy=False)).tocsr()
    result.data = np.log1p(result.data)
    return result.astype(np.float32)


def _call(name: str, *args: Any, **kwargs: Any) -> Any:
    original = base._normalize_log1p
    base._normalize_log1p = _normalize_log1p_zero_safe
    try:
        result = getattr(base, name)(*args, **kwargs)
    finally:
        base._normalize_log1p = original
    if name == "fit_predict":
        result.metadata = dict(getattr(result, "metadata", {}) or {})
        result.metadata.update({
            "runtime_adapter": "adapters.dgat_zero_safe",
            "zero_library_policy": ZERO_LIBRARY_POLICY,
        })
    return result


def prepare_task(task: Any, config: DGATConfig = DEFAULT_CONFIG) -> Any:
    return _call("prepare_task", task, config=config)


def fit_predict(
    task: Any, config: DGATConfig = DEFAULT_CONFIG, device: Any = "cpu",
    checkpoint_path: Any = None,
) -> Any:
    return _call(
        "fit_predict", task, config=config, device=device,
        checkpoint_path=checkpoint_path,
    )

