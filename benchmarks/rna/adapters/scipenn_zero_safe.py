"""Zero-library-safe sciPENN runtime adapter.

Scanpy defines its implicit target depth as the median of positive libraries
and leaves all-zero rows unchanged.  This wrapper supplies that behavior while
reusing the frozen leakage-safe sciPENN model, loss, HVG, and trainer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
from scipy import sparse

from . import scipenn as base


SciPENNConfig = base.SciPENNConfig
DEFAULT_CONFIG = base.DEFAULT_CONFIG
ZERO_LIBRARY_POLICY = "scanpy_positive_median_zero_rows_remain_zero_v1"


def _normalize_log1p_zero_safe(
    matrix: sparse.csr_matrix, target_sum: float
) -> sparse.csr_matrix:
    matrix = base._as_csr(matrix)
    base._validate_raw_counts(matrix, "raw_rna")
    libraries = np.asarray(matrix.sum(axis=1)).reshape(-1).astype(np.float64)
    if not np.isfinite(libraries).all() or np.any(libraries < 0):
        raise ValueError("RNA libraries contain invalid values")
    scale = np.zeros(libraries.shape, dtype=np.float64)
    positive = libraries > 0
    scale[positive] = float(target_sum) / libraries[positive]
    result = sparse.diags(scale).dot(matrix.astype(np.float64, copy=False)).tocsr()
    result.data = np.log1p(result.data)
    result = result.astype(np.float32)
    result.eliminate_zeros()
    return result


@dataclass(frozen=True)
class ZeroSafeSciPENNRNAState:
    n_input_features: int
    selected_feature_indices: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    library_target_sum: float
    n_training_observations: int
    n_hvg_fit_observations: int
    hvg_backend: str
    zero_training_libraries: int
    fit_role: str = "train"
    protocol: str = (
        "T_median_positive_library_log1p_HVG1000_global_zscore__zero_rows_safe"
    )
    zero_library_policy: str = ZERO_LIBRARY_POLICY

    @property
    def output_dim(self) -> int:
        return int(len(self.selected_feature_indices))

    def transform(
        self, raw_rna: Any, indices: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        matrix = base._as_csr(raw_rna)
        if matrix.shape[1] != self.n_input_features:
            raise ValueError("RNA feature width changed")
        if indices is not None:
            matrix = matrix[np.asarray(indices, dtype=np.int64)]
        normalized = _normalize_log1p_zero_safe(matrix, self.library_target_sum)
        dense = normalized[:, self.selected_feature_indices].toarray().astype(
            np.float32, copy=False
        )
        dense -= self.feature_mean
        dense /= self.feature_std
        if not np.isfinite(dense).all():
            raise ValueError("sciPENN transformed RNA contains non-finite values")
        return dense


def fit_rna_transform(
    raw_rna: Any,
    roles: Any,
    batch_labels: Optional[Any] = None,
    config: SciPENNConfig = DEFAULT_CONFIG,
) -> ZeroSafeSciPENNRNAState:
    matrix = base._as_csr(raw_rna)
    train, _, _ = base._role_indices(roles, matrix.shape[0])
    training = matrix[train]
    base._validate_raw_counts(training, "training raw_rna")
    libraries = np.asarray(training.sum(axis=1)).reshape(-1).astype(np.float64)
    if not np.isfinite(libraries).all() or np.any(libraries < 0):
        raise ValueError("training RNA contains invalid libraries")
    positive = libraries[libraries > 0]
    if not len(positive):
        raise ValueError("training RNA has no positive library")
    target_sum = float(np.median(positive))
    normalized_training = _normalize_log1p_zero_safe(training, target_sum)

    training_batches = None
    if batch_labels is not None:
        all_batches = np.asarray(batch_labels)
        if all_batches.ndim != 1 or len(all_batches) != matrix.shape[0]:
            raise ValueError("batch_labels must be aligned to raw_rna")
        training_batches = all_batches[train]
    selected, n_hvg_fit, backend = base._hvg_indices(
        normalized_training, training_batches, config
    )
    selected_training = normalized_training[:, selected]
    mean = np.asarray(selected_training.mean(axis=0)).reshape(-1).astype(np.float64)
    square_mean = np.asarray(selected_training.power(2).mean(axis=0)).reshape(-1)
    variance = np.maximum(square_mean - np.square(mean), 0.0)
    std = np.sqrt(variance)
    std[(~np.isfinite(std)) | (std <= 0)] = 1.0
    if not np.isfinite(mean).all():
        raise ValueError("training RNA feature means are non-finite")
    return ZeroSafeSciPENNRNAState(
        n_input_features=int(matrix.shape[1]),
        selected_feature_indices=selected.astype(np.int64, copy=True),
        feature_mean=mean.astype(np.float32),
        feature_std=std.astype(np.float32),
        library_target_sum=target_sum,
        n_training_observations=int(len(train)),
        n_hvg_fit_observations=int(n_hvg_fit),
        hvg_backend=backend,
        zero_training_libraries=int(np.sum(libraries == 0)),
    )


def fit_predict(
    task: Any,
    config: SciPENNConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    batch_labels: Optional[Any] = None,
) -> Any:
    # The formal worker is a single-task process.  Patching this one internal
    # fit primitive avoids duplicating the frozen trainer while remaining
    # process-local and exception-safe.
    original = base.fit_rna_transform
    base.fit_rna_transform = fit_rna_transform
    try:
        result = base.fit_predict(
            task, config=config, device=device, batch_labels=batch_labels
        )
    finally:
        base.fit_rna_transform = original
    result.metadata = {
        "runtime_adapter": "adapters.scipenn_zero_safe",
        "zero_library_policy": ZERO_LIBRARY_POLICY,
        "zero_training_libraries": result.fit.rna_state.zero_training_libraries,
    }
    return result

