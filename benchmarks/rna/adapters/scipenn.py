"""Leakage-safe sciPENN core for frozen benchmark outer tasks.

The native ``sciPENN_API`` is deliberately not used: its preprocessing may
combine training and query RNA for HVG selection, scale query batches from
query statistics, and create a new random validation split.  This adapter
instead fits library-depth, HVG, and scaling state on the frozen outer T rows,
uses the exact frozen V rows for checkpoint selection, and exposes prediction
from RNA alone after the checkpoint has been restored.

The network body is imported fail-closed from the local sciPENN source tree.
The censored MSE+quantile objective follows ``Network/Losses.py`` (including
its mean over the full batch-by-protein rectangle), with elementwise masks
applied safely before unavailable placeholders can enter arithmetic.

This production module is intentionally Python 3.7 compatible because the
frozen ``scipenn`` environment uses Python 3.7.
"""

from __future__ import annotations
import os
from pathlib import Path


import importlib
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import sparse


SEED = 23
SCIPENN_SOURCE_ROOT = Path(str(Path(os.environ.get("HITH_BASELINES","upstream")) / "sciPENN/src"))
SCIPENN_MODEL_FILE = SCIPENN_SOURCE_ROOT / "sciPENN/Network/Model.py"
SCIPENN_LOSS_FILE = SCIPENN_SOURCE_ROOT / "sciPENN/Network/Losses.py"
DEFAULT_QUANTILES = (0.1, 0.25, 0.75, 0.9)
RNA_PROTOCOL = (
    "T_median_library_normalize__log1p__T_only_scanpy_HVG1000_safe_sparse_moments__"
    "T_only_global_zscore_ddof0"
)


@dataclass(frozen=True)
class SciPENNConfig:
    """Frozen native sciPENN defaults with outer-V checkpointing."""

    n_hvg: int = 1000
    max_hvg_fit_observations: int = 100000
    hvg_min_mean: float = 0.0125
    hvg_max_mean: float = 3.0
    hvg_min_disp: float = 0.5
    hvg_n_bins: int = 20
    quantiles: Tuple[float, ...] = DEFAULT_QUANTILES
    learning_rate: float = 1.0e-3
    batch_size: int = 128
    prediction_batch_size: int = 512
    max_epochs: int = 10000
    patience: int = 12
    decay_patience: int = 6
    decay_factor: float = 0.1
    improvement_ratio: float = 1.005
    seed: int = SEED
    shuffle: bool = True

    def __post_init__(self) -> None:
        if self.n_hvg <= 0 or self.max_hvg_fit_observations <= 0:
            raise ValueError("HVG limits must be positive")
        if self.hvg_n_bins <= 0:
            raise ValueError("hvg_n_bins must be positive")
        if self.hvg_max_mean <= self.hvg_min_mean:
            raise ValueError("hvg_max_mean must exceed hvg_min_mean")
        if not self.quantiles:
            raise ValueError("formal sciPENN freezes four quantile heads")
        if any((not math.isfinite(q)) or q <= 0.0 or q >= 1.0 for q in self.quantiles):
            raise ValueError("all quantiles must lie strictly inside (0, 1)")
        if tuple(sorted(self.quantiles)) != self.quantiles:
            raise ValueError("quantiles must be sorted")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.batch_size < 2:
            raise ValueError("batch_size must be >=2 because sciPENN uses BatchNorm1d")
        if self.prediction_batch_size <= 0 or self.max_epochs <= 0:
            raise ValueError("prediction_batch_size/max_epochs must be positive")
        if self.patience <= 0 or self.decay_patience <= 0:
            raise ValueError("patience values must be positive")
        if not 0.0 < self.decay_factor < 1.0:
            raise ValueError("decay_factor must lie inside (0, 1)")
        if self.improvement_ratio <= 1.0:
            raise ValueError("improvement_ratio must exceed 1")
        if self.seed != SEED:
            raise ValueError("formal adapter seed is frozen to 23")

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["quantiles"] = list(self.quantiles)
        return result


DEFAULT_CONFIG = SciPENNConfig()


@dataclass(frozen=True)
class SciPENNRNAState:
    """All RNA preprocessing state fitted on outer T only."""

    n_input_features: int
    selected_feature_indices: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    library_target_sum: float
    n_training_observations: int
    n_hvg_fit_observations: int
    hvg_backend: str
    fit_role: str = "train"
    protocol: str = RNA_PROTOCOL

    @property
    def output_dim(self) -> int:
        return int(len(self.selected_feature_indices))

    def transform(
        self, raw_rna: Any, indices: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        matrix = _as_csr(raw_rna)
        if matrix.shape[1] != self.n_input_features:
            raise ValueError(
                "RNA feature width changed: expected {}, got {}".format(
                    self.n_input_features, matrix.shape[1]
                )
            )
        if indices is not None:
            matrix = matrix[np.asarray(indices, dtype=np.int64)]
        normalized = _normalize_log1p(matrix, self.library_target_sum)
        dense = normalized[:, self.selected_feature_indices].toarray().astype(
            np.float32, copy=False
        )
        dense -= self.feature_mean
        dense /= self.feature_std
        if not np.isfinite(dense).all():
            raise ValueError("sciPENN transformed RNA contains non-finite values")
        return dense


@dataclass
class SciPENNFit:
    """In-memory result returned to the future sciPENN task worker."""

    model: torch.nn.Module
    rna_state: SciPENNRNAState
    config: SciPENNConfig
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_loss: float
    source_model_file: str
    source_loss_file: str


@dataclass
class SciPENNTaskResult:
    """Validation-selected fit plus outer-E predictions in canonical z units."""

    fit: SciPENNFit
    evaluation_indices: np.ndarray
    prediction_zscore: np.ndarray


def _as_csr(value: Any) -> sparse.csr_matrix:
    if sparse.issparse(value):
        matrix = value.tocsr().astype(np.float32, copy=False)
    else:
        array = np.asarray(value)
        if array.ndim != 2:
            raise ValueError("raw_rna must be a two-dimensional matrix")
        matrix = sparse.csr_matrix(array, dtype=np.float32)
    if len(matrix.shape) != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("raw_rna must have non-zero rows and columns")
    return matrix


def _validate_raw_counts(matrix: sparse.csr_matrix, label: str) -> None:
    if matrix.data.size and not np.isfinite(matrix.data).all():
        raise ValueError("{} contains non-finite RNA counts".format(label))
    if matrix.data.size and np.any(matrix.data < 0):
        raise ValueError("{} contains negative RNA counts".format(label))


def _role_indices(roles: Any, expected_rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(roles).astype(str)
    if values.ndim != 1 or len(values) != expected_rows:
        raise ValueError("roles must be a one-dimensional vector aligned to raw_rna")
    unknown = sorted(set(values.tolist()).difference(("train", "validation", "test")))
    if unknown:
        raise ValueError("unknown outer roles: {}".format(unknown))
    train = np.flatnonzero(values == "train")
    validation = np.flatnonzero(values == "validation")
    test = np.flatnonzero(values == "test")
    if not len(train):
        raise ValueError("outer training role is empty")
    return train, validation, test


def _normalize_log1p(matrix: sparse.csr_matrix, target_sum: float) -> sparse.csr_matrix:
    matrix = _as_csr(matrix)
    _validate_raw_counts(matrix, "raw_rna")
    libraries = np.asarray(matrix.sum(axis=1)).reshape(-1).astype(np.float64)
    if not np.isfinite(libraries).all() or np.any(libraries <= 0):
        count = int(np.sum((~np.isfinite(libraries)) | (libraries <= 0)))
        raise ValueError("{} observations have invalid/zero RNA libraries".format(count))
    scaled = sparse.diags(target_sum / libraries).dot(
        matrix.astype(np.float64, copy=False)
    ).tocsr()
    scaled.data = np.log1p(scaled.data)
    scaled = scaled.astype(np.float32)
    scaled.eliminate_zeros()
    return scaled


def _safe_mean_var(value: Any, axis: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Scanpy-compatible moments without its broken old Numba sparse kernel.

    The frozen sciPENN environment combines Scanpy 1.9.3, NumPy 1.21.6 and
    Numba 0.50.0.  That Numba kernel fails at runtime on a real CSR matrix with
    ``expected dtype object, got numpy.dtype[float64]``.  Computing the same
    moments with SciPy sparse reductions is bounded by the feature axis and
    never materializes the observations-by-features matrix.
    """

    if axis not in (0, 1):
        raise ValueError("mean/variance axis must be 0 or 1")
    if sparse.issparse(value):
        matrix = value.astype(np.float64, copy=False)
        mean = np.asarray(matrix.mean(axis=axis)).reshape(-1)
        square_mean = np.asarray(matrix.multiply(matrix).mean(axis=axis)).reshape(-1)
    else:
        array = np.asarray(value)
        mean = np.mean(array, axis=axis, dtype=np.float64)
        square_mean = np.mean(np.multiply(array, array), axis=axis, dtype=np.float64)
    variance = np.maximum(square_mean - np.square(mean), 0.0)
    n_observations = int(value.shape[axis])
    if n_observations > 1:
        # Scanpy uses the R convention (unbiased sample variance).
        variance *= float(n_observations) / float(n_observations - 1)
    else:
        variance.fill(0.0)
    return np.asarray(mean, dtype=np.float64), np.asarray(variance, dtype=np.float64)


def _hvg_indices(
    normalized_training: sparse.csr_matrix,
    training_batches: Optional[np.ndarray],
    config: SciPENNConfig,
) -> Tuple[np.ndarray, int, str]:
    n_observations, n_features = normalized_training.shape
    if n_features <= config.n_hvg:
        return np.arange(n_features, dtype=np.int64), n_observations, "all_features"

    fit_indices = np.arange(n_observations, dtype=np.int64)
    if n_observations > config.max_hvg_fit_observations:
        rng = np.random.RandomState(config.seed)
        fit_indices = np.sort(
            rng.choice(
                fit_indices,
                size=config.max_hvg_fit_observations,
                replace=False,
            )
        )
    try:
        import anndata as ad
        import scanpy as sc
    except ImportError as error:
        raise RuntimeError(
            "scanpy/anndata are required when the task has more than {} RNA features".format(
                config.n_hvg
            )
        ) from error

    adata = ad.AnnData(normalized_training[fit_indices].copy())
    batch_key = None
    if training_batches is not None:
        observed_batches = np.asarray(training_batches).astype(str)[fit_indices]
        adata.obs["frozen_training_batch"] = observed_batches
        if len(np.unique(observed_batches)) > 1:
            batch_key = "frozen_training_batch"
    # Scanpy imports its private _get_mean_var into the HVG module.  Replace
    # only that primitive for the duration of this call, preserving Scanpy's
    # Seurat binning, batch aggregation, ranking and tie behavior exactly.
    hvg_module = importlib.import_module("scanpy.preprocessing._highly_variable_genes")
    original_get_mean_var = hvg_module._get_mean_var
    hvg_module._get_mean_var = _safe_mean_var
    try:
        sc.pp.highly_variable_genes(
            adata,
            min_mean=config.hvg_min_mean,
            max_mean=config.hvg_max_mean,
            min_disp=config.hvg_min_disp,
            n_bins=config.hvg_n_bins,
            n_top_genes=config.n_hvg,
            subset=False,
            batch_key=batch_key,
        )
    finally:
        hvg_module._get_mean_var = original_get_mean_var
    if "highly_variable" not in adata.var:
        raise RuntimeError("scanpy did not return a highly_variable vector")
    selected = np.flatnonzero(np.asarray(adata.var["highly_variable"], dtype=bool))
    if not len(selected):
        raise RuntimeError("sciPENN T-only HVG selection returned no features")
    # Scanpy may return more features at a tied boundary.  Freeze an exact,
    # deterministic width using its rank when available and index as tie-break.
    if len(selected) > config.n_hvg:
        if "highly_variable_rank" in adata.var:
            ranks = np.asarray(adata.var["highly_variable_rank"], dtype=np.float64)
            selected = np.asarray(
                sorted(selected.tolist(), key=lambda index: (ranks[index], index))[
                    : config.n_hvg
                ],
                dtype=np.int64,
            )
        else:
            selected = selected[: config.n_hvg]
    selected.sort()
    backend = (
        "scanpy_training_only_batch_safe_sparse_moments"
        if batch_key
        else "scanpy_training_only_global_safe_sparse_moments"
    )
    return selected.astype(np.int64), len(fit_indices), backend


def fit_rna_transform(
    raw_rna: Any,
    roles: Any,
    batch_labels: Optional[Any] = None,
    config: SciPENNConfig = DEFAULT_CONFIG,
) -> SciPENNRNAState:
    """Fit sciPENN depth, HVG, and scaling state on frozen T rows only."""

    matrix = _as_csr(raw_rna)
    train, _, _ = _role_indices(roles, matrix.shape[0])
    training = matrix[train]
    _validate_raw_counts(training, "training raw_rna")
    libraries = np.asarray(training.sum(axis=1)).reshape(-1).astype(np.float64)
    if not np.isfinite(libraries).all() or np.any(libraries <= 0):
        raise ValueError("training RNA contains invalid/zero libraries")
    # scanpy normalize_total(target_sum=None) uses a library-size-derived
    # target.  We freeze the analogous scalar from T and reuse it for V/E.
    target_sum = float(np.median(libraries))
    if not math.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("training median library size is invalid")
    normalized_training = _normalize_log1p(training, target_sum)

    training_batches = None
    if batch_labels is not None:
        all_batches = np.asarray(batch_labels)
        if all_batches.ndim != 1 or len(all_batches) != matrix.shape[0]:
            raise ValueError("batch_labels must be aligned to raw_rna")
        training_batches = all_batches[train]
    selected, n_hvg_fit, backend = _hvg_indices(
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
    return SciPENNRNAState(
        n_input_features=int(matrix.shape[1]),
        selected_feature_indices=selected.astype(np.int64, copy=True),
        feature_mean=mean.astype(np.float32),
        feature_std=std.astype(np.float32),
        library_target_sum=target_sum,
        n_training_observations=int(len(train)),
        n_hvg_fit_observations=int(n_hvg_fit),
        hvg_backend=backend,
    )


def fit_rna_transform_from_task(
    task: Any,
    config: SciPENNConfig = DEFAULT_CONFIG,
    batch_labels: Optional[Any] = None,
) -> SciPENNRNAState:
    """Convenience bridge for ``hith.data.LoadedTask``.

    ``section_keys`` are used as native-style batches when the caller does not
    provide another frozen batch identity.  Only their T subset reaches the HVG
    routine; V/E batch distributions never enter fitting.
    """

    labels = batch_labels
    if labels is None and hasattr(task, "section_keys"):
        labels = task.section_keys
    return fit_rna_transform(task.raw_rna, task.roles, labels, config=config)


def _official_model_class() -> Any:
    if not SCIPENN_MODEL_FILE.is_file() or not SCIPENN_LOSS_FILE.is_file():
        raise FileNotFoundError("missing frozen sciPENN Network sources")
    source_root = str(SCIPENN_SOURCE_ROOT)
    sys.path[:] = [entry for entry in sys.path if entry != source_root]
    sys.path.insert(0, source_root)
    module = importlib.import_module("sciPENN.Network.Model")
    observed = Path(module.__file__).resolve()
    expected = SCIPENN_MODEL_FILE.resolve()
    if observed != expected:
        raise RuntimeError(
            "wrong sciPENN model source: expected {}, imported {}".format(
                expected, observed
            )
        )
    return module.sciPENN_Model


def build_model(
    input_dim: int,
    n_proteins: int,
    config: SciPENNConfig = DEFAULT_CONFIG,
) -> torch.nn.Module:
    """Instantiate the local sciPENN body with a dynamic union output."""

    if input_dim <= 0 or n_proteins <= 0:
        raise ValueError("input_dim and n_proteins must be positive")
    model_class = _official_model_class()
    return model_class(
        p_mod1=int(input_dim),
        p_mod2=int(n_proteins),
        loss1=None,
        loss2=None,
        quantiles=list(config.quantiles),
        categories=None,
    )


def _loss_matrix(
    mean_prediction: torch.Tensor,
    quantile_prediction: Optional[torch.Tensor],
    target: torch.Tensor,
    mask: torch.Tensor,
    quantiles: Sequence[float],
) -> torch.Tensor:
    if mean_prediction.ndim != 2:
        raise ValueError("mean_prediction must be [batch, protein]")
    if target.shape != mean_prediction.shape or mask.shape != mean_prediction.shape:
        raise ValueError("prediction, target, and mask shapes must match")
    observed = mask.to(dtype=torch.bool, device=mean_prediction.device)
    target_on_device = target.to(
        device=mean_prediction.device, dtype=mean_prediction.dtype
    )
    if not bool(observed.any().item()):
        raise ValueError("masked sciPENN loss has no measured entries")
    if not bool(torch.isfinite(target_on_device[observed]).all().item()):
        raise ValueError("measured target entries must be finite")
    safe_target = torch.where(observed, target_on_device, mean_prediction.detach())
    combined = (mean_prediction - safe_target).square()

    if quantiles:
        if quantile_prediction is None:
            raise ValueError("quantile_prediction is required for frozen sciPENN loss")
        expected = mean_prediction.shape + (len(quantiles),)
        if tuple(quantile_prediction.shape) != tuple(expected):
            raise ValueError(
                "quantile_prediction shape must be {}, got {}".format(
                    expected, tuple(quantile_prediction.shape)
                )
            )
        q = torch.as_tensor(
            list(quantiles),
            dtype=quantile_prediction.dtype,
            device=quantile_prediction.device,
        )
        bias = quantile_prediction - safe_target[:, :, None]
        is_over = bias.detach() > 0.0
        weights = torch.where(is_over, 1.0 - q, q)
        quantile_loss = (bias.abs() * weights).mean(dim=2)
        combined = combined + quantile_loss
    return torch.where(observed, combined, torch.zeros_like(combined))


def masked_censored_loss(
    mean_prediction: torch.Tensor,
    quantile_prediction: Optional[torch.Tensor],
    target: torch.Tensor,
    mask: torch.Tensor,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> torch.Tensor:
    """Native sciPENN MSE+quantile loss with safe element masks.

    As in the source, unavailable entries are zeroed and the final reduction is
    a mean over the full batch-by-protein rectangle.  Replacing any masked
    target placeholder therefore leaves both value and gradients unchanged.
    """

    return _loss_matrix(
        mean_prediction, quantile_prediction, target, mask, quantiles
    ).mean()


def set_seed(seed: int = SEED) -> None:
    if seed != SEED:
        raise ValueError("formal adapter seed is frozen to 23")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:  # pragma: no cover - older torch without warn_only
        torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _iter_batches(
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    avoid_singleton: bool,
) -> Iterator[np.ndarray]:
    ordered = np.asarray(indices, dtype=np.int64).copy()
    if shuffle:
        np.random.RandomState(seed).shuffle(ordered)
    chunks = [
        ordered[start : start + batch_size]
        for start in range(0, len(ordered), batch_size)
    ]
    if avoid_singleton and chunks and len(chunks[-1]) == 1:
        if len(chunks) == 1:
            raise ValueError("sciPENN training requires at least two observations")
        chunks[-2] = np.concatenate((chunks[-2], chunks[-1]))
        chunks.pop()
    for chunk in chunks:
        yield chunk


def _target_arrays(
    protein_zscore: Any, protein_mask: Any, n_rows: int
) -> Tuple[np.ndarray, np.ndarray]:
    target = np.asarray(protein_zscore, dtype=np.float32)
    mask = np.asarray(protein_mask, dtype=bool)
    if target.ndim != 2 or target.shape != mask.shape or target.shape[0] != n_rows:
        raise ValueError("protein_zscore/mask must align as [observation, protein]")
    if target.shape[1] < 1:
        raise ValueError("protein union is empty")
    return target, mask


def _forward_predictions(
    model: torch.nn.Module, x: torch.Tensor
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    outputs = model(x)
    if not isinstance(outputs, dict) or "modality 2" not in outputs:
        raise RuntimeError("unexpected sciPENN model output contract")
    modality = outputs["modality 2"]
    if isinstance(modality, (tuple, list)):
        if len(modality) != 2:
            raise RuntimeError("unexpected sciPENN quantile output contract")
        return modality[0], modality[1]
    return modality, None


def _rna_tensor(
    state: SciPENNRNAState,
    raw_rna: Any,
    indices: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    return torch.as_tensor(
        state.transform(raw_rna, indices), dtype=torch.float32, device=device
    )


def _validation_loss(
    model: torch.nn.Module,
    state: SciPENNRNAState,
    raw_rna: Any,
    target: np.ndarray,
    mask: np.ndarray,
    indices: np.ndarray,
    config: SciPENNConfig,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    denominator = 0
    measured = 0
    with torch.no_grad():
        for batch in _iter_batches(
            indices, config.prediction_batch_size, False, 0, False
        ):
            batch_mask = mask[batch]
            x = _rna_tensor(state, raw_rna, batch, device)
            mean, quantile = _forward_predictions(model, x)
            y = torch.as_tensor(target[batch], dtype=torch.float32, device=device)
            m = torch.as_tensor(batch_mask, dtype=torch.bool, device=device)
            if batch_mask.any():
                values = _loss_matrix(mean, quantile, y, m, config.quantiles)
                total += float(values.sum().detach().cpu())
                measured += int(batch_mask.sum())
            denominator += int(len(batch) * target.shape[1])
    if measured == 0 or denominator == 0:
        raise ValueError("validation role has no measured protein entries")
    return total / denominator


def train(
    raw_rna: Any,
    roles: Any,
    protein_zscore: Any,
    protein_mask: Any,
    batch_labels: Optional[Any] = None,
    config: SciPENNConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    fixed_epochs: Optional[int] = None,
) -> SciPENNFit:
    """Train on T, select the best exact-V state, and never read E labels."""

    matrix = _as_csr(raw_rna)
    train_indices, validation_indices, _ = _role_indices(roles, matrix.shape[0])
    if len(train_indices) < 2:
        raise ValueError("sciPENN training requires at least two T observations")
    if fixed_epochs is None and not len(validation_indices):
        raise ValueError("sciPENN V checkpoint selection requires validation rows")
    target, mask = _target_arrays(protein_zscore, protein_mask, matrix.shape[0])
    train_mask = mask[train_indices]
    validation_mask = mask[validation_indices]
    if not train_mask.any() or (fixed_epochs is None and not validation_mask.any()):
        raise ValueError("both T and V require measured protein entries")
    if not np.isfinite(target[train_indices][train_mask]).all():
        raise ValueError("measured T targets must be finite")
    if fixed_epochs is None and not np.isfinite(target[validation_indices][validation_mask]).all():
        raise ValueError("measured V targets must be finite")

    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    set_seed(config.seed)
    state = fit_rna_transform(matrix, roles, batch_labels, config=config)
    model = build_model(state.output_dim, target.shape[1], config=config).to(
        resolved_device
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    history = []  # type: List[Dict[str, float]]
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    patience_reference = float("inf")
    epochs=int(fixed_epochs) if fixed_epochs is not None else config.max_epochs
    if epochs < 1: raise ValueError("fixed_epochs must be positive")
    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        train_batches = 0
        for batch in _iter_batches(
            train_indices,
            config.batch_size,
            config.shuffle,
            config.seed + epoch,
            True,
        ):
            batch_mask = mask[batch]
            if not batch_mask.any():
                continue
            x = _rna_tensor(state, matrix, batch, resolved_device)
            y = torch.as_tensor(target[batch], dtype=torch.float32, device=resolved_device)
            m = torch.as_tensor(batch_mask, dtype=torch.bool, device=resolved_device)
            optimizer.zero_grad()
            mean, quantile = _forward_predictions(model, x)
            loss_value = masked_censored_loss(
                mean, quantile, y, m, config.quantiles
            )
            loss_value.backward()
            optimizer.step()
            train_total += float(loss_value.detach().cpu())
            train_batches += 1
        if train_batches == 0:
            raise ValueError("no sciPENN training batch contained a measured target")

        validation_loss = float('nan') if fixed_epochs is not None else _validation_loss(
            model,
            state,
            matrix,
            target,
            mask,
            validation_indices,
            config,
            resolved_device,
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_total / train_batches,
                "validation_loss": validation_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        # Save the exact minimum-V state even when the improvement is smaller
        # than native sciPENN's 0.5% patience threshold.
        if fixed_epochs is not None:
            if epoch == epochs:
                best_loss=float('nan');best_epoch=epoch;best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        elif validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        meaningful_improvement = fixed_epochs is None and (
            not math.isfinite(patience_reference)
            or validation_loss < patience_reference / config.improvement_ratio
        )
        if fixed_epochs is not None:
            pass
        elif meaningful_improvement:
            patience_reference = validation_loss
            stale = 0
        else:
            stale += 1
            if stale % config.decay_patience == 0:
                for group in optimizer.param_groups:
                    group["lr"] = float(group["lr"]) * config.decay_factor
        if fixed_epochs is None and stale >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("sciPENN failed to produce a validation-selected state")
    model.load_state_dict(best_state)
    model.to(resolved_device)
    return SciPENNFit(
        model=model,
        rna_state=state,
        config=config,
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        source_model_file=str(SCIPENN_MODEL_FILE.resolve()),
        source_loss_file=str(SCIPENN_LOSS_FILE.resolve()),
    )


def train_task(
    task: Any,
    config: SciPENNConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    batch_labels: Optional[Any] = None,
    fixed_epochs: Optional[int] = None,
) -> SciPENNFit:
    labels = batch_labels
    if labels is None and hasattr(task, "section_keys"):
        labels = task.section_keys
    return train(
        task.raw_rna,
        task.roles,
        task.protein_zscore,
        task.protein_mask,
        batch_labels=labels,
        config=config,
        device=device,
        fixed_epochs=fixed_epochs,
    )


def predict(
    model: torch.nn.Module,
    rna_state: SciPENNRNAState,
    raw_rna: Any,
    indices: Optional[Sequence[int]] = None,
    batch_size: int = 512,
    device: Any = "cpu",
) -> np.ndarray:
    """Return sciPENN mean predictions from RNA only."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    matrix = _as_csr(raw_rna)
    selected = (
        np.arange(matrix.shape[0], dtype=np.int64)
        if indices is None
        else np.asarray(indices, dtype=np.int64)
    )
    resolved_device = torch.device(device)
    model = model.to(resolved_device)
    model.eval()
    chunks = []  # type: List[np.ndarray]
    with torch.no_grad():
        for batch in _iter_batches(selected, batch_size, False, 0, False):
            mean, _ = _forward_predictions(
                model, _rna_tensor(rna_state, matrix, batch, resolved_device)
            )
            chunks.append(mean.detach().cpu().numpy().astype(np.float32, copy=False))
    if not chunks:
        # The output layer is stable in the frozen local model.
        n_proteins = int(model.mod2_out.MSE_layer.out_features)
        return np.empty((0, n_proteins), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def fit_predict_task(
    task: Any,
    config: SciPENNConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    batch_labels: Optional[Any] = None,
) -> SciPENNTaskResult:
    """Canonical worker-facing interface: T fit, V select, E predict."""

    fit = train_task(
        task, config=config, device=device, batch_labels=batch_labels
    )
    evaluation_indices = np.flatnonzero(np.asarray(task.roles).astype(str) == "test")
    prediction = predict(
        fit.model,
        fit.rna_state,
        task.raw_rna,
        indices=evaluation_indices,
        batch_size=config.prediction_batch_size,
        device=device,
    )
    return SciPENNTaskResult(
        fit=fit,
        evaluation_indices=evaluation_indices,
        prediction_zscore=prediction,
    )


def fit_predict(
    task: Any,
    config: SciPENNConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    batch_labels: Optional[Any] = None,
) -> SciPENNTaskResult:
    """Alias used by method-agnostic workers."""

    return fit_predict_task(
        task, config=config, device=device, batch_labels=batch_labels
    )
