"""Leakage-safe DPAS-Graph adapter for the frozen external-baseline tasks.

This module owns only the experiment-side contract:

* normalize, select HVGs, scale, and (when needed) fit PCA on T only;
* build the official spatial-k6/RNA-k10 dual relation independently inside
  each physical section, while retaining target-free T/V/E context;
* expose T-only masked SmoothL1 + RNA reconstruction loss and V-only model
  selection; and
* instantiate the unmodified upstream encoder/decoders lazily.

No protein value is used to build RNA features or edges.  Evaluation protein
targets are intentionally absent from :class:`PreparedDPASGraphTask`.
"""

from __future__ import annotations
import os
from pathlib import Path


import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


SEED = 23
ROLE_TRAIN = "train"
ROLE_VALIDATION = "validation"
ROLE_EVALUATION = "test"
ROLE_ORDER = (ROLE_TRAIN, ROLE_VALIDATION, ROLE_EVALUATION)
DPAS_ROOT = Path(str(Path(os.environ.get("HITH_BASELINES","upstream")) / "DPAS-Graph"))
DPAS_SOURCE = DPAS_ROOT / "src"


@dataclass(frozen=True)
class DPASGraphConfig:
    """Frozen method defaults with explicit resource-adjustable epoch settings."""

    n_top_genes: int = 4000
    target_sum: float = 1e4
    pca_variance: float = 0.85
    pca_threshold: int = 1500
    hidden_dim: int = 1024
    encoder_dropout: float = 0.3
    decoder_dropout: float = 0.1
    protein_weight: float = 8.0
    rna_weight: float = 1.0
    encoder_learning_rate: float = 5e-4
    rna_decoder_learning_rate: float = 1e-4
    protein_decoder_learning_rate: float = 1e-4
    encoder_weight_decay: float = 2e-5
    decoder_weight_decay: float = 1e-5
    max_epochs: int = 100
    lr_step_size: int = 10
    lr_gamma: float = 0.8
    gradient_clip: float = 1.0
    seed: int = SEED

    def __post_init__(self) -> None:
        if self.n_top_genes < 1 or self.target_sum <= 0:
            raise ValueError("invalid RNA preprocessing configuration")
        if not 0 < self.pca_variance < 1 or self.pca_threshold < 1:
            raise ValueError("invalid PCA configuration")
        if self.hidden_dim < 1 or self.max_epochs < 1:
            raise ValueError("hidden_dim and max_epochs must be positive")
        rates = (
            self.encoder_learning_rate,
            self.rna_decoder_learning_rate,
            self.protein_decoder_learning_rate,
        )
        if any(rate <= 0 or not math.isfinite(rate) for rate in rates):
            raise ValueError("learning rates must be finite and positive")
        if self.encoder_weight_decay < 0 or self.decoder_weight_decay < 0:
            raise ValueError("weight decay cannot be negative")
        if self.protein_weight <= 0 or self.rna_weight < 0:
            raise ValueError("invalid loss weights")
        if self.lr_step_size < 1 or not 0 < self.lr_gamma <= 1:
            raise ValueError("invalid learning-rate schedule")
        if self.gradient_clip <= 0 or self.seed != SEED:
            raise ValueError("gradient_clip must be positive and seed is frozen to 23")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = DPASGraphConfig()


def _as_strings(values: Iterable[Any], label: str) -> np.ndarray:
    result = np.asarray([str(value) for value in values], dtype=str)
    if result.ndim != 1 or result.size == 0:
        raise ValueError("%s must be a non-empty one-dimensional array" % label)
    return result


def _validate_counts(counts: Any) -> Any:
    if sparse.issparse(counts):
        result = sparse.csr_matrix(counts, dtype=np.float32, copy=True)
        if result.ndim != 2 or not result.shape[0] or not result.shape[1]:
            raise ValueError("raw_rna must be a non-empty two-dimensional matrix")
        if not np.isfinite(result.data).all() or np.any(result.data < 0):
            raise ValueError("raw_rna contains negative or non-finite values")
        return result
    result = np.asarray(counts, dtype=np.float32)
    if result.ndim != 2 or not result.shape[0] or not result.shape[1]:
        raise ValueError("raw_rna must be a non-empty two-dimensional matrix")
    if not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError("raw_rna contains negative or non-finite values")
    return result


def _validate_library_size(library_size: Any, n_rows: int) -> np.ndarray:
    result = np.asarray(library_size, dtype=np.float64).reshape(-1)
    if result.shape != (n_rows,):
        raise ValueError("library_size does not align with raw_rna")
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("library_size must be finite and strictly positive")
    return result


def _log_normalize(
    counts: Any,
    library_size: np.ndarray,
    target_sum: float,
) -> Any:
    """Library-normalize and log1p without densifying a sparse matrix."""

    if target_sum <= 0 or not np.isfinite(target_sum):
        raise ValueError("target_sum must be finite and positive")
    scale = np.asarray(target_sum / library_size, dtype=np.float64)
    if sparse.issparse(counts):
        result = sparse.csr_matrix(counts, dtype=np.float64, copy=True)
        row_counts = np.diff(result.indptr)
        result.data *= np.repeat(scale, row_counts)
        np.log1p(result.data, out=result.data)
        return result
    result = np.asarray(counts, dtype=np.float64) * scale[:, None]
    np.log1p(result, out=result)
    return result


def _column_mean_variance(matrix: Any) -> Tuple[np.ndarray, np.ndarray]:
    if sparse.issparse(matrix):
        mean = np.asarray(matrix.mean(axis=0)).reshape(-1)
        second = np.asarray(matrix.multiply(matrix).mean(axis=0)).reshape(-1)
        variance = np.maximum(second - mean * mean, 0.0)
    else:
        values = np.asarray(matrix, dtype=np.float64)
        mean = values.mean(axis=0, dtype=np.float64)
        variance = values.var(axis=0, dtype=np.float64)
    return mean.astype(np.float64, copy=False), variance.astype(np.float64, copy=False)


def _hvg_order(log_train: Any, gene_ids: np.ndarray) -> np.ndarray:
    """Reproduce DPAS Stage-2 Seurat dispersion z-score on T log counts."""

    mean, variance = _column_mean_variance(log_train)
    if log_train.shape[0] > 1:
        variance *= float(log_train.shape[0]) / float(log_train.shape[0] - 1)
    epsilon = 1e-12
    dispersion = np.divide(
        variance,
        mean + epsilon,
        out=np.zeros_like(variance, dtype=np.float64),
        where=mean > 0,
    )
    log_dispersion = np.log(dispersion + epsilon)
    log_mean = np.log1p(mean)
    edges = np.quantile(log_mean, np.linspace(0.0, 1.0, 21))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    bins = np.digitize(log_mean, edges[1:-1], right=False)
    score = np.zeros(log_dispersion.shape, dtype=np.float64)
    for bin_index in range(20):
        members = np.flatnonzero(bins == bin_index)
        if not members.size:
            continue
        values = log_dispersion[members]
        spread = float(values.std(ddof=0))
        if spread < 1e-8:
            spread = 1.0
        score[members] = (values - float(values.mean())) / spread
    # Stable sort preserves the frozen RNA axis for exact score ties, matching
    # the upstream DPAS Stage-2 script.
    return np.argsort(-score, kind="mergesort").astype(np.int64)


def _seurat_v3_indices(
    train_counts: Any,
    gene_ids: np.ndarray,
    n_select: int,
) -> Tuple[np.ndarray, str]:
    """Official NicheTrans Seurat-v3 HVGs, with deterministic LOESS retries."""

    try:
        import anndata as ad
        import scanpy as sc
        import skmisc.loess  # noqa: F401 - required by Scanpy's seurat_v3 flavor
    except ImportError:
        return np.empty(0, dtype=np.int64), "dependency_unavailable"

    # skmisc.loess may terminate the interpreter on singular inputs, so each
    # numerically identical Scanpy attempt runs in an isolated child process.
    # A native crash is therefore an auditable failed attempt, never a silent
    # change of the HVG statistic.
    worker=Path(__file__).with_name('seurat_v3_isolated_worker.py')
    attempts = ((None, "seurat_v3_train_only"), (0.5, "seurat_v3_train_only_loess_span_0.5"), (1.0, "seurat_v3_train_only_loess_span_1"))
    matrix=train_counts.tocsr()
    with tempfile.TemporaryDirectory(prefix='seurat_v3_isolated_',dir='/tmp') as directory:
        source=Path(directory)/'input.npz';output=Path(directory)/'output.npz'
        np.savez_compressed(source,data=matrix.data,indices=matrix.indices,indptr=matrix.indptr,shape=np.asarray(matrix.shape,dtype=np.int64),gene_ids=np.asarray(gene_ids).astype(str))
        for span, method in attempts:
            output.unlink(missing_ok=True);env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','MPLCONFIGDIR':str(output.parent / 'mpl')}
            result=subprocess.run([sys.executable,str(worker),'--input',str(source),'--output',str(output),'--n-select',str(int(n_select)),'--span','DEFAULT' if span is None else str(span)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=600)
            if result.returncode==0 and output.is_file():
                selected=np.load(output,allow_pickle=False)['selected']
                if selected.size==n_select:return selected.astype(np.int64),method+'__PROCESS_ISOLATED'
    return np.empty(0, dtype=np.int64), "seurat_v3_failed"


def _selected_dense(matrix: Any, indices: np.ndarray) -> np.ndarray:
    selected = matrix[:, indices]
    if sparse.issparse(selected):
        selected = selected.toarray()
    result = np.asarray(selected, dtype=np.float64)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("normalized selected RNA is invalid")
    return result


@dataclass
class RNAFeatureTransform:
    """T-fitted RNA transform shared by model features and graph features."""

    gene_indices: np.ndarray
    gene_ids: Tuple[str, ...]
    target_sum: float
    scale_enabled: bool
    mean_: np.ndarray
    scale_: np.ndarray
    pca_: Optional[PCA]
    fitted_spot_ids: Tuple[str, ...]
    hvg_method: str = "dpas_train_only_seurat_dispersion_zscore_v1"
    pca_variance: float = 0.85
    pca_threshold: int = 1500

    def _normalized_selected(self, counts: Any, library_size: Any) -> np.ndarray:
        counts = _validate_counts(counts)
        library = _validate_library_size(library_size, counts.shape[0])
        if counts.shape[1] <= int(self.gene_indices.max(initial=-1)):
            raise ValueError("RNA width is incompatible with fitted gene indices")
        normalized = _log_normalize(counts[:, self.gene_indices], library, self.target_sum)
        return _selected_dense(normalized, np.arange(self.gene_indices.size, dtype=np.int64))

    def transform_model(self, counts: Any, library_size: Any) -> np.ndarray:
        values = self._normalized_selected(counts, library_size)
        if self.scale_enabled:
            values = np.clip((values - self.mean_[None, :]) / self.scale_[None, :], -10.0, 10.0)
        return values.astype(np.float32, copy=False)

    def transform_graph(self, counts: Any, library_size: Any) -> np.ndarray:
        values = self.transform_model(counts, library_size)
        if self.pca_ is not None:
            values = self.pca_.transform(values)
        return np.asarray(values, dtype=np.float32)

    def parameter_digest(self) -> str:
        """Stable digest of fit parameters; transformed V/E values are excluded."""

        digest = hashlib.sha256()
        metadata = {
            "gene_indices": self.gene_indices.tolist(),
            "gene_ids": list(self.gene_ids),
            "target_sum": self.target_sum,
            "scale_enabled": self.scale_enabled,
            "hvg_method": self.hvg_method,
            "pca_variance": self.pca_variance,
            "pca_threshold": self.pca_threshold,
            "fitted_spot_ids": list(self.fitted_spot_ids),
        }
        digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for value in (self.mean_, self.scale_):
            array = np.ascontiguousarray(value)
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(array.tobytes())
        if self.pca_ is not None:
            for value in (self.pca_.mean_, self.pca_.components_, self.pca_.explained_variance_):
                array = np.ascontiguousarray(value)
                digest.update(str(array.dtype).encode("ascii"))
                digest.update(array.tobytes())
        return digest.hexdigest()

    def manifest(self) -> Dict[str, Any]:
        return {
            "fit_role": ROLE_TRAIN,
            "validation_used_for_fit": False,
            "evaluation_used_for_fit": False,
            "hvg_method": self.hvg_method,
            "n_hvg": int(self.gene_indices.size),
            "target_sum": float(self.target_sum),
            "scale_enabled": bool(self.scale_enabled),
            "scale_clip": [-10.0, 10.0] if self.scale_enabled else None,
            "pca_enabled": self.pca_ is not None,
            "pca_components": None if self.pca_ is None else int(self.pca_.n_components_),
            "pca_variance": float(self.pca_variance),
            "fit_spot_count": len(self.fitted_spot_ids),
            "fit_parameter_sha256": self.parameter_digest(),
        }


def fit_rna_transform(
    raw_rna: Any,
    library_size: Any,
    rna_ids: Iterable[Any],
    train_mask: Any,
    spot_ids: Iterable[Any],
    *,
    n_top_genes: int = 4000,
    target_sum: float = 1e4,
    scale: bool = True,
    fit_pca: bool = True,
    pca_variance: float = 0.85,
    pca_threshold: int = 1500,
    hvg_method: str = "dpas_seurat_dispersion",
    seed: int = SEED,
) -> RNAFeatureTransform:
    """Fit every learned RNA preprocessing parameter from T observations only."""

    counts = _validate_counts(raw_rna)
    library = _validate_library_size(library_size, counts.shape[0])
    genes = _as_strings(rna_ids, "rna_ids")
    spots = _as_strings(spot_ids, "spot_ids")
    train = np.asarray(train_mask, dtype=bool).reshape(-1)
    if genes.size != counts.shape[1]:
        raise ValueError("rna_ids do not align with raw_rna")
    if np.unique(genes).size != genes.size:
        raise ValueError("rna_ids contain duplicates")
    if spots.size != counts.shape[0] or train.shape != (counts.shape[0],):
        raise ValueError("spot_ids/train_mask do not align with raw_rna")
    if not train.any():
        raise ValueError("at least one T observation is required")
    if int(n_top_genes) < 1:
        raise ValueError("n_top_genes must be positive")
    if hvg_method not in ("dpas_seurat_dispersion", "seurat_v3"):
        raise ValueError("unknown hvg_method: %s" % hvg_method)
    if seed != SEED:
        raise ValueError("the frozen execution seed is 23")

    # Crucially, both ranking and all fit statistics see only T rows.
    log_train_all = _log_normalize(counts[train], library[train], target_sum)
    n_select = min(int(n_top_genes), genes.size)
    fitted_hvg_method = "dpas_train_only_seurat_dispersion_zscore_v1"
    if hvg_method == "seurat_v3":
        selected, fitted_hvg_method = _seurat_v3_indices(
            counts[train], genes, n_select
        )
        if selected.size != n_select:
            raise RuntimeError('BLOCKED_MODEL_CONTRACT_SEURAT_V3_HVG_FAILED_WITHOUT_ALGORITHM_SUBSTITUTION')
    else:
        selected = _hvg_order(log_train_all, genes)[:n_select]
    # Keep model columns in the frozen source-axis order after selection.
    selected = np.sort(selected).astype(np.int64)
    train_selected = _selected_dense(log_train_all, selected)

    if scale:
        mean = train_selected.mean(axis=0, dtype=np.float64)
        raw_scale = train_selected.std(axis=0, dtype=np.float64, ddof=0)
        scale_values = np.where(raw_scale > 0, raw_scale, 1.0)
        pca_input = np.clip(
            (train_selected - mean[None, :]) / scale_values[None, :],
            -10.0,
            10.0,
        )
    else:
        mean = np.zeros(selected.size, dtype=np.float64)
        scale_values = np.ones(selected.size, dtype=np.float64)
        pca_input = train_selected

    pca = None
    if fit_pca and selected.size > int(pca_threshold) and min(pca_input.shape) >= 2:
        pca = PCA(n_components=float(pca_variance), svd_solver="full", random_state=int(seed))
        pca.fit(pca_input)

    return RNAFeatureTransform(
        gene_indices=selected,
        gene_ids=tuple(genes[selected].tolist()),
        target_sum=float(target_sum),
        scale_enabled=bool(scale),
        mean_=np.asarray(mean, dtype=np.float64),
        scale_=np.asarray(scale_values, dtype=np.float64),
        pca_=pca,
        fitted_spot_ids=tuple(spots[train].tolist()),
        hvg_method=fitted_hvg_method,
        pca_variance=float(pca_variance),
        pca_threshold=int(pca_threshold),
    )


def _knn_nonself(
    features: Any,
    k: int,
    tie_ids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("KNN features must be a non-empty two-dimensional matrix")
    if not np.isfinite(values).all():
        raise ValueError("KNN features contain NaN or Inf")
    if int(k) < 1:
        raise ValueError("k must be positive")
    n_nodes = values.shape[0]
    if len(tie_ids) != n_nodes:
        raise ValueError("tie_ids do not align with KNN features")
    actual_k = min(int(k), max(n_nodes - 1, 0))
    if actual_k == 0:
        return np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.float32)

    # Asking for a few extra candidates makes removal of self robust to exact
    # duplicate coordinates/features.  Final ordering is distance + spot ID.
    query_count = min(n_nodes, actual_k + 2)
    neighbors = NearestNeighbors(n_neighbors=query_count, algorithm="auto", n_jobs=1)
    neighbors.fit(values)
    distances, candidates = neighbors.kneighbors(values)
    sources: List[int] = []
    destinations: List[int] = []
    selected_distances: List[float] = []
    for center in range(n_nodes):
        available = [
            (float(distance), str(tie_ids[int(candidate)]), int(candidate))
            for distance, candidate in zip(distances[center], candidates[center])
            if int(candidate) != center
        ]
        available.sort(key=lambda item: (item[0], item[1], item[2]))
        if len(available) < actual_k:
            # This can only occur with an unusual backend self-return pattern;
            # query the whole section rather than silently changing k.
            full_distances, full_candidates = neighbors.kneighbors(
                values[center : center + 1], n_neighbors=n_nodes
            )
            available = [
                (float(distance), str(tie_ids[int(candidate)]), int(candidate))
                for distance, candidate in zip(full_distances[0], full_candidates[0])
                if int(candidate) != center
            ]
            available.sort(key=lambda item: (item[0], item[1], item[2]))
        for distance, _tie_id, candidate in available[:actual_k]:
            sources.append(center)
            destinations.append(candidate)
            selected_distances.append(distance)

    distance_array = np.asarray(selected_distances, dtype=np.float64)
    positive = distance_array[distance_array > 0]
    sigma = float(np.median(positive)) + 1e-6 if positive.size else 1.0
    weight = np.exp(-(distance_array * distance_array) / (2.0 * sigma * sigma))
    return (
        np.vstack(
            [np.asarray(sources, dtype=np.int64), np.asarray(destinations, dtype=np.int64)]
        ),
        weight.astype(np.float32),
    )


def build_dual_relation(
    coordinates: Any,
    graph_rna: Any,
    spot_ids: Iterable[Any],
    *,
    spatial_k: int = 6,
    rna_k: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build upstream-equivalent [spatial, RNA] edge attributes for one section."""

    coords = np.asarray(coordinates, dtype=np.float64)
    rna = np.asarray(graph_rna, dtype=np.float64)
    ids = _as_strings(spot_ids, "spot_ids")
    if coords.shape != (ids.size, 2) or rna.ndim != 2 or rna.shape[0] != ids.size:
        raise ValueError("coordinates, graph_rna, and spot_ids are not aligned")
    if not np.isfinite(coords).all() or not np.isfinite(rna).all():
        raise ValueError("graph inputs contain NaN or Inf")

    spatial_edges, spatial_weight = _knn_nonself(coords, int(spatial_k), ids)
    rna_edges, rna_weight = _knn_nonself(rna, int(rna_k), ids)
    n_nodes = ids.size
    self_nodes = np.arange(n_nodes, dtype=np.int64)

    source = np.concatenate([spatial_edges[0], rna_edges[0], self_nodes])
    destination = np.concatenate([spatial_edges[1], rna_edges[1], self_nodes])
    attributes = np.concatenate(
        [
            np.column_stack([spatial_weight, np.zeros_like(spatial_weight)]),
            np.column_stack([np.zeros_like(rna_weight), rna_weight]),
            np.ones((n_nodes, 2), dtype=np.float32),
        ],
        axis=0,
    )

    # Coalesce duplicate directed pairs by addition, exactly as torch-geometric
    # coalesce(..., reduce="add") in the upstream graph builder.
    key = source.astype(np.int64) * np.int64(n_nodes) + destination.astype(np.int64)
    order = np.argsort(key, kind="mergesort")
    sorted_key = key[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_key)) + 1]
    unique_key = sorted_key[starts]
    coalesced = np.add.reduceat(attributes[order], starts, axis=0).astype(np.float32)
    edge_index = np.vstack([unique_key // n_nodes, unique_key % n_nodes]).astype(np.int64)
    maxima = coalesced.max(axis=0, keepdims=True)
    coalesced /= np.maximum(maxima, np.float32(1e-8))
    if edge_index.shape[0] != 2 or coalesced.shape != (edge_index.shape[1], 2):
        raise AssertionError("invalid dual relation shape")
    return edge_index, coalesced


@dataclass
class RoleTargets:
    role: str
    global_indices: np.ndarray
    z: np.ndarray
    mask: np.ndarray

    def select(self, global_indices: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Select rows by frozen global index without accepting another role."""

        requested = np.asarray(global_indices, dtype=np.int64).reshape(-1)
        positions = np.searchsorted(self.global_indices, requested)
        valid = positions < self.global_indices.size
        if valid.any():
            valid[valid] &= self.global_indices[positions[valid]] == requested[valid]
        if not valid.all():
            raise ValueError("requested rows are not members of %s targets" % self.role)
        return self.z[positions], self.mask[positions]


def _role_targets(task: Any, role: str, roles: np.ndarray, n_proteins: int) -> RoleTargets:
    if role not in (ROLE_TRAIN, ROLE_VALIDATION):
        raise ValueError("adapter target access is restricted to T and V")
    global_indices = np.flatnonzero(roles == role).astype(np.int64)
    reader = getattr(task, "read_protein_role", None)
    if callable(reader):
        supplied = reader(role)
        if isinstance(supplied, Mapping):
            values, mask = supplied["z"], supplied["mask"]
        else:
            values, mask = supplied
    else:
        # LoadedTask has already canonicalized these arrays with a T-only
        # scaler.  Slice the permitted rows immediately and retain no full
        # protein matrix in the prepared adapter object.
        values = task.protein_zscore[global_indices]
        mask = task.protein_mask[global_indices]
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    expected = (global_indices.size, n_proteins)
    if values.shape != expected or mask.shape != expected:
        raise ValueError("%s targets do not have expected shape %r" % (role, expected))
    if np.any(mask & ~np.isfinite(values)):
        raise ValueError("%s measured targets contain NaN or Inf" % role)
    # Placeholder content is deliberately canonicalized; losses still index
    # with mask before arithmetic, so its value has no numerical effect.
    safe_values = np.zeros(expected, dtype=np.float32)
    safe_values[mask] = values[mask]
    return RoleTargets(role, global_indices, safe_values, mask.copy())


@dataclass
class DPASSection:
    section_key: str
    global_indices: np.ndarray
    spot_ids: np.ndarray
    roles: np.ndarray
    x: np.ndarray
    graph_rna: np.ndarray
    coordinates: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    train_local_indices: np.ndarray
    validation_local_indices: np.ndarray
    evaluation_local_indices: np.ndarray


@dataclass
class PreparedDPASGraphTask:
    unit_id: str
    execution_key: str
    rna_transform: RNAFeatureTransform
    protein_ids: np.ndarray
    sections: Tuple[DPASSection, ...]
    train_targets: RoleTargets
    validation_targets: RoleTargets
    evaluation_indices: np.ndarray
    provenance: Dict[str, Any]

    @property
    def rna_dim(self) -> int:
        return int(self.rna_transform.gene_indices.size)

    @property
    def protein_dim(self) -> int:
        return int(self.protein_ids.size)


@dataclass
class DPASGraphFit:
    model: Any
    prepared: PreparedDPASGraphTask
    config: DPASGraphConfig
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_rmse: float


@dataclass
class DPASGraphTaskResult:
    fit: DPASGraphFit
    evaluation_indices: np.ndarray
    prediction_zscore: np.ndarray


def _task_covariates(task: Any) -> Dict[str, Any]:
    counts = _validate_counts(task.raw_rna)
    n_rows, n_genes = counts.shape
    library = _validate_library_size(task.library_size, n_rows)
    rna_ids = _as_strings(task.rna_ids, "rna_ids")
    roles = _as_strings(task.roles, "roles")
    spot_ids = _as_strings(task.spot_ids, "spot_ids")
    section_keys = _as_strings(task.section_keys, "section_keys")
    protein_ids = _as_strings(task.protein_ids, "protein_ids")
    coordinates = np.asarray(task.coordinates, dtype=np.float64)
    if rna_ids.size != n_genes:
        raise ValueError("rna_ids do not align with raw_rna")
    if any(axis.size != n_rows for axis in (roles, spot_ids, section_keys)):
        raise ValueError("observation axes do not align with raw_rna")
    if coordinates.shape != (n_rows, 2) or not np.isfinite(coordinates).all():
        raise ValueError("coordinates must be a finite [N,2] array")
    unexpected = sorted(set(roles.tolist()) - set(ROLE_ORDER))
    if unexpected:
        raise ValueError("unexpected roles: %s" % unexpected)
    for role in (ROLE_TRAIN, ROLE_EVALUATION):
        if not np.any(roles == role):
            raise ValueError("task contains no %s observations" % role)
    return {
        "counts": counts,
        "library": library,
        "rna_ids": rna_ids,
        "roles": roles,
        "spot_ids": spot_ids,
        "section_keys": section_keys,
        "protein_ids": protein_ids,
        "coordinates": coordinates,
    }


def prepare_task(
    task: Any,
    *,
    n_top_genes: int = 4000,
    target_sum: float = 1e4,
    pca_variance: float = 0.85,
    pca_threshold: int = 1500,
    seed: int = SEED,
) -> PreparedDPASGraphTask:
    """Prepare one LoadedTask-style object without reading E protein values."""

    data = _task_covariates(task)
    roles = data["roles"]
    train = roles == ROLE_TRAIN
    transform = fit_rna_transform(
        data["counts"],
        data["library"],
        data["rna_ids"],
        train,
        data["spot_ids"],
        n_top_genes=n_top_genes,
        target_sum=target_sum,
        scale=True,
        fit_pca=True,
        pca_variance=pca_variance,
        pca_threshold=pca_threshold,
        seed=seed,
    )
    x = transform.transform_model(data["counts"], data["library"])
    graph_rna = x if transform.pca_ is None else np.asarray(transform.pca_.transform(x), dtype=np.float32)

    sections: List[DPASSection] = []
    # np.unique gives a stable, serialization-friendly section ordering.
    for section_key in np.unique(data["section_keys"]):
        global_indices = np.flatnonzero(data["section_keys"] == section_key).astype(np.int64)
        local_roles = roles[global_indices]
        local_spots = data["spot_ids"][global_indices]
        tie_ids = np.asarray(
            ["%s::%s" % (section_key, spot) for spot in local_spots], dtype=str
        )
        edge_index, edge_attr = build_dual_relation(
            data["coordinates"][global_indices],
            graph_rna[global_indices],
            tie_ids,
            spatial_k=6,
            rna_k=10,
        )
        sections.append(
            DPASSection(
                section_key=str(section_key),
                global_indices=global_indices,
                spot_ids=local_spots.copy(),
                roles=local_roles.copy(),
                x=x[global_indices].copy(),
                graph_rna=graph_rna[global_indices].copy(),
                coordinates=data["coordinates"][global_indices].astype(np.float32, copy=True),
                edge_index=edge_index,
                edge_attr=edge_attr,
                train_local_indices=np.flatnonzero(local_roles == ROLE_TRAIN).astype(np.int64),
                validation_local_indices=np.flatnonzero(local_roles == ROLE_VALIDATION).astype(np.int64),
                evaluation_local_indices=np.flatnonzero(local_roles == ROLE_EVALUATION).astype(np.int64),
            )
        )

    train_targets = _role_targets(task, ROLE_TRAIN, roles, data["protein_ids"].size)
    validation_targets = _role_targets(
        task, ROLE_VALIDATION, roles, data["protein_ids"].size
    )
    evaluation_indices = np.flatnonzero(roles == ROLE_EVALUATION).astype(np.int64)
    provenance = {
        "schema": "dpas_graph_spatial_only_adapter_v1",
        "seed": int(seed),
        "method": "DPAS-Graph",
        "graph_policy": "section_local_target_free_transductive",
        "role_context": "T_V_E_covariates_allowed_within_section",
        "cross_section_edges": False,
        "protein_used_for_graph": False,
        "spatial_k": 6,
        "rna_k": 10,
        "edge_channels": ["spatial_rbf", "rna_rbf"],
        "rna_transform": transform.manifest(),
        "target_coordinate": "outer_T_measured_finite_zscore_ddof0",
        "target_access_roles": [ROLE_TRAIN, ROLE_VALIDATION],
        "evaluation_target_access": False,
        "training_centers": ROLE_TRAIN,
        "selection_centers": ROLE_VALIDATION,
        "prediction_centers": ROLE_EVALUATION,
        "protein_loss": "masked_smooth_l1",
        "rna_auxiliary": "T_centers_only_rmse",
    }
    return PreparedDPASGraphTask(
        unit_id=str(getattr(task, "unit_id", "synthetic")),
        execution_key=str(getattr(task, "execution_key", getattr(task, "unit_id", "synthetic"))),
        rna_transform=transform,
        protein_ids=data["protein_ids"].copy(),
        sections=tuple(sections),
        train_targets=train_targets,
        validation_targets=validation_targets,
        evaluation_indices=evaluation_indices,
        provenance=provenance,
    )


def masked_smooth_l1(
    prediction: Any,
    target: Any,
    mask: Any,
    *,
    beta: float = 1.0,
) -> Any:
    """SmoothL1 over observed entries only; placeholders never enter arithmetic."""

    import torch
    import torch.nn.functional as functional

    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction, target, and mask shapes differ")
    use = mask.to(device=prediction.device, dtype=torch.bool)
    if not bool(use.any().item()):
        raise ValueError("masked_smooth_l1 received no observed entries")
    observed_target = target.to(device=prediction.device, dtype=prediction.dtype)[use]
    if not bool(torch.isfinite(observed_target).all().item()):
        raise ValueError("observed target contains NaN or Inf")
    return functional.smooth_l1_loss(
        prediction[use], observed_target, reduction="mean", beta=float(beta)
    )


def training_objective(
    protein_prediction: Any,
    rna_reconstruction: Any,
    rna_target: Any,
    train_center_indices: Any,
    train_target: Any,
    train_target_mask: Any,
    *,
    protein_weight: float = 8.0,
    rna_weight: float = 1.0,
) -> Tuple[Any, Dict[str, Any]]:
    """DPAS objective restricted to explicitly supplied T center indices."""

    import torch
    import torch.nn.functional as functional

    centers = torch.as_tensor(train_center_indices, dtype=torch.long, device=protein_prediction.device)
    if centers.ndim != 1 or centers.numel() == 0:
        raise ValueError("at least one T center is required")
    predicted_protein = protein_prediction.index_select(0, centers)
    target = torch.as_tensor(train_target, dtype=predicted_protein.dtype, device=predicted_protein.device)
    mask = torch.as_tensor(train_target_mask, dtype=torch.bool, device=predicted_protein.device)
    protein_loss = masked_smooth_l1(predicted_protein, target, mask)
    predicted_rna = rna_reconstruction.index_select(0, centers)
    target_rna = rna_target.to(device=predicted_rna.device, dtype=predicted_rna.dtype).index_select(0, centers)
    rna_loss = torch.sqrt(
        functional.mse_loss(predicted_rna, target_rna, reduction="mean") + 1e-8
    )
    total = float(protein_weight) * protein_loss + float(rna_weight) * rna_loss
    return total, {"protein_smooth_l1": protein_loss, "rna_rmse": rna_loss}


def masked_rmse(prediction: Any, target: Any, mask: Any) -> float:
    values = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(target, dtype=np.float64)
    observed = np.asarray(mask, dtype=bool)
    if values.shape != truth.shape or values.shape != observed.shape or not observed.any():
        raise ValueError("validation arrays are unaligned or empty")
    if not np.isfinite(values[observed]).all() or not np.isfinite(truth[observed]).all():
        raise ValueError("validation observed entries contain NaN or Inf")
    return float(np.sqrt(np.mean((values[observed] - truth[observed]) ** 2)))


@dataclass
class BestValidationSelector:
    """Minimal V-only checkpoint selector; it has no E-target input surface."""

    best_epoch: Optional[int] = None
    best_rmse: float = float("inf")

    def update(self, epoch: int, validation_rmse: float) -> bool:
        score = float(validation_rmse)
        if not np.isfinite(score):
            return False
        improved = score < self.best_rmse
        if improved:
            self.best_epoch = int(epoch)
            self.best_rmse = score
        return improved


def _import_upstream_models() -> Tuple[Any, Any, Any]:
    import types
    source = (DPAS_ROOT / "dpas-graph").resolve()
    if not (source / "models/dpas_graph.py").is_file():
        raise FileNotFoundError(source)
    if "dpas" not in sys.modules:
        package = types.ModuleType("dpas")
        package.__path__ = [str(source)]
        sys.modules["dpas"] = package
    if str(source) not in sys.modules["dpas"].__path__:
        raise ImportError("Unexpected DPAS package")
    from dpas.models.dpas_graph import (  # type: ignore
        Decoder_mRNA_MaskedSmall,
        Decoder_Protein_MLP,
        DualAdaptiveEncoder,
    )

    return DualAdaptiveEncoder, Decoder_mRNA_MaskedSmall, Decoder_Protein_MLP


def build_official_model(
    rna_dim: int,
    protein_dim: int,
    *,
    hidden_dim: int = 1024,
    encoder_dropout: float = 0.3,
    decoder_dropout: float = 0.1,
    seed: int = SEED,
) -> Any:
    """Wrap the official encoder and both decoders in one ``nn.Module``."""

    import torch

    if seed != SEED:
        raise ValueError("the frozen execution seed is 23")
    if int(rna_dim) < 1 or int(protein_dim) < 1:
        raise ValueError("rna_dim and protein_dim must be positive")
    torch.manual_seed(int(seed))
    encoder_type, rna_decoder_type, protein_decoder_type = _import_upstream_models()

    class OfficialDPASGraph(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder_type(
                in_channels=int(rna_dim),
                hidden_dim=int(hidden_dim),
                dropout=float(encoder_dropout),
            )
            self.rna_decoder = rna_decoder_type(
                hidden_dim=int(hidden_dim),
                output_dim=int(rna_dim),
                dropout=float(decoder_dropout),
            )
            self.protein_decoder = protein_decoder_type(
                hidden_dim=int(hidden_dim),
                proteins_or_dim=int(protein_dim),
                dropout=float(decoder_dropout),
            )

        def forward(self, x: Any, edge_index: Any, edge_attr: Any) -> Tuple[Any, Any, Any]:
            latent = self.encoder(x, edge_index, edge_attr)
            return self.protein_decoder(latent), self.rna_decoder(latent), latent

    model = OfficialDPASGraph()
    model.adapter_provenance = {
        "upstream_root": str(DPAS_ROOT),
        "upstream_modules": [
            "DualAdaptiveEncoder",
            "Decoder_mRNA_MaskedSmall",
            "Decoder_Protein_MLP",
        ],
        "seed": int(seed),
    }
    return model


def _set_torch_seed(seed: int) -> None:
    import torch

    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _section_tensors(section: DPASSection, device: Any) -> Tuple[Any, Any, Any]:
    import torch

    return (
        torch.as_tensor(section.x, dtype=torch.float32, device=device),
        torch.as_tensor(section.edge_index, dtype=torch.long, device=device),
        torch.as_tensor(section.edge_attr, dtype=torch.float32, device=device),
    )


def predict(
    model: Any,
    prepared: PreparedDPASGraphTask,
    indices: Optional[Sequence[int]] = None,
    *,
    device: Any = "cpu",
) -> np.ndarray:
    """Predict requested covariate rows; the API intentionally has no targets."""

    import torch

    requested = (
        prepared.evaluation_indices.copy()
        if indices is None
        else np.asarray(indices, dtype=np.int64).reshape(-1)
    )
    if np.unique(requested).size != requested.size:
        raise ValueError("prediction indices contain duplicates")
    location = {int(global_index): position for position, global_index in enumerate(requested)}
    output = np.empty((requested.size, prepared.protein_dim), dtype=np.float32)
    filled = np.zeros(requested.size, dtype=bool)
    resolved_device = torch.device(device)
    model = model.to(resolved_device)
    model.eval()
    with torch.no_grad():
        for section in prepared.sections:
            local = [
                local_index
                for local_index, global_index in enumerate(section.global_indices)
                if int(global_index) in location
            ]
            if not local:
                continue
            x, edge_index, edge_attr = _section_tensors(section, resolved_device)
            protein, _rna, _latent = model(x, edge_index, edge_attr)
            selected = protein[
                torch.as_tensor(local, dtype=torch.long, device=resolved_device)
            ].detach().cpu().numpy().astype(np.float32, copy=False)
            for row, local_index in enumerate(local):
                position = location[int(section.global_indices[local_index])]
                output[position] = selected[row]
                filled[position] = True
    if not filled.all():
        missing = requested[~filled].tolist()
        raise ValueError("prediction indices are absent from prepared sections: %s" % missing[:5])
    return output


def train_task(
    task: Any,
    config: DPASGraphConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    fixed_epochs: Optional[int] = None,
) -> DPASGraphFit:
    """Fit on T centers, select the minimum masked RMSE on V, never read E targets."""

    import torch

    _set_torch_seed(config.seed)
    prepared = prepare_task(
        task,
        n_top_genes=config.n_top_genes,
        target_sum=config.target_sum,
        pca_variance=config.pca_variance,
        pca_threshold=config.pca_threshold,
        seed=config.seed,
    )
    prepared.provenance["training_config"] = config.to_dict()
    resolved_device = torch.device(device)
    model = build_official_model(
        prepared.rna_dim,
        prepared.protein_dim,
        hidden_dim=config.hidden_dim,
        encoder_dropout=config.encoder_dropout,
        decoder_dropout=config.decoder_dropout,
        seed=config.seed,
    ).to(resolved_device)
    optimizers = (
        torch.optim.Adam(
            model.encoder.parameters(),
            lr=config.encoder_learning_rate,
            weight_decay=config.encoder_weight_decay,
        ),
        torch.optim.Adam(
            model.rna_decoder.parameters(),
            lr=config.rna_decoder_learning_rate,
            weight_decay=config.decoder_weight_decay,
        ),
        torch.optim.Adam(
            model.protein_decoder.parameters(),
            lr=config.protein_decoder_learning_rate,
            weight_decay=config.decoder_weight_decay,
        ),
    )
    schedulers = tuple(
        torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma
        )
        for optimizer in optimizers
    )
    selector = BestValidationSelector()
    best_state = None
    history: List[Dict[str, float]] = []

    total_epochs=int(fixed_epochs) if fixed_epochs is not None else config.max_epochs
    if total_epochs < 1:raise ValueError("fixed_epochs must be positive")
    for epoch in range(1, total_epochs + 1):
        model.train()
        epoch_total = 0.0
        epoch_protein = 0.0
        epoch_rna = 0.0
        steps = 0
        order = np.random.default_rng(config.seed + epoch).permutation(len(prepared.sections))
        for section_position in order:
            section = prepared.sections[int(section_position)]
            if not section.train_local_indices.size:
                continue
            global_train = section.global_indices[section.train_local_indices]
            target, target_mask = prepared.train_targets.select(global_train)
            if not target_mask.any():
                continue
            x, edge_index, edge_attr = _section_tensors(section, resolved_device)
            protein, reconstructed, _latent = model(x, edge_index, edge_attr)
            total, parts = training_objective(
                protein,
                reconstructed,
                x,
                section.train_local_indices,
                target,
                target_mask,
                protein_weight=config.protein_weight,
                rna_weight=config.rna_weight,
            )
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), config.gradient_clip)
            torch.nn.utils.clip_grad_norm_(model.rna_decoder.parameters(), config.gradient_clip)
            torch.nn.utils.clip_grad_norm_(model.protein_decoder.parameters(), config.gradient_clip)
            for optimizer in optimizers:
                optimizer.step()
            epoch_total += float(total.detach().cpu())
            epoch_protein += float(parts["protein_smooth_l1"].detach().cpu())
            epoch_rna += float(parts["rna_rmse"].detach().cpu())
            steps += 1
        if steps == 0:
            raise ValueError("no section supplied a measured T-center loss")

        validation_rmse=float('nan')
        if fixed_epochs is None:
            validation_prediction = predict(
                model, prepared, prepared.validation_targets.global_indices, device=resolved_device
            )
            validation_rmse = masked_rmse(
                validation_prediction, prepared.validation_targets.z,
                prepared.validation_targets.mask,
            )
        history.append(
            {
                "epoch": float(epoch),
                "train_total": epoch_total / steps,
                "train_protein_smooth_l1": epoch_protein / steps,
                "train_rna_rmse": epoch_rna / steps,
                "validation_rmse": validation_rmse,
            }
        )
        if fixed_epochs is not None and epoch==total_epochs:
            selector.best_epoch=epoch;selector.best_rmse=float('nan');best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        elif selector.update(epoch, validation_rmse):
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        for scheduler in schedulers:
            scheduler.step()

    if best_state is None or selector.best_epoch is None:
        raise RuntimeError("DPAS-Graph failed to produce a selected/fixed-epoch checkpoint")
    model.load_state_dict(best_state)
    model.to(resolved_device)
    return DPASGraphFit(
        model=model,
        prepared=prepared,
        config=config,
        history=history,
        best_epoch=selector.best_epoch,
        best_validation_rmse=selector.best_rmse,
    )


def fit_predict_task(
    task: Any,
    config: DPASGraphConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
) -> DPASGraphTaskResult:
    """Canonical worker interface: T-center fit, V select, E-center predict."""

    fit = train_task(task, config=config, device=device)
    prediction = predict(
        fit.model,
        fit.prepared,
        fit.prepared.evaluation_indices,
        device=device,
    )
    return DPASGraphTaskResult(
        fit=fit,
        evaluation_indices=fit.prepared.evaluation_indices.copy(),
        prediction_zscore=prediction,
    )


# Concise aliases for the later formal runner.
prepare = prepare_task


__all__ = [
    "SEED",
    "DPASGraphConfig",
    "DEFAULT_CONFIG",
    "RNAFeatureTransform",
    "RoleTargets",
    "DPASSection",
    "PreparedDPASGraphTask",
    "DPASGraphFit",
    "DPASGraphTaskResult",
    "BestValidationSelector",
    "fit_rna_transform",
    "build_dual_relation",
    "prepare_task",
    "prepare",
    "masked_smooth_l1",
    "training_objective",
    "masked_rmse",
    "build_official_model",
    "train_task",
    "predict",
    "fit_predict_task",
]
