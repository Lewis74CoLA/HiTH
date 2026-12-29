"""Leakage-safe STProtein adapter for frozen benchmark outer tasks.

The adapter reuses the upstream two-layer GraphSAGE encoder/decoder, keeps the
official 5:3 RNA-reconstruction/protein objective, and changes only the outer
task contract: RNA transforms are fitted on T, protein loss is elementwise
masked on T, checkpoint selection uses the frozen V rows, and E is prediction
only.  Spatial-k3 and RNA-feature-k20 edges are target-free, may provide
transductive T/V/E context, and are always disconnected between sections.
"""

from __future__ import annotations
import os
from pathlib import Path


import importlib
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


SEED = 23
ROLE_ORDER = ("train", "validation", "test")
STPROTEIN_SOURCE_ROOT = Path(str(Path(os.environ.get("HITH_BASELINES","upstream")) / "STProtein/STProtein"))
STPROTEIN_MODEL_FILE = STPROTEIN_SOURCE_ROOT / "model/model.py"


@dataclass(frozen=True)
class STProteinConfig:
    """Formal defaults frozen from the local STProtein reproduction."""

    n_hvg: int = 4000
    target_sum: float = 1.0e4
    spatial_k: int = 3
    feature_k: int = 20
    feature_metric: str = "correlation"
    learning_rate: float = 1.0e-4
    weight_decay: float = 1.0e-3
    reconstruction_weight: float = 5.0
    protein_weight: float = 3.0
    max_epochs: int = 12000
    validation_interval: int = 10
    gradient_clip: float = 5.0
    graph_batch_fallback: Tuple[int, ...] = (1,)
    seed: int = SEED

    def __post_init__(self) -> None:
        if self.n_hvg <= 0 or self.target_sum <= 0:
            raise ValueError("invalid STProtein RNA transform settings")
        if self.spatial_k != 3 or self.feature_k != 20:
            raise ValueError("formal STProtein graph freezes spatial k3 / feature k20")
        if self.feature_metric != "correlation":
            raise ValueError("formal STProtein feature graph freezes correlation distance")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid STProtein optimizer settings")
        if self.reconstruction_weight != 5.0 or self.protein_weight != 3.0:
            raise ValueError("official STProtein loss weights are frozen to 5:3")
        if self.max_epochs <= 0 or self.validation_interval <= 0:
            raise ValueError("epoch settings must be positive")
        if self.gradient_clip <= 0 or tuple(self.graph_batch_fallback) != (1,):
            raise ValueError("STProtein is frozen to full-graph batch fallback (1,)")
        if self.seed != SEED:
            raise ValueError("formal adapter seed is frozen to 23")

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["graph_batch_fallback"] = list(self.graph_batch_fallback)
        return result


DEFAULT_CONFIG = STProteinConfig()


@dataclass
class STProteinRNAState:
    n_input_genes: int
    hvg_indices: np.ndarray
    scale_mean: np.ndarray
    scale_std: np.ndarray
    pca: PCA
    target_sum: float
    n_training_observations: int
    hvg_backend: str

    @property
    def output_dim(self) -> int:
        return int(self.pca.n_components_)

    def transform(self, raw_rna: Any, indices: Optional[Sequence[int]] = None) -> np.ndarray:
        counts = _as_csr(raw_rna)
        if counts.shape[1] != self.n_input_genes:
            raise ValueError("RNA feature width changed after fitting")
        if indices is not None:
            counts = counts[np.asarray(indices, dtype=np.int64)]
        normalized = _normalize_log1p(counts[:, self.hvg_indices], self.target_sum)
        dense = normalized.toarray().astype(np.float32, copy=False)
        scaled = (dense - self.scale_mean) / self.scale_std
        result = self.pca.transform(scaled).astype(np.float32, copy=False)
        if not np.isfinite(result).all():
            raise ValueError("STProtein transformed RNA contains NaN/Inf")
        return result

    def manifest(self) -> Dict[str, Any]:
        return {
            "fit_role": "train",
            "normalization": "per_observation_total_1e4_log1p",
            "n_input_genes": self.n_input_genes,
            "n_hvg": int(len(self.hvg_indices)),
            "hvg_backend": self.hvg_backend,
            "scale_fit_role": "train",
            "scale_ddof": 0,
            "pca_fit_role": "train",
            "pca_components": self.output_dim,
            "n_training_observations": self.n_training_observations,
        }


@dataclass
class RoleTargets:
    role: str
    global_indices: np.ndarray
    z: np.ndarray
    mask: np.ndarray


@dataclass
class PreparedSTProteinTask:
    unit_id: str
    execution_key: str
    x: np.ndarray
    edge_index: np.ndarray
    roles: np.ndarray
    section_keys: np.ndarray
    protein_ids: np.ndarray
    train_targets: RoleTargets
    validation_targets: RoleTargets
    evaluation_indices: np.ndarray
    rna_state: STProteinRNAState
    graph_audit: Dict[str, Any]


@dataclass
class STProteinFit:
    model: torch.nn.Module
    prepared: PreparedSTProteinTask
    config: STProteinConfig
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_mse: float

    @property
    def best_validation_loss(self) -> float:
        """Shared checkpoint-writer name; STProtein selects by masked V MSE."""

        return self.best_validation_mse

    @property
    def rna_state(self) -> STProteinRNAState:
        return self.prepared.rna_state

    @property
    def preprocessing_state(self) -> STProteinRNAState:
        return self.prepared.rna_state


@dataclass
class STProteinTaskResult:
    fit: STProteinFit
    evaluation_indices: np.ndarray
    prediction_z: np.ndarray
    metadata: Dict[str, Any]
    checkpoint_path: Optional[str]

    @property
    def prediction_zscore(self) -> np.ndarray:
        return self.prediction_z


def _as_csr(value: Any) -> sparse.csr_matrix:
    if sparse.issparse(value):
        result = value.tocsr().astype(np.float32, copy=False)
    else:
        array = np.asarray(value)
        if array.ndim != 2:
            raise ValueError("raw_rna must be two-dimensional")
        result = sparse.csr_matrix(array, dtype=np.float32)
    if result.shape[0] < 1 or result.shape[1] < 1:
        raise ValueError("raw_rna cannot be empty")
    if result.data.size and (
        not np.isfinite(result.data).all() or np.any(result.data < 0)
    ):
        raise ValueError("raw_rna must contain finite nonnegative counts")
    return result


def _normalize_log1p(matrix: sparse.csr_matrix, target_sum: float) -> sparse.csr_matrix:
    matrix = _as_csr(matrix)
    libraries = np.asarray(matrix.sum(axis=1)).reshape(-1).astype(np.float64)
    if not np.isfinite(libraries).all() or np.any(libraries <= 0):
        raise ValueError("RNA contains zero or invalid libraries")
    result = sparse.diags(target_sum / libraries).dot(
        matrix.astype(np.float64, copy=False)
    ).tocsr()
    result.data = np.log1p(result.data)
    return result.astype(np.float32)


def _roles(values: Any, n_rows: int) -> np.ndarray:
    roles = np.asarray(values).astype(str)
    if roles.ndim != 1 or len(roles) != n_rows:
        raise ValueError("roles do not align with raw_rna")
    unknown = sorted(set(roles.tolist()).difference(ROLE_ORDER))
    if unknown or not np.any(roles == "train") or not np.any(roles == "test"):
        raise ValueError("invalid/empty roles: {}".format(unknown))
    return roles


def fit_rna_transform(
    raw_rna: Any,
    roles: Any,
    n_proteins: int,
    config: STProteinConfig = DEFAULT_CONFIG,
) -> STProteinRNAState:
    counts = _as_csr(raw_rna)
    role_axis = _roles(roles, counts.shape[0])
    train = np.flatnonzero(role_axis == "train")
    train_counts = counts[train]
    detected = np.asarray(train_counts.getnnz(axis=0)).reshape(-1)
    candidates = np.flatnonzero(detected >= 1)
    if len(candidates) < 2:
        raise ValueError("fewer than two genes are detected in T")

    n_hvg = min(config.n_hvg, len(candidates))
    if len(candidates) <= config.n_hvg:
        hvg = candidates.astype(np.int64)
        hvg_backend = "all_T_detected_features"
    else:
        try:
            import anndata as ad
            import scanpy as sc
        except ImportError as error:
            raise RuntimeError("scanpy/anndata required for STProtein seurat_v3 HVGs") from error
        training = ad.AnnData(train_counts[:, candidates].copy())
        # Preserve the project's already-audited STProtein recovery policy:
        # standard Seurat-v3 span=0.3 first, and only a numerical ValueError
        # triggers the deterministic span=1.0 retry.  This changes neither the
        # feature statistic nor the requested number of HVGs.
        hvg_span = 0.3
        try:
            sc.pp.highly_variable_genes(
                training, flavor="seurat_v3", n_top_genes=n_hvg,
                subset=False, span=hvg_span,
            )
        except ValueError:
            hvg_span = 1.0
            sc.pp.highly_variable_genes(
                training, flavor="seurat_v3", n_top_genes=n_hvg,
                subset=False, span=hvg_span,
            )
        selected = np.flatnonzero(
            np.asarray(training.var["highly_variable"], dtype=bool)
        )
        if not len(selected):
            raise RuntimeError("STProtein T-only HVG selection returned no genes")
        hvg = np.sort(candidates[selected])[:n_hvg].astype(np.int64)
        hvg_backend = "scanpy_seurat_v3_T_only_span_{}".format(hvg_span)

    normalized = _normalize_log1p(train_counts[:, hvg], config.target_sum)
    dense = normalized.toarray().astype(np.float32, copy=False)
    mean = dense.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = dense.std(axis=0, ddof=0, dtype=np.float64).astype(np.float32)
    std[(~np.isfinite(std)) | (std < 1.0e-8)] = 1.0
    scaled = (dense - mean) / std
    components = min(max(1, int(n_proteins) - 1), len(train) - 1, len(hvg))
    if components < 1:
        raise ValueError("STProtein PCA dimension is below one")
    pca = PCA(
        n_components=components,
        svd_solver="randomized" if components < min(scaled.shape) else "full",
        random_state=config.seed,
    ).fit(scaled)
    return STProteinRNAState(
        n_input_genes=int(counts.shape[1]),
        hvg_indices=hvg,
        scale_mean=mean,
        scale_std=std,
        pca=pca,
        target_sum=float(config.target_sum),
        n_training_observations=int(len(train)),
        hvg_backend=hvg_backend,
    )


def _knn_pairs(features: np.ndarray, k: int, metric: str) -> List[Tuple[int, int]]:
    n_nodes = len(features)
    if n_nodes <= 1:
        return []
    neighbors = min(k, n_nodes - 1)
    model = NearestNeighbors(
        n_neighbors=neighbors + 1, metric=metric, algorithm="brute" if metric == "correlation" else "auto"
    ).fit(features)
    indices = model.kneighbors(features, return_distance=False)
    pairs = []
    for source, candidates in enumerate(indices):
        selected = [int(target) for target in candidates if int(target) != source][
            :neighbors
        ]
        pairs.extend((source, target) for target in selected)
    return pairs


def build_section_graph(
    coordinates: Any,
    features: Any,
    section_keys: Any,
    spatial_k: int = 3,
    feature_k: int = 20,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Union target-free spatial/feature edges, disconnected by section."""

    xy = np.asarray(coordinates, dtype=np.float64)
    x = np.asarray(features, dtype=np.float32)
    sections = np.asarray(section_keys).astype(str)
    if xy.ndim != 2 or xy.shape[1] < 2 or x.ndim != 2:
        raise ValueError("coordinates/features must be two-dimensional")
    if len(xy) != len(x) or len(sections) != len(x):
        raise ValueError("graph axes do not align")
    if not np.isfinite(xy[:, :2]).all() or not np.isfinite(x).all():
        raise ValueError("graph covariates contain NaN/Inf")

    all_pairs = set()
    section_audit = {}
    for section in np.unique(sections):
        global_indices = np.flatnonzero(sections == section).astype(np.int64)
        spatial = _knn_pairs(xy[global_indices, :2], spatial_k, "euclidean")
        feature = _knn_pairs(x[global_indices], feature_k, "correlation")
        for source, target in spatial + feature:
            all_pairs.add((int(global_indices[source]), int(global_indices[target])))
        section_audit[str(section)] = {
            "nodes": int(len(global_indices)),
            "spatial_directed_edges": int(len(spatial)),
            "feature_directed_edges": int(len(feature)),
        }
    ordered = sorted(all_pairs)
    edge_index = (
        np.asarray(ordered, dtype=np.int64).T
        if ordered
        else np.empty((2, 0), dtype=np.int64)
    )
    if edge_index.size and np.any(sections[edge_index[0]] != sections[edge_index[1]]):
        raise AssertionError("STProtein graph contains a cross-section edge")
    audit = {
        "policy": "section_local_target_free_transductive",
        "role_context": "T_V_E_covariates_allowed_within_section",
        "cross_section_edges": 0,
        "protein_used_for_graph": False,
        "spatial_k": int(spatial_k),
        "feature_k": int(feature_k),
        "feature_metric": "correlation",
        "edge_union": "directed_spatial_or_directed_feature",
        "total_edges": int(edge_index.shape[1]),
        "sections": section_audit,
    }
    return edge_index, audit


def _role_targets(task: Any, role: str, roles: np.ndarray, n_proteins: int) -> RoleTargets:
    if role not in ("train", "validation"):
        raise ValueError("adapter target access is restricted to T/V")
    indices = np.flatnonzero(roles == role).astype(np.int64)
    reader = getattr(task, "read_protein_role", None)
    if callable(reader):
        supplied = reader(role)
        if isinstance(supplied, Mapping):
            values, mask = supplied["z"], supplied["mask"]
        else:
            values, mask = supplied
    else:
        values = np.asarray(task.protein_zscore)[indices]
        mask = np.asarray(task.protein_mask)[indices]
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    expected = (len(indices), n_proteins)
    if values.shape != expected or mask.shape != expected:
        raise ValueError("{} target shape mismatch".format(role))
    if np.any(mask & ~np.isfinite(values)):
        raise ValueError("{} measured targets contain NaN/Inf".format(role))
    safe = np.zeros(expected, dtype=np.float32)
    safe[mask] = values[mask]
    return RoleTargets(role, indices, safe, mask.copy())


def prepare_task(
    task: Any, config: STProteinConfig = DEFAULT_CONFIG
) -> PreparedSTProteinTask:
    counts = _as_csr(task.raw_rna)
    roles = _roles(task.roles, counts.shape[0])
    protein_ids = np.asarray(task.protein_ids).astype(str)
    if protein_ids.ndim != 1 or not len(protein_ids):
        raise ValueError("protein_ids must define a non-empty union")
    coordinates = np.asarray(task.coordinates, dtype=np.float64)
    section_keys = np.asarray(task.section_keys).astype(str)
    if coordinates.shape[0] != counts.shape[0] or len(section_keys) != counts.shape[0]:
        raise ValueError("section/coordinate axes do not align")
    state = fit_rna_transform(counts, roles, len(protein_ids), config=config)
    x = state.transform(counts)
    edge_index, graph_audit = build_section_graph(
        coordinates,
        x,
        section_keys,
        spatial_k=config.spatial_k,
        feature_k=config.feature_k,
    )
    return PreparedSTProteinTask(
        unit_id=str(getattr(task, "unit_id", "synthetic")),
        execution_key=str(
            getattr(task, "execution_key", getattr(task, "unit_id", "synthetic"))
        ),
        x=x,
        edge_index=edge_index,
        roles=roles,
        section_keys=section_keys,
        protein_ids=protein_ids,
        train_targets=_role_targets(task, "train", roles, len(protein_ids)),
        validation_targets=_role_targets(
            task, "validation", roles, len(protein_ids)
        ),
        evaluation_indices=np.flatnonzero(roles == "test").astype(np.int64),
        rna_state=state,
        graph_audit=graph_audit,
    )


def masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction/target/mask shapes differ")
    use = mask.to(device=prediction.device, dtype=torch.bool)
    if not bool(use.any().item()):
        raise ValueError("masked_mse received no measured entries")
    observed = target.to(device=prediction.device, dtype=prediction.dtype)[use]
    if not bool(torch.isfinite(observed).all().item()):
        raise ValueError("measured target contains NaN/Inf")
    return (prediction[use] - observed).square().mean()


def training_objective(
    protein_prediction: torch.Tensor,
    rna_reconstruction: torch.Tensor,
    rna_input: torch.Tensor,
    train_indices: torch.Tensor,
    protein_target: torch.Tensor,
    protein_mask: torch.Tensor,
    reconstruction_weight: float = 5.0,
    protein_weight: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    indices = train_indices.to(device=protein_prediction.device, dtype=torch.long)
    protein = masked_mse(
        protein_prediction[indices], protein_target, protein_mask
    )
    reconstruction = (
        rna_reconstruction[indices] - rna_input[indices]
    ).square().mean()
    total = reconstruction_weight * reconstruction + protein_weight * protein
    return total, {"protein_mse": protein, "rna_reconstruction_mse": reconstruction}


def _official_model_class() -> Any:
    if not STPROTEIN_MODEL_FILE.is_file():
        raise FileNotFoundError("missing frozen STProtein model source")
    root = str(STPROTEIN_SOURCE_ROOT)
    sys.path[:] = [entry for entry in sys.path if entry != root]
    sys.path.insert(0, root)
    module = importlib.import_module("model.model")
    if Path(module.__file__).resolve() != STPROTEIN_MODEL_FILE.resolve():
        raise RuntimeError("wrong STProtein model source imported: {}".format(module.__file__))
    return module.STProtein


def build_model(rna_dim: int, protein_dim: int) -> torch.nn.Module:
    if rna_dim <= 0 or protein_dim <= 0:
        raise ValueError("dynamic model dimensions must be positive")
    return _official_model_class()(hidden_dims=[int(rna_dim), int(protein_dim)])


def _set_seed(seed: int) -> None:
    if seed != SEED:
        raise ValueError("formal adapter seed is frozen to 23")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _masked_numpy_mse(prediction: np.ndarray, target: RoleTargets) -> float:
    if not target.mask.any():
        raise ValueError("validation has no measured target entries")
    error = prediction - target.z
    return float(np.mean(np.square(error[target.mask]), dtype=np.float64))


def predict(
    model: torch.nn.Module,
    prepared: PreparedSTProteinTask,
    indices: Optional[Sequence[int]] = None,
    device: Any = "cpu",
) -> np.ndarray:
    requested = (
        prepared.evaluation_indices
        if indices is None
        else np.asarray(indices, dtype=np.int64)
    )
    resolved = torch.device(device)
    model = model.to(resolved)
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(prepared.x, dtype=torch.float32, device=resolved)
        edge = torch.as_tensor(
            prepared.edge_index, dtype=torch.long, device=resolved
        )
        output, _ = model(x, edge)
        selected = output[
            torch.as_tensor(requested, dtype=torch.long, device=resolved)
        ]
    return selected.detach().cpu().numpy().astype(np.float32, copy=False)


def train_task(
    task: Any,
    config: STProteinConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
) -> STProteinFit:
    _set_seed(config.seed)
    prepared = prepare_task(task, config=config)
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = build_model(prepared.x.shape[1], len(prepared.protein_ids)).to(resolved)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    x = torch.as_tensor(prepared.x, dtype=torch.float32, device=resolved)
    edge = torch.as_tensor(prepared.edge_index, dtype=torch.long, device=resolved)
    train_indices = torch.as_tensor(
        prepared.train_targets.global_indices, dtype=torch.long, device=resolved
    )
    train_target = torch.as_tensor(
        prepared.train_targets.z, dtype=torch.float32, device=resolved
    )
    train_mask = torch.as_tensor(
        prepared.train_targets.mask, dtype=torch.bool, device=resolved
    )
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []  # type: List[Dict[str, float]]

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        protein, reconstructed = model(x, edge)
        loss, parts = training_objective(
            protein,
            reconstructed,
            x,
            train_indices,
            train_target,
            train_mask,
            config.reconstruction_weight,
            config.protein_weight,
        )
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError("STProtein training produced NaN/Inf")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()

        validate = (
            epoch == 1
            or epoch == config.max_epochs
            or epoch % config.validation_interval == 0
        )
        if validate:
            validation_prediction = predict(
                model,
                prepared,
                prepared.validation_targets.global_indices,
                device=resolved,
            )
            validation_mse = _masked_numpy_mse(
                validation_prediction, prepared.validation_targets
            )
            history.append(
                {
                    "epoch": float(epoch),
                    "train_total": float(loss.detach().cpu()),
                    "train_protein_mse": float(parts["protein_mse"].detach().cpu()),
                    "train_rna_reconstruction_mse": float(
                        parts["rna_reconstruction_mse"].detach().cpu()
                    ),
                    "validation_mse": validation_mse,
                }
            )
            if validation_mse < best_loss:
                best_loss = validation_mse
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

    if best_state is None:
        raise RuntimeError("STProtein failed to produce a V-selected checkpoint")
    model.load_state_dict(best_state)
    model.to(resolved)
    return STProteinFit(
        model=model,
        prepared=prepared,
        config=config,
        history=history,
        best_epoch=best_epoch,
        best_validation_mse=best_loss,
    )


def _write_checkpoint(path: Path, fit: STProteinFit) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.{}.tmp".format(path.name, os.getpid()))
    payload = {
        "schema": "hith_stprotein_checkpoint_v1",
        "state_dict": {
            key: value.detach().cpu() for key, value in fit.model.state_dict().items()
        },
        "config": fit.config.to_dict(),
        "best_epoch": fit.best_epoch,
        "best_validation_mse": fit.best_validation_mse,
        "protein_ids": fit.prepared.protein_ids,
        "preprocessing_state": fit.rna_state,
        "rna_transform": fit.prepared.rna_state.manifest(),
        "graph_audit": fit.prepared.graph_audit,
        "source_model_file": str(STPROTEIN_MODEL_FILE.resolve()),
    }
    try:
        torch.save(payload, str(temporary))
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def fit_predict(
    task: Any,
    config: Optional[STProteinConfig] = None,
    device: Any = "cpu",
    checkpoint_path: Optional[Any] = None,
) -> STProteinTaskResult:
    """Unified worker interface: T fit, V-best, E prediction, optional checkpoint."""

    frozen = DEFAULT_CONFIG if config is None else config
    fit = train_task(task, config=frozen, device=device)
    prediction = predict(fit.model, fit.prepared, device=device)
    written = None
    if checkpoint_path is not None:
        destination = Path(checkpoint_path)
        _write_checkpoint(destination, fit)
        written = str(destination)
    metadata = {
        "method": "STProtein",
        "seed": frozen.seed,
        "best_epoch": fit.best_epoch,
        "best_validation_mse": fit.best_validation_mse,
        "target_coordinate": "outer_T_measured_finite_zscore_ddof0",
        "target_access_roles": ["train", "validation"],
        "evaluation_target_access": False,
        "rna_transform": fit.prepared.rna_state.manifest(),
        "graph": fit.prepared.graph_audit,
        "source_model_file": str(STPROTEIN_MODEL_FILE.resolve()),
        "checkpoint_written": written is not None,
        "checkpoint_writable_from_fit": True,
    }
    return STProteinTaskResult(
        fit=fit,
        evaluation_indices=fit.prepared.evaluation_indices.copy(),
        prediction_z=prediction,
        metadata=metadata,
        checkpoint_path=written,
    )


fit_predict_task = fit_predict
