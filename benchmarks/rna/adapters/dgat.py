"""Leakage-safe DGAT adapter for frozen benchmark outer tasks.

The official DGAT encoder and RNA/protein decoders are reused unchanged at the
parameter/topology level.  A memory-equivalent encoder forward accumulates the
16 feature-attention heads instead of materializing their stack and optionally
activation-checkpoints each head.  Graphs use only spatial and RNA covariates,
are disconnected between physical sections, and may contain transductive
T/V/E context.  Protein values never construct an edge.

All five source objective terms and their weights/gates are retained.  Protein
reconstruction/alignment use only T protein rows on a target-free T subgraph;
protein supervision is elementwise masked for union panels.  V selects the
checkpoint and E is RNA-only prediction.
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
DGAT_SOURCE_ROOT = Path(str(Path(os.environ.get("HITH_BASELINES","upstream")) / "DGAT"))
DGAT_MODEL_FILE = DGAT_SOURCE_ROOT / "Model/dgat.py"


@dataclass(frozen=True)
class DGATConfig:
    """Defaults frozen from the local formal DGAT runtime profile."""

    target_sum: float = 1.0e4
    rna_clip_max: float = 10.0
    pca_variance: float = 0.85
    pca_threshold: int = 1500
    pca_fit_rows: int = 512
    spatial_k: int = 6
    rna_k: int = 10
    hidden_dim: int = 1024
    num_attention_heads: int = 16
    encoder_dropout: float = 0.3
    use_activation_checkpoint: bool = True
    encoder_learning_rate: float = 5.0e-4
    rna_decoder_learning_rate: float = 1.0e-4
    protein_encoder_learning_rate: float = 5.0e-4
    protein_decoder_learning_rate: float = 1.0e-4
    encoder_weight_decay: float = 2.0e-5
    decoder_weight_decay: float = 1.0e-5
    max_epochs: int = 100
    lr_step_size: int = 10
    lr_gamma: float = 0.8
    gradient_clip: float = 1.0
    graph_batch_size: int = 4
    graph_batch_fallback: Tuple[int, ...] = (4, 2, 1)
    max_nodes_per_graph_batch: int = 16384
    seed: int = SEED

    def __post_init__(self) -> None:
        if self.target_sum <= 0 or self.rna_clip_max <= 0:
            raise ValueError("invalid DGAT RNA transform settings")
        if not 0.0 < self.pca_variance < 1.0 or self.pca_fit_rows < 2:
            raise ValueError("invalid DGAT PCA settings")
        if self.spatial_k != 6 or self.rna_k != 10:
            raise ValueError("formal DGAT graph freezes spatial k6 / RNA k10")
        if self.hidden_dim <= 0 or self.num_attention_heads <= 0:
            raise ValueError("invalid DGAT architecture settings")
        rates = (
            self.encoder_learning_rate,
            self.rna_decoder_learning_rate,
            self.protein_encoder_learning_rate,
            self.protein_decoder_learning_rate,
        )
        if any(rate <= 0 or not math.isfinite(rate) for rate in rates):
            raise ValueError("DGAT learning rates must be finite and positive")
        if self.encoder_weight_decay < 0 or self.decoder_weight_decay < 0:
            raise ValueError("DGAT weight decay cannot be negative")
        if self.max_epochs <= 0 or self.lr_step_size <= 0:
            raise ValueError("DGAT epoch/schedule settings must be positive")
        if not 0.0 < self.lr_gamma <= 1.0 or self.gradient_clip <= 0:
            raise ValueError("invalid DGAT schedule/gradient clip")
        if self.graph_batch_size not in self.graph_batch_fallback:
            raise ValueError("DGAT graph_batch_size must use the frozen fallback list")
        if tuple(self.graph_batch_fallback) != (4, 2, 1):
            raise ValueError("formal DGAT batch fallback is frozen to (4,2,1)")
        if self.max_nodes_per_graph_batch != 16384:
            raise ValueError("formal DGAT node envelope is frozen to 16384")
        if self.seed != SEED:
            raise ValueError("formal adapter seed is frozen to 23")

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["graph_batch_fallback"] = list(self.graph_batch_fallback)
        return result


DEFAULT_CONFIG = DGATConfig()


@dataclass
class DGATRNAState:
    n_features: int
    mean: np.ndarray
    std: np.ndarray
    target_sum: float
    clip_max: float
    pca: Optional[PCA]
    n_training_observations: int
    pca_fit_observations: int

    def transform_model(
        self, raw_rna: Any, indices: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        matrix = _as_csr(raw_rna)
        if matrix.shape[1] != self.n_features:
            raise ValueError("DGAT RNA width changed after fitting")
        if indices is not None:
            matrix = matrix[np.asarray(indices, dtype=np.int64)]
        normalized = _normalize_log1p(matrix, self.target_sum).toarray().astype(
            np.float32, copy=False
        )
        scaled = (normalized - self.mean) / self.std
        scaled = np.minimum(scaled, self.clip_max).astype(np.float32, copy=False)
        if not np.isfinite(scaled).all():
            raise ValueError("DGAT transformed RNA contains NaN/Inf")
        return scaled

    def transform_graph(
        self, raw_rna: Any, indices: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        model = self.transform_model(raw_rna, indices)
        if self.pca is not None:
            model = self.pca.transform(model).astype(np.float32, copy=False)
        return model

    def manifest(self) -> Dict[str, Any]:
        return {
            "fit_role": "train",
            "normalization": "per_observation_total_1e4_log1p",
            "scaler_ddof": 0,
            "clip_max": self.clip_max,
            "n_features": self.n_features,
            "n_training_observations": self.n_training_observations,
            "pca_fit_role": "train",
            "pca_fit_observations": self.pca_fit_observations,
            "pca_components": None
            if self.pca is None
            else int(self.pca.n_components_),
            "pca_variance": None if self.pca is None else 0.85,
        }


@dataclass
class RoleTargets:
    role: str
    global_indices: np.ndarray
    z: np.ndarray
    mask: np.ndarray

    def select(self, requested: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        values = np.asarray(requested, dtype=np.int64)
        positions = np.searchsorted(self.global_indices, values)
        valid = positions < len(self.global_indices)
        if valid.any():
            valid[valid] &= self.global_indices[positions[valid]] == values[valid]
        if not valid.all():
            raise ValueError("requested rows do not belong to {} targets".format(self.role))
        return self.z[positions], self.mask[positions]


@dataclass
class DGATSection:
    section_key: str
    global_indices: np.ndarray
    roles: np.ndarray
    x: np.ndarray
    graph_rna: np.ndarray
    coordinates: np.ndarray
    edge_index: np.ndarray
    edge_weight: np.ndarray
    train_local_indices: np.ndarray
    validation_local_indices: np.ndarray
    evaluation_local_indices: np.ndarray
    train_edge_index: np.ndarray
    train_edge_weight: np.ndarray


@dataclass
class PreparedDGATTask:
    unit_id: str
    execution_key: str
    protein_ids: np.ndarray
    rna_state: DGATRNAState
    sections: Tuple[DGATSection, ...]
    train_targets: RoleTargets
    validation_targets: RoleTargets
    evaluation_indices: np.ndarray
    graph_audit: Dict[str, Any]


class DGATModelBundle(torch.nn.Module):
    def __init__(
        self,
        encoder_rna: torch.nn.Module,
        decoder_rna: torch.nn.Module,
        encoder_protein: torch.nn.Module,
        decoder_protein: torch.nn.Module,
    ) -> None:
        super().__init__()
        self.encoder_rna = encoder_rna
        self.decoder_rna = decoder_rna
        self.encoder_protein = encoder_protein
        self.decoder_protein = decoder_protein

    def predict_protein(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor
    ) -> torch.Tensor:
        return self.decoder_protein(
            self.encoder_rna(x, edge_index, edge_weight)
        )


@dataclass
class DGATFit:
    model: DGATModelBundle
    prepared: PreparedDGATTask
    config: DGATConfig
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_rmse: float

    @property
    def rna_state(self) -> DGATRNAState:
        """Expose the fitted transform to the shared compact-checkpoint writer."""

        return self.prepared.rna_state

    @property
    def preprocessing_state(self) -> DGATRNAState:
        return self.prepared.rna_state


@dataclass
class DGATTaskResult:
    fit: DGATFit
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
    raw_rna: Any, roles: Any, config: DGATConfig = DEFAULT_CONFIG
) -> DGATRNAState:
    counts = _as_csr(raw_rna)
    role_axis = _roles(roles, counts.shape[0])
    train_indices = np.flatnonzero(role_axis == "train")
    train_normalized = _normalize_log1p(counts[train_indices], config.target_sum)
    mean = np.asarray(train_normalized.mean(axis=0)).reshape(-1).astype(np.float64)
    second = np.asarray(train_normalized.power(2).mean(axis=0)).reshape(-1)
    variance = np.maximum(second - np.square(mean), 0.0)
    std = np.sqrt(variance)
    std[(~np.isfinite(std)) | (std <= 0)] = 1.0
    mean32, std32 = mean.astype(np.float32), std.astype(np.float32)

    pca = None
    pca_fit_n = 0
    if counts.shape[1] > config.pca_threshold:
        sampled = train_indices[: config.pca_fit_rows]
        dense = _normalize_log1p(counts[sampled], config.target_sum).toarray().astype(
            np.float32, copy=False
        )
        dense = np.minimum(
            (dense - mean32) / std32, config.rna_clip_max
        ).astype(np.float32, copy=False)
        if len(dense) < 2:
            raise ValueError("DGAT PCA requires at least two T rows")
        pca = PCA(n_components=config.pca_variance, svd_solver="full").fit(dense)
        pca_fit_n = int(len(sampled))
    return DGATRNAState(
        n_features=int(counts.shape[1]),
        mean=mean32,
        std=std32,
        target_sum=float(config.target_sum),
        clip_max=float(config.rna_clip_max),
        pca=pca,
        n_training_observations=int(len(train_indices)),
        pca_fit_observations=pca_fit_n,
    )


def build_knn_union(
    spatial: Any,
    molecular: Any,
    spatial_k: int = 6,
    rna_k: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Local DGAT spatial/RNA edge union; both sources are target-free."""

    xy = np.asarray(spatial, dtype=np.float64)
    rna = np.asarray(molecular, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] < 2 or rna.ndim != 2 or len(xy) != len(rna):
        raise ValueError("invalid DGAT graph covariates")
    if not len(xy) or not np.isfinite(xy[:, :2]).all() or not np.isfinite(rna).all():
        raise ValueError("DGAT graph covariates are empty/non-finite")
    weights = {}  # type: Dict[Tuple[int, int], float]
    for features, k in ((xy[:, :2], spatial_k), (rna, rna_k)):
        model = NearestNeighbors(n_neighbors=min(k, len(features))).fit(features)
        neighbors = model.kneighbors(features, return_distance=False)
        for source, targets in enumerate(neighbors):
            for target in targets:
                key = (source, int(target))
                weights[key] = weights.get(key, 0.0) + 1.0
        for node in range(len(features)):
            key = (node, node)
            weights[key] = weights.get(key, 0.0) + 1.0
    ordered = sorted(weights)
    return (
        np.asarray(ordered, dtype=np.int64).T,
        np.asarray([weights[key] for key in ordered], dtype=np.float32),
    )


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


def prepare_task(task: Any, config: DGATConfig = DEFAULT_CONFIG) -> PreparedDGATTask:
    counts = _as_csr(task.raw_rna)
    roles = _roles(task.roles, counts.shape[0])
    section_keys = np.asarray(task.section_keys).astype(str)
    coordinates = np.asarray(task.coordinates, dtype=np.float64)
    protein_ids = np.asarray(task.protein_ids).astype(str)
    if len(section_keys) != counts.shape[0] or coordinates.shape[0] != counts.shape[0]:
        raise ValueError("DGAT section/coordinate axes do not align")
    if protein_ids.ndim != 1 or not len(protein_ids):
        raise ValueError("protein_ids must define a non-empty union")
    rna_state = fit_rna_transform(counts, roles, config=config)
    sections = []  # type: List[DGATSection]
    audit_sections = {}
    for section_key in np.unique(section_keys):
        global_indices = np.flatnonzero(section_keys == section_key).astype(np.int64)
        local_roles = roles[global_indices]
        local_x = rna_state.transform_model(counts, global_indices)
        local_graph_rna = (
            rna_state.pca.transform(local_x).astype(np.float32, copy=False)
            if rna_state.pca is not None
            else local_x
        )
        local_coordinates = coordinates[global_indices, :2].astype(np.float32)
        edge_index, edge_weight = build_knn_union(
            local_coordinates,
            local_graph_rna,
            config.spatial_k,
            config.rna_k,
        )
        train_local = np.flatnonzero(local_roles == "train").astype(np.int64)
        if len(train_local):
            train_edge, train_weight = build_knn_union(
                local_coordinates[train_local],
                local_graph_rna[train_local],
                config.spatial_k,
                config.rna_k,
            )
        else:
            train_edge = np.empty((2, 0), dtype=np.int64)
            train_weight = np.empty(0, dtype=np.float32)
        sections.append(
            DGATSection(
                section_key=str(section_key),
                global_indices=global_indices,
                roles=local_roles,
                x=local_x,
                graph_rna=local_graph_rna,
                coordinates=local_coordinates,
                edge_index=edge_index,
                edge_weight=edge_weight,
                train_local_indices=train_local,
                validation_local_indices=np.flatnonzero(
                    local_roles == "validation"
                ).astype(np.int64),
                evaluation_local_indices=np.flatnonzero(
                    local_roles == "test"
                ).astype(np.int64),
                train_edge_index=train_edge,
                train_edge_weight=train_weight,
            )
        )
        audit_sections[str(section_key)] = {
            "nodes": int(len(global_indices)),
            "edges": int(edge_index.shape[1]),
            "train_nodes": int(len(train_local)),
            "train_edges": int(train_edge.shape[1]),
            "exceeds_graph_batch_node_envelope": bool(
                len(global_indices) > config.max_nodes_per_graph_batch
            ),
        }
    oversized_sections = {
        name: details["nodes"]
        for name, details in audit_sections.items()
        if details["exceeds_graph_batch_node_envelope"]
    }
    graph_audit = {
        "policy": "section_local_target_free_transductive",
        "role_context": "T_V_E_covariates_allowed_within_section",
        "cross_section_edges": 0,
        "protein_values_used_for_edges": False,
        "protein_T_nodes_used_for_source_auxiliary_losses": True,
        "spatial_k": config.spatial_k,
        "rna_k": config.rna_k,
        "graph_batch_size": config.graph_batch_size,
        "graph_batch_fallback": list(config.graph_batch_fallback),
        "max_nodes_per_graph_batch": config.max_nodes_per_graph_batch,
        "oversized_single_section_policy": (
            "full_graph_batch_size_1_no_sampling_to_preserve_graph_semantics"
        ),
        "oversized_single_sections": oversized_sections,
        "sections": audit_sections,
    }
    return PreparedDGATTask(
        unit_id=str(getattr(task, "unit_id", "synthetic")),
        execution_key=str(
            getattr(task, "execution_key", getattr(task, "unit_id", "synthetic"))
        ),
        protein_ids=protein_ids,
        rna_state=rna_state,
        sections=tuple(sections),
        train_targets=_role_targets(task, "train", roles, len(protein_ids)),
        validation_targets=_role_targets(
            task, "validation", roles, len(protein_ids)
        ),
        evaluation_indices=np.flatnonzero(roles == "test").astype(np.int64),
        graph_audit=graph_audit,
    )


def masked_rmse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction/target/mask shapes differ")
    use = mask.to(device=prediction.device, dtype=torch.bool)
    if not bool(use.any().item()):
        raise ValueError("masked_rmse received no measured entries")
    observed = target.to(device=prediction.device, dtype=prediction.dtype)[use]
    if not bool(torch.isfinite(observed).all().item()):
        raise ValueError("measured target contains NaN/Inf")
    return torch.sqrt((prediction[use] - observed).square().mean() + epsilon)


def source_objective(
    z_rna: torch.Tensor,
    z_protein: torch.Tensor,
    rna_reconstruction: torch.Tensor,
    protein_reconstruction: torch.Tensor,
    protein_prediction: torch.Tensor,
    rna_prediction: torch.Tensor,
    rna_target: torch.Tensor,
    protein_target: torch.Tensor,
    protein_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """All five local-source DGAT loss terms with original gates/weights."""

    rna_recon = torch.sqrt(
        (rna_reconstruction - rna_target).square().mean() + 1.0e-8
    )
    protein_recon = masked_rmse(
        protein_reconstruction, protein_target, protein_mask
    )
    align = (z_rna - z_protein).square().mean()
    protein_pred = masked_rmse(protein_prediction, protein_target, protein_mask)
    rna_pred = torch.sqrt((rna_prediction - rna_target).square().mean() + 1.0e-8)
    beta = 0.0 if float(protein_recon.detach().cpu()) < 0.015 else 1.0
    gamma = 0.0 if float(align.detach().cpu()) < 0.015 else 1.0
    delta = 0.0 if float(protein_pred.detach().cpu()) < 0.015 else 3.0
    total = (
        5.0 * rna_recon
        + beta * protein_recon
        + gamma * align
        + delta * protein_pred
        + rna_pred
    )
    return total, {
        "rna_reconstruction_rmse": rna_recon,
        "protein_reconstruction_rmse": protein_recon,
        "latent_alignment_mse": align,
        "protein_prediction_rmse": protein_pred,
        "rna_cross_prediction_rmse": rna_pred,
    }


def _official_module() -> Any:
    if not DGAT_MODEL_FILE.is_file():
        raise FileNotFoundError("missing frozen DGAT model source. Set HITH_BASELINES as in docs/benchmarks.md")
    root = str(DGAT_SOURCE_ROOT)
    sys.path[:] = [entry for entry in sys.path if entry != root]
    sys.path.insert(0, root)
    module = importlib.import_module("Model.dgat")
    if Path(module.__file__).resolve() != DGAT_MODEL_FILE.resolve():
        raise RuntimeError("wrong DGAT model source imported: {}".format(module.__file__))
    return module


def _memory_efficient_encoder_class() -> Any:
    upstream = _official_module()
    base = upstream.GATEncoder

    class MemoryEfficientGATEncoder(base):
        """Exact encoder equations with sequential attention-head accumulation."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._use_activation_checkpoint = bool(
                kwargs.pop("use_activation_checkpoint", True)
            )
            super().__init__(*args, **kwargs)

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_weight: Optional[torch.Tensor] = None,
            return_feature_att: bool = False,
        ) -> Any:
            identity = self.skip1(x)
            x1 = self.dropout(
                self.relu(self.bn1(self.conv1(x, edge_index) + identity))
            )
            attention_sum = None
            for head in self.att_heads:
                if self.training and self._use_activation_checkpoint:
                    from torch.utils.checkpoint import checkpoint

                    try:
                        value = checkpoint(head, x1, use_reentrant=False)
                    except TypeError:  # torch 2.0 compatibility
                        value = checkpoint(head, x1)
                else:
                    value = head(x1)
                attention_sum = value if attention_sum is None else attention_sum + value
            attention = attention_sum / self.num_heads
            self.last_feature_att = attention.detach()
            x1 = x1 * attention
            x2 = self.dropout(
                self.relu(self.bn2(self.conv2(x1, edge_index) + self.skip2(x1)))
            )
            x3 = self.dropout(
                self.relu(self.bn3(self.conv3(x2, edge_index) + self.skip3(x2)))
            )
            return (x3, attention) if return_feature_att else x3

    return MemoryEfficientGATEncoder


def build_model(
    rna_dim: int,
    protein_ids: Sequence[str],
    config: DGATConfig = DEFAULT_CONFIG,
) -> DGATModelBundle:
    if rna_dim <= 0 or not len(protein_ids):
        raise ValueError("DGAT dynamic model dimensions must be positive")
    upstream = _official_module()
    encoder_class = _memory_efficient_encoder_class()
    # ModuleDict forbids periods in keys; internal stable names preserve union order.
    branch_names = ["protein_{:05d}".format(index) for index in range(len(protein_ids))]
    return DGATModelBundle(
        encoder_rna=encoder_class(
            int(rna_dim),
            config.hidden_dim,
            num_heads=config.num_attention_heads,
            dropout=config.encoder_dropout,
            use_activation_checkpoint=config.use_activation_checkpoint,
        ),
        decoder_rna=upstream.Decoder_mRNA(
            config.hidden_dim, int(rna_dim), dropout=0
        ),
        encoder_protein=encoder_class(
            len(protein_ids),
            config.hidden_dim,
            num_heads=config.num_attention_heads,
            dropout=config.encoder_dropout,
            use_activation_checkpoint=config.use_activation_checkpoint,
        ),
        decoder_protein=upstream.Decoder_Protein(
            config.hidden_dim, branch_names, dropout=0
        ),
    )


def _set_seed(seed: int) -> None:
    if seed != SEED:
        raise ValueError("formal adapter seed is frozen to 23")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _section_tensors(
    section: DGATSection, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(section.x, dtype=torch.float32, device=device),
        torch.as_tensor(section.edge_index, dtype=torch.long, device=device),
        torch.as_tensor(section.edge_weight, dtype=torch.float32, device=device),
    )


def _training_section_batches(
    prepared: PreparedDGATTask,
    order: Sequence[int],
    config: DGATConfig,
) -> List[Tuple[DGATSection, ...]]:
    """Pack disconnected sections without exceeding the frozen node envelope."""

    batches = []  # type: List[Tuple[DGATSection, ...]]
    current = []  # type: List[DGATSection]
    current_nodes = 0
    for section_position in order:
        section = prepared.sections[int(section_position)]
        if not len(section.train_local_indices):
            continue
        section_nodes = int(len(section.global_indices))
        if section_nodes > config.max_nodes_per_graph_batch:
            # A physical section cannot be split without changing message
            # passing.  Match the frozen safe_graph_batch_size policy: flush
            # the current pack and run the oversized full graph alone.
            if current:
                batches.append(tuple(current))
                current = []
                current_nodes = 0
            batches.append((section,))
            continue
        exceeds = current and (
            len(current) >= config.graph_batch_size
            or current_nodes + section_nodes > config.max_nodes_per_graph_batch
        )
        if exceeds:
            batches.append(tuple(current))
            current = []
            current_nodes = 0
        current.append(section)
        current_nodes += section_nodes
    if current:
        batches.append(tuple(current))
    return batches


def _combined_training_tensors(
    sections: Sequence[DGATSection],
    prepared: PreparedDGATTask,
    device: torch.device,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Collate section-disconnected RNA and T-protein graphs like a PyG batch."""

    if not sections:
        raise ValueError("cannot collate an empty DGAT graph batch")
    x_parts = []
    rna_edges = []
    rna_weights = []
    train_indices = []
    global_train = []
    protein_edges = []
    protein_weights = []
    rna_offset = 0
    protein_offset = 0
    for section in sections:
        x_parts.append(section.x)
        rna_edges.append(section.edge_index + rna_offset)
        rna_weights.append(section.edge_weight)
        train_indices.append(section.train_local_indices + rna_offset)
        global_train.append(section.global_indices[section.train_local_indices])
        protein_edges.append(section.train_edge_index + protein_offset)
        protein_weights.append(section.train_edge_weight)
        rna_offset += len(section.global_indices)
        protein_offset += len(section.train_local_indices)

    requested = np.concatenate(global_train).astype(np.int64, copy=False)
    target, mask = prepared.train_targets.select(requested)
    return (
        torch.as_tensor(
            np.concatenate(x_parts, axis=0), dtype=torch.float32, device=device
        ),
        torch.as_tensor(
            np.concatenate(rna_edges, axis=1), dtype=torch.long, device=device
        ),
        torch.as_tensor(
            np.concatenate(rna_weights), dtype=torch.float32, device=device
        ),
        torch.as_tensor(
            np.concatenate(train_indices), dtype=torch.long, device=device
        ),
        torch.as_tensor(target, dtype=torch.float32, device=device),
        torch.as_tensor(mask, dtype=torch.bool, device=device),
        torch.as_tensor(
            np.concatenate(protein_edges, axis=1),
            dtype=torch.long,
            device=device,
        ),
        torch.as_tensor(
            np.concatenate(protein_weights), dtype=torch.float32, device=device
        ),
    )


def predict(
    model: DGATModelBundle,
    prepared: PreparedDGATTask,
    indices: Optional[Sequence[int]] = None,
    device: Any = "cpu",
) -> np.ndarray:
    requested = (
        prepared.evaluation_indices.copy()
        if indices is None
        else np.asarray(indices, dtype=np.int64)
    )
    if len(np.unique(requested)) != len(requested):
        raise ValueError("DGAT prediction indices contain duplicates")
    location = {int(index): position for position, index in enumerate(requested)}
    output = np.empty((len(requested), len(prepared.protein_ids)), dtype=np.float32)
    filled = np.zeros(len(requested), dtype=bool)
    resolved = torch.device(device)
    model = model.to(resolved)
    model.eval()
    with torch.no_grad():
        for section in prepared.sections:
            local = [
                position
                for position, global_index in enumerate(section.global_indices)
                if int(global_index) in location
            ]
            if not local:
                continue
            x, edge, weight = _section_tensors(section, resolved)
            prediction = model.predict_protein(x, edge, weight)
            selected = prediction[
                torch.as_tensor(local, dtype=torch.long, device=resolved)
            ].detach().cpu().numpy().astype(np.float32, copy=False)
            for row, local_index in enumerate(local):
                destination = location[int(section.global_indices[local_index])]
                output[destination] = selected[row]
                filled[destination] = True
    if not filled.all():
        raise ValueError("some DGAT prediction rows were absent from sections")
    return output


def _masked_numpy_rmse(prediction: np.ndarray, target: RoleTargets) -> float:
    if not target.mask.any():
        raise ValueError("validation has no measured target entries")
    error = prediction - target.z
    return float(np.sqrt(np.mean(np.square(error[target.mask]), dtype=np.float64)))


def train_task(
    task: Any,
    config: DGATConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    fixed_epochs: Optional[int] = None,
) -> DGATFit:
    _set_seed(config.seed)
    prepared = prepare_task(task, config=config)
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = build_model(
        prepared.rna_state.n_features, prepared.protein_ids, config=config
    ).to(resolved)
    optimizers = (
        torch.optim.Adam(
            model.encoder_rna.parameters(),
            lr=config.encoder_learning_rate,
            weight_decay=config.encoder_weight_decay,
        ),
        torch.optim.Adam(
            model.decoder_rna.parameters(),
            lr=config.rna_decoder_learning_rate,
            weight_decay=config.decoder_weight_decay,
        ),
        torch.optim.Adam(
            model.encoder_protein.parameters(),
            lr=config.protein_encoder_learning_rate,
            weight_decay=config.encoder_weight_decay,
        ),
        torch.optim.Adam(
            model.decoder_protein.parameters(),
            lr=config.protein_decoder_learning_rate,
            weight_decay=config.decoder_weight_decay,
        ),
    )
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []  # type: List[Dict[str, float]]

    total_epochs=int(fixed_epochs) if fixed_epochs is not None else config.max_epochs
    if total_epochs < 1:raise ValueError("fixed_epochs must be positive")
    for epoch in range(1, total_epochs + 1):
        model.train()
        totals = []  # type: List[float]
        component_sums = {}  # type: Dict[str, float]
        order = np.random.RandomState(config.seed + epoch).permutation(
            len(prepared.sections)
        )
        for section_batch in _training_section_batches(prepared, order, config):
            (
                x,
                edge,
                weight,
                train_local,
                y,
                y_mask,
                protein_edge,
                protein_weight,
            ) = _combined_training_tensors(section_batch, prepared, resolved)
            if not bool(y_mask.any().item()):
                continue
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            z_rna_all = model.encoder_rna(x, edge, weight)
            z_rna = z_rna_all[train_local]
            # y already has canonical zero placeholders at unavailable entries;
            # arbitrary input placeholders never reach the protein encoder.
            z_protein = model.encoder_protein(y, protein_edge, protein_weight)
            rna_reconstruction = model.decoder_rna(z_rna)
            protein_reconstruction = model.decoder_protein(z_protein)
            protein_prediction = model.decoder_protein(z_rna)
            rna_prediction = model.decoder_rna(z_protein)
            total, parts = source_objective(
                z_rna,
                z_protein,
                rna_reconstruction,
                protein_reconstruction,
                protein_prediction,
                rna_prediction,
                x[train_local],
                y,
                y_mask,
            )
            if not bool(torch.isfinite(total).item()):
                raise RuntimeError("DGAT training produced NaN/Inf")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            for optimizer in optimizers:
                optimizer.step()
            totals.append(float(total.detach().cpu()))
            for name, value in parts.items():
                component_sums[name] = component_sums.get(name, 0.0) + float(
                    value.detach().cpu()
                )
        if not totals:
            raise ValueError("no DGAT section supplied a measured T loss")

        validation_rmse=float('nan')
        if fixed_epochs is None:
            validation_prediction = predict(
                model, prepared, prepared.validation_targets.global_indices,
                device=resolved,
            )
            validation_rmse = _masked_numpy_rmse(
                validation_prediction, prepared.validation_targets
            )
        record = {
            "epoch": float(epoch),
            "train_total": float(np.mean(totals)),
            "validation_rmse": validation_rmse,
        }
        for name, value in component_sums.items():
            record["train_{}".format(name)] = value / len(totals)
        history.append(record)
        if fixed_epochs is not None and epoch==total_epochs:
            best_loss=float('nan');best_epoch=epoch;best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        elif validation_rmse < best_loss:
            best_loss = validation_rmse
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        if epoch % config.lr_step_size == 0:
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = float(group["lr"]) * config.lr_gamma

    if best_state is None:
        raise RuntimeError("DGAT failed to produce a selected/fixed-epoch checkpoint")
    model.load_state_dict(best_state)
    model.to(resolved)
    return DGATFit(
        model=model,
        prepared=prepared,
        config=config,
        history=history,
        best_epoch=best_epoch,
        best_validation_rmse=best_loss,
    )


def _write_checkpoint(path: Path, fit: DGATFit) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.{}.tmp".format(path.name, os.getpid()))
    payload = {
        "schema": "hith_dgat_checkpoint_v1",
        "state_dict": {
            key: value.detach().cpu() for key, value in fit.model.state_dict().items()
        },
        "config": fit.config.to_dict(),
        "best_epoch": fit.best_epoch,
        "best_validation_rmse": fit.best_validation_rmse,
        "protein_ids": fit.prepared.protein_ids,
        "preprocessing_state": fit.rna_state,
        "rna_transform": fit.prepared.rna_state.manifest(),
        "graph_audit": fit.prepared.graph_audit,
        "source_model_file": str(DGAT_MODEL_FILE.resolve()),
    }
    try:
        torch.save(payload, str(temporary))
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def fit_predict(
    task: Any,
    config: Optional[DGATConfig] = None,
    device: Any = "cpu",
    checkpoint_path: Optional[Any] = None,
) -> DGATTaskResult:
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
        "method": "DGAT",
        "seed": frozen.seed,
        "best_epoch": fit.best_epoch,
        "best_validation_rmse": fit.best_validation_rmse,
        "target_coordinate": "outer_T_measured_finite_zscore_ddof0",
        "target_access_roles": ["train", "validation"],
        "evaluation_target_access": False,
        "rna_transform": fit.prepared.rna_state.manifest(),
        "graph": fit.prepared.graph_audit,
        "loss": "source_5term_weights_and_threshold_gates_with_masked_protein_RMSE",
        "memory_efficient_attention": "sequential_head_accumulation",
        "source_model_file": str(DGAT_MODEL_FILE.resolve()),
        "checkpoint_written": written is not None,
        "checkpoint_writable_from_fit": True,
    }
    return DGATTaskResult(
        fit=fit,
        evaluation_indices=fit.prepared.evaluation_indices.copy(),
        prediction_z=prediction,
        metadata=metadata,
        checkpoint_path=written,
    )


fit_predict_task = fit_predict
