"""Spatial-only NicheTrans adapter for the frozen external-baseline tasks.

The primary NicheTrans baseline consumes RNA and an eight-slot spatial niche;
it does not consume images or cell-type annotations.  HVG selection and RNA
normalization are fitted from T only.  Neighbor indices are then constructed
target-free over all covariates in each physical section, so T/V/E may provide
context to one another but an index can never cross a section boundary.

Only T/V protein arrays are retained.  E rows are represented solely by their
indices, making the prediction interface independent of E protein values.
"""

from __future__ import annotations
import os
from pathlib import Path


import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .dpas_graph import (
    ROLE_EVALUATION,
    ROLE_ORDER,
    ROLE_TRAIN,
    ROLE_VALIDATION,
    SEED,
    RNAFeatureTransform,
    RoleTargets,
    _as_strings,
    _role_targets,
    _task_covariates,
    fit_rna_transform,
)


NICHTRANS_ROOT = Path(str(Path(os.environ.get("HITH_BASELINES","upstream")) / "NicheTrans"))
NEAREST_SLOTS = 4
NEXT_SLOTS = 4
TOTAL_NEIGHBOR_SLOTS = NEAREST_SLOTS + NEXT_SLOTS


@dataclass(frozen=True)
class NicheTransConfig:
    """Spatial-only upstream defaults with adjustable safe batch sizes."""

    n_top_genes: int = 3000
    target_sum: float = 1e4
    noise_rate: float = 0.5
    dropout_rate: float = 0.1
    learning_rate: float = 3e-4
    weight_decay: float = 5e-4
    max_epochs: int = 20
    batch_size: int = 32
    prediction_batch_size: int = 256
    lr_step_size: int = 20
    lr_gamma: float = 0.1
    neighbor_mask_probability: float = 0.3
    neighbor_keep_probability: float = 0.5
    seed: int = SEED

    def __post_init__(self) -> None:
        if self.n_top_genes < 1 or self.target_sum <= 0:
            raise ValueError("invalid RNA preprocessing configuration")
        if not 0 <= self.noise_rate < 1 or not 0 <= self.dropout_rate < 1:
            raise ValueError("dropout/noise rates must be in [0,1)")
        if self.learning_rate <= 0 or not math.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if self.weight_decay < 0 or self.max_epochs < 1:
            raise ValueError("invalid weight decay or epoch count")
        if self.batch_size < 2 or self.prediction_batch_size < 1:
            raise ValueError("training batch_size must be >=2 and prediction batch positive")
        if self.lr_step_size < 1 or not 0 < self.lr_gamma <= 1:
            raise ValueError("invalid learning-rate schedule")
        if not 0 <= self.neighbor_mask_probability <= 1:
            raise ValueError("neighbor_mask_probability must be in [0,1]")
        if not 0 <= self.neighbor_keep_probability <= 1:
            raise ValueError("neighbor_keep_probability must be in [0,1]")
        if self.seed != SEED:
            raise ValueError("the frozen execution seed is 23")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = NicheTransConfig()


@dataclass
class NicheNeighborIndex:
    """Global neighbor rows; -1 marks a zero-padded slot."""

    indices: np.ndarray
    valid_mask: np.ndarray
    distances: np.ndarray


def _section_neighbor_index(
    coordinates: Any,
    tie_ids: Sequence[str],
    *,
    nearest_slots: int = NEAREST_SLOTS,
    next_slots: int = NEXT_SLOTS,
) -> NicheNeighborIndex:
    coords = np.asarray(coordinates, dtype=np.float64)
    ids = _as_strings(tie_ids, "spot_ids")
    if coords.shape != (ids.size, 2) or not np.isfinite(coords).all():
        raise ValueError("coordinates and spot_ids must form a finite aligned [N,2] section")
    if nearest_slots != 4 or next_slots != 4:
        raise ValueError("the frozen NicheTrans contract requires nearest4 + next4")
    slots = int(nearest_slots + next_slots)
    n_nodes = ids.size
    indices = np.full((n_nodes, slots), -1, dtype=np.int64)
    valid = np.zeros((n_nodes, slots), dtype=bool)
    distances_out = np.full((n_nodes, slots), np.nan, dtype=np.float32)
    if n_nodes == 1:
        return NicheNeighborIndex(indices, valid, distances_out)

    count = min(n_nodes, slots + 2)
    knn = NearestNeighbors(n_neighbors=count, algorithm="auto", n_jobs=1).fit(coords)
    distances, candidates = knn.kneighbors(coords)
    wanted = min(slots, n_nodes - 1)
    for center in range(n_nodes):
        available = [
            (float(distance), str(ids[int(candidate)]), int(candidate))
            for distance, candidate in zip(distances[center], candidates[center])
            if int(candidate) != center
        ]
        available.sort(key=lambda item: (item[0], item[1], item[2]))
        if len(available) < wanted:
            full_distances, full_candidates = knn.kneighbors(
                coords[center : center + 1], n_neighbors=n_nodes
            )
            available = [
                (float(distance), str(ids[int(candidate)]), int(candidate))
                for distance, candidate in zip(full_distances[0], full_candidates[0])
                if int(candidate) != center
            ]
            available.sort(key=lambda item: (item[0], item[1], item[2]))
        for slot, (distance, _tie_id, candidate) in enumerate(available[:slots]):
            indices[center, slot] = candidate
            valid[center, slot] = True
            distances_out[center, slot] = np.float32(distance)
    return NicheNeighborIndex(indices, valid, distances_out)


def build_section_local_neighbors(
    coordinates: Any,
    spot_ids: Iterable[Any],
    section_keys: Iterable[Any],
) -> NicheNeighborIndex:
    """Create deterministic nearest4+next4 global indices inside sections."""

    coords = np.asarray(coordinates, dtype=np.float64)
    spots = _as_strings(spot_ids, "spot_ids")
    sections = _as_strings(section_keys, "section_keys")
    if coords.shape != (spots.size, 2) or sections.size != spots.size:
        raise ValueError("coordinates, spot_ids, and section_keys are not aligned")
    if not np.isfinite(coords).all():
        raise ValueError("coordinates contain NaN or Inf")

    n_rows = spots.size
    global_indices = np.full((n_rows, TOTAL_NEIGHBOR_SLOTS), -1, dtype=np.int64)
    global_valid = np.zeros((n_rows, TOTAL_NEIGHBOR_SLOTS), dtype=bool)
    global_distances = np.full((n_rows, TOTAL_NEIGHBOR_SLOTS), np.nan, dtype=np.float32)
    for section in np.unique(sections):
        rows = np.flatnonzero(sections == section).astype(np.int64)
        tie_ids = np.asarray(["%s::%s" % (section, spots[row]) for row in rows], dtype=str)
        local = _section_neighbor_index(coords[rows], tie_ids)
        global_valid[rows] = local.valid_mask
        global_distances[rows] = local.distances
        for local_center, global_center in enumerate(rows):
            valid = local.valid_mask[local_center]
            global_indices[global_center, valid] = rows[local.indices[local_center, valid]]
    return NicheNeighborIndex(global_indices, global_valid, global_distances)


def materialize_neighbors(expression: Any, neighbors: NicheNeighborIndex) -> np.ndarray:
    """Gather [N,8,G] neighbor RNA and fill absent slots with exact zeros."""

    values = np.asarray(expression, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("expression must be a finite [N,G] array")
    if neighbors.indices.shape != (values.shape[0], TOTAL_NEIGHBOR_SLOTS):
        raise ValueError("neighbor index does not align with expression")
    if neighbors.valid_mask.shape != neighbors.indices.shape:
        raise ValueError("neighbor validity mask shape mismatch")
    valid_indices = neighbors.indices[neighbors.valid_mask]
    if valid_indices.size and (
        int(valid_indices.min()) < 0 or int(valid_indices.max()) >= values.shape[0]
    ):
        raise ValueError("valid neighbor index is out of bounds")
    output = np.zeros(
        (values.shape[0], TOTAL_NEIGHBOR_SLOTS, values.shape[1]), dtype=np.float32
    )
    output[neighbors.valid_mask] = values[valid_indices]
    return output


@dataclass
class PreparedNicheTransTask:
    unit_id: str
    execution_key: str
    rna_transform: RNAFeatureTransform
    protein_ids: np.ndarray
    x: np.ndarray
    neighbor_index: NicheNeighborIndex
    section_keys: np.ndarray
    spot_ids: np.ndarray
    roles: np.ndarray
    train_targets: RoleTargets
    validation_targets: RoleTargets
    evaluation_indices: np.ndarray
    provenance: Dict[str, Any]

    @property
    def rna_dim(self) -> int:
        return int(self.x.shape[1])

    @property
    def protein_dim(self) -> int:
        return int(self.protein_ids.size)

    def neighbor_values(self) -> np.ndarray:
        return materialize_neighbors(self.x, self.neighbor_index)


@dataclass
class NicheTransFit:
    model: Any
    prepared: PreparedNicheTransTask
    config: NicheTransConfig
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_rmse: float


@dataclass
class NicheTransTaskResult:
    fit: NicheTransFit
    evaluation_indices: np.ndarray
    prediction_zscore: np.ndarray


def prepare_task(
    task: Any,
    *,
    n_top_genes: int = 3000,
    target_sum: float = 1e4,
    seed: int = SEED,
) -> PreparedNicheTransTask:
    """Prepare the primary spatial-only NicheTrans path from a LoadedTask."""

    data = _task_covariates(task)
    roles = data["roles"]
    train = roles == ROLE_TRAIN
    # The upstream spatial-only NicheTrans consumes log-normalized HVGs.  It
    # does not scale RNA or use PCA; those optional fit surfaces are explicitly
    # disabled rather than silently fitted on all rows.
    transform = fit_rna_transform(
        data["counts"],
        data["library"],
        data["rna_ids"],
        train,
        data["spot_ids"],
        n_top_genes=n_top_genes,
        target_sum=target_sum,
        scale=False,
        fit_pca=False,
        hvg_method="seurat_v3",
        seed=seed,
    )
    x = transform.transform_model(data["counts"], data["library"])
    neighbors = build_section_local_neighbors(
        data["coordinates"], data["spot_ids"], data["section_keys"]
    )
    train_targets = _role_targets(task, ROLE_TRAIN, roles, data["protein_ids"].size)
    validation_targets = _role_targets(
        task, ROLE_VALIDATION, roles, data["protein_ids"].size
    )
    evaluation_indices = np.flatnonzero(roles == ROLE_EVALUATION).astype(np.int64)
    provenance = {
        "schema": "nichetrans_spatial_only_adapter_v1",
        "seed": int(seed),
        "method": "NicheTrans",
        "variant": "spatial_only_no_image_no_cell_type",
        "graph_policy": "section_local_target_free_transductive",
        "role_context": "T_V_E_covariates_allowed_within_section",
        "cross_section_neighbors": False,
        "protein_used_for_neighbors": False,
        "neighbor_shape": ["N", TOTAL_NEIGHBOR_SLOTS],
        "neighbor_slots": {"nearest": NEAREST_SLOTS, "next": NEXT_SLOTS},
        "padding": "index_-1_and_zero_RNA",
        "rna_transform": transform.manifest(),
        "rna_scale_enabled": False,
        "rna_pca_enabled": False,
        "target_coordinate": "outer_T_measured_finite_zscore_ddof0",
        "target_access_roles": [ROLE_TRAIN, ROLE_VALIDATION],
        "evaluation_target_access": False,
        "training_centers": ROLE_TRAIN,
        "selection_centers": ROLE_VALIDATION,
        "prediction_centers": ROLE_EVALUATION,
        "protein_loss": "masked_mse",
    }
    return PreparedNicheTransTask(
        unit_id=str(getattr(task, "unit_id", "synthetic")),
        execution_key=str(getattr(task, "execution_key", getattr(task, "unit_id", "synthetic"))),
        rna_transform=transform,
        protein_ids=data["protein_ids"].copy(),
        x=x,
        neighbor_index=neighbors,
        section_keys=data["section_keys"].copy(),
        spot_ids=data["spot_ids"].copy(),
        roles=roles.copy(),
        train_targets=train_targets,
        validation_targets=validation_targets,
        evaluation_indices=evaluation_indices,
        provenance=provenance,
    )


def masked_mse(prediction: Any, target: Any, mask: Any) -> Any:
    """MSE over observed entries only; unmeasured placeholders are untouched."""

    import torch

    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction, target, and mask shapes differ")
    use = mask.to(device=prediction.device, dtype=torch.bool)
    if not bool(use.any().item()):
        raise ValueError("masked_mse received no observed entries")
    observed_target = target.to(device=prediction.device, dtype=prediction.dtype)[use]
    if not bool(torch.isfinite(observed_target).all().item()):
        raise ValueError("observed target contains NaN or Inf")
    difference = prediction[use] - observed_target
    return (difference * difference).mean()


def training_objective(
    prediction: Any,
    train_center_indices: Any,
    train_target: Any,
    train_target_mask: Any,
) -> Any:
    """NicheTrans protein loss restricted to explicitly supplied T centers."""

    import torch

    centers = torch.as_tensor(train_center_indices, dtype=torch.long, device=prediction.device)
    if centers.ndim != 1 or centers.numel() == 0:
        raise ValueError("at least one T center is required")
    selected = prediction.index_select(0, centers)
    target = torch.as_tensor(train_target, dtype=selected.dtype, device=selected.device)
    mask = torch.as_tensor(train_target_mask, dtype=torch.bool, device=selected.device)
    return masked_mse(selected, target, mask)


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
    """V-only checkpoint selection with deterministic earlier-epoch ties."""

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


def evaluation_inputs(prepared: PreparedNicheTransTask) -> Tuple[np.ndarray, np.ndarray]:
    """Return E center/neighbor covariates; no target parameter exists."""

    centers = prepared.evaluation_indices
    neighbors = materialize_neighbors(prepared.x, prepared.neighbor_index)
    return prepared.x[centers], neighbors[centers]


def build_official_model(
    rna_dim: int,
    protein_dim: int,
    *,
    noise_rate: float = 0.2,
    dropout_rate: float = 0.1,
    seed: int = SEED,
) -> Any:
    """Instantiate the unmodified upstream spatial-only ``NicheTrans`` model."""

    import torch

    if seed != SEED:
        raise ValueError("the frozen execution seed is 23")
    if int(rna_dim) < 1 or int(protein_dim) < 1:
        raise ValueError("rna_dim and protein_dim must be positive")
    if not NICHTRANS_ROOT.is_dir():
        raise FileNotFoundError(NICHTRANS_ROOT)
    root = str(NICHTRANS_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    torch.manual_seed(int(seed))
    from model.nicheTrans import NicheTrans  # type: ignore

    model = NicheTrans(
        source_length=int(rna_dim),
        target_length=int(protein_dim),
        noise_rate=float(noise_rate),
        dropout_rate=float(dropout_rate),
    )
    model.adapter_provenance = {
        "upstream_root": str(NICHTRANS_ROOT),
        "upstream_module": "model.nicheTrans.NicheTrans",
        "variant": "spatial_only",
        "seed": int(seed),
    }
    return model


def _set_torch_seed(seed: int) -> None:
    import torch

    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _batches(
    indices: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
    require_non_singleton: bool,
) -> List[np.ndarray]:
    order = np.asarray(indices, dtype=np.int64).copy()
    if shuffle:
        order = np.random.default_rng(seed).permutation(order)
    chunks = [order[start : start + batch_size] for start in range(0, order.size, batch_size)]
    if require_non_singleton and chunks and chunks[-1].size == 1:
        if len(chunks) == 1:
            raise ValueError("NicheTrans BatchNorm requires at least two T centers")
        chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
        chunks.pop()
    return chunks


def _neighbor_batch(
    x: Any,
    neighbor_indices: Any,
    neighbor_valid: Any,
    centers: Any,
) -> Any:
    selected_indices = neighbor_indices.index_select(0, centers)
    selected_valid = neighbor_valid.index_select(0, centers)
    safe = selected_indices.clamp_min(0)
    gathered = x[safe]
    return gathered * selected_valid.unsqueeze(-1).to(dtype=x.dtype)


def _predict_from_tensors(
    model: Any,
    x: Any,
    neighbor_indices: Any,
    neighbor_valid: Any,
    indices: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    import torch

    chunks: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in _batches(
            indices,
            batch_size,
            shuffle=False,
            seed=0,
            require_non_singleton=False,
        ):
            centers = torch.as_tensor(batch, dtype=torch.long, device=x.device)
            output = model(
                x.index_select(0, centers),
                _neighbor_batch(x, neighbor_indices, neighbor_valid, centers),
            )
            chunks.append(output.detach().cpu().numpy().astype(np.float32, copy=False))
    if not chunks:
        target_length = int(getattr(model, "target_length"))
        return np.empty((0, target_length), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def predict(
    model: Any,
    prepared: PreparedNicheTransTask,
    indices: Optional[Sequence[int]] = None,
    *,
    batch_size: int = 256,
    device: Any = "cpu",
) -> np.ndarray:
    """Predict requested centers from RNA/niche covariates; no target argument exists."""

    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    requested = (
        prepared.evaluation_indices.copy()
        if indices is None
        else np.asarray(indices, dtype=np.int64).reshape(-1)
    )
    if requested.size and (
        int(requested.min()) < 0 or int(requested.max()) >= prepared.x.shape[0]
    ):
        raise ValueError("prediction index is out of bounds")
    resolved_device = torch.device(device)
    model = model.to(resolved_device)
    x = torch.as_tensor(prepared.x, dtype=torch.float32, device=resolved_device)
    neighbor_indices = torch.as_tensor(
        prepared.neighbor_index.indices, dtype=torch.long, device=resolved_device
    )
    neighbor_valid = torch.as_tensor(
        prepared.neighbor_index.valid_mask, dtype=torch.bool, device=resolved_device
    )
    return _predict_from_tensors(
        model,
        x,
        neighbor_indices,
        neighbor_valid,
        requested,
        batch_size,
    )


def train_task(
    task: Any,
    config: NicheTransConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    fixed_epochs: Optional[int] = None,
) -> NicheTransFit:
    """Fit T centers with masked MSE and freeze the minimum-V-RMSE state."""

    import torch

    _set_torch_seed(config.seed)
    prepared = prepare_task(
        task,
        n_top_genes=config.n_top_genes,
        target_sum=config.target_sum,
        seed=config.seed,
    )
    prepared.provenance["training_config"] = config.to_dict()
    resolved_device = torch.device(device)
    model = build_official_model(
        prepared.rna_dim,
        prepared.protein_dim,
        noise_rate=config.noise_rate,
        dropout_rate=config.dropout_rate,
        seed=config.seed,
    ).to(resolved_device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma
    )
    x = torch.as_tensor(prepared.x, dtype=torch.float32, device=resolved_device)
    neighbor_indices = torch.as_tensor(
        prepared.neighbor_index.indices, dtype=torch.long, device=resolved_device
    )
    neighbor_valid = torch.as_tensor(
        prepared.neighbor_index.valid_mask, dtype=torch.bool, device=resolved_device
    )
    train_target = torch.as_tensor(
        prepared.train_targets.z, dtype=torch.float32, device=resolved_device
    )
    train_mask = torch.as_tensor(
        prepared.train_targets.mask, dtype=torch.bool, device=resolved_device
    )
    selector = BestValidationSelector()
    best_state = None
    history: List[Dict[str, float]] = []
    target_positions = np.arange(prepared.train_targets.global_indices.size, dtype=np.int64)

    total_epochs=int(fixed_epochs) if fixed_epochs is not None else config.max_epochs
    if total_epochs < 1:raise ValueError("fixed_epochs must be positive")
    for epoch in range(1, total_epochs + 1):
        model.train()
        train_total = 0.0
        steps = 0
        for positions in _batches(
            target_positions,
            config.batch_size,
            shuffle=True,
            seed=config.seed + epoch,
            require_non_singleton=True,
        ):
            position_tensor = torch.as_tensor(
                positions, dtype=torch.long, device=resolved_device
            )
            batch_mask = train_mask.index_select(0, position_tensor)
            if not bool(batch_mask.any().item()):
                continue
            global_centers = prepared.train_targets.global_indices[positions]
            centers = torch.as_tensor(
                global_centers, dtype=torch.long, device=resolved_device
            )
            neighbor_values = _neighbor_batch(
                x, neighbor_indices, neighbor_valid, centers
            )
            # Preserve upstream stochastic neighbor masking, now under seed 23.
            if float(torch.rand((), device=resolved_device).item()) < config.neighbor_mask_probability:
                keep = (
                    torch.rand(
                        (centers.numel(), TOTAL_NEIGHBOR_SLOTS, 1),
                        device=resolved_device,
                    )
                    < config.neighbor_keep_probability
                )
                neighbor_values = neighbor_values * keep.to(dtype=neighbor_values.dtype)
            prediction = model(x.index_select(0, centers), neighbor_values)
            loss = masked_mse(
                prediction,
                train_target.index_select(0, position_tensor),
                batch_mask,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_total += float(loss.detach().cpu())
            steps += 1
        if steps == 0:
            raise ValueError("no NicheTrans batch contained measured T targets")

        validation_rmse=float('nan')
        if fixed_epochs is None:
            validation_prediction = _predict_from_tensors(
                model, x, neighbor_indices, neighbor_valid,
                prepared.validation_targets.global_indices,
                config.prediction_batch_size,
            )
            validation_rmse = masked_rmse(
                validation_prediction, prepared.validation_targets.z,
                prepared.validation_targets.mask,
            )
        history.append(
            {
                "epoch": float(epoch),
                "train_masked_mse": train_total / steps,
                "validation_rmse": validation_rmse,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if fixed_epochs is not None and epoch==total_epochs:
            selector.best_epoch=epoch;selector.best_rmse=float('nan');best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        elif selector.update(epoch, validation_rmse):
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        scheduler.step()

    if best_state is None or selector.best_epoch is None:
        raise RuntimeError("NicheTrans failed to produce a selected/fixed-epoch checkpoint")
    model.load_state_dict(best_state)
    model.to(resolved_device)
    return NicheTransFit(
        model=model,
        prepared=prepared,
        config=config,
        history=history,
        best_epoch=selector.best_epoch,
        best_validation_rmse=selector.best_rmse,
    )


def fit_predict_task(
    task: Any,
    config: NicheTransConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
) -> NicheTransTaskResult:
    """Canonical worker interface: T-center fit, V select, E-center predict."""

    fit = train_task(task, config=config, device=device)
    prediction = predict(
        fit.model,
        fit.prepared,
        fit.prepared.evaluation_indices,
        batch_size=config.prediction_batch_size,
        device=device,
    )
    return NicheTransTaskResult(
        fit=fit,
        evaluation_indices=fit.prepared.evaluation_indices.copy(),
        prediction_zscore=prediction,
    )


# Concise alias for the later formal runner.
prepare = prepare_task


__all__ = [
    "SEED",
    "NicheTransConfig",
    "DEFAULT_CONFIG",
    "NEAREST_SLOTS",
    "NEXT_SLOTS",
    "TOTAL_NEIGHBOR_SLOTS",
    "NicheNeighborIndex",
    "PreparedNicheTransTask",
    "NicheTransFit",
    "NicheTransTaskResult",
    "BestValidationSelector",
    "build_section_local_neighbors",
    "materialize_neighbors",
    "prepare_task",
    "prepare",
    "masked_mse",
    "training_objective",
    "masked_rmse",
    "evaluation_inputs",
    "build_official_model",
    "train_task",
    "predict",
    "fit_predict_task",
]
