"""Zero-library-safe, throughput-bounded STProtein runtime adapter.

The official graph model, loss, optimizer, seed, T-only preprocessing and
minimum-V checkpoint selector are unchanged. Runtime work is reduced by
building independent section graphs in a bounded CPU pool and by stopping
after a fixed number of V checks without an improvement instead of blindly
executing all 12,000 full-graph epochs.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import sparse

from . import stprotein as base


STProteinConfig = base.STProteinConfig
DEFAULT_CONFIG = base.DEFAULT_CONFIG
ZERO_LIBRARY_POLICY = "normalize_total_zero_rows_remain_zero_v1"
RUNTIME_OPTIMIZATION = "parallel_section_graph_v1+v_only_fixed_patience_early_stop_v1"
EARLY_STOP_MIN_EPOCHS = 200
EARLY_STOP_PATIENCE_CHECKS = 30
PROGRESS_EVERY_VALIDATIONS = 5
MAX_GRAPH_BUILD_WORKERS = 8


def _normalize_log1p_zero_safe(
    matrix: sparse.csr_matrix, target_sum: float
) -> sparse.csr_matrix:
    matrix = base._as_csr(matrix)
    libraries = np.asarray(matrix.sum(axis=1)).reshape(-1).astype(np.float64)
    if not np.isfinite(libraries).all() or np.any(libraries < 0):
        raise ValueError("RNA contains invalid libraries")
    scale = np.zeros(libraries.shape, dtype=np.float64)
    positive = libraries > 0
    scale[positive] = float(target_sum) / libraries[positive]
    result = sparse.diags(scale).dot(
        matrix.astype(np.float64, copy=False)
    ).tocsr()
    result.data = np.log1p(result.data)
    return result.astype(np.float32)


def _configured_threads() -> int:
    raw = os.environ.get(
        "EXTERNAL_CPU_THREADS", os.environ.get("OMP_NUM_THREADS", "1")
    )
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = 1
    return max(1, min(MAX_GRAPH_BUILD_WORKERS, value))


def _parallel_section_graph(
    coordinates: Any,
    features: Any,
    section_keys: Any,
    spatial_k: int = 3,
    feature_k: int = 20,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact base graph contract with independent sections built concurrently."""

    xy = np.asarray(coordinates, dtype=np.float64)
    x = np.asarray(features, dtype=np.float32)
    sections = np.asarray(section_keys).astype(str)
    if xy.ndim != 2 or xy.shape[1] < 2 or x.ndim != 2:
        raise ValueError("coordinates/features must be two-dimensional")
    if len(xy) != len(x) or len(sections) != len(x):
        raise ValueError("graph axes do not align")
    if not np.isfinite(xy[:, :2]).all() or not np.isfinite(x).all():
        raise ValueError("graph covariates contain NaN/Inf")
    ordered_sections = np.unique(sections)

    def build_one(section: str):
        global_indices = np.flatnonzero(sections == section).astype(np.int64)
        spatial_pairs = base._knn_pairs(
            xy[global_indices, :2], spatial_k, "euclidean"
        )
        feature_pairs = base._knn_pairs(
            x[global_indices], feature_k, "correlation"
        )
        return str(section), global_indices, spatial_pairs, feature_pairs

    workers = min(_configured_threads(), max(1, len(ordered_sections)))
    if workers == 1:
        built = [build_one(str(section)) for section in ordered_sections]
    else:
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="stprotein-graph"
        ) as pool:
            built = list(
                pool.map(build_one, [str(value) for value in ordered_sections])
            )

    all_pairs = set()
    section_audit = {}
    for section, global_indices, spatial_pairs, feature_pairs in built:
        for source, target in spatial_pairs + feature_pairs:
            all_pairs.add(
                (int(global_indices[source]), int(global_indices[target]))
            )
        section_audit[section] = {
            "nodes": int(len(global_indices)),
            "spatial_directed_edges": int(len(spatial_pairs)),
            "feature_directed_edges": int(len(feature_pairs)),
        }
    pairs = sorted(all_pairs)
    edge_index = (
        np.asarray(pairs, dtype=np.int64).T
        if pairs
        else np.empty((2, 0), dtype=np.int64)
    )
    if edge_index.size and np.any(
        sections[edge_index[0]] != sections[edge_index[1]]
    ):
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
        "runtime_graph_workers": int(workers),
        "runtime_graph_optimization": "independent_section_thread_pool",
    }
    return edge_index, audit


def prepare_task(task: Any, config: STProteinConfig = DEFAULT_CONFIG) -> Any:
    original_normalize = base._normalize_log1p
    original_graph = base.build_section_graph
    base._normalize_log1p = _normalize_log1p_zero_safe
    base.build_section_graph = _parallel_section_graph
    try:
        return base.prepare_task(task, config=config)
    finally:
        base._normalize_log1p = original_normalize
        base.build_section_graph = original_graph


def train_task(
    task: Any,
    config: STProteinConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    fixed_epochs: Optional[int] = None,
) -> Any:
    base._set_seed(config.seed)
    prepared = prepare_task(task, config=config)
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = base.build_model(
        prepared.x.shape[1], len(prepared.protein_ids)
    ).to(resolved)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    x = torch.as_tensor(prepared.x, dtype=torch.float32, device=resolved)
    edge = torch.as_tensor(
        prepared.edge_index, dtype=torch.long, device=resolved
    )
    train_indices = torch.as_tensor(
        prepared.train_targets.global_indices,
        dtype=torch.long,
        device=resolved,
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
    checks_without_improvement = 0
    validations = 0
    stopped_early = False
    history = []  # type: List[Dict[str, float]]

    total_epochs=int(fixed_epochs) if fixed_epochs is not None else config.max_epochs
    if total_epochs < 1:raise ValueError("fixed_epochs must be positive")
    for epoch in range(1, total_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        protein, reconstructed = model(x, edge)
        loss, parts = base.training_objective(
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

        validate = fixed_epochs is None and (
            epoch == 1
            or epoch == config.max_epochs
            or epoch % config.validation_interval == 0
        )
        if fixed_epochs is not None:
            history.append({"epoch":float(epoch),"train_total":float(loss.detach().cpu()),"train_protein_mse":float(parts["protein_mse"].detach().cpu()),"train_rna_reconstruction_mse":float(parts["rna_reconstruction_mse"].detach().cpu()),"validation_mse":float('nan')})
            if epoch==total_epochs:
                best_loss=float('nan');best_epoch=epoch;best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            continue
        if not validate:
            continue
        validations += 1
        validation_prediction = base.predict(
            model,
            prepared,
            prepared.validation_targets.global_indices,
            device=resolved,
        )
        validation_mse = base._masked_numpy_mse(
            validation_prediction, prepared.validation_targets
        )
        scalar_values = torch.stack(
            [
                loss.detach(),
                parts["protein_mse"].detach(),
                parts["rna_reconstruction_mse"].detach(),
            ]
        ).cpu().numpy()
        history.append(
            {
                "epoch": float(epoch),
                "train_total": float(scalar_values[0]),
                "train_protein_mse": float(scalar_values[1]),
                "train_rna_reconstruction_mse": float(scalar_values[2]),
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
            checks_without_improvement = 0
        else:
            checks_without_improvement += 1
        if validations == 1 or validations % PROGRESS_EVERY_VALIDATIONS == 0:
            print(
                "STPROTEIN_PROGRESS "
                + json.dumps(
                    {
                        "epoch": epoch,
                        "max_epochs": config.max_epochs,
                        "validation_checks": validations,
                        "checks_without_improvement": checks_without_improvement,
                        "best_epoch": best_epoch,
                        "best_validation_mse": best_loss,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        if (
            epoch >= EARLY_STOP_MIN_EPOCHS
            and checks_without_improvement >= EARLY_STOP_PATIENCE_CHECKS
        ):
            stopped_early = True
            break

    if best_state is None:
        raise RuntimeError("STProtein failed to produce a V-selected checkpoint")
    model.load_state_dict(best_state)
    model.to(resolved)
    fit = base.STProteinFit(
        model=model,
        prepared=prepared,
        config=config,
        history=history,
        best_epoch=best_epoch,
        best_validation_mse=best_loss,
    )
    fit.runtime_optimization = {
        "name": RUNTIME_OPTIMIZATION,
        "early_stop_min_epochs": EARLY_STOP_MIN_EPOCHS,
        "early_stop_patience_checks": EARLY_STOP_PATIENCE_CHECKS,
        "validation_checks": validations,
        "stopped_early": stopped_early,
        "last_epoch": int(history[-1]["epoch"]),
    }
    return fit


def fit_predict(
    task: Any,
    config: STProteinConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    checkpoint_path: Optional[Any] = None,
) -> Any:
    fit = train_task(task, config=config, device=device)
    prediction = base.predict(fit.model, fit.prepared, device=device)
    written = None
    if checkpoint_path is not None:
        base._write_checkpoint(checkpoint_path, fit)
        written = str(checkpoint_path)
    metadata = {
        "method": "STProtein",
        "seed": config.seed,
        "best_epoch": fit.best_epoch,
        "best_validation_mse": fit.best_validation_mse,
        "target_coordinate": "outer_T_measured_finite_zscore_ddof0",
        "target_access_roles": ["train", "validation"],
        "evaluation_target_access": False,
        "rna_transform": fit.prepared.rna_state.manifest(),
        "graph": fit.prepared.graph_audit,
        "source_model_file": str(base.STPROTEIN_MODEL_FILE.resolve()),
        "checkpoint_written": written is not None,
        "checkpoint_writable_from_fit": True,
        "runtime_adapter": "adapters.stprotein_zero_safe",
        "zero_library_policy": ZERO_LIBRARY_POLICY,
        "runtime_optimization": dict(fit.runtime_optimization),
    }
    return base.STProteinTaskResult(
        fit=fit,
        evaluation_indices=fit.prepared.evaluation_indices.copy(),
        prediction_z=prediction,
        metadata=metadata,
        checkpoint_path=written,
    )


fit_predict_task = fit_predict
