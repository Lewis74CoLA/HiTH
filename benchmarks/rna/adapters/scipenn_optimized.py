"""High-throughput, zero-library-safe sciPENN runtime adapter.

The frozen scientific model, objective, shuffle order, T-only preprocessing,
and exact frozen-V selector are reused.  This runtime adapter removes the
observed systems bottleneck by transforming RNA exactly once and, when safe,
keeping RNA/targets/masks resident on the single assigned GPU.

This module remains Python 3.7 compatible for the frozen ``scipenn`` env.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import scipenn as base
from . import scipenn_zero_safe as zero_safe


SciPENNConfig = base.SciPENNConfig
DEFAULT_CONFIG = base.DEFAULT_CONFIG
ZERO_LIBRARY_POLICY = zero_safe.ZERO_LIBRARY_POLICY
GPU_INPUT_CACHE_POLICY = {
    "mode": "auto_dense_resident_else_host_stream",
    "maximum_dense_rna_bytes": 8 * 2**30,
    "minimum_cuda_free_after_cache_bytes": 24 * 2**30,
    "target_and_mask_resident_only_when_rna_resident": True,
}
RUNTIME_OPTIMIZATION = (
    "one_T_fitted_whole_task_RNA_transform__single_device_resident_inputs__"
    "one_epoch_device_sync"
)


@dataclass
class PreparedSciPENNInput:
    state: Any
    transformed_rna: np.ndarray
    train_indices: np.ndarray
    validation_indices: np.ndarray
    evaluation_indices: np.ndarray


@dataclass
class SciPENNInputCache:
    mode: str
    transformed_rna: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    device: torch.device
    estimated_rna_bytes: int
    estimated_target_bytes: int
    free_before_bytes: Optional[int] = None
    free_after_estimate_bytes: Optional[int] = None
    resolution_reason: str = "unresolved"
    resident_rna: Optional[torch.Tensor] = None
    resident_target: Optional[torch.Tensor] = None
    resident_mask: Optional[torch.Tensor] = None


def _is_cuda_oom(error: BaseException) -> bool:
    text = str(error).lower()
    return "out of memory" in text and ("cuda" in text or "cudnn" in text)


def prepare_transformed_task(
    task: Any, config: SciPENNConfig = DEFAULT_CONFIG,
    batch_labels: Optional[Any] = None,
) -> PreparedSciPENNInput:
    matrix = base._as_csr(task.raw_rna)
    train, validation, evaluation = base._role_indices(task.roles, matrix.shape[0])
    labels = batch_labels
    if labels is None and hasattr(task, "section_keys"):
        labels = task.section_keys
    state = zero_safe.fit_rna_transform(
        matrix, task.roles, batch_labels=labels, config=config
    )
    transformed = np.ascontiguousarray(state.transform(matrix), dtype=np.float32)
    if transformed.shape != (matrix.shape[0], state.output_dim):
        raise ValueError("sciPENN transformed RNA shape mismatch")
    return PreparedSciPENNInput(
        state=state,
        transformed_rna=transformed,
        train_indices=train,
        validation_indices=validation,
        evaluation_indices=evaluation,
    )


def _resolve_cache(
    prepared: PreparedSciPENNInput,
    target: np.ndarray,
    mask: np.ndarray,
    device: Any,
    mode: str = "auto",
) -> SciPENNInputCache:
    if mode not in ("auto", "stream", "resident"):
        raise ValueError("sciPENN cache mode must be auto, stream, or resident")
    resolved = torch.device(device)
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        # torch 1.13 (the frozen sciPENN environment) does not accept the
        # index-less torch.device("cuda") in cuda.mem_get_info().  The worker
        # exposes exactly one physical GPU, so bind the logical current device
        # explicitly and use it consistently for the cache and model inputs.
        if resolved.index is None:
            resolved = torch.device("cuda", int(torch.cuda.current_device()))
    estimated_rna = int(prepared.transformed_rna.nbytes)
    estimated_target = int(target.nbytes + mask.nbytes)
    cache = SciPENNInputCache(
        mode="stream",
        transformed_rna=prepared.transformed_rna,
        target=target,
        mask=mask,
        device=resolved,
        estimated_rna_bytes=estimated_rna,
        estimated_target_bytes=estimated_target,
    )
    if mode == "stream":
        cache.resolution_reason = "forced_stream"
        return cache
    if resolved.type == "cuda":
        free, _total = torch.cuda.mem_get_info(resolved)
        cache.free_before_bytes = int(free)
        cache.free_after_estimate_bytes = int(
            free - estimated_rna - estimated_target
        )
        if mode == "auto" and estimated_rna > int(
            GPU_INPUT_CACHE_POLICY["maximum_dense_rna_bytes"]
        ):
            cache.resolution_reason = "dense_rna_exceeds_policy_cap"
            return cache
        if mode == "auto" and cache.free_after_estimate_bytes < int(
            GPU_INPUT_CACHE_POLICY["minimum_cuda_free_after_cache_bytes"]
        ):
            cache.resolution_reason = "cuda_free_after_cache_below_reserve"
            return cache
    try:
        cache.resident_rna = torch.from_numpy(prepared.transformed_rna).to(resolved)
        cache.resident_target = torch.from_numpy(
            np.ascontiguousarray(target, dtype=np.float32)
        ).to(resolved)
        cache.resident_mask = torch.from_numpy(
            np.ascontiguousarray(mask, dtype=np.bool_)
        ).to(resolved)
        cache.mode = "resident"
        cache.resolution_reason = (
            "forced_resident" if mode == "resident" else "auto_resident"
        )
        return cache
    except RuntimeError as error:
        cache.resident_rna = None
        cache.resident_target = None
        cache.resident_mask = None
        if mode != "auto" or resolved.type != "cuda" or not _is_cuda_oom(error):
            raise
        torch.cuda.empty_cache()
        cache.resolution_reason = "resident_allocation_oom_fallback_stream"
        return cache


def _row_index(indices: np.ndarray, cache: SciPENNInputCache) -> torch.Tensor:
    return torch.as_tensor(
        np.asarray(indices, dtype=np.int64), dtype=torch.long, device=cache.device
    )


def _batch_tensors(
    cache: SciPENNInputCache, indices: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = np.asarray(indices, dtype=np.int64)
    if cache.mode == "resident":
        if (
            cache.resident_rna is None
            or cache.resident_target is None
            or cache.resident_mask is None
        ):
            raise RuntimeError("sciPENN resident cache tensors are missing")
        index = _row_index(rows, cache)
        return (
            torch.index_select(cache.resident_rna, 0, index),
            torch.index_select(cache.resident_target, 0, index),
            torch.index_select(cache.resident_mask, 0, index),
        )
    return (
        torch.as_tensor(
            cache.transformed_rna[rows], dtype=torch.float32, device=cache.device
        ),
        torch.as_tensor(cache.target[rows], dtype=torch.float32, device=cache.device),
        torch.as_tensor(cache.mask[rows], dtype=torch.bool, device=cache.device),
    )


def _validation_loss(
    model: torch.nn.Module,
    cache: SciPENNInputCache,
    indices: np.ndarray,
    config: SciPENNConfig,
) -> float:
    model.eval()
    total = 0.0
    denominator = 0
    measured = 0
    sums = []  # type: List[torch.Tensor]
    with torch.no_grad():
        for batch in base._iter_batches(
            indices, config.prediction_batch_size, False, 0, False
        ):
            x, y, mask = _batch_tensors(cache, batch)
            mean, quantile = base._forward_predictions(model, x)
            if bool(mask.any().item()):
                values = base._loss_matrix(
                    mean, quantile, y, mask, config.quantiles
                )
                sums.append(values.sum().detach())
                measured += int(cache.mask[batch].sum())
            denominator += int(len(batch) * cache.target.shape[1])
    if measured == 0 or denominator == 0:
        raise ValueError("validation role has no measured protein entries")
    if sums:
        for scalar in torch.stack(sums).cpu():
            total += float(scalar)
    return total / denominator


def _train_prepared(
    prepared: PreparedSciPENNInput,
    protein_zscore: Any,
    protein_mask: Any,
    config: SciPENNConfig,
    cache: SciPENNInputCache,
) -> Any:
    n_rows = prepared.transformed_rna.shape[0]
    target, mask = base._target_arrays(protein_zscore, protein_mask, n_rows)
    train_indices = prepared.train_indices
    validation_indices = prepared.validation_indices
    if len(train_indices) < 2:
        raise ValueError("sciPENN training requires at least two T observations")
    if not len(validation_indices):
        raise ValueError("sciPENN V checkpoint selection requires validation rows")
    if not mask[train_indices].any() or not mask[validation_indices].any():
        raise ValueError("both T and V require measured protein entries")
    if not np.isfinite(target[train_indices][mask[train_indices]]).all():
        raise ValueError("measured T targets must be finite")
    if not np.isfinite(target[validation_indices][mask[validation_indices]]).all():
        raise ValueError("measured V targets must be finite")

    base.set_seed(config.seed)
    model = base.build_model(
        prepared.state.output_dim, target.shape[1], config=config
    ).to(cache.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = []  # type: List[Dict[str, float]]
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    patience_reference = float("inf")
    training_started = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss_scalars = []  # type: List[torch.Tensor]
        for batch in base._iter_batches(
            train_indices,
            config.batch_size,
            config.shuffle,
            config.seed + epoch,
            True,
        ):
            if not cache.mask[batch].any():
                continue
            x, y, batch_mask = _batch_tensors(cache, batch)
            optimizer.zero_grad()
            mean, quantile = base._forward_predictions(model, x)
            loss = base.masked_censored_loss(
                mean, quantile, y, batch_mask, config.quantiles
            )
            loss.backward()
            optimizer.step()
            loss_scalars.append(loss.detach())
        if not loss_scalars:
            raise ValueError("no sciPENN training batch contained a measured target")
        loss_values = torch.stack(loss_scalars).cpu()
        train_total = 0.0
        for scalar in loss_values:
            train_total += float(scalar)
        train_batches = len(loss_scalars)
        loss_scalars.clear()

        validation_loss = _validation_loss(
            model, cache, validation_indices, config
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_total / train_batches,
                "validation_loss": validation_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        meaningful = (
            not math.isfinite(patience_reference)
            or validation_loss < patience_reference / config.improvement_ratio
        )
        if meaningful:
            patience_reference = validation_loss
            stale = 0
        else:
            stale += 1
            if stale % config.decay_patience == 0:
                for group in optimizer.param_groups:
                    group["lr"] = float(group["lr"]) * config.decay_factor
        should_stop = stale >= config.patience
        if epoch == 1 or epoch % 10 == 0 or should_stop or epoch == config.max_epochs:
            print(
                "SCIPENN_PROGRESS "
                + json.dumps(
                    {
                        "batch_size": int(config.batch_size),
                        "best_epoch": int(best_epoch),
                        "best_validation_loss": float(best_loss),
                        "cache_mode": cache.mode,
                        "current_validation_loss": float(validation_loss),
                        "epoch": int(epoch),
                        "epoch_elapsed_seconds": float(
                            time.perf_counter() - epoch_started
                        ),
                        "max_epochs": int(config.max_epochs),
                        "stale": int(stale),
                        "total_elapsed_seconds": float(
                            time.perf_counter() - training_started
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        if should_stop:
            break

    if best_state is None:
        raise RuntimeError("sciPENN failed to produce a validation-selected state")
    model.load_state_dict(best_state)
    model.to(cache.device)
    fit = base.SciPENNFit(
        model=model,
        rna_state=prepared.state,
        config=config,
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        source_model_file=str(base.SCIPENN_MODEL_FILE.resolve()),
        source_loss_file=str(base.SCIPENN_LOSS_FILE.resolve()),
    )
    fit.runtime_cache_mode = cache.mode
    fit.runtime_cache_reason = cache.resolution_reason
    return fit


def _predict_cached(
    model: torch.nn.Module,
    cache: SciPENNInputCache,
    indices: Sequence[int],
    batch_size: int,
) -> np.ndarray:
    selected = np.asarray(indices, dtype=np.int64)
    model.eval()
    chunks = []  # type: List[np.ndarray]
    with torch.no_grad():
        for batch in base._iter_batches(selected, batch_size, False, 0, False):
            x, _target, _mask = _batch_tensors(cache, batch)
            mean, _quantile = base._forward_predictions(model, x)
            chunks.append(mean.detach().cpu().numpy().astype(np.float32, copy=False))
    if not chunks:
        n_proteins = int(model.mod2_out.MSE_layer.out_features)
        return np.empty((0, n_proteins), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def fit_predict(
    task: Any,
    config: SciPENNConfig = DEFAULT_CONFIG,
    device: Any = "cpu",
    batch_labels: Optional[Any] = None,
    _cache_mode: str = "auto",
) -> Any:
    prepared = prepare_transformed_task(
        task, config=config, batch_labels=batch_labels
    )
    target, mask = base._target_arrays(
        task.protein_zscore, task.protein_mask, prepared.transformed_rna.shape[0]
    )
    cache = _resolve_cache(prepared, target, mask, device, mode=_cache_mode)
    fit = _train_prepared(prepared, target, mask, config, cache)
    prediction = _predict_cached(
        fit.model,
        cache,
        prepared.evaluation_indices,
        config.prediction_batch_size,
    )
    result = base.SciPENNTaskResult(
        fit=fit,
        evaluation_indices=prepared.evaluation_indices.copy(),
        prediction_zscore=prediction,
    )
    result.metadata = {
        "runtime_adapter": "adapters.scipenn_optimized",
        "runtime_optimization": RUNTIME_OPTIMIZATION,
        "zero_library_policy": ZERO_LIBRARY_POLICY,
        "zero_training_libraries": int(prepared.state.zero_training_libraries),
        "input_cache_policy": dict(GPU_INPUT_CACHE_POLICY),
        "input_cache_mode": cache.mode,
        "input_cache_resolution_reason": cache.resolution_reason,
        "rna_dense_estimated_bytes": cache.estimated_rna_bytes,
        "target_dense_estimated_bytes": cache.estimated_target_bytes,
        "gpu_free_before_bytes": cache.free_before_bytes,
        "gpu_free_after_estimate_bytes": cache.free_after_estimate_bytes,
    }
    return result


fit_predict_task = fit_predict


def benchmark_batches(
    task: Any,
    batch_sizes: Sequence[int],
    device: Any = "cuda",
    warmup_steps: int = 2,
    measured_steps: int = 8,
    config: SciPENNConfig = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    """Benchmark formal train steps without touching runtime state."""

    if warmup_steps < 0 or measured_steps < 1:
        raise ValueError("invalid sciPENN benchmark step counts")
    candidates = [int(value) for value in batch_sizes]
    if not candidates or any(value < 2 for value in candidates):
        raise ValueError("sciPENN benchmark batches must be >=2")
    prepared = prepare_transformed_task(task, config=config)
    target, mask = base._target_arrays(
        task.protein_zscore, task.protein_mask, prepared.transformed_rna.shape[0]
    )
    cache = _resolve_cache(prepared, target, mask, device, mode="auto")
    results = []
    for batch_size in candidates:
        base.set_seed(config.seed)
        model = base.build_model(
            prepared.state.output_dim, target.shape[1], config=config
        ).to(cache.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        order = np.asarray(prepared.train_indices, dtype=np.int64)
        if len(order) < batch_size:
            batches = [order]
        else:
            batches = [
                order[start : start + batch_size]
                for start in range(0, len(order) - batch_size + 1, batch_size)
            ]
        required = warmup_steps + measured_steps
        if not batches:
            raise ValueError("sciPENN benchmark task has no train batch")
        trial = []
        peak = 0
        try:
            if cache.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(cache.device)
            model.train()
            for step in range(required):
                batch = batches[step % len(batches)]
                x, y, batch_mask = _batch_tensors(cache, batch)
                if cache.device.type == "cuda":
                    torch.cuda.synchronize(cache.device)
                started = time.perf_counter()
                optimizer.zero_grad()
                mean, quantile = base._forward_predictions(model, x)
                loss = base.masked_censored_loss(
                    mean, quantile, y, batch_mask, config.quantiles
                )
                loss.backward()
                optimizer.step()
                if cache.device.type == "cuda":
                    torch.cuda.synchronize(cache.device)
                elapsed = time.perf_counter() - started
                if step >= warmup_steps:
                    trial.append(elapsed)
            if cache.device.type == "cuda":
                peak = int(torch.cuda.max_memory_reserved(cache.device))
            seconds = float(sum(trial))
            results.append(
                {
                    "batch_size": int(batch_size),
                    "status": "PASS",
                    "measured_steps": int(measured_steps),
                    "seconds_per_step": seconds / measured_steps,
                    "examples_per_second": batch_size * measured_steps / seconds,
                    "peak_memory_reserved_bytes": peak,
                }
            )
        except RuntimeError as error:
            if cache.device.type != "cuda" or not _is_cuda_oom(error):
                raise
            torch.cuda.empty_cache()
            results.append(
                {"batch_size": int(batch_size), "status": "OOM", "error": str(error)}
            )
        finally:
            del optimizer
            del model
            if cache.device.type == "cuda":
                torch.cuda.empty_cache()
    return {
        "schema": "scipenn_batch_benchmark_v1",
        "cache_mode": cache.mode,
        "cache_reason": cache.resolution_reason,
        "rna_dense_estimated_bytes": cache.estimated_rna_bytes,
        "target_dense_estimated_bytes": cache.estimated_target_bytes,
        "trials": results,
    }


__all__ = [
    "DEFAULT_CONFIG", "GPU_INPUT_CACHE_POLICY", "RUNTIME_OPTIMIZATION",
    "SciPENNConfig", "ZERO_LIBRARY_POLICY", "benchmark_batches",
    "fit_predict", "fit_predict_task", "prepare_transformed_task",
]
