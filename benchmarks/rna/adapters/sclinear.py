"""Formal scLinear adapter for one frozen outer task.

This preserves the method's RNA SVD -> row-wise z-score -> linear regression
path while enforcing the benchmark split contract.  The SVD sees RNA from T
only during ``fit``; V/E RNA is transform-only; and each protein regression
sees only measured T labels in the canonical outer-T z-score coordinate.
"""

from __future__ import annotations
import os
from pathlib import Path


import hashlib
import json
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

if TYPE_CHECKING:
    from hith.data import LoadedTask


@dataclass(frozen=True)
class ScLinearConfig:
    """Frozen defaults for the formal scLinear execution path."""

    library_target: float = 10_000.0
    max_components: int = 300
    random_state: int = 23
    svd_n_iter: int = 5
    cpu_threads: int = 1


@dataclass
class ScLinearResult:
    """Predictions plus the compact, reproducible fitted model state."""

    prediction_z: np.ndarray
    evaluation_indices: np.ndarray
    evaluation_spot_ids: np.ndarray
    evaluation_section_keys: np.ndarray
    protein_ids: np.ndarray
    trained_protein_mask: np.ndarray
    usable_gene_indices: np.ndarray
    usable_gene_ids: np.ndarray
    svd_components: np.ndarray
    coefficients: np.ndarray
    intercepts: np.ndarray
    fit_ids: np.ndarray
    fit_ids_sha256: str
    config_hash: str
    fit_hash: str
    provenance: dict[str, Any]


def _json_hash(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    result = hashlib.sha256()
    result.update(str(array.dtype).encode("ascii"))
    result.update(str(array.shape).encode("ascii"))
    result.update(memoryview(array).cast("B"))
    return result.hexdigest()


def _ids_hash(values: np.ndarray) -> str:
    return hashlib.sha256("\n".join(np.asarray(values, dtype=str)).encode("utf-8")).hexdigest()


def _resolve_config(config: ScLinearConfig | Mapping[str, Any] | None) -> ScLinearConfig:
    if config is None:
        resolved = ScLinearConfig()
    elif isinstance(config, ScLinearConfig):
        resolved = config
    elif isinstance(config, Mapping):
        allowed = {field.name for field in fields(ScLinearConfig)}
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise ValueError(f"unknown_sclinear_config_fields:{unknown}")
        resolved = ScLinearConfig(**dict(config))
    else:
        raise TypeError("config_must_be_ScLinearConfig_mapping_or_none")
    if not np.isfinite(resolved.library_target) or resolved.library_target <= 0:
        raise ValueError("library_target_must_be_positive_finite")
    if resolved.max_components < 1:
        raise ValueError("max_components_must_be_positive")
    if resolved.svd_n_iter < 1:
        raise ValueError("svd_n_iter_must_be_positive")
    if not 1 <= resolved.cpu_threads <= 48:
        raise ValueError("cpu_threads_must_be_between_1_and_48")
    return resolved


def _validate_task(task: "LoadedTask") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = task.raw_rna
    if not sparse.issparse(raw) or raw.ndim != 2:
        raise ValueError("sclinear_requires_sparse_2d_raw_rna")
    raw = sparse.csr_matrix(raw, dtype=np.float32)
    n_observations, n_genes = raw.shape
    if n_observations < 1 or n_genes < 1:
        raise ValueError("sclinear_empty_rna_matrix")
    if not np.isfinite(raw.data).all() or np.any(raw.data < 0):
        raise ValueError("sclinear_raw_rna_invalid")

    roles = np.asarray(task.roles, dtype=str)
    if len(roles) != n_observations or set(np.unique(roles)) - {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("sclinear_role_axis_invalid")
    train, evaluation = roles == "train", roles == "test"
    if not train.any() or not evaluation.any():
        raise ValueError("sclinear_empty_train_or_evaluation_role")

    library = np.asarray(task.library_size, dtype=np.float32).reshape(-1)
    if len(library) != n_observations or not np.isfinite(library).all() or np.any(library <= 0):
        raise ValueError("sclinear_library_size_invalid")
    protein_z = np.asarray(task.protein_zscore, dtype=np.float32)
    protein_mask = np.asarray(task.protein_mask, dtype=bool)
    protein_ids = np.asarray(task.protein_ids, dtype=str)
    protein_seen = np.asarray(task.protein_seen, dtype=bool)
    expected = (n_observations, len(protein_ids))
    if protein_z.shape != expected or protein_mask.shape != expected:
        raise ValueError("sclinear_protein_matrix_axis_invalid")
    if len(protein_seen) != len(protein_ids):
        raise ValueError("sclinear_protein_seen_axis_invalid")
    if np.any(protein_mask & ~np.isfinite(protein_z)):
        raise ValueError("sclinear_measured_target_nonfinite")
    return roles, train, evaluation


def _log_library_normalize(
    raw: sparse.csr_matrix, library_size: np.ndarray, target: float
) -> sparse.csr_matrix:
    scale = (np.float32(target) / np.asarray(library_size, dtype=np.float32)).reshape(-1, 1)
    transformed = raw.multiply(scale).tocsr().astype(np.float32, copy=False)
    transformed.sum_duplicates()
    np.log1p(transformed.data, out=transformed.data)
    if not np.isfinite(transformed.data).all():
        raise ValueError("sclinear_log_normalized_rna_nonfinite")
    return transformed


def _row_zscore(values: np.ndarray) -> tuple[np.ndarray, int]:
    values = np.asarray(values, dtype=np.float32)
    row_mean = values.mean(axis=1, keepdims=True, dtype=np.float32)
    row_std = values.std(axis=1, keepdims=True, dtype=np.float32)
    zero = ~np.isfinite(row_std) | (row_std <= 0)
    safe_std = row_std.copy()
    safe_std[zero] = np.float32(1.0)
    result = ((values - row_mean) / safe_std).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("sclinear_row_zscore_nonfinite")
    return result, int(zero.sum())


def fit_predict(
    task: "LoadedTask", config: ScLinearConfig | Mapping[str, Any] | None = None
) -> ScLinearResult:
    """Fit on T and predict every E row in the complete frozen union order."""

    resolved = _resolve_config(config)
    roles, train, evaluation = _validate_task(task)
    raw = sparse.csr_matrix(task.raw_rna, dtype=np.float32)
    library = np.asarray(task.library_size, dtype=np.float32).reshape(-1)
    protein_z = np.asarray(task.protein_zscore, dtype=np.float32)
    protein_mask = np.asarray(task.protein_mask, dtype=bool)
    protein_seen = np.asarray(task.protein_seen, dtype=bool)
    protein_ids = np.asarray(task.protein_ids, dtype=str)
    rna_ids = np.asarray(task.rna_ids, dtype=str)
    if len(rna_ids) != raw.shape[1]:
        raise ValueError("sclinear_rna_id_axis_invalid")

    fit_ids = np.asarray(
        [
            f"{dataset}::{section}::{spot}"
            for dataset, section, spot in zip(
                np.asarray(task.dataset_ids, dtype=str)[train],
                np.asarray(task.section_ids, dtype=str)[train],
                np.asarray(task.spot_ids, dtype=str)[train],
            )
        ],
        dtype=str,
    )
    fit_ids_sha256 = _ids_hash(fit_ids)
    config_payload = asdict(resolved)
    config_hash = _json_hash(config_payload)

    with threadpool_limits(limits=resolved.cpu_threads):
        normalized = _log_library_normalize(raw, library, resolved.library_target)
        train_nonzero = np.asarray(normalized[train].getnnz(axis=0)).reshape(-1) > 0
        usable_gene_indices = np.flatnonzero(train_nonzero).astype(np.int64)
        if not len(usable_gene_indices):
            raise ValueError("sclinear_no_T_usable_genes")
        matrix = normalized[:, usable_gene_indices].tocsr()
        train_matrix = matrix[train]
        rank_ceiling = min(int(train.sum()), int(matrix.shape[1]))
        candidate_components = min(
            int(resolved.max_components), int(matrix.shape[1]), rank_ceiling
        )
        if candidate_components < 1:
            raise ValueError("sclinear_T_svd_not_feasible")

        svd = TruncatedSVD(
            n_components=candidate_components,
            algorithm="randomized",
            n_iter=resolved.svd_n_iter,
            random_state=resolved.random_state,
        )
        svd.fit(train_matrix)
        singular_values = np.asarray(svd.singular_values_, dtype=np.float64)
        tolerance = (
            np.finfo(np.float32).eps
            * max(train_matrix.shape)
            * max(float(singular_values.max(initial=0.0)), 1.0)
        )
        train_rank = int(np.sum(singular_values > tolerance))
        dimension = min(
            int(resolved.max_components), int(matrix.shape[1]), train_rank
        )
        if dimension < 1:
            raise ValueError("sclinear_T_svd_numerical_rank_zero")
        latent_raw = svd.transform(matrix)[:, :dimension].astype(np.float32, copy=False)
        latent, zero_variance_latent_rows = _row_zscore(latent_raw)
        svd_components = np.asarray(svd.components_[:dimension], dtype=np.float32)

        evaluation_indices = np.flatnonzero(evaluation).astype(np.int64)
        evaluation_latent = latent[evaluation]
        n_proteins = len(protein_ids)
        prediction = np.full(
            (int(evaluation.sum()), n_proteins), np.nan, dtype=np.float32
        )
        coefficients = np.full((n_proteins, dimension), np.nan, dtype=np.float32)
        intercepts = np.full(n_proteins, np.nan, dtype=np.float32)
        trained = np.zeros(n_proteins, dtype=bool)
        support = np.zeros(n_proteins, dtype=np.int64)
        protein_fit_ids_sha256: list[str | None] = [None] * n_proteins
        for protein in range(n_proteins):
            if not protein_seen[protein]:
                continue
            fit = train & protein_mask[:, protein]
            support[protein] = int(fit.sum())
            if support[protein] < 1:
                raise ValueError(
                    f"sclinear_train_seen_without_measured_T:{protein_ids[protein]}"
                )
            target = protein_z[fit, protein]
            if not np.isfinite(target).all():
                raise ValueError(
                    f"sclinear_nonfinite_measured_T_target:{protein_ids[protein]}"
                )
            protein_fit_ids_sha256[protein] = _ids_hash(
                fit_ids[protein_mask[train, protein]]
            )
            model = LinearRegression(fit_intercept=True, copy_X=True, n_jobs=1)
            model.fit(latent[fit], target)
            current = np.asarray(
                model.predict(evaluation_latent), dtype=np.float32
            ).reshape(-1)
            if not np.isfinite(current).all():
                raise ValueError(
                    f"sclinear_nonfinite_E_prediction:{protein_ids[protein]}"
                )
            prediction[:, protein] = current
            coefficients[protein] = np.asarray(model.coef_, dtype=np.float32).reshape(-1)
            intercepts[protein] = np.float32(model.intercept_)
            trained[protein] = True

    if not np.array_equal(trained, protein_seen):
        raise ValueError("sclinear_trained_head_set_mismatch")
    if not np.isfinite(prediction[:, trained]).all() or not np.isnan(
        prediction[:, ~trained]
    ).all():
        raise ValueError("sclinear_prediction_contract_invalid")

    usable_gene_ids = rna_ids[usable_gene_indices]
    evaluation_spot_ids = np.asarray(task.spot_ids, dtype=str)[evaluation]
    evaluation_section_keys = np.asarray(task.section_keys, dtype=str)[evaluation]
    components_hash = _array_hash(svd_components)
    coefficients_hash = _array_hash(coefficients)
    intercepts_hash = _array_hash(intercepts)
    fit_hash = _json_hash(
        {
            "adapter": "scLinear_T_only_SVD_masked_OLS_v1",
            "unit_id": str(task.unit_id),
            "config_hash": config_hash,
            "fit_ids_sha256": fit_ids_sha256,
            "usable_gene_ids_sha256": _ids_hash(usable_gene_ids),
            "svd_components_sha256": components_hash,
            "coefficients_sha256": coefficients_hash,
            "intercepts_sha256": intercepts_hash,
            "trained_protein_mask_sha256": _array_hash(trained),
            "protein_fit_ids_sha256": protein_fit_ids_sha256,
        }
    )
    provenance = {
        "schema": "external_sclinear_adapter_v1",
        "method": "scLinear",
        "source_repository": str(Path(os.environ.get("HITH_BASELINES","upstream")) / "scLinear"),
        "unit_id": str(task.unit_id),
        "execution_key": str(task.execution_key),
        "config": config_payload,
        "config_hash": config_hash,
        "cpu_threads": int(resolved.cpu_threads),
        "rna_preprocessing": {
            "input": "LoadedTask.raw_rna integer counts",
            "library_size_source": "LoadedTask.library_size",
            "library_target": float(resolved.library_target),
            "transform": "count/library_size*target then log1p",
            "usable_gene_rule": "nonzero in at least one T observation",
            "usable_gene_count": int(len(usable_gene_indices)),
        },
        "svd": {
            "implementation": "sklearn.decomposition.TruncatedSVD",
            "algorithm": "randomized",
            "fit_role": "train",
            "validation_fit_rows": 0,
            "evaluation_fit_rows": 0,
            "fit_observation_count": int(train.sum()),
            "fit_ids_sha256": fit_ids_sha256,
            "requested_max_components": int(resolved.max_components),
            "candidate_components": int(candidate_components),
            "T_numerical_rank": int(train_rank),
            "rank_tolerance": float(tolerance),
            "actual_components": int(dimension),
            "components_sha256": components_hash,
            "random_state": int(resolved.random_state),
            "n_iter": int(resolved.svd_n_iter),
            "query_policy": "V/E RNA transform only; never SVD fit",
        },
        "latent_row_zscore": {
            "axis": "components within observation",
            "zero_variance_policy": "std replaced by 1",
            "zero_variance_row_count": int(zero_variance_latent_rows),
        },
        "protein_regression": {
            "implementation": "sklearn.linear_model.LinearRegression",
            "target_coordinate": "LoadedTask canonical outer-T protein zscore",
            "fit_rule": "role == train AND protein_mask == True",
            "validation_labels_used": False,
            "evaluation_labels_used": False,
            "complete_union_width": int(len(protein_ids)),
            "trained_head_count": int(trained.sum()),
            "untrained_output": "NaN",
            "T_measured_support": support.tolist(),
            "T_measured_fit_ids_sha256": protein_fit_ids_sha256,
            "coefficients_sha256": coefficients_hash,
            "intercepts_sha256": intercepts_hash,
        },
        "role_counts": {
            role: int(np.sum(roles == role))
            for role in ("train", "validation", "test")
        },
        "evaluation_observation_count": int(evaluation.sum()),
        "fit_hash": fit_hash,
    }
    return ScLinearResult(
        prediction_z=prediction,
        evaluation_indices=evaluation_indices,
        evaluation_spot_ids=evaluation_spot_ids,
        evaluation_section_keys=evaluation_section_keys,
        protein_ids=protein_ids.copy(),
        trained_protein_mask=trained,
        usable_gene_indices=usable_gene_indices,
        usable_gene_ids=usable_gene_ids.copy(),
        svd_components=svd_components,
        coefficients=coefficients,
        intercepts=intercepts,
        fit_ids=fit_ids,
        fit_ids_sha256=fit_ids_sha256,
        config_hash=config_hash,
        fit_hash=fit_hash,
        provenance=provenance,
    )


__all__ = ["ScLinearConfig", "ScLinearResult", "fit_predict"]
