from __future__ import annotations
import hashlib, json, re
import numpy as np
from scipy import sparse
from typing import Any, Iterable, Sequence
from dataclasses import dataclass
ROLE_ORDER = ("train", "validation", "test")
TARGET_COORDINATE = "outer_T_measured_finite_zscore_ddof0"


@dataclass
class CanonicalTargets:
    """Protein values in the frozen outer-training evaluation coordinate."""

    z: np.ndarray
    mask: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    support: np.ndarray
    seen: np.ndarray
    reasons: tuple[str, ...]
    provenance: dict[str, Any]


@dataclass
class LoadedTask:
    """All method-independent inputs for one frozen outer task."""

    unit_id: str
    execution_key: str
    raw_rna: sparse.csr_matrix
    library_size: np.ndarray
    rna_ids: np.ndarray
    roles: np.ndarray
    coordinates: np.ndarray
    spot_ids: np.ndarray
    section_ids: np.ndarray
    dataset_ids: np.ndarray
    section_keys: np.ndarray
    biological_groups: np.ndarray
    fold_ids: np.ndarray
    protein_ids: np.ndarray
    protein_values: np.ndarray
    protein_mask: np.ndarray
    protein_zscore: np.ndarray
    protein_mean: np.ndarray
    protein_std: np.ndarray
    protein_support: np.ndarray
    protein_seen: np.ndarray
    protein_reasons: tuple[str, ...]
    provenance: dict[str, Any]

    @property
    def train(self) -> np.ndarray:
        return self.roles == "train"

    @property
    def validation(self) -> np.ndarray:
        return self.roles == "validation"

    @property
    def test(self) -> np.ndarray:
        return self.roles == "test"

    # Compatibility aliases for adapters which follow the completed B0 loader.
    @property
    def targets(self) -> np.ndarray:
        return self.protein_values

    @property
    def target_mask(self) -> np.ndarray:
        return self.protein_mask

    @property
    def target_z(self) -> np.ndarray:
        return self.protein_zscore


def _canonical_json_digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _array_digest(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    result = hashlib.sha256()
    result.update(str(array.dtype).encode("ascii"))
    result.update(str(array.shape).encode("ascii"))
    result.update(memoryview(array).cast("B"))
    return result.hexdigest()


def _identity_digest(values: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _normalized_identifier(value: Any) -> str:
    """The frozen feature-contract normalization: uppercase alphanumerics."""

    return "".join(character for character in str(value).upper() if character.isalnum())


def _canonical_protein_identifier(value: Any) -> str:
    """Normalize exact IDs and remove only frozen COMET channel suffixes.

    The suffix removal is a representation cleanup, not an alias lookup: the
    COMET canonical stores marker IDs as ``<marker> - <channel>_mean`` while the
    frozen protein vocabulary stores the exact marker portion.  No biological
    synonym, prefix, substring, or edit-distance matching is permitted.
    """

    normalized = _normalized_identifier(value)
    for suffix in ("TRITCMEAN", "FITCMEAN"):
        if normalized.endswith(suffix) and len(normalized) > len(suffix):
            return normalized[: -len(suffix)]
    return normalized


def canonical_train_only_zscore(
    values: np.ndarray,
    mask: np.ndarray,
    roles: Sequence[str] | np.ndarray,
    *,
    protein_ids: Sequence[str] | np.ndarray | None = None,
    observation_ids: Sequence[str] | np.ndarray | None = None,
) -> CanonicalTargets:
    """Fit the canonical protein scaler using measured training entries only."""

    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    roles = np.asarray(roles, dtype=str)
    if values.ndim != 2 or mask.shape != values.shape or len(roles) != len(values):
        raise ValueError("target_axis_mismatch")
    if set(np.unique(roles).tolist()) - set(ROLE_ORDER):
        raise ValueError(f"unknown_roles:{sorted(set(roles) - set(ROLE_ORDER))}")
    if np.any(mask & ~np.isfinite(values)):
        raise ValueError("measured_target_nonfinite")
    train = roles == "train"
    if not train.any():
        raise ValueError("empty_training_role")

    n_proteins = values.shape[1]
    mean = np.full(n_proteins, np.nan, dtype=np.float32)
    std = np.full(n_proteins, np.nan, dtype=np.float32)
    support = np.zeros(n_proteins, dtype=np.int64)
    seen = np.zeros(n_proteins, dtype=bool)
    z = np.zeros_like(values, dtype=np.float32)
    reasons: list[str] = []
    for protein in range(n_proteins):
        fit = train & mask[:, protein]
        support[protein] = int(fit.sum())
        if support[protein] == 0:
            reasons.append("NO_TRAIN_SUPPORT")
            continue
        observed_mean = float(np.mean(values[fit, protein]))
        observed_std = float(np.std(values[fit, protein], ddof=0))
        mean[protein] = observed_mean
        std[protein] = observed_std
        if not np.isfinite(observed_std) or observed_std <= 0:
            reasons.append("TRAIN_ZERO_VARIANCE")
            continue
        seen[protein] = True
        measured = mask[:, protein]
        z[measured, protein] = (
            values[measured, protein] - observed_mean
        ) / observed_std
        reasons.append("TRAINABLE")

    ids = (
        np.asarray(observation_ids, dtype=str)
        if observation_ids is not None
        else np.arange(len(values)).astype(str)
    )
    if len(ids) != len(values):
        raise ValueError("normalization_observation_id_length_mismatch")
    proteins = (
        np.asarray(protein_ids, dtype=str)
        if protein_ids is not None
        else np.arange(n_proteins).astype(str)
    )
    if len(proteins) != n_proteins:
        raise ValueError("normalization_protein_id_length_mismatch")
    provenance = {
        "schema": "canonical_outer_train_target_scaler_v1",
        "coordinate": TARGET_COORDINATE,
        "fit_role": "train",
        "fit_rule": "role == train AND measured mask AND finite target",
        "ddof": 0,
        "validation_used_for_fit": False,
        "test_used_for_fit": False,
        "role_counts": {role: int(np.sum(roles == role)) for role in ROLE_ORDER},
        "fit_observation_identity": _identity_digest(ids[train].tolist()),
        "protein_axis_identity": _identity_digest(proteins.tolist()),
        "support_sha256": _array_digest(support),
        "mean_sha256": _array_digest(mean),
        "std_sha256": _array_digest(std),
        "seen_sha256": _array_digest(seen),
    }
    return CanonicalTargets(
        z=z,
        mask=mask,
        mean=mean,
        std=std,
        support=support,
        seen=seen,
        reasons=tuple(reasons),
        provenance=provenance,
    )

