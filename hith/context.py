from __future__ import annotations
import numpy as np
from . import require
import hashlib; from typing import Any, Iterable
from dataclasses import dataclass, asdict
MIN_CONTEXT_VALIDATION_N=10

ALPHA_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)

KAPPA_GRID = (50, 150, 400, 1000)

def pearson(y: np.ndarray, prediction: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if len(y) < 2 or not np.isfinite(y).all() or not np.isfinite(prediction).all():
        return float("nan")
    if np.ptp(y) == 0 or np.ptp(prediction) == 0:
        return float("nan")
    return float(np.corrcoef(y, prediction)[0, 1])

@dataclass(frozen=True)
class AlphaChoice:
    selected_alpha: float
    selection_primary_metric: str
    selection_primary_score: float
    selection_secondary_score: float
    n_validation_observations: int
    target_variance: float
    n_unique_alpha_candidates: int
    fallback_used: bool
    fallback_reason: str
    fallback_source: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

def _candidate_scores(y: np.ndarray, image: np.ndarray, rna: np.ndarray,
                      grid: Iterable[float]) -> tuple[list[float], list[float], list[float]]:
    candidates = sorted(float(x) for x in grid)
    pcc, neg_mse = [], []
    for alpha in candidates:
        prediction = alpha * image + (1.0 - alpha) * rna
        pcc.append(pearson(y, prediction))
        neg_mse.append(-float(np.mean((np.asarray(y, float) - prediction) ** 2)))
    return candidates, pcc, neg_mse

def choose_protein_alpha(y: np.ndarray, image: np.ndarray, rna: np.ndarray,
                         grid: Iterable[float] = ALPHA_GRID) -> AlphaChoice:
    y, image, rna = (np.asarray(x, dtype=float).reshape(-1) for x in (y, image, rna))
    if not (len(y) == len(image) == len(rna)) or not len(y):
        raise ValueError("alpha_selector_axis_mismatch_or_empty")
    candidates, scores, secondary = _candidate_scores(y, image, rna, grid)
    finite = [index for index, value in enumerate(scores) if np.isfinite(value)]
    if finite:
        # candidates are sorted, so np.argmax preserves smaller-alpha ties.
        index = finite[int(np.argmax([scores[i] for i in finite]))]
        metric, primary = "PCC", scores[index]
    else:
        index = int(np.argmax(secondary))
        metric, primary = "NEG_VALIDATION_MSE_FALLBACK", float("nan")
    return AlphaChoice(candidates[index], metric, float(primary), float(secondary[index]), len(y),
                       float(np.var(y)), len(candidates), False, "", "")

def choose_context_alpha(y: np.ndarray, image: np.ndarray, rna: np.ndarray, global_choice: AlphaChoice,
                         grid: Iterable[float] = ALPHA_GRID,
                         minimum_n: int = MIN_CONTEXT_VALIDATION_N) -> AlphaChoice:
    y, image, rna = (np.asarray(x, dtype=float).reshape(-1) for x in (y, image, rna))
    reason = ""
    if len(y) < minimum_n:
        reason = "INSUFFICIENT_CONTEXT_VALIDATION_N_LT10"
    elif not np.isfinite(y).all() or float(np.var(y)) == 0.0:
        reason = "CONSTANT_OR_NONFINITE_CONTEXT_TARGET"
    else:
        candidates, scores, secondary = _candidate_scores(y, image, rna, grid)
        finite = [index for index, value in enumerate(scores) if np.isfinite(value)]
        if finite:
            index = finite[int(np.argmax([scores[i] for i in finite]))]
            return AlphaChoice(candidates[index], "PCC", float(scores[index]), float(secondary[index]), len(y),
                               float(np.var(y)), len(candidates), False, "", "")
        reason = "ALL_CONTEXT_PCC_NONFINITE"
    return AlphaChoice(global_choice.selected_alpha, "FALLBACK_TO_M1_ALPHA_P", float("nan"), float("nan"),
                       len(y), float(np.var(y)) if len(y) else float("nan"), len(tuple(grid)), True, reason, "M1_ALPHA_P")

def axis_hash(*arrays: np.ndarray) -> str:
    value = hashlib.sha256()
    for source in arrays:
        array = np.ascontiguousarray(source)
        value.update(str(array.dtype).encode("ascii"))
        value.update(str(array.shape).encode("ascii"))
        if array.dtype.kind in "OUS":
            value.update("\n".join(map(str, array.reshape(-1))).encode("utf-8"))
        else:
            value.update(memoryview(array).cast("B"))
    return value.hexdigest()

def _finite_macro(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(array[np.isfinite(array)].mean()) if np.isfinite(array).any() else float("nan")

def select_alpha_s3(
    y: np.ndarray,
    eligible: np.ndarray,
    validation: np.ndarray,
    test: np.ndarray,
    sections: np.ndarray,
    proteins: np.ndarray,
    rna_prediction: np.ndarray,
    image_prediction: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Apply the frozen ALPHA_S3 selector without exposing E labels.

    The canonical alpha chooser is called for every protein/context.  The
    support-aware shrinkage formula and kappa tie rule follow the canonical
    ``select_stabilized_alpha`` implementation, extended only for truly unseen
    test sections by the plan-mandated exact alpha_p fallback.
    """



    y = np.asarray(y, dtype=np.float64)
    eligible = np.asarray(eligible, bool)
    validation, test = np.asarray(validation, bool), np.asarray(test, bool)
    sections, proteins = np.asarray(sections, str), np.asarray(proteins, str)
    rna = np.asarray(rna_prediction, dtype=np.float64)
    image = np.asarray(image_prediction, dtype=np.float64)
    if not (y.shape == eligible.shape == rna.shape == image.shape):
        raise ValueError("ALPHA_S3_AXIS_MISMATCH")
    if np.any(validation & test):
        raise ValueError("ALPHA_S3_ROLE_OVERLAP")
    alpha_p: dict[int, Any] = {}
    for protein in range(y.shape[1]):
        use = validation & eligible[:, protein] & np.isfinite(rna[:, protein]) & np.isfinite(image[:, protein])
        if not use.any():
            # No legal validation labels means no data-selected alpha.  The
            # conservative image weight 0 is deterministic and is recorded as
            # an unsupported internal fallback, never as a Shared-alpha model.
            alpha_p[protein] = None
            continue
        alpha_p[protein] = choose_protein_alpha(y[use, protein], image[use, protein], rna[use, protein], ALPHA_GRID)

    validation_sections = sorted(set(sections[validation].tolist()))
    raw: dict[tuple[str, int], Any] = {}
    for section in validation_sections:
        section_rows = validation & (sections == section)
        n_s = int(section_rows.sum())
        for protein in range(y.shape[1]):
            global_choice = alpha_p[protein]
            if global_choice is None:
                raw[(section, protein)] = None
                continue
            use = section_rows & eligible[:, protein] & np.isfinite(rna[:, protein]) & np.isfinite(image[:, protein])
            if n_s < 10:
                raw[(section, protein)] = choose_context_alpha(
                    np.asarray([], dtype=float), np.asarray([], dtype=float), np.asarray([], dtype=float),
                    global_choice, ALPHA_GRID, minimum_n=10,
                )
            elif use.sum() < 2 or not np.isfinite(y[use, protein]).all() or np.ptp(y[use, protein]) == 0:
                raw[(section, protein)] = choose_context_alpha(
                    y[use, protein], image[use, protein], rna[use, protein], global_choice,
                    ALPHA_GRID, minimum_n=max(10, int(use.sum()) + 1),
                )
            else:
                # n_s is gated above at section-row grain.  minimum_n=2 here
                # prevents the canonical helper from silently redefining n_s
                # as per-protein observed-entry support.
                raw[(section, protein)] = choose_context_alpha(
                    y[use, protein], image[use, protein], rna[use, protein], global_choice,
                    ALPHA_GRID, minimum_n=2,
                )

    candidate_scores: dict[int, float] = {}
    for kappa in KAPPA_GRID:
        pccs: list[float] = []
        for section in validation_sections:
            section_rows = validation & (sections == section)
            n_s = int(section_rows.sum())
            for protein in range(y.shape[1]):
                base = alpha_p[protein]
                context = raw[(section, protein)]
                if base is None:
                    continue
                effective = 0.0 if context is None or context.fallback_used else n_s / (n_s + float(kappa))
                alpha = float(base.selected_alpha + effective * (context.selected_alpha - base.selected_alpha))
                use = section_rows & eligible[:, protein] & np.isfinite(rna[:, protein]) & np.isfinite(image[:, protein])
                if use.any():
                    prediction = alpha * image[use, protein] + (1.0 - alpha) * rna[use, protein]
                    pccs.append(pearson(y[use, protein], prediction))
        candidate_scores[int(kappa)] = _finite_macro(pccs)
    finite = {key: value for key, value in candidate_scores.items() if np.isfinite(value)}
    if finite:
        best = max(finite.values())
        tied = [key for key, value in finite.items() if abs(value - best) <= 1e-12]
        selected_kappa = max(tied)
        selection_status = "VALIDATION_SECTION_PROTEIN_MACRO_PCC"
    else:
        selected_kappa = max(KAPPA_GRID)
        selection_status = "ALL_PCC_UNDEFINED_LARGEST_KAPPA_FALLBACK"

    output = np.full_like(rna, np.nan, dtype=np.float32)
    records: list[dict[str, Any]] = []
    for section in sorted(set(sections[test].tolist())):
        rows = test & (sections == section)
        seen_on_validation = section in validation_sections
        n_s = int((validation & (sections == section)).sum())
        for protein in range(y.shape[1]):
            base = alpha_p[protein]
            if base is None:
                alpha_base = 0.0
                alpha_raw = 0.0
                effective = 0.0
                active = False
                why = "NO_LEGAL_VALIDATION_PROTEIN_SUPPORT_RNA_WEIGHT_1"
            elif not seen_on_validation:
                alpha_base = float(base.selected_alpha)
                alpha_raw = alpha_base
                effective = 0.0
                active = False
                why = "UNSEEN_TEST_CONTEXT_ALPHA_P_FALLBACK"
            else:
                context = raw[(section, protein)]
                alpha_base = float(base.selected_alpha)
                alpha_raw = float(context.selected_alpha)
                effective = 0.0 if context.fallback_used else n_s / (n_s + float(selected_kappa))
                active = not context.fallback_used and effective > 0
                why = "SECTION_ADAPTIVE_ACTIVE" if active else str(context.fallback_reason)
            alpha = float(np.clip(alpha_base + effective * (alpha_raw - alpha_base), 0.0, 1.0))
            output[rows, protein] = (alpha * image[rows, protein] + (1.0 - alpha) * rna[rows, protein]).astype(np.float32)
            records.append({
                "section_id": section, "protein_id": str(proteins[protein]), "alpha_p": alpha_base,
                "alpha_ps_raw": alpha_raw, "kappa": selected_kappa, "n_s": n_s,
                "effective_shrinkage": effective, "effective_weight": alpha,
                "section_adaptive_active": active, "why": why,
            })
    metadata = {
        "algorithm": "ALPHA_S3", "alpha_semantics": "IMAGE_WEIGHT",
        "selected_kappa": selected_kappa, "kappa_candidate_scores": candidate_scores,
        "kappa_selection_status": selection_status,
        "validation_only": True, "test_labels_seen_by_selector": False,
        "axis_hash": axis_hash(sections, proteins),
        "alpha_p_unsupported_proteins": int(sum(value is None for value in alpha_p.values())),
    }
    return output, records, metadata
