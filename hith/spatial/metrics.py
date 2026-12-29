from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.stats import rankdata

from .common import bytes_digest
from .graph import SpatialGraph


EPS = 1e-12
_CACHE_LIMIT = 72
_INDUCED_CACHE: "OrderedDict[tuple[str, str], tuple[SpatialGraph, np.ndarray]]" = OrderedDict()
_MULTISCALE_CACHE: "OrderedDict[str, tuple[sparse.csr_matrix, sparse.csr_matrix]]" = OrderedDict()
_EDGE_KEY_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()


def _bounded_put(cache: OrderedDict, key: Any, value: Any) -> Any:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _CACHE_LIMIT:
        cache.popitem(last=False)
    return value


def _induced_cached(graph: SpatialGraph, valid: np.ndarray) -> tuple[SpatialGraph, np.ndarray]:
    packed = np.packbits(np.asarray(valid, bool), bitorder="little")
    key = (graph.graph_hash, bytes_digest(packed, np.asarray([len(valid)], np.int64)))
    cached = _INDUCED_CACHE.get(key)
    if cached is not None:
        _INDUCED_CACHE.move_to_end(key)
        return cached
    return _bounded_put(_INDUCED_CACHE, key, graph.induced(valid))


def _multiscale_matrices(graph: SpatialGraph) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    cached = _MULTISCALE_CACHE.get(graph.graph_hash)
    if cached is not None:
        _MULTISCALE_CACHE.move_to_end(graph.graph_hash)
        return cached
    adjacency = graph.adjacency(include_self=True)
    two_hop = adjacency @ adjacency
    two_hop.data[:] = 1.0
    two_hop.eliminate_zeros()
    return _bounded_put(_MULTISCALE_CACHE, graph.graph_hash,
                        (adjacency, two_hop.tocsr()))


def _edge_keys(graph: SpatialGraph) -> np.ndarray:
    cached = _EDGE_KEY_CACHE.get(graph.graph_hash)
    if cached is not None:
        _EDGE_KEY_CACHE.move_to_end(graph.graph_hash)
        return cached
    value = np.asarray([f"{graph.keys[i]}->{graph.keys[j]}" for i, j in graph.edges])
    return _bounded_put(_EDGE_KEY_CACHE, graph.graph_hash, value)


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    left, right = np.asarray(left, float), np.asarray(right, float)
    if len(left) < 2 or not np.isfinite(left).all() or not np.isfinite(right).all():
        return float("nan")
    if np.ptp(left) <= EPS or np.ptp(right) <= EPS:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def moran_i(values: np.ndarray, edges: np.ndarray) -> float:
    """Global Moran's I for symmetric, binary, unstandardized weights."""

    values = np.asarray(values, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(values) < 3 or not len(edges) or not np.isfinite(values).all():
        return float("nan")
    centered = values - values.mean()
    denominator = float(centered @ centered)
    if denominator <= EPS:
        return float("nan")
    numerator = float(np.sum(centered[edges[:, 0]] * centered[edges[:, 1]]))
    return float(len(values) / len(edges) * numerator / denominator)


def geary_c(values: np.ndarray, edges: np.ndarray) -> float:
    """Global Geary's C for symmetric, binary, unstandardized weights."""

    values = np.asarray(values, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(values) < 3 or not len(edges) or not np.isfinite(values).all():
        return float("nan")
    centered = values - values.mean()
    denominator = float(centered @ centered)
    if denominator <= EPS:
        return float("nan")
    differences = values[edges[:, 0]] - values[edges[:, 1]]
    return float((len(values) - 1) / (2.0 * len(edges)) *
                 float(differences @ differences) / denominator)


def _stable_top_mask(values: np.ndarray, keys: np.ndarray, fraction: float) -> tuple[np.ndarray | None, dict[str, Any]]:
    values, keys = np.asarray(values, float), np.asarray(keys, str)
    n = len(values)
    k = max(1, int(math.ceil(fraction * n)))
    base = {"fraction": fraction, "n_valid": n, "k": k,
            "tie_rule": "descending_value_then_ascending_canonical_spot_key"}
    if n < max(10, int(math.ceil(2 / fraction))):
        return None, {**base, "status": "INSUFFICIENT_SPOT_SUPPORT"}
    if not np.isfinite(values).all() or np.ptp(values) <= EPS:
        return None, {**base, "status": "CONSTANT_OR_NONFINITE"}
    if np.nanmin(values) >= 0 and int(np.sum(values > 0)) < k:
        return None, {**base, "status": "INSUFFICIENT_POSITIVE_SUPPORT"}
    order = np.lexsort((keys, -values))
    selected = order[:k]
    mask = np.zeros(n, dtype=bool)
    mask[selected] = True
    boundary = float(values[order[k - 1]])
    tied = int(np.sum(np.isclose(values, boundary, rtol=0, atol=EPS)))
    return mask, {**base, "status": "PASS", "boundary_value": boundary,
                  "boundary_tie_count": tied}


def hotspot_iou(truth: np.ndarray, prediction: np.ndarray, keys: np.ndarray,
                fraction: float) -> tuple[float, dict[str, Any]]:
    true_mask, true_meta = _stable_top_mask(truth, keys, fraction)
    pred_mask, pred_meta = _stable_top_mask(prediction, keys, fraction)
    metadata = {"truth": true_meta, "prediction": pred_meta}
    if true_mask is None or pred_mask is None:
        metadata["status"] = "NOT_APPLICABLE"
        return float("nan"), metadata
    union = int(np.sum(true_mask | pred_mask))
    intersection = int(np.sum(true_mask & pred_mask))
    metadata.update({"status": "PASS", "intersection": intersection, "union": union})
    return float(intersection / union) if union else float("nan"), metadata


def _row_mean(matrix: sparse.csr_matrix, values: np.ndarray) -> np.ndarray:
    counts = np.asarray(matrix.sum(axis=1)).ravel()
    result = np.asarray(matrix @ values).ravel()
    return np.divide(result, counts, out=np.full(len(values), np.nan), where=counts > 0)


def multiscale_pcc(truth: np.ndarray, prediction: np.ndarray,
                   graph: SpatialGraph) -> dict[str, float]:
    adjacency, two_hop = _multiscale_matrices(graph)
    one_truth, one_pred = _row_mean(adjacency, truth), _row_mean(adjacency, prediction)
    two_truth, two_pred = _row_mean(two_hop, truth), _row_mean(two_hop, prediction)
    return {
        "Spatial_PCC_spot": pearson(truth, prediction),
        "Spatial_PCC_order1": pearson(one_truth, one_pred),
        "Spatial_PCC_order2": pearson(two_truth, two_pred),
    }


def edge_concordance(truth: np.ndarray, prediction: np.ndarray, graph: SpatialGraph) -> dict[str, Any]:
    if not graph.n_edges:
        return {"Edge_Gradient_PCC": np.nan, "Edge_Abs_Gradient_MAE": np.nan,
                "Edge_Boundary_IoU_20": np.nan, "edge_status": "NO_EDGES"}
    edge_keys = _edge_keys(graph)
    true_gradient = truth[graph.edges[:, 1]] - truth[graph.edges[:, 0]]
    pred_gradient = prediction[graph.edges[:, 1]] - prediction[graph.edges[:, 0]]
    boundary, boundary_meta = hotspot_iou(np.abs(true_gradient), np.abs(pred_gradient), edge_keys, .20)
    return {
        "Edge_Gradient_PCC": pearson(true_gradient, pred_gradient),
        "Edge_Abs_Gradient_MAE": float(np.mean(np.abs(np.abs(pred_gradient) - np.abs(true_gradient)))),
        "Edge_Boundary_IoU_20": boundary,
        "edge_status": "PASS",
        "edge_boundary_status": boundary_meta.get("status", "NOT_APPLICABLE"),
    }


def residual_permutation_evidence(residual: np.ndarray, edges: np.ndarray, *,
                                  permutations: int, seed: int) -> dict[str, Any]:
    observed = moran_i(residual, edges)
    expectation = -1.0 / (len(residual) - 1) if len(residual) > 1 else np.nan
    if permutations <= 0 or not np.isfinite(observed):
        return {"Residual_Moran_permutation_p": np.nan,
                "Residual_Moran_permutations": 0,
                "Residual_Moran_permutation_status": "NOT_RUN_DESCRIPTIVE_ONLY"}
    rng = np.random.default_rng(seed)
    simulated = np.asarray([moran_i(rng.permutation(residual), edges)
                            for _ in range(int(permutations))])
    valid = simulated[np.isfinite(simulated)]
    if not len(valid):
        return {"Residual_Moran_permutation_p": np.nan,
                "Residual_Moran_permutations": int(permutations),
                "Residual_Moran_permutation_status": "FAILED_NO_FINITE_PERMUTATION"}
    p_value = (1 + int(np.sum(np.abs(valid - expectation) >= abs(observed - expectation)))) / (len(valid) + 1)
    return {"Residual_Moran_permutation_p": float(p_value),
            "Residual_Moran_permutations": int(len(valid)),
            "Residual_Moran_permutation_status": "PASS_CONDITIONAL_DESCRIPTIVE_EVIDENCE"}


def _regular_grid(values: np.ndarray, coordinates: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
    coordinates = np.asarray(coordinates, float)
    xs, x_inverse = np.unique(coordinates[:, 0], return_inverse=True)
    ys, y_inverse = np.unique(coordinates[:, 1], return_inverse=True)
    shape = (len(ys), len(xs))
    if shape[0] * shape[1] != len(values):
        return None, {"status": "SSIM_NOT_APPLICABLE", "reason": "INCOMPLETE_OR_IRREGULAR_GRID"}
    if min(shape) < 3:
        return None, {"status": "SSIM_NOT_APPLICABLE", "reason": "GRID_TOO_SMALL"}
    pairs = np.stack((y_inverse, x_inverse), axis=1)
    if np.unique(pairs, axis=0).shape[0] != len(values):
        return None, {"status": "SSIM_NOT_APPLICABLE", "reason": "DUPLICATE_GRID_CELL"}
    for levels in (xs, ys):
        spacing = np.diff(levels)
        if len(spacing) and (np.min(spacing) <= 0 or np.std(spacing) / np.mean(spacing) > 1e-6):
            return None, {"status": "SSIM_NOT_APPLICABLE", "reason": "NONUNIFORM_GRID_SPACING"}
    grid = np.empty(shape, dtype=np.float64)
    grid[y_inverse, x_inverse] = values
    return grid, {"status": "PASS", "shape": list(shape), "interpolation": False}


def conditional_ssim(truth: np.ndarray, prediction: np.ndarray,
                     coordinates: np.ndarray) -> tuple[float, dict[str, Any]]:
    truth_grid, metadata = _regular_grid(truth, coordinates)
    if truth_grid is None:
        return float("nan"), metadata
    pred_grid, pred_meta = _regular_grid(prediction, coordinates)
    if pred_grid is None or pred_grid.shape != truth_grid.shape:
        return float("nan"), pred_meta
    from skimage.metrics import structural_similarity
    smallest = min(truth_grid.shape)
    window = min(7, smallest if smallest % 2 else smallest - 1)
    if window < 3:
        return float("nan"), {"status": "SSIM_NOT_APPLICABLE", "reason": "GRID_TOO_SMALL"}
    low = float(min(np.min(truth_grid), np.min(pred_grid)))
    high = float(max(np.max(truth_grid), np.max(pred_grid)))
    if high - low <= EPS:
        return float("nan"), {"status": "SSIM_NOT_APPLICABLE", "reason": "CONSTANT_COMMON_RANGE"}
    value = structural_similarity(truth_grid, pred_grid, data_range=high - low, win_size=window)
    return float(value), {**metadata, "win_size": window,
                          "data_range_rule": "common_truth_prediction_range"}


def evaluate_protein(truth: np.ndarray, prediction: np.ndarray, truth_mask: np.ndarray,
                     graph: SpatialGraph, *, permutations: int = 0,
                     permutation_seed: int = 1729) -> dict[str, Any]:
    """Evaluate one protein on one model-specific common valid node/edge set."""

    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    truth_mask = np.asarray(truth_mask, bool)
    if not (truth.shape == prediction.shape == truth_mask.shape == (graph.n_nodes,)):
        raise ValueError("PROTEIN_GRAPH_AXIS_MISMATCH")
    valid = truth_mask & np.isfinite(truth) & np.isfinite(prediction)
    subgraph, positions = _induced_cached(graph, valid)
    y, p = truth[positions], prediction[positions]
    base: dict[str, Any] = {
        "n_section_spots": graph.n_nodes,
        "n_valid_spots": int(len(positions)),
        "valid_coverage": float(len(positions) / graph.n_nodes) if graph.n_nodes else 0.0,
        "valid_spot_hash": bytes_digest(graph.keys[positions].astype(str)),
        "n_common_edges": subgraph.n_edges,
        "graph_hash_full": graph.graph_hash,
        "graph_hash_common_mask": subgraph.graph_hash,
    }
    if len(positions) < 3 or subgraph.n_edges == 0:
        return {**base, "metric_status": "NOT_EVALUABLE_INSUFFICIENT_COMMON_GRAPH"}
    if np.ptp(y) <= EPS:
        return {**base, "metric_status": "NOT_EVALUABLE_CONSTANT_TRUTH"}
    if np.ptp(p) <= EPS:
        return {**base, "metric_status": "NOT_EVALUABLE_CONSTANT_PREDICTION"}
    true_moran, pred_moran = moran_i(y, subgraph.edges), moran_i(p, subgraph.edges)
    true_geary, pred_geary = geary_c(y, subgraph.edges), geary_c(p, subgraph.edges)
    residual = p - y
    residual_moran = moran_i(residual, subgraph.edges)
    expectation = -1.0 / (len(y) - 1)
    hot20, hot20_meta = hotspot_iou(y, p, subgraph.keys, .20)
    hot10, hot10_meta = hotspot_iou(y, p, subgraph.keys, .10)
    error = p - y
    result = {
        **base,
        "metric_status": "PASS",
        "PCC": pearson(y, p),
        "Spearman": pearson(rankdata(y), rankdata(p)),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAE": float(np.mean(np.abs(error))),
        "Moran_I_true": true_moran,
        "Moran_I_pred": pred_moran,
        "Delta_Moran_I": pred_moran - true_moran,
        "Abs_Delta_Moran_I": abs(pred_moran - true_moran),
        "Geary_C_true": true_geary,
        "Geary_C_pred": pred_geary,
        "Delta_Geary_C": pred_geary - true_geary,
        "Abs_Delta_Geary_C": abs(pred_geary - true_geary),
        "Residual_Moran_I": residual_moran,
        "Residual_Moran_random_expectation": expectation,
        "Residual_Moran_deviation": residual_moran - expectation,
        "Hotspot_IoU_20": hot20,
        "Hotspot_IoU_10": hot10,
        "Hotspot_IoU_20_status": hot20_meta.get("status", "NOT_APPLICABLE"),
        "Hotspot_IoU_10_status": hot10_meta.get("status", "NOT_APPLICABLE"),
        **edge_concordance(y, p, subgraph),
        **multiscale_pcc(y, p, subgraph),
    }
    ssim, ssim_meta = conditional_ssim(y, p, subgraph.coordinates)
    result.update({"SSIM": ssim, "SSIM_status": ssim_meta.get("status", "SSIM_NOT_APPLICABLE"),
                   "SSIM_reason": ssim_meta.get("reason", "")})
    result.update(residual_permutation_evidence(
        residual, subgraph.edges, permutations=permutations, seed=permutation_seed))
    return result


def evaluate_autocorrelation_only(truth: np.ndarray, prediction: np.ndarray,
                                  truth_mask: np.ndarray,
                                  graph: SpatialGraph) -> dict[str, float]:
    """Exact Moran/Geary sensitivity path without unused full-metric work."""
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    truth_mask = np.asarray(truth_mask, bool)
    if not (truth.shape == prediction.shape == truth_mask.shape == (graph.n_nodes,)):
        raise ValueError("PROTEIN_GRAPH_AXIS_MISMATCH")
    valid = truth_mask & np.isfinite(truth) & np.isfinite(prediction)
    subgraph, positions = _induced_cached(graph, valid)
    y, p = truth[positions], prediction[positions]
    if len(positions) < 3 or subgraph.n_edges == 0 or np.ptp(y) <= EPS or np.ptp(p) <= EPS:
        return {"Moran_I_true": np.nan, "Moran_I_pred": np.nan,
                "Abs_Delta_Moran_I": np.nan, "Geary_C_true": np.nan,
                "Geary_C_pred": np.nan, "Abs_Delta_Geary_C": np.nan}
    true_moran, pred_moran = moran_i(y, subgraph.edges), moran_i(p, subgraph.edges)
    true_geary, pred_geary = geary_c(y, subgraph.edges), geary_c(p, subgraph.edges)
    return {
        "Moran_I_true": true_moran, "Moran_I_pred": pred_moran,
        "Abs_Delta_Moran_I": abs(pred_moran - true_moran),
        "Geary_C_true": true_geary, "Geary_C_pred": pred_geary,
        "Abs_Delta_Geary_C": abs(pred_geary - true_geary),
    }


def evaluate_pair_on_common_mask(truth: np.ndarray, prediction_a: np.ndarray,
                                 prediction_b: np.ndarray, truth_mask: np.ndarray,
                                 graph: SpatialGraph) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recompute a model pair on an exact common mask before taking deltas."""

    common = (np.asarray(truth_mask, bool) & np.isfinite(truth) &
              np.isfinite(prediction_a) & np.isfinite(prediction_b))
    return (
        evaluate_protein(truth, prediction_a, common, graph),
        evaluate_protein(truth, prediction_b, common, graph),
    )
