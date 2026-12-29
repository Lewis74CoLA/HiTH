from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

from .common import bytes_digest, digest


@dataclass(frozen=True)
class SpatialGraph:
    """A deterministic undirected, binary graph for one physical section."""

    coordinates: np.ndarray
    keys: np.ndarray
    edges: np.ndarray
    distances: np.ndarray
    k: int
    distance_threshold: float
    graph_hash: str
    diagnostics: dict[str, Any]

    @property
    def n_nodes(self) -> int:
        return int(len(self.keys))

    @property
    def n_edges(self) -> int:
        return int(len(self.edges))

    def adjacency(self, include_self: bool = False) -> sparse.csr_matrix:
        if not len(self.edges):
            matrix = sparse.csr_matrix((self.n_nodes, self.n_nodes), dtype=np.float64)
        else:
            row = np.concatenate((self.edges[:, 0], self.edges[:, 1]))
            col = np.concatenate((self.edges[:, 1], self.edges[:, 0]))
            matrix = sparse.csr_matrix((np.ones(len(row)), (row, col)),
                                       shape=(self.n_nodes, self.n_nodes), dtype=np.float64)
        if include_self:
            matrix = matrix + sparse.eye(self.n_nodes, format="csr")
            matrix.data[:] = 1.0
        return matrix

    def induced(self, mask: np.ndarray) -> tuple["SpatialGraph", np.ndarray]:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n_nodes,):
            raise ValueError("GRAPH_MASK_AXIS_MISMATCH")
        positions = np.flatnonzero(mask)
        remap = np.full(self.n_nodes, -1, dtype=np.int64)
        remap[positions] = np.arange(len(positions), dtype=np.int64)
        keep_edges = mask[self.edges[:, 0]] & mask[self.edges[:, 1]] if len(self.edges) else np.zeros(0, bool)
        edges = remap[self.edges[keep_edges]] if keep_edges.any() else np.empty((0, 2), np.int64)
        distances = self.distances[keep_edges]
        result = _materialize_graph(
            self.coordinates[positions], self.keys[positions], edges, distances,
            self.k, self.distance_threshold, source="INDUCED_COMMON_VALID_MASK",
        )
        return result, positions


def _materialize_graph(coordinates: np.ndarray, keys: np.ndarray, edges: np.ndarray,
                       distances: np.ndarray, k: int, threshold: float,
                       source: str) -> SpatialGraph:
    coordinates = np.asarray(coordinates, np.float64)
    keys = np.asarray(keys, str)
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    distances = np.asarray(distances, np.float64)
    if len(edges):
        order = np.lexsort((keys[edges[:, 1]], keys[edges[:, 0]]))
        edges, distances = edges[order], distances[order]
    adjacency = sparse.csr_matrix(
        (np.ones(2 * len(edges)),
         (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
        shape=(len(keys), len(keys)),
    ) if len(edges) else sparse.csr_matrix((len(keys), len(keys)))
    components = int(connected_components(adjacency, directed=False, return_labels=False)) if len(keys) else 0
    distance_summary = {
        "min": float(np.min(distances)) if len(distances) else None,
        "median": float(np.median(distances)) if len(distances) else None,
        "q95": float(np.quantile(distances, .95)) if len(distances) else None,
        "max": float(np.max(distances)) if len(distances) else None,
    }
    graph_hash = bytes_digest(keys.astype(str), coordinates.astype(np.float64), edges.astype(np.int64))
    diagnostics = {
        "graph_source": source,
        "weight_convention": "symmetric_binary_unstandardized",
        "self_edges": 0,
        "n_nodes": int(len(keys)),
        "n_edges": int(len(edges)),
        "connected_components": components,
        "distance_threshold": float(threshold),
        "edge_distance": distance_summary,
        "graph_hash": graph_hash,
    }
    return SpatialGraph(coordinates, keys, edges, distances, int(k), float(threshold),
                        graph_hash, diagnostics)


def build_symmetric_knn_graph(coordinates: np.ndarray, keys: np.ndarray, *, k: int = 6,
                              gap_multiplier: float = 3.0,
                              nearest_quantile: float = .99) -> SpatialGraph:
    """Build a reproducible symmetric kNN graph using coordinates only.

    Long edges are clipped at ``max(gap_multiplier * median(nearest_distance),
    q99(nearest_distance))``.  This is frozen independently of protein values
    and prevents obvious tissue-gap bridges while retaining isolated areas as
    explicit connected components.
    """

    coordinates = np.asarray(coordinates, dtype=np.float64)
    keys = np.asarray(keys, dtype=str)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) != len(keys):
        raise ValueError("COORDINATE_AXIS_MISMATCH")
    if len(keys) != len(set(keys.tolist())):
        raise ValueError("DUPLICATE_CANONICAL_SPOT_KEY")
    if not np.isfinite(coordinates).all():
        raise ValueError("NONFINITE_COORDINATES")
    if len(keys) < 2:
        return _materialize_graph(coordinates, keys, np.empty((0, 2), np.int64),
                                  np.empty(0), k, float("inf"), "SYMMETRIC_KNN")
    if np.unique(coordinates, axis=0).shape[0] != len(coordinates):
        raise ValueError("DUPLICATE_COORDINATE")
    effective_k = min(max(1, int(k)), len(keys) - 1)
    model = NearestNeighbors(n_neighbors=effective_k + 1, algorithm="auto")
    model.fit(coordinates)
    distances, neighbors = model.kneighbors(coordinates, return_distance=True)
    distances, neighbors = distances[:, 1:], neighbors[:, 1:]
    nearest = distances[:, 0]
    positive = nearest[nearest > 0]
    if not len(positive):
        raise ValueError("NO_POSITIVE_NEIGHBOR_DISTANCE")
    threshold = max(float(gap_multiplier) * float(np.median(positive)),
                    float(np.quantile(positive, nearest_quantile)))

    by_pair: dict[tuple[int, int], float] = {}
    for source in range(len(keys)):
        for target, distance in zip(neighbors[source], distances[source]):
            if not np.isfinite(distance) or distance <= 0 or distance > threshold:
                continue
            left, right = sorted((source, int(target)), key=lambda index: keys[index])
            pair = (left, right)
            by_pair[pair] = min(float(distance), by_pair.get(pair, float("inf")))
    pairs = sorted(by_pair, key=lambda pair: (keys[pair[0]], keys[pair[1]]))
    edges = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    edge_distances = np.asarray([by_pair[pair] for pair in pairs], dtype=np.float64)
    return _materialize_graph(coordinates, keys, edges, edge_distances,
                              effective_k, threshold, "SYMMETRIC_KNN")


def graph_contract() -> dict[str, Any]:
    return {
        "primary": {"kind": "symmetric_binary_knn", "k": 6},
        "sensitivity": {"kind": "symmetric_binary_knn", "k": 12},
        "gap_rule": "max(3*median_positive_nearest_distance,q99_positive_nearest_distance)",
        "normalization": "unstandardized symmetric binary weights",
        "graph_selection_uses_truth_or_prediction": False,
        "contract_hash": digest("spatial_graph_v1", 6, 12, 3.0, .99),
    }

