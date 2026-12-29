from __future__ import annotations
import numpy as np
from . import require
from typing import Any
from scipy import sparse

SEED = 23

class FeatureMap:
    n_components: int
    model_bytes: int

    def transform(self, x: np.ndarray, runtime: CudaRuntime):
        raise NotImplementedError

def _transformed_parts(mapper: FeatureMap, x: np.ndarray, indices: np.ndarray, runtime: CudaRuntime):
    """Yield CUDA features, splitting only after an actual CUDA OOM."""
    queue = [part for part in runtime.chunks(indices, mapper.n_components, x.shape[1])]
    while queue:
        part = queue.pop(0)
        try:
            yield part, mapper.transform(x[part], runtime)
        except runtime.torch.cuda.OutOfMemoryError:
            runtime.cleanup()
            if len(part) <= 128:
                raise
            middle = len(part) // 2
            runtime.oom_events.append({"rows_before": len(part), "rows_after": [middle, len(part) - middle],
                                       "components": mapper.n_components})
            queue[0:0] = [part[:middle], part[middle:]]

class NystromMap(FeatureMap):
    def __init__(self, landmarks: Any, normalization: Any, gamma: float, allocation: dict[str, int]):
        self.landmarks = landmarks
        self.normalization = normalization
        self.gamma = float(gamma)
        self.allocation = allocation
        self.n_components = int(landmarks.shape[0])
        self.model_bytes = int((landmarks.numel() + normalization.numel()) * 4)

    def transform(self, x: np.ndarray, runtime: CudaRuntime):
        torch = runtime.torch
        value = torch.as_tensor(np.asarray(x, np.float32), device=runtime.device)
        # Squared distances without materializing a third axis.
        distances = value.square().sum(1, keepdim=True)
        distances = distances + self.landmarks.square().sum(1).unsqueeze(0)
        distances.addmm_(value, self.landmarks.T, beta=1.0, alpha=-2.0)
        distances.clamp_(min=0).mul_(-self.gamma).exp_()
        return distances @ self.normalization

def _balanced_allocation(domains: np.ndarray, total: int) -> dict[str, int]:
    names, counts = np.unique(domains.astype(str), return_counts=True)
    total = min(int(total), int(counts.sum()))
    if total < len(names):
        raise RuntimeError(f"n_components_lt_domain_count:{total}:{len(names)}")
    weights = np.sqrt(counts.astype(float))
    ideal = total * weights / weights.sum()
    allocation = np.minimum(np.floor(ideal).astype(int), counts)
    allocation[allocation == 0] = 1
    while allocation.sum() < total:
        eligible = np.flatnonzero(allocation < counts)
        allocation[eligible[int(np.argmax(ideal[eligible] - allocation[eligible]))]] += 1
    while allocation.sum() > total:
        eligible = np.flatnonzero(allocation > 1)
        allocation[eligible[int(np.argmax(allocation[eligible] - ideal[eligible]))]] -= 1
    return {str(name): int(value) for name, value in zip(names, allocation)}

def _landmarks(domains: np.ndarray, count: int, balanced: bool) -> tuple[np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(SEED)
    count = min(int(count), len(domains))
    if not balanced:
        selected = np.sort(rng.choice(len(domains), count, replace=False))
        return selected, {str(name): int(np.sum(domains[selected].astype(str) == str(name)))
                          for name in sorted(set(domains.astype(str)))}
    allocation = _balanced_allocation(domains, count)
    parts = []
    for domain, number in allocation.items():
        available = np.flatnonzero(domains.astype(str) == domain)
        parts.append(rng.choice(available, number, replace=False))
    return np.sort(np.concatenate(parts)), allocation

def fit_nystrom(x_train: np.ndarray, domains: np.ndarray, gamma: float, components: int,
                 runtime: CudaRuntime, balanced: bool = True) -> NystromMap:
    torch = runtime.torch
    indices, allocation = _landmarks(domains, components, balanced)
    landmarks = torch.as_tensor(np.asarray(x_train[indices], np.float32), device=runtime.device)
    distances = landmarks.square().sum(1, keepdim=True)
    distances = distances + landmarks.square().sum(1).unsqueeze(0)
    distances.addmm_(landmarks, landmarks.T, beta=1.0, alpha=-2.0)
    basis = distances.clamp_(min=0).mul_(-float(gamma)).exp_()
    values, vectors = torch.linalg.eigh(basis)
    values.clamp_(min=1e-6)
    normalization = (vectors * values.rsqrt().unsqueeze(0)) @ vectors.T
    del distances, basis, values, vectors
    return NystromMap(landmarks, normalization, gamma, allocation)

def _median_gamma(x: np.ndarray) -> float:
    from scipy.spatial.distance import pdist
    rng = np.random.default_rng(SEED)
    sample = np.asarray(x)[rng.choice(len(x), min(len(x), 1500), replace=False)]
    distance = pdist(sample.astype(np.float64), metric="sqeuclidean")
    positive = distance[np.isfinite(distance) & (distance > 0)]
    return 1.0 / max(float(np.median(positive)) if len(positive) else 1.0, 1e-12)

def _groups(mask: np.ndarray, train: np.ndarray, validation: np.ndarray, seen: np.ndarray) -> list[list[int]]:
    output: dict[bytes, list[int]] = {}
    for protein in np.flatnonzero(seen):
        key = np.packbits(np.concatenate((train & mask[:, protein], validation & mask[:, protein]))).tobytes()
        output.setdefault(key, []).append(int(protein))
    return list(output.values())

def _fit_group_spectral(mapper: FeatureMap, x: np.ndarray, y: np.ndarray, fit: np.ndarray,
                        proteins: list[int], alphas: list[float], runtime: CudaRuntime) -> tuple[list[Any], list[Any], int]:
    torch = runtime.torch
    indices = np.flatnonzero(fit)
    k = mapper.n_components
    if len(indices) < k:
        parts = []
        for _, z in _transformed_parts(mapper, x, indices, runtime):
            parts.append(z)
        z = torch.cat(parts, dim=0)
        target = torch.as_tensor(y[np.ix_(indices, proteins)], device=runtime.device, dtype=torch.float32)
        mean_z, mean_y = z.mean(0), target.mean(0)
        zc, yc = z - mean_z, target - mean_y
        dual = zc @ zc.T
        dual = (dual + dual.T) * 0.5
        eigenvalues, eigenvectors = torch.linalg.eigh(dual)
        eigenvalues.clamp_(min=0)
        projected = eigenvectors.T @ yc
        coefficients, intercepts = [], []
        for alpha in alphas:
            coef = zc.T @ (eigenvectors @ (projected / (eigenvalues[:, None] + float(alpha))))
            coefficients.append(coef)
            intercepts.append(mean_y - mean_z @ coef)
        del parts, z, target, zc, yc, dual, eigenvalues, eigenvectors, projected
        return coefficients, intercepts, len(proteins)
    sum_z = torch.zeros(k, device=runtime.device)
    sum_y = torch.zeros(len(proteins), device=runtime.device)
    ztz = torch.zeros((k, k), device=runtime.device)
    zty = torch.zeros((k, len(proteins)), device=runtime.device)
    for part, z in _transformed_parts(mapper, x, indices, runtime):
        target = torch.as_tensor(y[np.ix_(part, proteins)], device=runtime.device, dtype=torch.float32)
        sum_z += z.sum(0)
        sum_y += target.sum(0)
        ztz.addmm_(z.T, z)
        zty.addmm_(z.T, target)
        del z, target
    n = max(1, len(indices))
    mean_z, mean_y = sum_z / n, sum_y / n
    gram = ztz - torch.outer(sum_z, sum_z) / n
    gram = (gram + gram.T) * 0.5
    cross = zty - sum_z[:, None] * sum_y[None, :] / n
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    eigenvalues.clamp_(min=0)
    projected = eigenvectors.T @ cross
    coefficients, intercepts = [], []
    for alpha in alphas:
        coef = eigenvectors @ (projected / (eigenvalues[:, None] + float(alpha)))
        coefficients.append(coef)
        intercepts.append(mean_y - mean_z @ coef)
    del sum_z, sum_y, ztz, zty, gram, cross, eigenvalues, eigenvectors, projected
    return coefficients, intercepts, len(proteins)
