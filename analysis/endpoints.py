"""Common paired endpoints for frozen proteomic maps."""
from dataclasses import dataclass, field
import hashlib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

MODELS = ["truth", "hith", "rna_only", "histology_only"]
PRIMARY_DRAWS = 119
EPSILON = 1e-10


def correlation(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    aa, bb = a - a.mean(), b - b.mean()
    scale = np.sqrt(np.sum(aa * aa) * np.sum(bb * bb))
    return np.sum(aa * bb) / scale if scale > 0 else np.nan


def rank(a):
    return (rankdata(a, method="average") - 0.5) / len(a)


def rich(a, quantile=.8):
    return a > np.quantile(a, quantile)


def tissue_geometry(xy):
    distance, indexes = cKDTree(xy).query(xy, k=min(7, len(xy)))
    positive = distance[:, 1][distance[:, 1] > 0]
    if not len(positive):
        raise ValueError("No measurable nearest-neighbor distance")
    pitch = float(np.median(positive))
    # Exclude neighbors across sampled gaps, preserving the same graph for all maps.
    neighbors = indexes[:, 1:]
    use = distance[:, 1:] <= 1.6 * pitch
    return pitch, neighbors, use


def smooth(x, nbr, use):
    return ((x[nbr] * use).sum(axis=1) + x) / (1 + use.sum(axis=1))


def moran(x, nbr, use):
    z = x - x.mean()
    denom = np.dot(z, z) * use.sum()
    return len(x) * np.sum(z[:, None] * z[nbr] * use) / denom if denom > 0 else np.nan


def average_precision(y, x):
    if y.sum() == 0 or y.all():
        return np.nan
    return average_precision_score(y, x)


def overlap(y, pred, metric):
    both, union = (y & pred).sum(), (y | pred).sum()
    if metric == "Dice":
        return 2 * both / (y.sum() + pred.sum()) if y.sum() + pred.sum() else np.nan
    return both / union if union else np.nan


def robust_scale(x):
    scale = np.quantile(x, .75) - np.quantile(x, .25)
    return max(scale, np.std(x), EPSILON)


def gain_ci(xy, pitch, score, sign, identifier):
    """Paired spatial-block percentile intervals. Endpoints stay fixed across draws."""
    cell = np.floor((xy - xy.min(axis=0)) / (6 * pitch)).astype(int)
    _, labels = np.unique(cell, axis=0, return_inverse=True)
    blocks = [np.flatnonzero(labels == i) for i in range(labels.max() + 1)]
    if len(blocks) < 8:
        return len(blocks), [np.nan] * 6, 0
    seed = int.from_bytes(hashlib.blake2b(identifier.encode(), digest_size=8).digest(), "little")
    rng = np.random.default_rng(seed)
    out = []
    for draw in rng.integers(0, len(blocks), (PRIMARY_DRAWS, len(blocks))):
        val = np.asarray(score(np.concatenate([blocks[i] for i in draw])), dtype=float)[1:]
        if np.isfinite(val).all():
            d = sign * (val[0] - val[1:])
            out.append((d[0], d[1], d.min()))
    if len(out) < .8 * PRIMARY_DRAWS:
        return len(blocks), [np.nan] * 6, len(out)
    return len(blocks), np.quantile(out, [.025, .975], axis=0).T.flatten(), len(out)


@dataclass
class Results:
    selected: set
    rows: list = field(default_factory=list)
    profiles: list = field(default_factory=list)
    failures: list = field(default_factory=list)

    def record(self, task, section, protein, target, grade, data, metric, values,
               direction="higher", primary=False, bootstrap=None, n_positive=None,
               normalization=None, instance_override=None, n_patients=1):
        value = np.asarray(values, dtype=float)
        if not np.isfinite(value).all():
            self.failures.append([task, section, protein, target, metric, len(data),
                                  "Undefined endpoint (constant score, empty class or support)"])
            return
        members = protein.split(" × ")
        cohort = "initial" if all((section, p) in self.selected for p in members) else "expansion"
        instance = instance_override or f"{task}|{section}|{protein}|{target}"
        sign = 1 if direction == "higher" else -1
        diff = sign * (value[1] - value[2:])
        comparator = value[2 + np.argmin(diff)]
        relative = (diff.min() / abs(comparator) if abs(comparator) >= EPSILON else np.nan)
        if metric in {"Pearson", "Spearman", "Moran_I"} or comparator < 0:
            relative = np.nan
        row = dict(task_id=task, instance_id=instance, section=section,
                   dataset=section.split("::")[0].split("_zenodo")[0],
                   protein=protein, target=target, grade=grade, cohort=cohort,
                   primary=primary, metric=metric, direction=direction,
                   n_spots=len(data), n_positive=n_positive, n_biological_units=n_patients,
                   ground_truth=value[0], HiTH=value[1], RNA_only=value[2],
                   Histology_only=value[3], delta_vs_RNA=diff[0], delta_vs_Histology=diff[1],
                   delta_vs_best=diff.min(), relative_gain_vs_best=relative,
                   best_unimodal=MODELS[2 + np.argmin(diff)], normalization=normalization)
        if direction == "context":
            for key in ("delta_vs_RNA", "delta_vs_Histology", "delta_vs_best",
                        "relative_gain_vs_best", "best_unimodal"):
                row[key] = None
        if bootstrap is not None:
            xy = data[["x", "y"]].to_numpy()
            pitch, _, _ = tissue_geometry(xy)
            nb, ci, valid = gain_ci(xy, pitch, bootstrap, sign, instance + metric)
            row.update(spatial_blocks=nb, bootstrap_valid=valid,
                       ci_low_vs_RNA=ci[0], ci_high_vs_RNA=ci[1],
                       ci_low_vs_Histology=ci[2], ci_high_vs_Histology=ci[3],
                       ci_low_vs_best=ci[4], ci_high_vs_best=ci[5])
        self.rows.append(row)

    def classification(self, task, section, protein, target, grade, data, y,
                       matrix=None, primary=True, bootstrap=True, shape_metrics=True):
        y = np.asarray(y, dtype=bool)
        if min(y.sum(), (~y).sum()) < 10:
            self.failures.append([task, section, protein, target, "AUPRC", len(data),
                                  f"Fewer than 10 spots in one class ({int(y.sum())} positive)"])
            return
        matrix = data[MODELS].to_numpy() if matrix is None else matrix
        def test(index):
            return [average_precision(y[index], a[index]) for a in matrix.T]
        self.record(task, section, protein, target, grade, data, "AUPRC",
                    test(np.arange(len(data))), primary=primary,
                    bootstrap=test if bootstrap else None, n_positive=y.sum())
        for metric in ("AUROC", "Dice", "IoU") if shape_metrics else ():
            vals = []
            for col in matrix.T:
                if metric == "AUROC":
                    vals.append(roc_auc_score(y, col))
                else:
                    threshold = np.quantile(col, 1 - y.mean(), method="linear")
                    vals.append(overlap(y, col > threshold, metric))
            self.record(task, section, protein, target, grade, data, metric, vals,
                        n_positive=y.sum())

    def composition(self, task, section, protein, target, grade, data, ref, primary=False):
        vals = rank(ref)
        a = data[MODELS].to_numpy()
        signed = [correlation(vals, rank(col)) for col in a.T]
        self.record(task, section, protein, target, grade, data, "Spearman", signed,
                    primary=primary, n_positive=(ref > 0).sum())

    def contrast(self, task, section, protein, target, grade, data, y, primary=True):
        y = np.asarray(y, dtype=bool)
        if min(y.sum(), (~y).sum()) < 10:
            self.failures.append([task, section, protein, target, "Contrast_error_IQR",
                                  len(data), "Insufficient spots in one region"])
            return
        a = data[MODELS].to_numpy(dtype=float)
        scale = robust_scale(a[:, 0])
        def score(ix):
            b, mask = a[ix], y[ix]
            if not mask.any() or mask.all():
                return [np.nan] * 4
            diff = b[mask].mean(axis=0) - b[~mask].mean(axis=0)
            return np.abs(diff - diff[0]) / scale
        diff = a[y].mean(axis=0) - a[~y].mean(axis=0)
        self.record(task, section, protein, target, grade, data, "Contrast_error_scaled",
                    score(np.arange(len(data))), direction="lower", primary=primary,
                    bootstrap=score if primary else None, n_positive=y.sum(),
                    normalization=f"truth max(IQR, SD) = {scale:.8g}")
        self.record(task, section, protein, target, grade, data, "Signed_abundance_contrast",
                    diff, direction="context", n_positive=y.sum())
        for tag, mask in [("inside", y), ("outside", ~y)]:
            self.profiles.append(dict(task_id=task, section=section, protein=protein, target=target,
                bin=tag, n_spots=int(mask.sum()), **dict(zip(MODELS, a[mask].mean(axis=0)))))

    def distance_profile(self, task, section, protein, target, grade, data, distance,
                         bins, primary=True):
        distance = np.asarray(distance)
        groups = np.digitize(distance, bins) - 1
        a = data[MODELS].to_numpy(dtype=float)
        valid = [k for k in range(len(bins) - 1) if (groups == k).sum() >= 10]
        if len(valid) < 2:
            self.failures.append([task, section, protein, target, "Profile_RMSE_scaled",
                                  len(data), "Fewer than two supported distance bins"])
            return
        scale = robust_scale(a[:, 0])
        def score(ix):
            v, g = a[ix], groups[ix]
            if any((g == j).sum() < 2 for j in valid):
                return [np.nan] * 4
            profiles = np.vstack([v[g == j].mean(axis=0) for j in valid])
            return np.sqrt(np.mean((profiles - profiles[:, [0]]) ** 2, axis=0)) / scale
        used = np.flatnonzero(np.isin(groups, valid))
        # Resample on the full matched spatial support, keeping bin definitions fixed.
        self.record(task, section, protein, target, grade, data, "Profile_RMSE_scaled",
                    score(used), direction="lower", primary=primary,
                    bootstrap=score if primary else None, normalization=f"truth max(IQR, SD) = {scale:.8g}")
        for j in valid:
            x = a[groups == j]
            self.profiles.append(dict(task_id=task, section=section, protein=protein, target=target,
                bin=f"[{bins[j]}, {bins[j+1]})", bin_start=bins[j], bin_end=bins[j+1],
                n_spots=len(x), **dict(zip(MODELS, x.mean(axis=0)))))


def pair_endpoints(out, task, section, p, q, target, a, b, grades="C", bootstrap=True):
    d = a.merge(b[["spot_id", "outer_unit_id", "graph_index", *MODELS]],
                on=["spot_id", "outer_unit_id", "graph_index"], suffixes=("", "_q"),
                validate="one_to_one")
    if len(d) < 40:
        return
    x = d[MODELS].to_numpy(dtype=float)
    y = d[[f"{m}_q" for m in MODELS]].to_numpy(dtype=float)
    xy = d[["x", "y"]].to_numpy()
    pitch, nbr, edges = tissue_geometry(xy)
    sy = np.column_stack([smooth(col, nbr, edges) for col in y.T])
    label = rich(x[:, 0]) & rich(sy[:, 0])
    names = p + " × " + q
    # Rank-normalized two-marker score based on the weaker of the two enrichments.
    score = np.column_stack([np.minimum(rank(c), rank(n)) for c, n in zip(x.T, sy.T)])
    out.classification(task, section, names, target, grades, d, label, score,
                       bootstrap=bootstrap)
    raw = [correlation(rank(k), rank(v)) for k, v in zip(x.T, sy.T)]
    out.record(task, section, names, target, grades, d, "Cross_Spearman_abs_error",
               abs(np.asarray(raw) - raw[0]), direction="lower")
    out.record(task, section, names, target, grades, d, "Cross_Spearman_signed",
               raw, direction="context")
    contemporaneous = [correlation(rank(k), rank(v)) for k, v in zip(x.T, y.T)]
    out.record(task, section, names, target, grades, d, "Same_spot_Spearman_signed",
               contemporaneous, direction="context")
    nearest = []
    for c, n in zip(x.T, y.T):
        a_hi, b_hi = rich(c), rich(n)
        nearest.append(float(np.median(cKDTree(xy[b_hi]).query(xy[a_hi])[0]) / pitch)
                       if a_hi.any() and b_hi.any() else np.nan)
    out.record(task, section, names, target, grades, d, "Hotspot_distance_abs_error_in_pitch",
               abs(np.asarray(nearest) - nearest[0]), direction="lower")
    out.record(task, section, names, target, grades, d, "Hotspot_distance_in_pitch", nearest,
               direction="context")
def dominant(cell_rows, col):
    counts = cell_rows.dropna(subset=[col]).groupby(["barcode", col]).size().unstack(fill_value=0)
    if counts.empty:
        return pd.Series(dtype=str)
    is_dominant = counts.max(axis=1) / counts.sum(axis=1) > .5
    return counts.idxmax(axis=1).where(is_dominant)


def matched_annotation(data, labels):
    marked = labels.reindex(data.spot_id)
    return data.loc[marked.notna().to_numpy()].reset_index(drop=True), marked.dropna().to_numpy()


def eligible(p, target, choice=None):
    return target is not None and p in target and (choice is None or p in choice)


def region_comparisons(res, task, section, protein, d, labels, grade, name,
                       levels=None, primary=True):
    a, label = matched_annotation(d, labels)
    if levels is None:
        levels = sorted(set(label))
    for level in levels:
        y = label == level
        if min(y.sum(), (~y).sum()) < 10:
            res.failures.append([task, section, protein, f"{name}: {level}", "contrast",
                                 len(a), f"Insufficient spots in one region ({y.sum()} inside)"])
            continue
        res.contrast(task, section, protein, f"{name}: {level}", grade, a, y, primary=primary)


