"""Construct calibration residuals from held training predictions and frozen experts."""
import argparse
import hashlib

import numpy as np
import pandas as pd
import torch

from hith import require
from hith.normalization import convert
from hith.training import heads


def residuals(model, held, panel):
    require((held["role"] == 4).all(), "Only held training rows are admissible")
    require(len(np.unique(held["keys"])) == len(held["role"]), "Duplicate held keys")
    proteins = held["protein"]
    require(np.array_equal(proteins, model["panel"]), "Panel mismatch")
    order = pd.Index(panel).get_indexer(proteins)
    require((order >= 0).all(), "Missing calibration protein")
    sec = held["section"]
    result = np.full((len(sec), len(panel)), np.nan)
    for name in np.unique(sec):
        ix = np.flatnonzero(sec == name)
        domains = np.unique(held["domain"][ix], axis=0)
        require(len(domains) == 1, "Conflicting assay domains")
        z = heads(held["rna"][ix], held["image"][ix], held["experts"][ix],
                  model["head"], name, proteins)
        pred = convert(z, sec[ix], {name: tuple(domains[0])}, proteins, model["meta"],
                       reverse=True, strict=False).astype("f4")
        error = held["truth"][ix] - pred
        result[np.ix_(ix, order)] = np.where(held["mask"][ix], error, np.nan)
    return result


def select(proteins, error, measured, k, strategy, seed):
    """Rank the lymphoid panel using training residuals and assay availability."""
    support = (np.isfinite(error).sum(0) >= 25) & measured
    support[support] &= np.nanstd(error[:, support], axis=0) > 1e-10
    order = sorted(np.flatnonzero(support), key=lambda i: hashlib.sha256(
        f"phase2_fixed_query|{proteins[i]}".encode()).hexdigest())
    q, pool = order[:10], np.array(order[10:])
    n = len(pool)
    require(len(q) == 10 and n >= max(5, k) and k >= 0, "Insufficient disjoint support")
    if k == 0:
        return proteins[q], proteins[[]]
    z = np.nan_to_num(error[:, np.r_[pool, q]], nan=0., posinf=0., neginf=0.)
    c = np.abs(np.corrcoef(z.T))
    relevance = np.nan_to_num(c[:n, n:].mean(1))
    c = np.nan_to_num(c[:n, :n])
    if strategy == "RANDOM":
        rank = np.random.default_rng(seed).permutation(n)
    elif strategy == "T_ONLY_CORRELATION":
        rank = np.argsort(-relevance, kind="stable")
    else:
        require(strategy == "T_ONLY_DIVERSITY", "Unknown training-only strategy")
        rank = [int(relevance.argmax())]
        while len(rank) < k:
            rank.append(max(set(range(n)) - set(rank), key=lambda j: (
                float(np.min(1. - c[j, rank])), float(relevance[j]), -j)))
    return proteins[q], proteins[pool[rank[:k]]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["checkpoint", "held", "evaluation", "output"]:
        parser.add_argument(name)
    args = parser.parse_args()
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    with np.load(args.held) as h, np.load(args.evaluation) as e:
        if "keys" in e:
            require(not np.intersect1d(h["keys"], e["keys"]).size, "Overlapping roles")
        err = residuals(bundle, dict(h), e["protein"])
        np.savez_compressed(args.output, **dict(e), held_role=h["role"], held_residuals=err)

