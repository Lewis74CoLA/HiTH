"""Run the z-score control on one eligible domain with preprojected features."""
import argparse
from pathlib import Path

import numpy as np
import torch

from hith import require
from hith.data import canonical_train_only_zscore
from hith.features import split
from hith.normalization import role_masks
from hith.training import fit_head, fit_mlp, fit_sk, experts, heads


def fit(data, seed=23):
    """Use separate population moments for each cross-fit, head and refit."""
    r, h, y, mask, sec, xy, panel, ids = (data[k] for k in
        ("rna", "image", "y", "mask", "section", "coordinates", "proteins", "keys"))
    require(len(set(ids)) == len(ids) == len(r) == len(h) == len(sec), "Invalid training axis")
    require("roles" not in data or np.all(data["roles"] == "train"), "Expected training rows only")
    require(mask.dtype == bool and y.shape == mask.shape == (len(ids), len(panel)), "Invalid panel")
    require(len(set(panel)) == len(panel), "Duplicate protein")
    role, _ = split(sec, xy)
    banks = role_masks(role)
    stats = {}
    require((mask[role == 3].sum(axis=0) >= 10).all(), "Insufficient selection support")
    for name, use in banks.items():
        target = canonical_train_only_zscore(np.where(use[:, None], y, np.nan), mask & use[:, None],
                                             np.where(use, "train", "test"),
                                             protein_ids=panel, observation_ids=ids)
        require((target.seen & (target.support >= 10)).all(), f"Supply eligible channels for {name}")
        stats[name] = target

    def specialists(name):
        state = {}
        use = banks[name]
        for label, x in (("RNA", r), ("Histology", h)):
            for kind, solver in (("MLP", fit_mlp), ("SK", fit_sk)):
                state[kind + "_" + label] = solver(x, stats[name].z, mask & use[:, None], use, seed)[1]
        return state

    q = role >= 1
    folds = role[q]
    a, b = [native(r[q], h[q], specialists(k), stats[k].mean, stats[k].std) for k in ("OOF_A", "OOF_B")]
    pooled = (a + b) / 2
    pooled[folds == 1] = a[folds == 1]
    pooled[folds == 2] = b[folds == 2]
    meta, full = stats["META_FIT"], stats["FULL_T"]
    use = mask[q] & (folds != 4)[:, None]
    target = np.where(use, (y[q] - meta.mean) / meta.std, 0).astype("f4")
    x = standardize(pooled, meta.mean, meta.std)
    roles = np.where(folds <= 2, 1, np.where(folds == 3, 2, 3))
    _, head, *_ = fit_head("F111", target, use, r[q], h[q], x, roles, sec[q], xy[q], panel, seed)
    return dict(head=head, weights=specialists("FULL_T"), panel=panel, full=(full.mean, full.std),
                meta=(meta.mean, meta.std), transform="zscore")


def native(r, h, weights, mean, std):
    values = experts(r, h, weights, len(mean)).astype("f8")
    return values * std[None, :, None, None] + mean[None, :, None, None]


def standardize(values, mean, std):
    return ((values - mean[None, :, None, None]) / std[None, :, None, None]).astype("f4")


def predict(model, r, h, section):
    """Apply the stored full-training and fusion scales in sequence."""
    x = standardize(native(r, h, model["weights"], *model["full"]), *model["meta"])
    mean, std = model["meta"]
    return heads(r, h, x, model["head"], section, model["panel"]) * std + mean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("query", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    with np.load(a.train) as train, np.load(a.query) as query:
        require(not {"y", "mask", "proteins"}.intersection(query), "Remove query labels")
        ids, sec = query["keys"], query["section"]
        require(len(ids) == len(set(ids)) and set(ids).isdisjoint(train["keys"]), "Invalid query keys")
        require(sec.shape == ids.shape and len(query["rna"]) == len(query["image"]) == len(ids),
                "Misaligned query")
        require(train["projection"].item() == query["projection"].item(), "Projection mismatch")
        model = fit(dict(train))
        output = np.empty((len(ids), len(model["panel"])), dtype="f4")
        for s in np.unique(sec):
            ix = sec == s
            output[ix] = predict(model, query["rna"][ix], query["image"][ix], s)
        with a.output.open("xb") as f:
            np.savez_compressed(f, keys=ids, proteins=model["panel"], pred=output)


if __name__ == "__main__":
    main()
