"""Compute tissue endpoints or summarize frozen matched scores for Fig. S2."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from hith import require
from .endpoints import MODELS, average_precision, rank, rich, smooth, tissue_geometry

TYPES = {
    "Myeloid": "CD14 ITGAX ITGAM FCGR3A CD68 CD163 HLADRA",
    "B-associated": "CD19 MS4A1 PAX5 CR2",
    "T-associated": "CD3E CD4 CD8A",
    "Epithelial": "EPCAM KRT5",
    "Stromal": "ACTA2 VIM",
    "Endothelial": "PECAM1",
}


def composition(frame):
    markers = sorted({p for group in TYPES.values() for p in group.split()})
    basis = np.array([[float(p in group.split()) for group in TYPES.values()] for p in markers])
    basis /= np.linalg.norm(basis, axis=0)
    design = np.vstack([basis, np.sqrt(.02) * np.eye(len(TYPES))])
    full = frame.pivot(index="spot_id", columns="protein", values=MODELS)
    full = full.loc[:, pd.MultiIndex.from_product([MODELS, markers])].dropna()
    require(len(full) and np.isfinite(full).all().all(), "Invalid shared panel")
    fractions = {}
    for model in MODELS:
        score = np.maximum(0, np.apply_along_axis(rank, 0, full[model].to_numpy()) - .5)
        w = np.stack([nnls(design, np.r_[s, np.zeros(len(TYPES))])[0] for s in score])
        total = w.sum(axis=1, keepdims=True)
        fractions[model] = np.c_[np.divide(w, total, out=np.zeros_like(w), where=total > 0),
                                  total[:, 0] == 0]
    out = pd.DataFrame({"target": [*TYPES, "Unassigned"], "n": len(full)})
    for m in MODELS[1:]:
        out[m] = np.abs(fractions[m] - fractions["truth"]).mean(axis=0)
    return out


def pair(frame, markers, region=None, symmetric=False):
    if region:
        frame = frame[frame.ivy_class == region]
    left, right = (frame[frame.protein == p] for p in markers)
    keys = ["spot_id", "outer_unit_id", "graph_index"]
    d = left.merge(right[keys + MODELS + ["x", "y"]], on=keys, suffixes=("", "_q"),
                   validate="one_to_one")
    require(len(d) >= 2 and d.spot_id.is_unique, "Check paired marker support")
    xy = d[["x", "y"]].to_numpy()
    require(np.array_equal(xy, d[["x_q", "y_q"]].to_numpy()), "Misregistered markers")
    pitch, near, use = tissue_geometry(xy)
    values = {}
    for m in MODELS:
        u, v = d[m].to_numpy(dtype=float), d[m + "_q"].to_numpy(dtype=float)
        require(np.isfinite([u, v]).all(), "Non-finite marker")
        u = smooth(u, near, use) if symmetric else u
        v = smooth(v, near, use)
        if m == "truth":
            label = rich(u) & rich(v)
        else:
            values[m] = average_precision(label, np.minimum(rank(u), rank(v)))
    return pd.DataFrame([dict(n=len(d), positives=label.sum(), pitch=pitch, **values)])


def summarize(source):
    x = pd.read_table(source / "tissue_scores.tsv", float_precision="round_trip")
    profiles = pd.read_table(source / "tissue_profiles.tsv", float_precision="round_trip")
    for (sample, protein, ref), z in profiles.groupby(["sample", "protein", "ref"]):
        row = x[(x.test == "6f " + ref) & x.section.str.endswith("::" + sample) & (x.protein == protein)]
        require(len(row) == 1 and z.scale.nunique() == 1 and z.scale.min() > 0, "Profile mismatch")
        for col, model in zip(["abs_R", "abs_I", "abs_H"], ["RNA_only", "Histology_only", "HiTH"]):
            val = np.sqrt(np.mean(z[col] ** 2)) / z.scale.iloc[0]
            np.testing.assert_allclose(val, row[model], rtol=0, atol=1e-10)
    sign = np.where(x.metric == "AUPRC", 1, -1)
    x["gain"] = np.minimum(sign * (x.HiTH - x.RNA_only), sign * (x.HiTH - x.Histology_only))
    x["improved"] = x.gain > 0
    x["group"] = x.test.str.replace("^6", "", regex=True)
    x.loc[x.target.eq("Unassigned"), "group"] = "c Unassigned"
    return x.groupby(["group", "metric"]).agg(records=("gain", "size"), sections=("section", "nunique"),
                                             improved=("improved", "sum"), mean_gain=("gain", "mean"),
                                             median_gain=("gain", "median")).reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["summary", "composition", "pair"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--markers", nargs=2, default=["NEUN", "CD8"])
    p.add_argument("--annotations", type=Path)
    p.add_argument("--region")
    p.add_argument("--symmetric", action="store_true")
    a = p.parse_args()
    if a.mode == "summary":
        d = summarize(a.source)
    else:
        x = pd.read_parquet(a.source)
        require(x.section.nunique() == 1, "Supply one section")
        if a.annotations:
            ann = pd.read_parquet(a.annotations, columns=["section", "spot_id", "ivy_class"])
            x = x.merge(ann, on=["section", "spot_id"], how="left", validate="many_to_one")
        if a.region and "ivy_class" not in x:
            p.error("Provide region labels with --annotations")
        d = composition(x) if a.mode == "composition" else pair(x, a.markers, a.region, a.symmetric)
    d.to_csv(a.output, index=False, sep="\t")


if __name__ == "__main__":
    main()
