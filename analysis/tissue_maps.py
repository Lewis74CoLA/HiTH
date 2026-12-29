"""Recompute the Fig. S2 score ledger from frozen out-of-fold maps."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from hith import require
from .endpoints import (MODELS, average_precision, matched_annotation, rank, rich,
                        robust_scale, smooth, tissue_geometry)
from .tissue import composition, pair

BREAST = "EPCAM KRT5 ACTA2 CD14 CD68 CD163 ITGAX ITGAM FCGR3A CD19 CR2 MS4A1 PAX5".split()
BRAIN = "PDCD1 CD8A CD163 CD68 ITGAX".split()


def classifications(label, scores):
    require(min(label.sum(), (~label).sum()) >= 10, "Sparse endpoint")
    return dict(n=len(label), positives=label.sum(),
                **{m: average_precision(label, v) for m, v in zip(MODELS[1:], scores.T[1:])})


def recovery(maps, marker):
    """Count true positives unique to either unimodal prediction and recovered by HiTH."""
    scores = maps.loc[maps.protein == marker, MODELS].to_numpy(float)
    require(len(scores) and np.isfinite(scores).all(), "Incomplete marker support")
    positive = rich(scores[:, 0])
    require(min(positive.sum(), (~positive).sum()) >= 10, "Sparse endpoint")
    joint, rna, image = (rich(v, 1 - positive.mean()) for v in scores.T[1:])
    rows = []
    for arm, unique in [("RNA", rna & ~image), ("Image", image & ~rna)]:
        selected = positive & unique
        rows.append(dict(arm=arm, exclusive_true_positives=selected.sum(),
                         recovered=(joint & selected).sum()))
    return rows


def program(x, markers, proxy=None):
    support = BREAST if proxy is None else BRAIN
    z = x[x.protein.isin(support)]
    axis = z.pivot(index="spot_id", columns="protein", values=MODELS).dropna()
    if proxy is not None:
        axis = axis[axis.index.isin(proxy.dropna(subset=["aif1_rna"]).spot_id)]
    require(len(axis) and set(support) <= set(axis.columns.get_level_values(1)), "Missing marker")
    values = np.stack([axis[m][markers].to_numpy() for m in MODELS], axis=2)
    if proxy is None:
        y = values[:, :, 0]
        votes = (y > np.quantile(y, .8, axis=0)).sum(axis=1)
        return classifications(2 * votes >= len(markers), np.apply_along_axis(rank, 0, values).mean(1))
    coords = z[["spot_id", "x", "y"]].drop_duplicates().set_index("spot_id")
    require(coords.index.is_unique, "Ambiguous coordinates")
    _, near, edges = tissue_geometry(coords.loc[axis.index].to_numpy())
    first, second = (np.column_stack([smooth(v, near, edges) for v in a.T])
                     for a in values.transpose(1, 0, 2))
    return classifications(rich(first[:, 0]) & rich(second[:, 0]),
                           np.minimum(*(np.apply_along_axis(rank, 0, a) for a in [first, second])))


def profile(d, dist, bins):
    group = np.digitize(dist, bins) - 1
    raw = d[MODELS].to_numpy(float)
    curves = np.array([raw[group == k].mean(0) for k in range(len(bins) - 1) if (group == k).sum() >= 10])
    require(len(curves) >= 2, "Insufficient profile bins")
    scores = np.sqrt(np.mean((curves - curves[:, [0]]) ** 2, axis=0)) / robust_scale(raw[:, 0])
    return dict(n=len(d), **dict(zip(MODELS[1:], scores[1:])))


def vascular_distance(m, vessels):
    require(m.codex_sample_id.nunique() == 1, "Ambiguous CODEX sample")
    pos = m[["barcode", "spot_x", "spot_y"]].drop_duplicates().set_index("barcode")
    require(pos.index.is_unique, "Ambiguous vascular coordinates")
    pitch, _, _ = tissue_geometry(pos.to_numpy())
    cells = vessels[vessels["sample"] == m.codex_sample_id.iloc[0]]
    require(len(cells), "No vascular cells")
    tree = cKDTree(cells[["aligned_x", "aligned_y"]])
    return pd.Series(tree.query(pos.to_numpy())[0] / pitch, index=pos.index)


def compute(section, design, maps, aux):
    require(maps.section.eq(section).all() and not maps.duplicated(["spot_id", "protein"]).any(),
            "Invalid section or duplicate marker")
    frac = dist = None
    for row in design.itertuples():
        test = row.test
        markers = row.protein.split(" × ")
        d = maps[maps.protein == row.protein]
        if test in ("6a", "6d"):
            scores = classifications(rich(d.truth.to_numpy()), d[MODELS].to_numpy())
        elif test in ("6b multi", "6e sym"):
            scores = program(maps, markers, aux["proxy"] if test == "6e sym" else None)
        elif test == "6c NNLS":
            if frac is None:
                frac = composition(maps).set_index("target")
            scores = frac.loc[row.target].to_dict()
        elif test == "6f Vasc":
            if dist is None:
                dist = vascular_distance(aux["members"], aux["vessels"])
            data, distance = matched_annotation(d, dist)
            scores = profile(data, distance, [0, 1, 2, 4, 8, 16, np.inf])
        elif test == "6f CD31":
            data = d.merge(aux["geometry"], on=["spot_id", "section"], validate="one_to_one")
            data = data[data.pathology.ne("outside entire_tumor")].dropna(subset=["cd31_otsu_distance_um"])
            scores = profile(data, data.cd31_otsu_distance_um, [0, 25, 50, 100, 200, 400, np.inf])
        else:
            require(test in ("6b pair", "6e dir", "6g whole", "6g IVY"), "Unknown endpoint")
            frame = maps
            if test == "6g IVY":
                ann = aux["annotations"]
                allowed = ann[ann.ivy_class == row.target.split(": ")[1]].spot_id
                frame = maps[maps.spot_id.isin(allowed)]
            scores = pair(frame, markers).iloc[0].to_dict()
        yield dict(test=test, section=section, protein=row.protein, target=row.target, metric=row.metric,
                   n=int(scores["n"]), pos=scores.get("positives", np.nan), HiTH=scores["hith"],
                   RNA_only=scores["rna_only"], Histology_only=scores["histology_only"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--recovery", type=Path, help="Optional Fig. S2a exclusive-hit counts")
    p.add_argument("--design", default="examples/tissue_scores.tsv")
    a = p.parse_args()
    design = pd.read_table(a.design, usecols=["test", "section", "protein", "target", "metric"])
    aux = {k: pd.read_parquet(a.directory / f"{k}.parquet") for k in ["geometry", "annotations", "proxy"]}
    aux["members"] = pd.read_csv(a.directory / "members.csv",
                                 usecols=["sample_id", "codex_sample_id", "barcode", "spot_x", "spot_y"])
    vessels = pd.read_table(a.directory / "vessels.tsv")
    rows, counts = [], []
    for section, group in design.groupby("section"):
        x = pd.read_parquet(a.directory / "oof" / (section.replace("::", "__") + ".parquet"))
        data = {k: v[v.section == section] for k, v in aux.items() if k != "members"}
        data.update(members=aux["members"][aux["members"].sample_id == section.split("::")[1]], vessels=vessels)
        if a.recovery:
            for marker in group.loc[group.test == "6a", "protein"].unique():
                counts.extend(dict(section=section, protein=marker, **row) for row in recovery(x, marker))
        rows.extend(compute(section, group, x, data))
    if a.recovery:
        pd.DataFrame(counts).to_csv(a.recovery, sep="\t", index=False)
    pd.DataFrame(rows).to_csv(a.output, sep="\t", index=False)


if __name__ == "__main__":
    main()
