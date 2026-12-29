"""Generate Supplementary Tables S1–S7 from validation scores and frozen estimates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hith import require
from hith.comparison import METRICS


def read(cfg, name):
    return pd.read_table(Path(cfg["inputs"]) / (name + ".tsv"), float_precision="round_trip")


def modality(cfg, tasks):
    validation = read(cfg, "validation").set_index("unit")
    require(validation.index.is_unique and set(validation.index) == set(tasks.index)
            and np.isfinite(validation.values).all(), "Missing validation scores")
    require(validation.PCC_RNA.ne(validation.PCC_Hist).all(), "Validation tie requires adjudication")
    selected = pd.Series(np.where(validation.PCC_RNA > validation.PCC_Hist, "RNA_ONLY",
                                  "HISTOLOGY_ONLY"), index=validation.index, name="selected")
    x = read(cfg, "section_pcc").join(selected, on="unit")
    require(not x.duplicated(["unit", "section", "model"]).any() and
            x.groupby(["unit", "section"]).size().eq(3).all(), "Incomplete modality scores")
    x = x[x.model.eq("F111") | x.model.eq(x.selected)].copy()
    x["arm"] = np.where(x.model.eq("F111"), "joint", "selected_unimodal")
    rows = []
    for key in ("unit", "section"):
        grouped = x.groupby([key, "arm"])[["sum", "count"]].sum()
        scores = (grouped["sum"] / grouped["count"]).unstack()
        require(scores.notna().all().all() and (key != "unit" or set(scores.index) == set(tasks.index)),
                "Missing PCC support")
        joint, best = scores.joint.mean(), scores.selected_unimodal.mean()
        rows.append(dict(weighting=key, joint=joint, selected_unimodal=best, gain=joint-best,
                         relative_pct=100*(joint-best)/best, groups=len(scores),
                         RNA_selections=selected.eq("RNA_ONLY").sum(),
                         image_selections=selected.eq("HISTOLOGY_ONLY").sum()))
    return pd.DataFrame(rows)


def rna_sections(cfg):
    x = read(cfg, "rna_sections")
    pcc, mae = [x.pivot(index="section", columns="model", values=m) for m in ("PCC", "MAE")]
    require(set(pcc.columns) == set(cfg["rna"]) and np.isfinite(pcc.values).all() and
            np.isfinite(mae.values).all(), "Incomplete RNA comparison")
    out = pd.DataFrame(dict(PCC=pcc.mean(), MAE=mae.mean(), sections=len(pcc),
                            PCC_wins=pcc.lt(pcc.F111, axis=0).sum(),
                            MAE_wins=mae.gt(mae.F111, axis=0).sum()))
    for metric in ("PCC", "MAE"):
        k = metric + "_wins"
        out[k] = out[k].astype("Int64")
        out.loc["F111", k] = pd.NA
        out[k+"_pct"] = 100*out[k]/len(pcc)
    return out.loc[cfg["rna"]].reset_index()


def channels(cfg):
    x = read(cfg, "tonsil_channels")
    keys = ["route", "support_type", "branch"]
    require(not x.duplicated(keys + ["protein"]).any() and x.route.eq(cfg["tonsil_same_donor"]).all(),
            "Invalid tonsil channel set")
    require(x.groupby(keys).support.nunique().eq(1).all(), "Unequal channel support")
    x["improved"] = x.mean_delta > 0
    x["stable_up"] = x.fraction_positive >= .8
    x["stable_down"] = x.fraction_negative >= .8
    return x.groupby(keys).agg(records_per_channel=("support", "first"), channels=("protein", "size"),
                               improved=("improved", "sum"), stable_up=("stable_up", "sum"),
                               stable_down=("stable_down", "sum"), mean_channel_delta=("mean_delta", "mean")).reset_index()


def tables(cfg):
    tasks = pd.read_table(cfg["tasks"]).set_index("unit")
    require(tasks.index.is_unique, "Repeated task")
    yield modality(cfg, tasks)
    yield rna_sections(cfg)

    atoms = read(cfg, "matched_tasks")
    x = atoms[atoms.panel == "2c"]
    require(not x.duplicated(["model", "unit"]).any() and x.unit.isin(tasks.index).all()
            and x.groupby("unit").size().eq(len(cfg["image"])).all(), "Incomplete image comparison")
    means = x.groupby("model")[METRICS].mean()
    ref = read(cfg, "panels").query("panel == '2c' and weight == 'task'").set_index("model")
    np.testing.assert_allclose(means.loc[ref.index], ref[METRICS], atol=1e-12, rtol=0)
    yield means.join(ref[["tasks", "sections", "proteins"]]).loc[cfg["image"]].reset_index()

    spatial = read(cfg, "spatial_summary")
    require(spatial.k.eq(6).all() and spatial.weighting.eq("physical_section_equal").all()
            and spatial.scope.eq("EIGHT_MODEL_RNA").all() and spatial.track.eq("H1").all(),
            "Check spatial weighting and scope")
    pivot = spatial.pivot(index="model", columns="endpoint", values="estimate")
    require(pivot.shape == (8, 4) and pivot.notna().all().all(), "Incomplete spatial estimates")
    yield pivot.loc[cfg["rna"], cfg["spatial"]].reset_index()

    t = read(cfg, "transfer_tasks")
    keys = ["route", "source_form", "source", "target", "branch", "triple_arm"]
    arms = ["M0", "M1", "M2"]
    require(not t.duplicated(keys + ["unit", "seed"]).any() and np.isfinite(t[arms]).all().all(),
            "Repeated or missing transfer scores")
    g = t.groupby(keys)
    counts = g.agg(seeds=("seed", "nunique"), tasks=("unit", "nunique"), pairs=("unit", "size"))
    require(counts.pairs.eq(counts.tasks * counts.seeds).all(), "Incomplete transfer grid")
    summary = g[arms].mean().join(counts).reset_index()
    summary["delta_joint_milli"] = 1000 * (summary.M1-summary.M0)
    summary["delta_fine_milli"] = 1000 * (summary.M2-summary.M0)
    require(set(summary.route) == set(cfg["routes"]), "Unrecognized direction")
    summary["order"] = summary.route.map({v:i for i,v in enumerate(cfg["routes"])})
    yield summary.sort_values(["order", "triple_arm", "source_form", "branch"],
                              ascending=[True, True, True, False]).drop(columns="order")

    x = read(cfg, "tonsil_channels")
    x["arm"] = x.support_type + "_" + x.branch
    matrix = x.pivot(index="protein", columns="arm", values="mean_delta")
    require(matrix.notna().all().all() and matrix.shape[1] == 4, "Incomplete channel comparison")
    yield (1000 * matrix[cfg["channels"]]).reset_index()
    counts = pd.crosstab(tasks.family, tasks.species, margins=True, margins_name="Total")
    require(set(counts.index) == set(cfg["families"]), "Unrecognized split")
    yield counts.loc[cfg["families"]].reset_index()


def display(i, x, cfg):
    if i == 1:
        y = x[["weighting", "joint", "selected_unimodal", "gain", "relative_pct"]].copy()
        y["weighting"] = ["Per task", "Per section"]
        y["gain"] = y.gain.map("{:+.4f}".format)
        y["relative_pct"] = y.relative_pct.map("{:.1f}%".format)
    elif i == 2:
        y = x[["model", "PCC", "MAE"]].copy()
        y["MAE"] = y.MAE.map("{:,.3f}".format)
        for k in ("PCC_wins", "MAE_wins"):
            y[k] = ["—" if pd.isna(n) else f"{n} ({p:.1f}%)".replace("100.0%", "100%")
                    for n,p in zip(x[k], x[k+"_pct"])]
    elif i == 3:
        y = x[["model", "PCC", "Spearman", "MAE", "RMSE"]].replace({"Histology-only":"Histology only"})
    elif i == 4:
        y = x.copy()
    elif i == 5:
        y = x[["branch", "tasks", "M0", "M1", "M2", "delta_joint_milli", "delta_fine_milli"]].copy()
        y.insert(0, "direction", x.apply(lambda r: f"{r.source} → {r.target}" if r.source_form=="HUMAN"
            else ("Spleen" if r.source_form=="EXACT_SPLEEN" else "4 tissues") + " → S" +
            r.target[-1] + (" · steps" if r.triple_arm=="M2-CM" else " · coverage"), axis=1))
        y["branch"] = y.branch.map({"JOINT":"Joint","RNA_ONLY":"RNA"})
        for k in y.columns[-2:]:
            y[k] = y[k].map("{:+.3f}".format)
    elif i == 6:
        y = x.copy()
        for k in cfg["channels"]:
            y[k] = x[k].map("{:+.3f}".format)
        y.loc[len(y)] = ["Proteins with a gain"] + [f"{(x[k]>0).sum()}/{len(x)}" for k in cfg["channels"]]
    else:
        y = x.copy()
        y["family"] = cfg["split_names"]
        y["Total"] = y.Total.map("{:,}".format)
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    data = list(tables(cfg))
    args.output.mkdir(parents=True)
    channels(cfg).to_csv(args.output / "Table_S6_channels.tsv", index=False, sep="\t")
    read(cfg, "spatial_support").to_csv(args.output / "Table_S4_support.tsv", index=False, sep="\t")
    for i, table in enumerate(data, 1):
        table = table.replace({"model": {"F111": "HiTH", "HISTOLOGY_ONLY": "Histology-only"}})
        table.to_csv(args.output / f"Table_S{i}.tsv",index=False,sep="\t",float_format="%.17g")
        display(i, table, cfg).to_csv(args.output / f"Table_S{i}_display.tsv", index=False,
                                      sep="\t", float_format="%.5f" if i==5 else "%.4f")


if __name__ == "__main__":
    main()

