"""Rebuild matched panels from native-scale, per-section and per-protein scores."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from . import require
from .statistics import identify
from .evaluation import score
from .normalization import axis_hash

METRICS = ["PCC", "Spearman", "RMSE", "MAE"]
KEYS = ["unit", "section", "protein"]
SIZES = {"2a": 3, "2b": 8, "2c": 6, "3a": 8}


def records(unit, panel, ids, sections, proteins, truth, measured, predictions):
    """Use the same finite rows for every method in a section and channel."""
    require(len(predictions) == SIZES[panel], "Wrong comparison set")
    common = measured & np.isfinite(truth)
    for values in predictions.values():
        require(values.shape == truth.shape, "Prediction axes must match truth")
        common &= np.isfinite(values)
    for s in np.unique(sections):
        for j, protein in enumerate(proteins):
            use = (sections == s) & common[:, j]
            if not use.any():
                continue
            h = axis_hash(ids[use])
            for model, values in predictions.items():
                row = dict(unit=unit, section=s, protein=protein, support_hash=h,
                           cells=int(use.sum()), panel=panel, model=model)
                row.update(zip(METRICS, score(truth[use,j].astype(float), values[use,j].astype(float))))
                yield row


def matched(data, panel):
    x = data.loc[data.panel == panel].copy()
    require(x.model.nunique() == SIZES[panel], f"Expected {SIZES[panel]} methods in {panel}")
    keys = KEYS + (["dataset"] if "dataset" in x else [])
    require(not x.duplicated(keys + ["model"]).any(), "Duplicate score key")
    require(not x[keys + ["model", "support_hash"]].isna().any().any(), "Missing identity")
    x["valid"] = np.isfinite(x[METRICS]).all(axis=1)
    g = x.groupby(keys, sort=False)
    keep = ((g.model.transform("size") == SIZES[panel]) & (g.support_hash.transform("nunique") == 1)
            & (g.cells.transform("nunique") == 1) & x.cells.gt(0))
    if panel != "2a":
        keep &= g.valid.transform("all")
    x = x.loc[keep]
    require(not x.empty, "No common support")
    return x


def summarize(x, weight="unit"):
    weight = "unit" if weight == "task" else weight
    require(weight in ("unit", "section", "donor"), "Unknown weighting")
    original = x.groupby("model").size().rename("input_rows")
    x = identify(x, weight == "donor")
    require(not x.empty, "No eligible records")
    keys = ["model", "unit", "_section", "protein"]
    require(not x[keys].isna().any().any() and not x.duplicated(keys).any(),
            "Missing or duplicate task-section-protein. Pool OOF predictions before scoring.")
    x[METRICS] = x[METRICS].replace([np.inf, -np.inf], np.nan)
    levels = {"unit": ["unit"], "section": ["_section"], "donor": ["_donor", "_section"]}
    grouped = x.groupby(["model"] + levels[weight])[METRICS].mean()
    if weight == "donor":
        grouped = grouped.groupby(level=[0, 1]).mean()
    mean = grouped.groupby(level=0).mean()
    meta = x.groupby("model").agg(tasks=("unit","nunique"), sections=("_section","nunique"),
                                  proteins=("protein","nunique"), cells=("cells","sum"))
    counts = x.groupby("model")[METRICS].count().add_prefix("valid_")
    out = mean.join(meta).join(counts).join(original).join(x.groupby("model").size().rename("eligible_rows"))
    for tag, col in [("sections", "_section"), ("tasks", "unit"), ("donors", "_donor")]:
        if col in x:
            n = x.groupby(["model", col])[METRICS].mean().groupby(level=0).count()
            out = out.join(n.add_prefix(tag + "_"))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--weight", choices=["task","unit","section","donor"], default="unit")
    p.add_argument("--role", choices=["FULL_SECTION_OOF","FULL_SECTION_HELDOUT"])
    p.add_argument("--registry", type=Path, help="Unique section to dataset, donor, verified mapping")
    a = p.parse_args()
    df = pd.read_parquet(a.table) if a.table.is_dir() or a.table.suffix == ".parquet" else pd.read_table(a.table)
    if a.registry:
        reg = pd.read_table(a.registry, dtype={"donor": str})
        join = ["section"] + (["dataset"] if "dataset" in df else [])
        df = df.drop(columns=["donor", "verified"], errors="ignore")
        df = df.merge(reg[["section", "dataset", "donor", "verified"]], on=join,
                      how="left", validate="many_to_one")
        require(df.dataset.notna().all() and df.verified.notna().all(),
                "Include every section in the registry with an explicit verification flag")
    if a.role:
        if "e_role" not in df:
            df=df.merge(pd.read_table("manifests/tasks.tsv")[["unit","e_role"]],validate="many_to_one")
        df = df[df.e_role == a.role]
    result = pd.concat({k:summarize(matched(df, k), a.weight) for k in df.panel.unique()}, names=["panel"])
    result.to_csv(a.output, sep="\t")


if __name__ == "__main__":
    main()
