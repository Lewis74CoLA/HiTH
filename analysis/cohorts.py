"""Analyze aligned endpoint tables using an independent section registry."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from hith import require
from hith.statistics import identify, donor_values, inference
from .endpoints import Results, region_comparisons

COMPARISONS = ["delta_vs_RNA", "delta_vs_Histology", "delta_vs_best"]


def register(data, path, cohort="primary"):
    """Apply the supplied eligibility flags without inferring donor identities."""
    reg = pd.read_table(path, dtype={"donor": str})
    if cohort == "documented":
        require("conservative" in reg, "Provide a conservative flag for every section")
        flags = reg[["verified", "conservative"]].apply(lambda x: x.astype(str).str.lower().str.strip())
        require(flags.isin(["true", "false", "1", "0"]).all().all(), "Invalid registry flags")
        reg["verified"] = flags.isin(["true", "1"]).all(axis=1)
    reg = reg[["section", "dataset", "donor", "verified"]]
    x = data.drop(columns=["dataset", "donor", "verified"], errors="ignore")
    x = x.merge(reg, on="section", how="left", validate="many_to_one")
    require(x.dataset.notna().all(), "Registry must include unknown sections with verified=false")
    identify(x, True)
    return x


def supplementary(x, out):
    d = x.loc[(x.mapping_status == "single") & (x["quantile"] == .8) & (x.metric == "AUPRC") &
              x.endpoint.isin(["RNA0 high-Q classification", "RNA+ low-Q classification"])].copy()
    require(not d.duplicated(["section", "protein", "endpoint"]).any(), "Repeated S3 measurements")
    d["delta"] = d.delta_vs_best
    np.testing.assert_allclose(d.delta, d.HiTH-d[["RNA_only", "Histology_only"]].max(axis=1), atol=2e-8)
    rows = []
    for (task, endpoint), g in d.groupby(["task", "endpoint"]):
        vec = donor_values(g)
        key = f"{(task, endpoint, 'AUPRC', 0.8)}/single/eligible/delta_vs_best"
        lo, hi, _, _ = inference(vec, key)
        rows.append(dict(endpoint=endpoint, n_instances=len(g), counts_HiTH_improved=(g.delta > 0).sum(),
                         n_donors=len(vec), mean_donor_delta=vec.mean(), donor_ci_low=lo, donor_ci_high=hi))
    d.to_csv(out/"cross.tsv", sep="\t", index=False)
    return pd.DataFrame(rows)


def report(s, metric, key):
    vec = donor_values(s, metric)
    lo, hi, p, effect = inference(vec, key)
    v = identify(s.loc[np.isfinite(s[metric])], True)
    return dict(comparison=metric, n_instances=len(s), eligible=len(v), sections=v._section.nunique(),
                donors=len(vec), mean=vec.mean(), ci_low=lo, ci_high=hi,
                p=p if metric != "delta_vs_best" else np.nan, paired_dz=effect)


def patients(x):
    keys = ["task_id", "target", "protein", "metric", "grade"]
    for group, g in x.groupby(keys):
        for col in COMPARISONS:
            yield dict(zip(keys, group), **report(g, col, "|".join((*group[:-1], col))))


def immune(x):
    x = x[(x.metric == "AUPRC") & (x.target == "Measured protein hotspot top 20%")]
    for scope in ["original", "new", "all"]:
        g = x if scope == "all" else x[x.source_group == scope]
        ix = ["dataset", "section", "donor", "verified"]
        a = identify(g, True).groupby(ix + ["immune_group"])[COMPARISONS].mean().unstack()
        for col in COMPARISONS:
            if not {"immune", "other curated"} <= set(a[col]):
                continue
            d = (a[col]["immune"] - a[col]["other curated"]).dropna().rename(col).reset_index()
            yield dict(scope=scope, **report(d, col, f"{scope}|{col}|immune contrast"))


def regions(x, out):
    result = Results(set())
    for (s, p), g in x.groupby(["section", "protein"]):
        require(g.spot_id.is_unique, "Duplicate spots")
        region_comparisons(result, "region", s, p, g.reset_index(drop=True),
                           g.set_index("spot_id").region, "C", "region")
    pd.DataFrame(result.failures).to_csv(out/"excluded.tsv", sep="\t", index=False)
    return pd.DataFrame(result.rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["s3", "patient", "immune", "region", "stage"])
    parser.add_argument("table")
    parser.add_argument("output", type=Path)
    parser.add_argument("--registry")
    parser.add_argument("--cohort", choices=["primary", "documented"], default="primary",
                        help="Restrict donor eligibility to documented identities with conservative=true")
    a = parser.parse_args()
    if a.mode == "region" and a.cohort != "primary":
        parser.error("The region analysis does not group by donor")
    x = pd.read_table(a.table, low_memory=False, float_precision="round_trip")
    a.output.mkdir(parents=True, exist_ok=False)
    if a.mode == "region":
        result = regions(x, a.output)
    else:
        require(a.registry, "Supply an independent registry")
        if a.mode in ("patient", "stage"):
            x = x[x.primary & (x.task_id != "X01")]
        x = register(x, a.registry, a.cohort)
        if a.mode == "s3":
            result = supplementary(x, a.output)
        elif a.mode == "stage":
            x = identify(x, True)
            x["stage"] = x.section.str.extract(r"-(S[12])(?:_|$)", expand=False)
            require(x.stage.notna().all(), "Missing stage")
            cols = ["HiTH", "RNA_only", "Histology_only"] + COMPARISONS
            ix = ["dataset", "donor", "stage", "target"]
            result = x.groupby(ix+["section"])[cols].mean().groupby(level=list(range(4))).mean().reset_index()
        else:
            result = pd.DataFrame(immune(x) if a.mode == "immune" else patients(x))
            if a.mode == "immune":
                keep = result.p.notna()
                if keep.any():
                    result.loc[keep, "q"] = false_discovery_control(result.loc[keep, "p"])
    require(len(result), "No eligible endpoints")
    result.to_csv(a.output/"summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()

