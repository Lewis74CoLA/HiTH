"""Build tables from frozen, support-matched score records."""
import argparse

import numpy as np
import pandas as pd

from hith import require
from hith.comparison import summarize, matched, METRICS


def transfer(x):
    keys = ["route", "source_form", "branch", "triple_arm", "metric"]
    x = x[x.report_contract == "MAIN_H1_PTFT_P31_MATCHED"].copy()
    require(not x.duplicated(keys+["unit", "seed"]).any(), "Repeated route record")
    require(np.isfinite(x[["M0","M1","M2"]]).all().all() and x.metric.isin(METRICS).all(), "Invalid triple")
    cols = ["M0", "M1", "M2"]
    for left, right in [("M1","M0"), ("M2","M0"), ("M2","M1")]:
        name = left+"_minus_"+right
        x[name] = (x[left]-x[right])*np.where(x.metric.isin(["PCC","Spearman"]),1,-1)
        cols.append(name)
    groups = x.groupby(keys)
    return groups[cols].mean().join(groups.agg(seeds=("seed","nunique"), tasks=("unit","nunique"),
        pairs=("unit","size"), atoms=("atoms","sum"), cells=("support_cells","sum"))).reset_index()


def sparse(x, cohort):
    ix = ["section", "fraction", "sampler", "seed", "protein"]
    a = x.pivot(index=ix, columns="method", values=METRICS)
    rows = []
    for i, (left, right) in enumerate([("HiTH + IDW","HiTH"), ("HiTH + KNN","HiTH"),
                                       ("HiTH + IDW","Direct IDW"), ("HiTH + KNN","Direct KNN")], 1):
        if not {left,right} <= set(x.method):
            continue
        delta = (a.xs(left,axis=1,level=1)-a.xs(right,axis=1,level=1)).reset_index()
        delta["Dataset"] = delta.section.str.split("::").str[0]
        for (ds,f), t in delta.groupby(["Dataset","fraction"]):
            if t.PCC.count():
                rows.append([cohort,ds,i,f"{f:.0%}",t.loc[t.PCC.notna(),"section"].nunique(),t.PCC.count(),*t.groupby("section")[METRICS].mean().mean()])
    return pd.DataFrame(rows, columns=["Cohort","Dataset","Comparison","Reference fraction","Sections",
                                      "Matched PCC records"]+["Δ"+m for m in METRICS])


def images(x):
    a = summarize(matched(x, "2c"), "task").reset_index()
    a["model"] = a.model.replace({"F111":"HiTH", "HISTOLOGY_ONLY":"Histology-only HiTH"})
    t = a[["tasks","sections","proteins","model"]+METRICS].copy()
    t.columns = [c.capitalize() if c.islower() else c for c in t]
    t.insert(0, "Evaluation set", "All six models")
    return t


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["images","sparse","transfer"])
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--cohort", default="External")
    args = p.parse_args()
    data = pd.read_parquet(args.input) if args.kind=="images" else pd.read_table(args.input)
    result = {"images":images,"sparse":lambda x:sparse(x,args.cohort),"transfer":transfer}[args.kind](data)
    require(len(result), "Empty selection")
    result.to_csv(args.output,sep="\t",index=False)

