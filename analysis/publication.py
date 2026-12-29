"""Rebuild the four diagnostic tables without relying on display values."""
import argparse
from pathlib import Path

import pandas as pd

from hith import require
from hith.comparison import METRICS
from .assemble import sparse


def image_table(data, track):
    take = data[(data.track == track) & (data.input_analysis == "ALL_SIGNED_INPUTS") &
                (data.weighting == "task_equal") & (data.support == "four_metric_common")].copy()
    take["Evaluation set"] = take.scope.str.replace("THREE:", "", regex=False).replace({"SIX_MODEL":"All six models"})
    require(len(take)==18 and not take.duplicated(["scope","model"]).any(), "Incomplete image comparisons")
    columns = ["Evaluation set","tasks","physical_sections","proteins","model"]+METRICS
    return take[columns].rename(columns=dict(tasks="Tasks",physical_sections="Sections",proteins="Proteins",model="Model"))


def hotspot_table(data):
    x = data[(data.k==6) & (data.weighting=="physical_section_equal") &
             (data.scope=="EIGHT_MODEL_RNA") & (data.input_analysis=="ALL_SIGNED_INPUTS") &
             data.endpoint.isin(["Hotspot_IoU10","Hotspot_IoU20"])]
    t = x.pivot(index="model", columns="endpoint", values=["estimate","defined_atoms"]).sort_index(axis=1,level=1,sort_remaining=False)
    require(t.shape==(8,4) and t.notna().all().all(), "Incomplete spatial panel")
    result = pd.DataFrame(index=t.index)
    for k in (10,20):
        result[f"Top-{k}% IoU"] = t["estimate",f"Hotspot_IoU{k}"]
    for k in (10,20):
        result[f"Top-{k}% graph–protein records"] = t["defined_atoms",f"Hotspot_IoU{k}"].astype(int)
    return result.sort_values("Top-10% IoU",ascending=False).rename_axis("Model").reset_index()


def internal_table(data):
    names = {"F111_ONLY":"HiTH","KNN_ONLY_REAL":"Direct KNN","IDW_ONLY_REAL":"Direct IDW",
             "F111_KNN_REAL":"HiTH + KNN","F111_IDW_REAL":"HiTH + IDW"}
    x = data[data.arm.isin(names)].copy()
    x["method"] = x.arm.map(names)
    by = ["section","sampler","fraction","seed","protein"]
    require(x.groupby(by).support_sha.nunique().eq(1).all(), "Unmatched query positions")
    return sparse(x,"Internal")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["images","spatial","internal","external","output"]:
        p.add_argument(name,type=Path)
    a = p.parse_args()
    data = pd.read_table(a.images)
    frames = [image_table(data,track) for track in ("H1","PAPER_ADAPTED")]
    frames.append(hotspot_table(pd.read_table(a.spatial)))
    frames.append(pd.concat([sparse(pd.read_table(a.external),"External"),internal_table(pd.read_table(a.internal))]))
    a.output.mkdir(parents=True)
    for i,t in enumerate(frames,1):
        if i < 4:
            t["Model"] = t.Model.replace({"F111":"HiTH","HISTOLOGY_ONLY":"Histology-only HiTH"})
        else:
            t=t.sort_values(["Cohort","Dataset","Comparison","Reference fraction"], key=lambda v: v.str.rstrip("%").astype(int) if v.name=="Reference fraction" else v)
        t.to_csv(a.output/f"diagnostic_{i}.tsv",sep="\t",index=False,float_format="%+.6f" if i==4 else "%.6f")

