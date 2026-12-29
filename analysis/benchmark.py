"""Recompute paper task means, ranks and relative error reductions from study scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hith import require
from hith.comparison import METRICS
from hith.fusion import GRID

PANELS = {
    "2a": ["F111", "HISTOLOGY_ONLY", "RNA_ONLY"],
    "2b": ["F111", "DGAT", "scLinear", "DPAS-Graph", "cTP-net", "sciPENN", "NicheTrans", "STProtein"],
    "2c": ["F111", "HISTOLOGY_ONLY", "HIPI", "MIPHEI-ViT", "HistoPlexer-SpotWS", "Hist2Prot-SpotWS"],
    "3a": GRID,
    "H1": ["F111", "Z_F111"],
    "encoder": ["C32H32", "CTP32", "CTP64", "HOPT32", "HOPT64"],
    "scale": ["C32H32", "S1", "S2", "S3", "S1_S2", "S1_S3", "S2_S3"],
    "pred": ["F111", "MLP_ONLY", "SK_ONLY"],
    "shuffle": ["C32H32", "SHUFFLED"],
}


def aggregate(data: pd.DataFrame, tasks: pd.DataFrame, images: pd.DataFrame) -> pd.DataFrame:
    """Require one complete method grid per panel. Keep each scheduled task once."""
    require(set(data.panel) == set(PANELS), "Missing or unfamiliar panel")
    require(tasks.unit.is_unique and images.unit.is_unique and set(images.unit) <= set(tasks.unit),
            "Invalid task manifests")
    require(not data.duplicated(["panel", "unit", "model"]).any(), "Repeated score row")
    require(np.isfinite(data[METRICS]).all().all(), "Nonfinite task mean")
    results = []
    for panel, models in PANELS.items():
        part = data[data.panel == panel]
        units = images.unit if panel == "2c" else tasks.unit
        require(set(part.unit) == set(units) and set(part.model) == set(models)
                and len(part) == len(units) * len(models), f"Incomplete grid in {panel}")
        part = part.merge(tasks[["unit", "family", "species", "e_role"]], validate="m:1")
        scopes = {"all": part}
        if panel == "2b":
            scopes.update(dict(tuple(part.groupby("family"))))
            for (species, role), frame in part.groupby(["species", "e_role"]):
                scopes[f"{species} {role}"] = frame
        for scope, frame in scopes.items():
            means = frame.groupby("model")[METRICS].mean()
            ref = "F111" if "F111" in means.index else "C32H32"
            for metric in METRICS:
                lower = metric in ("RMSE", "MAE")
                means[metric + "_rank"] = means[metric].rank(ascending=lower, method="min")
                if lower:
                    baseline = means[metric].replace(0, np.nan)
                    means[metric + "_reduction_pct"] = 100 * (baseline - means.loc[ref, metric]) / baseline
            results.append(means.assign(panel=panel, scope=scope, tasks=frame.unit.nunique(), reference=ref))
    return pd.concat(results).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="Directory containing matched_tasks.tsv and component_tasks.tsv.gz")
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifests", type=Path, default=Path("manifests"))
    args = parser.parse_args()
    data = pd.concat([pd.read_table(args.scores / name, float_precision="round_trip")
                      for name in ("matched_tasks.tsv", "component_tasks.tsv.gz")])
    result = aggregate(data, pd.read_table(args.manifests / "tasks.tsv"),
                       pd.read_table(args.manifests / "image_tasks.tsv"))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, sep="\t", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
