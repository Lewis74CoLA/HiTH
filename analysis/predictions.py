"""Build matched per-protein scores for one task from aligned native-scale predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hith import require
from hith.comparison import SIZES, matched, records


def score_task(unit, panel, truth, files):
    """Use a separate label archive and reject ambiguous axes or reordered rows."""
    with np.load(truth, allow_pickle=False) as data:
        ids, sections, proteins, y, mask = (data[k] for k in ("keys", "section", "proteins", "y", "mask"))
    require(ids.ndim == proteins.ndim == 1 and ids.shape == sections.shape, "Invalid axes")
    require(len(set(ids)) == len(ids) and len(set(proteins)) == len(proteins), "Duplicate axis label")
    require(mask.dtype == bool and mask.shape == y.shape == (len(ids), len(proteins)), "Invalid label matrix")
    predictions = {}
    for name, path in files:
        require(name not in predictions, "Duplicate method")
        with np.load(path, allow_pickle=False) as pred:
            require(np.array_equal(ids, pred["keys"]) and np.array_equal(proteins, pred["proteins"]),
                    f"Axis mismatch for {name}")
            predictions[name] = pred["pred"]
    data = pd.DataFrame(records(unit, panel, ids, sections, proteins, y, mask, predictions))
    require(not data.empty, "No shared finite observations")
    return matched(data, panel).drop(columns="valid")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("unit")
    p.add_argument("panel", choices=SIZES)
    p.add_argument("truth", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prediction", nargs=2, metavar=("METHOD", "NPZ"), action="append", required=True)
    args = p.parse_args()
    scores = score_task(args.unit, args.panel, args.truth, args.prediction)
    scores.to_csv(args.output, sep="\t", index=False, mode="x")


if __name__ == "__main__":
    main()
