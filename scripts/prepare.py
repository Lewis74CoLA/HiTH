"""Reconstruct historical section inputs from explicitly registered assay files."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hith.datasets import read


def prepare(record, output):
    dst = output / record["section"].replace("::", "/")
    dst.parent.mkdir(parents=True, exist_ok=True)
    matrix = dst.with_suffix(".npz")
    points = dst.with_suffix(".points.tsv")
    if matrix.exists() or points.exists():
        raise FileExistsError(f"Choose a fresh output directory for {dst}")
    ids, data = read(record)
    with matrix.open("xb") as stream:
        np.savez_compressed(stream, **data)
    xy = data["coordinates"]
    pd.DataFrame({"id": ids, "x": xy[:, 0], "y": xy[:, 1]}).to_csv(points, sep="\t", index=False)
    print(record["section"], len(ids), len(data["genes"]), len(data["proteins"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path,
                        default=[Path("configs/visium.json"), Path("configs/other_assays.json")])
    parser.add_argument("--section", action="append")
    parser.add_argument("--output", type=Path, default=Path("matrices"))
    args = parser.parse_args()
    cases = [c for path in args.configs for c in json.loads(path.read_text())]
    names = {c["section"] for c in cases}
    if len(names) != len(cases) or set(args.section or ()) - names:
        parser.error("Unknown or duplicate section in the supplied configuration")
    for case in cases:
        if not args.section or case["section"] in args.section:
            prepare(case, args.output)
