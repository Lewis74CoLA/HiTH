"""Recover historical image comparator rows from verified observation lists."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import require
from .normalization import axis_hash
from .splits import load, reconstruct


def member_tables(root: Path, observations: pd.DataFrame, units=None):
    """Use the image fit group for training and validation and the task for test."""
    index = pd.read_table(root / "image_tasks.tsv", dtype={"group": str}).set_index("unit")
    spec = load(root / "sections.json.gz")
    plan = load(root / "image_roles.json.gz")
    axes = {}
    for section, rows in observations.groupby("section"):
        if section not in plan["sections"]:
            continue
        raw = sorted(rows.id)
        meta = spec[section]
        order = meta["order"] if len(raw) == meta["n"] else meta["unfiltered"].get(axis_hash(raw))
        require(order is not None and len(set(raw)) == len(raw), "Invalid input roster")
        ids = np.asarray(raw, object)[order]
        require(axis_hash(ids) == meta["sha256"], f"Retained axis differs for {section}")
        axes[section] = ids

    cache = {}
    for unit, frame in reconstruct(root, observations, index.index if units is None else units):
        row = index.loc[unit]
        if row.group not in cache:
            parts = []
            for key, role in (("t", "train"), ("v", "validation")):
                digest, codes = plan["groups"][row.group][key]
                # Each integer encodes section index and zero-based retained position.
                members = [(plan["sections"][c // 1_000_000], c % 1_000_000) for c in codes]
                pairs = [(s, axes[s][i]) for s, i in members]
                require(len(pairs) == row[key] and axis_hash(s + "\x1f" + i for s, i in pairs) == digest,
                        f"Image membership drift in {row.group}")
                parts.append(pd.DataFrame(pairs, columns=["section", "id"]).assign(role=role))
            cache[row.group] = pd.concat(parts, ignore_index=True)
        # Some multi-section tasks have only a subset of E in this comparison.
        keep = (frame.role == "E") & frame.section.isin(row.eval_sections.split("|"))
        test = frame.loc[keep, ["section", "id"]].assign(role="test")
        require(len(test) == row.eval_spots, "Unexpected image test size")
        require(set(test.section) == set(row.eval_sections.split("|")), "Unexpected test sections")
        table = pd.concat([cache[row.group], test], ignore_index=True)
        require(not table.duplicated(["section", "id"]).any(), f"Overlapping roles in {unit}")
        yield unit, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--manifests", type=Path, default=Path("manifests"))
    parser.add_argument("--unit", action="append")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    data = pd.read_table(args.observations, dtype=str, keep_default_na=False)
    args.destination.mkdir(parents=True, exist_ok=False)
    counts = []
    for unit, rows in member_tables(args.manifests, data, args.unit):
        if not args.check_only:
            rows.to_csv(args.destination / (unit + ".tsv.gz"), sep="\t", index=False)
        counts.append(dict(unit=unit, **rows.role.value_counts().to_dict()))
    pd.DataFrame(counts).to_csv(args.destination / "counts.tsv", sep="\t", index=False)
    print(f"Verified {len(counts)} image tasks")


if __name__ == "__main__":
    main()
