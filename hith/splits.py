"""Rebuild outer roles from the original filtered observation universes."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import require
from .normalization import axis_hash


def load(path):
    if not path.exists() and path.name in {"domains.json.gz", "raw.json.gz"}:
        raise FileNotFoundError(f"{path} requires authorized registration resources. See docs/external_resources.md")
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def reconstruct(directory: Path, observations: pd.DataFrame, units=None):
    """Yield a task and its signed T/V/E rows. Input order is immaterial."""
    sections = load(directory / "sections.json.gz")
    rules = load(directory / "assignments.json.gz")
    ids = {}
    for s, frame in observations.groupby("section", sort=False):
        spec = sections[s]
        values = sorted(frame.id.astype(str))
        require(len(values) == len(set(values)), f"Row count or duplicate ID in {s}")
        order = spec["order"] if len(values) == spec["n"] else spec["unfiltered"].get(axis_hash(values))
        require(order is not None, f"Unrecognized full observation set in {s}")
        axis = np.asarray(values, object)[order]
        require(axis_hash(axis) == spec["sha256"], f"Different observation universe for {s}")
        ids[s] = pd.DataFrame(dict(section=s, id=axis, fold=spec["fold"], group=spec["group"]))
    for unit in (rules if units is None else units):
        parts = []
        for section, assignments in rules[unit]["items"]:
            frame = ids[section]
            role = frame.fold.map({int(k): v for k, v in assignments.items()})
            parts.append(frame.assign(role=role).dropna(subset=["role"]))
        frame = pd.concat(parts, ignore_index=True)
        keys = (frame.section + "\x1f" + frame.id).to_numpy()
        require(len(set(keys)) == len(keys), f"Duplicate observation in {unit}")
        for role, expected in rules[unit]["hashes"].items():
            require(axis_hash(sorted(keys[frame.role == role])) == expected, f"{unit} {role} membership drift")
        yield unit, frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--manifests", type=Path, default=Path("manifests"))
    p.add_argument("--unit", action="append")
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    data = pd.read_table(a.observations, dtype=str, keep_default_na=False)
    a.destination.mkdir(exist_ok=True, parents=True)
    summary = []
    for u, f in reconstruct(a.manifests, data, a.unit):
        if not a.check_only:
            f.to_csv(a.destination / (u + ".tsv.gz"), sep="\t", index=False)
        summary.append({"unit": u, **f.role.value_counts().to_dict()})
    pd.DataFrame(summary).fillna(0).to_csv(a.destination/"counts.tsv", sep="\t", index=False)
    print(f"Verified all three memberships for {len(summary)} tasks")


if __name__ == "__main__":
    main()
