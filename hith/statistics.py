"""Physical sections, verified donor clusters and matched comparisons."""
import hashlib

import numpy as np
import pandas as pd

from . import require


def identify(frame, donor=False):
    """Use dataset-local identifiers. A qualified section may supply the dataset."""
    x = frame.copy()
    require("section" in x and x.section.notna().all(), "A physical section is required")
    section = x.section.astype(str).str.strip()
    require(section.ne("").all(), "Empty section")
    if "dataset" in x:
        require(x.dataset.notna().all(), "Missing dataset")
        dataset = x.dataset.astype(str).str.strip()
        require(dataset.ne("").all(), "Empty dataset")
    elif section.str.contains("::", regex=False).all():
        dataset = section.str.split("::", n=1).str[0]
        require(dataset.ne("").all(), "Empty dataset prefix")
    else:
        require(not donor, "Supply dataset or dataset::section")
        dataset = pd.Series("", index=x.index)
    x["_section"] = list(zip(dataset, section))
    if donor:
        require({"donor", "verified"} <= set(x), "Supply a verified donor registry")
        label = x.donor.astype("string").str.strip()
        flags = x.verified.astype("string").str.lower().str.strip().fillna("false")
        require(flags.isin(["true", "false", "1", "0"]).all(), "Expected Boolean verified")
        ok = (flags.isin(["true", "1"]) & label.notna() &
              ~label.str.lower().isin(["", "na", "n/a", "none", "null", "unknown", "unverified", "unresolved"]))
        x["_donor"] = [pair if known else None for pair, known in zip(zip(dataset, label), ok)]
        require(x.groupby("_section")._donor.nunique(dropna=False).le(1).all(),
                "Conflicting registry entries for the same section")
        x = x.loc[ok].copy()
    return x


def donor_values(frame, value="delta"):
    x = identify(frame, True)
    x = x.loc[np.isfinite(x[value])]
    return x.groupby(["_donor", "_section"])[value].mean().groupby(level=0).mean()


def inference(values, key):
    """Paired differences, sorted by donor before sampling. The key fixes the stream."""
    values = np.asarray(values, dtype=float)
    require(values.ndim == 1 and np.isfinite(values).all(), "Expected finite paired differences")
    n = len(values)
    if n < 3:
        return [np.nan] * 4
    seed = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(n, size=(4999, n))].mean(axis=1)
    z = values.mean()
    signs = (2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1 if n <= 15
             else rng.choice([-1, 1], size=(9999, n)))
    extreme = (np.abs(signs @ values / n) >= abs(z) - 1e-12).sum()
    p = extreme / len(signs) if n <= 15 else (extreme + 1) / (len(signs) + 1)
    sd = np.std(values, ddof=1)
    return [*np.quantile(draws, [.025, .975]), p, z / sd if sd > 0 else np.nan]


def paired(frame, a, b, metric):
    """Positive means a minus b. Align support before subtracting within each atom."""
    x = identify(frame.loc[frame.model.isin([a, b])], True)
    keys = ["_donor", "_section", "unit", "protein"]
    require(a != b and not x.duplicated(keys + ["model"]).any(), "Ambiguous pair")
    require(not x[keys + ["support_hash", "cells"]].isna().any().any(), "Missing support")
    require(x.cells.gt(0).all(), "Empty measurement support")
    table = x.pivot(index=keys + ["support_hash", "cells"], columns="model", values=metric)
    require({a, b} <= set(table), "Missing method")
    d = (table[a] - table[b]).replace([np.inf, -np.inf], np.nan).dropna()
    require(len(d) > 0, "No complete pairs")
    return d.groupby(level=[0, 1]).mean().groupby(level=0).mean()

