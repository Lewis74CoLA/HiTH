"""Recover matched-spleen validation membership and epoch exposure budgets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hith import require


def split(keys, fit, observed):
    require(fit.dtype == observed.dtype == bool and fit.shape == keys.shape == (len(observed),)
            and len(np.unique(keys)) == len(keys), "Invalid target membership")
    eligible = np.flatnonzero(fit & observed.any(axis=1))
    require(len(eligible) >= 35, "Too few supervised training rows")
    # The literal prefix is part of the registered hash input.
    ordered = sorted(eligible, key=lambda i: hashlib.sha256(
        ("Phase31 mouse inner selection|" + keys[i]).encode()).digest())
    validation = np.zeros(len(keys), bool)
    validation[ordered[:max(10, len(ordered) // 5)]] = True
    return fit & ~validation, validation


def budget(reference, source, target, regime):
    require(0 < source <= reference and target > 0, "Check training exposure")
    require(regime in ("CM", "UEM"), "Unknown regime")
    ratio = source / reference if regime == "UEM" else 1.
    return dict(M1_source_rows=max(1, round(target * ratio)), M1_source_loss_scale=ratio,
                M2_pretrain_rows=source if regime == "UEM" else reference)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--route", required=True, choices=["M02", "M03"])
    p.add_argument("--config", type=Path, default=Path("configs/mouse_transfer.json"))
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    ref = cfg["reference_full_source_train_rows"][a.route]
    with np.load(a.inputs, allow_pickle=False) as z:
        require(z["unit"].item() not in cfg["excluded_outer_units"], "Source section in target T/V")
        require(not np.intersect1d(z["source_fit_keys"], z["keys"]).size, "Source overlap")
        require(len(np.unique(z["source_fit_keys"])) == len(z["source_fit_keys"]), "Repeated source")
        train, val = split(z["keys"], z["fit"], z["observed"])
        n = int((train & z["observed"].any(1)).sum())
        plans = {k: budget(ref, len(z["source_fit_keys"]), n, k) for k in ("CM", "UEM")}
    np.savez_compressed(a.output, train=train, validation=val, schedules=json.dumps(plans))


if __name__ == "__main__":
    main()
