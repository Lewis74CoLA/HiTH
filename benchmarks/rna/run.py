"""Run one RNA comparator in its own interpreter, using explicit outer roles."""
import argparse
import dataclasses
import importlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from hith.data import LoadedTask, canonical_train_only_zscore
from hith.normalization import fit_compact, convert
from hith.evaluation import score

METHODS = ("sclinear", "ctpnet", "dgat", "scipenn", "nichetrans", "dpas_graph", "stprotein")


def prepare(z, scale):
    roles, section, ids, panel = (z[k].astype(str) for k in ("roles", "section", "keys", "proteins"))
    groups = z["domain"].astype(str)
    domains = {s: tuple(g) for s, g in zip(section, groups, strict=True)}
    if any(domains[s] != tuple(g) for s, g in zip(section, groups)):
        raise ValueError("Inconsistent assay identity")
    y, mask = z["y"], z["mask"]
    if set(roles) != {"train", "validation", "test"} or len(set(ids)) != len(ids):
        raise ValueError("Require unique keys and explicit train, validation and test rows")
    raw = sparse.csr_matrix(z["counts"], dtype=np.float32)
    if not np.isfinite(raw.data).all() or raw.data.min(initial=0) < 0:
        raise ValueError("Invalid RNA counts")
    target = canonical_train_only_zscore(y, mask, roles, protein_ids=panel, observation_ids=ids)
    train, test = roles == "train", roles == "test"
    values = target.z
    if scale == "H1":
        state = fit_compact(y, mask, train, groups, ids, panel, "FULL_T")
        values = convert(y, section, domains, panel, state, strict=False)

        def inverse(x):
            return convert(x, section[test], domains, panel, state, reverse=True, strict=False)
    else:
        def inverse(x):
            return x * target.std + target.mean
    used = mask & np.isfinite(values) & ~test[:, None]
    task = LoadedTask("user", "user", raw, np.asarray(raw.sum(1)).ravel(), z["genes"], roles,
                      z["coordinates"], ids, section, groups[:, 0], section, z.get("group", section),
                      z.get("fold", np.full(len(ids), -1)), panel, np.where(used,y,np.nan), used,
                      np.where(used,values,np.nan), target.mean, target.std, target.support, target.seen,
                      target.reasons, target.provenance)
    return task, inverse


def profile(method, scale, unit):
    name, params = method, {}
    if unit:
        bank = json.loads(Path("configs/rna_profiles.json").read_text())
        item = bank["profiles"][bank["units"][scale][method][unit]]
        name, params = item["adapter"], item["config"]
        if name not in {method, method+"_optimized", method+"_zero_safe", method+"_checkpointed"}:
            raise ValueError("Invalid adapter")
    if method == "ctpnet" and not (Path(__file__).parent / "adapters" / (name + ".py")).is_file():
        raise ImportError("The optional cTP-net adapter is required. See docs/external_resources.md")
    module = importlib.import_module(".adapters." + name, __package__)
    default = module.ScLinearConfig() if method == "sclinear" else module.DEFAULT_CONFIG
    params = {k: tuple(v) if isinstance(v, list) else v for k,v in params.items()}
    return module, dataclasses.replace(default, **params)


def run(method, z, scale, short, device, checkpoint, unit=None):
    module, cfg = profile(method, scale, unit)
    task, inverse = prepare(z, scale)
    if method == "sclinear":
        result = module.fit_predict(task, config=cfg)
        state = {"coefficients": result.coefficients, "intercepts": result.intercepts,
                 "components": result.svd_components, "genes": result.usable_gene_ids}
    else:
        if short:
            overrides = dict(max_epochs=1)
            if hasattr(cfg, "validation_interval"):
                overrides["validation_interval"] = 1
            cfg = dataclasses.replace(cfg, **overrides)
        fn = getattr(module, "fit_predict_task", None) or module.fit_predict
        result = fn(task, config=cfg, device=device)
        state = {"model": result.fit.model.state_dict(), "config": dataclasses.asdict(cfg)}
    if checkpoint:
        torch.save(state, checkpoint)
    index = result.evaluation_indices
    np.testing.assert_array_equal(index, np.flatnonzero(task.test))
    pred = inverse(result.prediction_z if hasattr(result, "prediction_z") else result.prediction_zscore)
    mask = z["mask"][index] & np.isfinite(pred)
    if not mask.any():
        raise ValueError("No predictions with measured support")
    metrics = [score(y[m].astype(float), x[m].astype(float)) for y, x, m in zip(z["y"][index].T, pred.T, mask.T)]
    return dict(pred=pred, keys=task.spot_ids[index], proteins=task.protein_ids, metrics=metrics, mask=mask)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=METHODS)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--scale", choices=["H1","zscore"], default="zscore")
    p.add_argument("--paper-unit", help="Use the archived configuration for this task and target scale")
    p.add_argument("--smoke", action="store_true", help="One epoch; never use for paper scores")
    p.add_argument("--device", default="cpu")
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    with np.load(a.input, allow_pickle=False) as z:
        response = run(a.method, z, a.scale, a.smoke, a.device, a.checkpoint, a.paper_unit)
    np.savez_compressed(a.output, **response)
    print(a.method, response["pred"].shape, int(response["mask"].sum()))


if __name__ == "__main__":
    main()
