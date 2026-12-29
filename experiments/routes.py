"""Human transfer on a common, target-fitted feature projection."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from hith import api, require
from hith.training import fit_mlp
from hith.transfer import expert, inf


def load(path):
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    require(len(np.unique(data["keys"])) == len(data["keys"]), "Duplicate observations")
    return data


def validate(src, tgt, query, branch):
    require(branch in ("F111", "RNA_ONLY"), "Unknown transfer branch")
    for x in [src, tgt, query]:
        require(x["projection"].item() == tgt["projection"].item(), "Mismatched projection")
        require(len(x["keys"]) == len(x["rna"]) and x["rna"].dtype == np.float32, "Invalid RNA")
        require(x["rna"].shape[1] == tgt["rna"].shape[1], "Incompatible source features")
        if x is not src or branch == "F111":
            require(x["image"].shape == (len(x["keys"]), tgt["image"].shape[1]), "Incompatible images")
    for x in [src, tgt]:
        require(x["mask"].dtype == bool and x["mask"].shape == x["y"].shape and
                np.isfinite(x["y"][x["mask"]]).all(), "Bad labels")
        require(not np.intersect1d(x["keys"], query["keys"]).size, "Evaluation overlap")
    require(not np.intersect1d(src["keys"], tgt["keys"]).size, "Provide a disjoint source cohort")


def fitter(src, mode, branch):
    def fit(label, x, y, mask, rows, seed):
        if mode == "M0" or (label == "Histology" and branch == "RNA_ONLY"):
            return fit_mlp(x, y, mask, rows, seed)
        a = SimpleNamespace(x=src["rna" if label == "RNA" else "image"].astype("f4"),
                            y=np.where(src["mask"],src["y"],0).astype("f4"),
                            mask=src["mask"], fit=src["mask"].any(1))
        require(a.fit.any(), "Empty source")
        if mode == "M1":
            options = dict(source=a, draw=int((rows & mask.any(1)).sum()))
        else:
            initial, _ = expert(a.x,a.y,a.mask,a.fit,seed,"cpu",source_mode=True,draw=int(a.fit.sum()))
            options = dict(initial=initial)
        weights, history = expert(x,y,mask,rows,seed,"cpu",**options)
        return inf(weights,x,y.shape[1],"cpu"), weights, history
    return fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "target", "query", "output"]:
        p.add_argument(k, type=Path)
    p.add_argument("--branch", choices=["RNA_ONLY", "F111"], required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    src,tgt,q = map(load,(args.source,args.target,args.query))
    validate(src,tgt,q,args.branch)
    domains = {}
    for x in (tgt,q):
        for section,d in zip(x["section"],x["domain"],strict=True):
            require(domains.setdefault(section,tuple(d)) == tuple(d), "Ambiguous assay")
    if args.check_only:
        return
    args.output.mkdir(parents=True)
    for seed in args.seeds:
        for mode in ("M0","M1","M2"):
            model = api.train(**{k:tgt[k] for k in ("rna","image","y","mask","section","coordinates","proteins","keys")},
                              domains=domains,seed=seed,arm=args.branch,mlp_fitter=fitter(src,mode,args.branch))
            pred = np.full((len(q["keys"]),len(model["panel"])), np.nan, "f4")
            for s in np.unique(q["section"]):
                i = q["section"] == s
                pred[i] = api.predict(model,q["rna"][i],q["image"][i],s,domains[s])
            torch.save(model,args.output/f"{seed}_{mode}.pt")
            np.savez_compressed(args.output/f"{seed}_{mode}.npz",pred=pred,keys=q["keys"],proteins=model["panel"])


if __name__ == "__main__":
    main()

