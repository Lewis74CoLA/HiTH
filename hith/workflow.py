"""Fit HiTH from counts and frozen embeddings or apply a fitted bundle."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from . import require
from . import api
from .features import projected_held
from .preprocessing import fit_features, normalize


def key_hashes(keys):
    """Hash globally unique observation IDs for overlap checks on new bundles."""
    return {sha256(k.encode()).digest() for k in keys}


def inputs(z):
    """Validate row identities, section domains and aligned feature matrices."""
    keys, genes, sec, groups = (z[k].astype(str) for k in ("keys","genes","section","domain"))
    n = len(keys)
    require(n and keys.shape == sec.shape == (n,) and groups.shape==(n,2), "Invalid row metadata")
    require(len(set(keys))==n and pd.Index(genes).is_unique, "Duplicate key or gene")
    domains = {s:tuple(g) for s,g in zip(sec,groups)}
    require(all(domains[s]==tuple(g) for s,g in zip(sec,groups)), "Ambiguous domain")
    if "counts" in z:
        x = sparse.csr_matrix(z["counts"],dtype="f4")
    else:
        x = sparse.csr_matrix((z["data"],z["indices"],z["indptr"]),shape=(n,len(genes)))
        x.check_format(full_check=True)
    require(x.shape==(n,len(genes)), "Invalid count dimensions")
    views = [z[k].astype("f4") for k in ("ctranspath","optimus")]
    require(all(v.ndim==2 and len(v)==n and np.isfinite(v).all() for v in views), "Invalid image block")
    return keys, genes, sec, domains, x, views


def fit(z, arm="F111", seed=23):
    """Only training observations may enter this function."""
    keys, genes, sec, domains, x, views = inputs(z)
    require("roles" not in z or (z["roles"].shape == keys.shape and np.all(z["roles"] == "train")),
            "Remove validation and test rows")
    xy = z["coordinates"]
    r,h,state = fit_features(normalize(x,slice(None)),*views,sec,xy,seed)
    model = api.train(r,h,z["y"],z["mask"],sec,xy,z["proteins"],keys,domains,seed,arm=arm)
    return dict(model=model, projection=state, genes=genes, seed=seed, version=2,
                training_keys=key_hashes(keys))


def infer(bundle, z):
    """Align training HVGs by ID. Normalize on each query library without fitting."""
    require(not {"y","mask","proteins"}.intersection(z), "Provide an unlabeled query")
    keys, genes, sec, domains, x, views = inputs(z)
    require(key_hashes(keys).isdisjoint(bundle.get("training_keys", ())), "Query overlaps training keys")
    model, state = bundle["model"],bundle["projection"]
    cols = pd.Index(genes).get_indexer(bundle["genes"][state["RNA_HVG"]])
    require((cols>=0).all(), "Query lacks training HVGs. Supply an aligned assay.")
    norm = normalize(x,cols)
    pred = np.full((len(keys),len(model["panel"])),np.nan,"f4")
    for s in pd.unique(sec):
        ix = np.flatnonzero(sec==s)
        r,h = projected_held(norm[ix].toarray(),[v[ix] for v in views],state)
        pred[ix] = api.predict(model,r,h,s,domains[s])
    return dict(keys=keys,proteins=model["panel"],pred=pred)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["train","predict"])
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--arm",default="F111")
    p.add_argument("--seed",type=int,default=23)
    a = p.parse_args()
    torch.set_num_threads(1)
    with np.load(a.input,allow_pickle=False) as z:
        if a.command=="train":
            bundle = fit(z,a.arm,a.seed)
            with a.output.open("xb") as stream:
                torch.save(bundle,stream)
        else:
            if not a.checkpoint:
                p.error("Supply --checkpoint from a trusted training run")
            pred = infer(torch.load(a.checkpoint,map_location="cpu",weights_only=False),z)
            with a.output.open("xb") as stream:
                np.savez_compressed(stream,**pred)


if __name__=="__main__":
    main()
