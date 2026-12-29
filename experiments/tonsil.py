"""Predict genuine assay gaps in two CytAssist tonsils from three DBiT sections."""
import argparse
import h5py
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from pathlib import Path
from hith import api,require
from hith.features import project,split,rna_projection
from hith.normalization import role_masks
from hith.datasets import canonical, read_10x
from hith.splits import load
from hith.preprocessing import align_scales

SOURCES = ["GSE308167_human::GSM923973"+k for k in "234"]


def reconstruct(sample,assets,observations,projection,native):
    target = "visium_cytAssist_four::"+sample
    names = read_10x(native)[2]
    ab = names[names.feature_type=="Antibody Capture"]
    require(len(ab)>0 and not ab[["name","id"]].apply(lambda v:v.str.contains(
        r"MAC.?2|LGALS3|GALECTIN.?3|\bTOX\b",case=False)).any().any(),"Target must be physically unmeasured")
    info = load(Path("manifests/domains.json.gz"))["details"]
    axes = load(Path("manifests/sections.json.gz"))
    sections = SOURCES+[target]
    counts,images,values,genes,xyz,ids = [],[],[],[],[],[]
    for s in sections:
        rows = assets[assets.section==s]
        path = rows.matrix.to_numpy().astype(str).reshape(6)[0]
        query = s==target
        raw,obs,_,y,proteins,xy = canonical(path,s,query=query)
        names = sorted(observations.loc[observations.section==s,"id"])
        rowspec = axes[s]
        from hith.normalization import axis_hash
        order = rowspec["order"] if len(names)==rowspec["n"] else rowspec["unfiltered"][axis_hash(names)]
        chosen = np.asarray(names)[order]
        require(axis_hash(chosen)==rowspec["sha256"],"Unknown observations")
        ix = pd.Index(obs).get_indexer(chosen)
        require(min(ix)>=0,"Section membership changed")
        ids.append(chosen)
        if not query:
            values.append(pd.DataFrame(y[ix],columns=proteins))
            xyz.append(xy[ix].astype(float))
        with h5py.File(path) as f:
            var = f["var"]
            v = var["gene_name" if "gene_name" in var else "feature_name"]
            if isinstance(v,h5py.Group):
                names = v["categories"].asstr()[:][v["codes"][:]]
            else:
                names = v.asstr()[:]
            genes.append(pd.Index(names))
        x = raw[ix].astype("f4")
        counts.append(x.multiply(1e4/np.maximum(1,np.asarray(x.sum(1)))).log1p().tocsr())
        files = rows.set_index(["encoder","scale"]).path
        images.append(np.concatenate([project(align_scales(chosen,[files[e,j] for j in ("S1","S2","S3")]),name,projection)
                       for e,name in [("CTransPath","CTransPath"),("H-Optimus-0","HOptimus0")]],axis=1))
    axis = sorted(set.intersection(*[set(v[~v.duplicated(False)]) for v in genes]))
    x = sparse.vstack([a[:,np.flatnonzero(~v.duplicated(False))[v[~v.duplicated(False)].get_indexer(axis)]]
                       for a,v in zip(counts,genes)])
    sec = np.concatenate([np.repeat(s,len(i)) for s,i in zip(SOURCES,ids)])
    xy = np.vstack(xyz)
    role = split(sec,xy)[0]
    r,rs = rna_projection(x,np.r_[role==0,np.zeros(len(ids[-1]),bool)],23)
    labels = pd.concat(values,ignore_index=True,sort=True)
    y = labels.to_numpy("f4")
    keep = np.logical_and.reduce([np.isfinite(y[k]).sum(0)>=10 for k in [*role_masks(role).values(),role==3]])
    panel = labels.columns.to_numpy(str)[keep]
    y = y[:,keep]
    keys = np.char.add(np.char.add(sec,"\x1f"),np.concatenate(ids[:-1]))
    domains = {s:tuple(info[s]["domain"]) for s in sections}
    require(np.isfinite(y[:,list(panel).index("MAC2")]).sum()==1843 and
            np.isfinite(y[:,list(panel).index("TOX")]).sum()==2189,"Label provenance changed")
    return (r[:len(sec)],np.concatenate(images[:-1]),y,np.isfinite(y),sec,xy,panel,keys,domains),(
        r[len(sec):],images[-1],target,domains[target]),ids[-1],dict(axis=axis,rna=rs,image=projection)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample",choices=["tonsil","tonsil_add"])
    p.add_argument("assets")
    p.add_argument("observations")
    p.add_argument("projection")
    p.add_argument("native")
    p.add_argument("dest",type=Path)
    p.add_argument("--frozen",help="Trusted original (heads,weights,H1 states) tuple")
    a = p.parse_args()
    proj = torch.load(a.projection,map_location="cpu",weights_only=False)["projection"]
    t,e,ids,features = reconstruct(a.sample,pd.read_table(a.assets),pd.read_table(a.observations,dtype=str),proj,a.native)
    if a.frozen:
        heads,wt,states = torch.load(a.frozen,map_location="cpu",weights_only=False)
        model = dict(weights=wt,head=heads["F111"],panel=t[6],meta=states["META_FIT"],full=states["FULL_T"])
    else:
        model = api.train(*t)
    pred = api.predict(model,*e)
    a.dest.mkdir(parents=True,exist_ok=False)
    torch.save(dict(model=model,features=features),a.dest/"model.pt")
    np.savez_compressed(a.dest/"pred.npz",pred=pred,keys=ids,proteins=t[6],source=SOURCES,
                        support=[t[3][t[4]==s].sum(0) for s in SOURCES])
    print(a.sample,pred.shape,np.isfinite(pred).sum())


if __name__=="__main__":
    main()
