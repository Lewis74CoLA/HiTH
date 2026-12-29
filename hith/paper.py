"""Train and predict one registered task from section matrices and six image blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from . import api, require
from .ablations import ENCODERS, SCALES, VIEWS, projection, apply_blocks
from .auxiliary import permutation
from .datasets import canonical
from .features import projected_held, split
from .preprocessing import align_scales, normalize, fit_features
from .normalization import axis_hash
from .splits import load, reconstruct


def centers(xy,obs,s,manifests,ix,detail):
    coords = xy.astype("<f8")
    if "lookup" in detail:
        coords = np.column_stack([pd.Series(coords[:,j]).map(dict(p)) for j,p in enumerate(detail["lookup"])])
    elif detail["coordinate_transform"]:
        transform = np.array(detail["coordinate_transform"])
        coords = coords[:,0:1]*transform[0]+coords[:,1:2]*transform[1]+transform[2]
    # Preserve the signed pixel centers exactly. Rounding alone can change kNN ties.
    if detail["roundoff"]:
        source = load(manifests/"sections.json.gz")[s]
        order = source["order"] if len(obs)==source["n"] else source["unfiltered"][axis_hash(sorted(obs))]
        idx = pd.Index(obs).get_indexer(np.asarray(sorted(obs))[order])
        corrected = coords[idx]
        corrected.view("<i8")[:] += np.array(detail["roundoff"],"<i8")
        require(hashlib.sha256(corrected.tobytes()).hexdigest()==detail["coord_hash"],"Pixel registration drift")
        coords[idx] = corrected
    return coords[ix]


def prepare(matrix, ids, s, panel, spec, kind, data, manifests, query):
    registered = Path(matrix).suffix==".npz"
    if registered:
        with np.load(matrix,allow_pickle=False) as z:
            obs,genes,xy = z["ids"],z["genes"],z["coordinates"]
            require(np.all(z["section"]==s) and len(np.unique(obs))==len(obs),"Section mismatch")
            raw=sparse.csr_matrix((z["data"],z["indices"],z["indptr"]),shape=(len(obs),len(genes)))
            if not query:
                targets,proteins=np.where(z["mask"],z["y"],np.nan),z["proteins"]
    else:
        raw, obs, genes, targets, proteins, xy = canonical(matrix, s, manifests, query)
    detail, blocks = data["details"][s], data["blocks"]
    digest = hashlib.sha256(json.dumps(list(genes),separators=(",",":"),ensure_ascii=False).encode())
    require(digest.hexdigest()==detail["gene_hash"], f"Gene axis differs in {s}")
    ix = pd.Index(obs).get_indexer(ids)
    require(min(ix)>=0, "Missing observations")
    if registered:
        require(hashlib.sha256(xy.astype("<f8").tobytes()).hexdigest()==detail["coord_hash"],
                "Expected registered pixel centers in paper order")
        require(axis_hash(obs)==load(manifests/"sections.json.gz")[s]["sha256"],"Observation order differs")
        coords=xy[ix]
    else:
        coords = centers(xy,obs,s,manifests,ix,detail)
    values = np.full((len(ix),len(panel)),np.nan,"f8")
    if not query:
        cols = pd.Index(proteins).get_indexer(panel)
        values[:,cols>=0] = targets[np.ix_(ix,cols[cols>=0])]
    x = sparse.csr_matrix(raw[ix],dtype="f4")
    if kind=="MOUSE":
        lookup = blocks[detail["mouse"]]
        z = normalize(x,[lookup[g] for g in blocks[spec["axis"]]])
    elif kind=="HUMAN_B34":
        cols, indices, ptr, mapped = blocks[detail["b34"]]
        agg = sparse.csr_matrix((np.ones(len(indices),"f4"),indices,ptr),shape=(len(cols),blocks[spec["axis"]]))
        z = normalize(x,cols,mapped,agg)
    else:
        z = normalize(x,blocks[spec["column_maps"][s]])
    return z, coords, values


def blocks(views):
    return {(e,s):x for e,v in zip(ENCODERS,views) for s,x in zip(SCALES,np.split(v,3,axis=1))}


def run(unit, observations, assets, dest, manifests=Path("manifests"), arm="F111", view="FULL"):
    data = load(manifests/"domains.json.gz")
    case = data["rules"][unit]
    _,rows = next(reconstruct(manifests,observations,[unit]))
    test = rows.loc[rows.role=="E"].reset_index(drop=True)
    union = pd.Index(case["panel"])
    result = np.full((len(test),len(union)),np.nan,"f4")
    domains = {s:tuple(d["domain"]) for s,d in data["details"].items()}
    dest.mkdir(parents=True,exist_ok=False)
    for index,spec in enumerate(case["domains"]):
        panel = np.array(spec["proteins"],str)
        def part(s,ids,query):
            subset = assets[assets.section==s]
            require(subset.matrix.nunique()==1 and len(subset)==6, f"Invalid asset manifest for {s}")
            files = subset.set_index(["encoder","scale"]).path
            z,xy,y = prepare(subset.matrix.iloc[0],ids,s,panel,spec,case["kind"],data,manifests,query)
            return (z,xy,y,*[align_scales(ids,[files[e,k] for k in SCALES]) for e in ENCODERS])
        train = pd.concat([rows.loc[(rows.role=="T") & (rows.section==s)] for s in spec["train"]])
        sec = train.section.to_numpy(str)
        keys = (train.section+"\x1f"+train.id).to_numpy(str)
        require(len(keys)==spec["n"],"Training roster size mismatch")
        parts = [part(s,f.id.to_numpy(str),False) for s,f in train.groupby("section",sort=False)]
        counts = sparse.vstack([a[0] for a in parts]).tocsr()
        xy,y,c,h = [np.concatenate(v) for v in list(zip(*parts))[1:]]
        role = split(sec,xy)[0]
        require(hashlib.sha256(role.tobytes()).hexdigest()==spec["roles"],"Spatial guard changed")
        r,img,state = fit_features(counts,c,h,sec,xy)
        def project(z,views):
            return projected_held(z[:,state["RNA_HVG"]].toarray(),views,state)
        if case["reproject"]:
            r,img = [np.concatenate(v) for v in zip(*(project(p[0],p[3:]) for p in parts))]
        weights = None
        if view!="FULL":
            info = dict(role=role,sec=sec,projection=state,pub={"META_FIT":{"fit_roster_SHA256":spec["meta_hash"]}})
            img,weights,_,_ = projection(view,blocks([c,h]),info)
        model = api.train(r,img,y,np.isfinite(y),sec,xy,panel,keys,domains,arm=arm)
        torch.save(dict(model=model,projection=state,view=view,scalers=weights,unit=unit,index=index),dest/f"domain_{index}.pt")
        for s in spec["sections"]:
            ix = np.flatnonzero(test.section==s)
            z,_,_,c,h = part(s,test.id.to_numpy(str)[ix],True)
            r,img = project(z,[c,h])
            if weights:
                img = apply_blocks(blocks([c,h]),weights,VIEWS[view][-1])
            if view=="SHUFFLED":
                if len(ix)==1:
                    continue
                seed = pd.read_table(manifests/"tasks.tsv").set_index("unit").at[unit,"E_role_hash"]
                img = img[permutation(np.repeat(s,len(ix)),np.repeat("E",len(ix)),seed)[0]]
            result[np.ix_(ix,union.get_indexer(panel))] = api.predict(model,r,img,s,domains[s])
    np.savez_compressed(dest/"pred.npz",pred=result,spot=test.id.to_numpy(str),section=test.section.to_numpy(str),
                        protein=union.to_numpy(str),keys=(test.section+"\x1f"+test.id).to_numpy(str),proteins=union.to_numpy(str))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("unit")
    p.add_argument("observations")
    p.add_argument("assets")
    p.add_argument("dest",type=Path)
    p.add_argument("--arm",default="F111")
    p.add_argument("--view",choices=["FULL",*VIEWS],default="FULL")
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.unit,pd.read_table(a.observations,dtype=str,keep_default_na=False),pd.read_table(a.assets),a.dest,arm=a.arm,view=a.view)
