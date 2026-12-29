"""Map-level spatial statistics and donor-level paired inference."""
import argparse
from hith.statistics import inference, donor_values
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from hith.spatial.graph import build_symmetric_knn_graph
from hith.spatial.metrics import evaluate_protein
from .endpoints import tissue_geometry, average_precision, correlation

def boundary(membership, neighbors, active):
    return ((membership[:, None] != membership[neighbors]) & active).any(axis=1)


def boundary_f1(truth, prediction, xy, pitch):
    if not truth.any():
        return np.nan
    if not prediction.any():
        return 0.0
    ref, guess = xy[truth], xy[prediction]
    precision = (cKDTree(ref).query(guess)[0] <= pitch).mean()
    recall = (cKDTree(guess).query(ref)[0] <= pitch).mean()
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def analyze(t):
    t=t.dropna(subset=["truth","pred","x","y"])
    xy=t[["x","y"]].to_numpy(float)
    y,p=t.truth.to_numpy(float),t.pred.to_numpy(float)
    graph=build_symmetric_knn_graph(xy,t.key.to_numpy(str))
    stats=evaluate_protein(y,p,np.ones(len(y),bool),graph)
    pitch,nbr,use=tissue_geometry(xy)
    for q in (.8,.9):
        hot,low=y>np.quantile(y,q),y<=np.quantile(y,1-q)
        pred=p>np.quantile(p,q)
        stats[f"AP_{q}"]=average_precision(hot,p)
        stats[f"boundary_F1_{q}"]=boundary_f1(boundary(hot,nbr,use),boundary(pred,nbr,use),xy,pitch)
        if "umi" in t:
            detected=t.umi.to_numpy()>0
            for k,m,v,x in [("RNA_positive_low",detected,low,-p),("RNA_zero_high",~detected,hot,p)]:
                stats[f"{k}_{q}"]=average_precision(v[m],x[m]) if m.any() else np.nan
    for col in t:
        if col.startswith(("fraction_","marker_")):
            stats[col+"_PCC"]=correlation(t[col].to_numpy(),p)
            stats[col+"_coenrichment"]=np.mean((p>np.quantile(p,.8))&(t[col].to_numpy()>t[col].quantile(.8)))
    if "region" in t:
        for k,g in t.groupby("region"):
            stats["PCC_"+str(k)]=correlation(g.truth,g.pred)
    return {k:v for k,v in stats.items() if np.isscalar(v)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("table")
    p.add_argument("output")
    p.add_argument("--bootstrap",action="store_true")
    p.add_argument("--s3",action="store_true",help="Use the supplementary single-gene comparison seed")
    a=p.parse_args()
    if a.s3 and not a.bootstrap:
        p.error("--s3 requires --bootstrap")
    df=pd.read_table(a.table)
    result=[]
    if a.bootstrap:
        for key,g in df.groupby("endpoint"):
            v=donor_values(g).to_numpy()
            if not len(v):
                raise ValueError("No verified donors")
            seed=str(key)
            if a.s3:
                task={"RNA+ low-Q classification":"G02","RNA0 high-Q classification":"G03"}[key]
                seed=f"{(task,key,'AUPRC',0.8)}/single/eligible/delta_vs_best"
            lo,hi,prob,effect=inference(v,seed)
            if a.s3:
                prob=np.nan
            result.append(dict(endpoint=key,n=len(v),mean=v.mean(),low=lo,high=hi,p=prob,effect=effect))
    else:
        for (sec,k),g in df.groupby(["section","protein"]):
            result.append(dict(section=sec,protein=k,**analyze(g)))
    pd.DataFrame(result).to_csv(a.output,sep="\t",index=False)
