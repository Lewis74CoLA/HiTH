"""Execute one frozen anchor or sparse-reference plan with disjoint query labels."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from hith import require
from hith.splits import load
from hith.normalization import axis_hash
from hith.auxiliary import anchor,interpolate,ARMS
from hith.evaluation import score


def run(z,unit,kind,index,paired=False,score_output=True):
    data=load(Path("manifests") / ("paired_measurement.json.gz" if paired else "measurement.json.gz"))[unit]
    require(axis_hash(z["spot"])==data["axis_sha256"],"Wrong E order")
    plan=data[kind][index]
    panel=pd.Index(z["protein"])
    y,base=z["truth"].astype("f4"),z["pred"].astype("f4")
    require(panel.is_unique and y.shape==base.shape==(len(z["spot"]),len(panel)),"Invalid matrices")
    if kind=="anchor":
        cols=panel.get_indexer(plan["queries"])
        a=panel.get_indexer(plan["anchors"])
        require((cols>=0).all() and (a>=0).all(),"Missing anchor or query")
        rows=np.arange(len(y))
        err=z["held_residuals"]
        require(err.shape[1]==len(panel) and np.all(z["held_role"]==4),"Need held T residuals")
        pred=anchor(err,a,cols,y[:,a]-base[:,a],base[:,cols])
        outputs={"base":base[:,cols],"anchor":pred}
        if len(a):
            x=y[:,a]-base[:,a]
            perm=np.random.default_rng(plan["seed"]+811).permutation(len(x))
            outputs["permuted"]=anchor(err,a,cols,x[perm],base[:,cols])
    else:
        cols=panel.get_indexer(plan["query_proteins"])
        require((cols>=0).all(),"Missing sparse query")
        ref=np.array(plan["spot_indices"])
        rows=np.setdiff1d(np.arange(len(y)),ref)
        if paired:
            require(np.isfinite(y[np.ix_(ref,cols)]).all(), "Incomplete paired references")
            outputs={k:v.astype("f4") for k,v in interpolate(z["coordinates"],y[:,cols],base[:,cols],ref,rows,plan).items()}
        else:
            outputs={k:np.full((len(rows),len(cols)),np.nan,"f4") for k in ARMS}
            for j,c in enumerate(cols):
                rr=ref[np.isfinite(y[ref,c])]
                valid=np.isfinite(y[rows,c])
                if min(len(rr),valid.sum())<3:
                    continue
                for k,v in interpolate(z["coordinates"],y[:,c],base[:,c],rr,rows[valid],plan).items():
                    outputs[k][valid,j]=v
    truth=y[np.ix_(rows,cols)]
    common=np.isfinite(truth)
    for values in outputs.values():
        common &= np.isfinite(values)
    metrics=np.array([[score(v[m].astype(float),p[m].astype(float)) for v,p,m in zip(truth.T,x.T,common.T)]
                      for x in outputs.values()]) if score_output else None
    return dict(**outputs,metrics=metrics,models=list(outputs),spot=z["spot"][rows],protein=z["protein"][cols],common=common)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("unit")
    p.add_argument("kind",choices=["anchor","sparse"])
    p.add_argument("index",type=int)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--paired", action="store_true", help="Use the fixed query and KNN5 archive")
    a=p.parse_args()
    with np.load(a.input) as z:
        np.savez_compressed(a.output,**run(z,a.unit,a.kind,a.index,a.paired))
