"""Compare scratch, joint and source-initialized training for one MLP expert."""
import argparse
from types import SimpleNamespace
import numpy as np
import torch
from hith.transfer import expert, inf
from hith import require


def read(path):
    with np.load(path) as z:
        x,y=z["x"].astype("f4"),z["y"].astype("f4")
        mask=z["mask"].astype(bool)
        fit=z["roles"]=="train"
        require(mask.shape==y.shape and np.isfinite(y[mask]).all() and fit.any(),"Invalid supervision")
        return SimpleNamespace(x=x,y=np.where(mask,y,0),mask=mask,fit=fit,keys=z["keys"],test=z["roles"]=="test")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("output")
    p.add_argument("--draw",type=int,required=True)
    p.add_argument("--weight",type=float,default=1.)
    p.add_argument("--seed",type=int,default=23)
    a=p.parse_args()
    src,tgt=read(a.source),read(a.target)
    require(not set(src.keys[src.fit])&set(tgt.keys) and tgt.test.any() and a.draw>0,"Invalid transfer split")
    def train(d,**kw):
        return expert(d.x,d.y,d.mask,d.fit,a.seed,"cpu",**kw)[0]
    models={"scratch":train(tgt),"joint":train(tgt,source=src,draw=a.draw,weight=a.weight),
            "finetuned":train(tgt,initial=train(src,source_mode=True,draw=int((src.fit&src.mask.any(1)).sum())))}
    pred={k:inf(v,tgt.x[tgt.test],tgt.y.shape[1],"cpu") for k,v in models.items()}
    np.savez_compressed(a.output,keys=tgt.keys[tgt.test],**pred)
    torch.save(models,a.output+".pt")
