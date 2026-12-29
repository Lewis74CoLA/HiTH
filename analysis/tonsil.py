"""Compare reference-marker levels between predicted rank groups."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from hith.biology import rk,adj


def summarize(sample,z):
    measured=pd.DataFrame(z["M"],columns=z["panel"])
    predicted=rk(z["P"])
    for protein in ["MAC2","TOX"]:
        if protein in measured:
            raise ValueError("Measured target")
        u=predicted[:,list(z["p"]).index(protein)]
        other=predicted.sum(1)-u
        for ref in ["CD68","PECAM1","CXCR5","CD19","MS4A1"]:
            b=rk(measured.drop(columns=ref)).mean(1)
            score=adj(u,rk(measured[ref]),np.c_[z["base"],other,b,b**2])
            low=measured[ref][u<=.2].mean()
            high=measured[ref][u>.8].mean()
            yield dict(sample=sample,protein=protein,ref=ref,low_group_ref_mean=low,high_group_ref_mean=high,
                       pct_change=100*(float(high)/float(low)-1),adjusted_rank_r=score,n_low=sum(u<=.2),n_high=sum(u>.8))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("output")
    a=p.parse_args()
    rows=[]
    for sample in ("tonsil","tonsil_add"):
        with np.load(a.directory/(sample+"_adjustment.npz")) as z:
            rows.extend(summarize(sample,z))
    pd.DataFrame(rows).to_csv(a.output,sep="\t",index=False)
