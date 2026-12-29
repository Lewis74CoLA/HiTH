"""Render native-scale panel summaries and matched transfer contrasts."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def matrix(pdf,table,title,diverging=False):
    data=table.to_numpy(float)
    norm=abs(data).max(0) if not np.isnan(data).any() else np.nanmax(abs(data),axis=0)
    fig,ax=plt.subplots(figsize=(max(7,table.shape[1]*1.25),max(3,table.shape[0]*.38+1.6)),layout="constrained")
    if diverging:
        norm=np.nanmax(abs(data))
    im=ax.imshow(data/np.where(norm==0,1,norm),cmap="RdBu_r" if diverging else "BuGn",
                 aspect="auto",vmin=-1 if diverging else 0,vmax=1)
    ax.set_xticks(range(len(table.columns)),table.columns,rotation=25,ha="right")
    ax.set_yticks(range(len(table)),table.index)
    for (i,j),val in np.ndenumerate(data):
        if np.isfinite(val):
            shade=im.cmap(im.norm(im.get_array()[i,j]))
            ax.text(j,i,f"{val:.4f}",ha="center",va="center",fontsize=8,
                    color="white" if np.dot(shade[:3],[.299,.587,.114])<.5 else "#112733")
    ax.set_title(title,loc="left",pad=15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("output")
    a=p.parse_args()
    with PdfPages(a.output) as pdf:
        t=pd.read_table(a.directory/"panels.tsv")
        for k,g in t[t.weight=="task"].groupby("panel"):
            x=g.set_index("model").rename(index={"F111":"HiTH"})
            matrix(pdf,x[["PCC","Spearman","MAE","RMSE"]],f"Fig. {k}   •   Task means   /   colour scaled by column")
        transfer(pdf, a.directory)


def transfer(pdf, directory):
    t=pd.read_table(directory/"routes.tsv")
    for k,g in t.groupby("panel"):
        g=g.copy()
        g["name"]=g.label+" · "+g.triple_arm
        if k=="d":
            g=g[g.schedule=="Compute-matched"]
        matrix(pdf,1000*g.pivot(index="name",columns="metric",values="M2_vs_M0"),
               f"Fig. S1{k}   •   Correlation gains and error reductions vs target only (×1000)",True)
    t=pd.read_table(directory/"protein_deltas.tsv")
    t["name"]=t.label+" · "+t.triple_arm
    for name,g in t[t.comparison=="M2 vs M0"].groupby("comparison"):
        x=g.pivot(index="protein",columns="name",values="mean_delta")
        for i in range(0,len(x.columns),6):
            matrix(pdf,1000*x.iloc[:,i:i+6],f"Fig. S1e   •   ΔPCC (×1000)   /   {name}",True)


if __name__=="__main__":
    main()
