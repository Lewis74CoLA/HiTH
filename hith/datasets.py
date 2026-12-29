"""Readers for count, antibody, spatial imaging and canonical section files."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from . import require
from .preprocessing import read_10x, read_positions, align_scales
from .normalization import axis_hash
from .splits import load


def array(node):
    if isinstance(node,h5py.Dataset):
        return node[:]
    kind=node.attrs["encoding-type"]
    if kind=="dataframe":
        return np.column_stack([node[c][:] for c in node.attrs["column-order"]])
    require(kind in ("csr_matrix","csc_matrix"),"Unsupported sparse matrix")
    cls=sparse.csr_matrix if kind=="csr_matrix" else sparse.csc_matrix
    return cls(tuple(node[k][:] for k in ("data","indices","indptr")),shape=node.attrs["shape"]).tocsr()


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def axis(group):
    return group[group.attrs["_index"]].asstr()[:].astype(str)


def canonical(path,section,directory=Path("manifests"),query=False):
    channels=pd.read_table(directory/"channels.tsv",dtype=str)
    ch=channels.loc[channels.section==section]
    layer,n=json.loads((directory/"layers.json").read_text())[section]
    with h5py.File(path) as f:
        obs,genes=axis(f["obs"]),axis(f["var"])
        require(len(obs)==n and len(ch)>0,"Unexpected section")
        counts=array(f["layers"][layer])
        if query:
            return counts,obs,genes,None,None,array(f["obsm/spatial"])
        y=dense(array(f["obsm"][ch.matrix.iloc[0]]))
        if section.startswith(("GSE198353","GSE263333")):
            idx=pd.Index(f["uns/protein/feature_ids"].asstr()[:]).get_indexer(ch.column_or_id)
        else:
            idx=ch.column_or_id.astype(int).to_numpy()
        require(min(idx)>=0 and max(idx)<y.shape[1],"Channel mapping failed")
        y=y[:,idx]
        mask=np.isfinite(y)
        if "protein_measured_mask" in f["obsm"]:
            mask &= dense(array(f["obsm/protein_measured_mask"]))[:,idx].astype(bool)
        xy=array(f["obsm/spatial"])
    return counts,obs,genes,np.where(mask,y,np.nan),ch.protein.to_numpy(str),xy


def mtx(matrix,barcodes,features):
    x=mmread(str(matrix)).T.tocsr()
    ids=pd.read_table(barcodes,header=None,dtype=str)[0].to_numpy(str)
    f=pd.read_table(features,header=None,dtype=str)
    require(x.shape==(len(ids),len(f)),"Matrix Market axes must be feature by observation")
    return x,ids,f


def clr(x):
    log=np.log1p(x.astype("f4"))
    return log-log.mean(1,keepdims=True)


def pla(path,ids):
    z=pd.read_table(path,index_col=0).loc[:,ids]
    for old,new in [("VCAM1","CD40"),("CD29","CD279"),("LFA1","CD11a")]:
        z.index=z.index.str.replace("^"+old+"_B:",new+"_A:",regex=True)
    z=z.loc[~z.index.str.contains(":.*_A|_B:|HLADPRQ")].copy()
    z.index=z.index.str.replace("_A|_B","",regex=True)
    require(z.index.is_unique,"Duplicate PLA pairs")
    # A homotypic pair contributes twice.
    left,right=zip(*(i.split(":") for i in z.index),strict=True)
    sums=z.groupby(list(left)).sum().add(z.groupby(list(right)).sum(),fill_value=0)
    x=sums.T.to_numpy("f4")
    x=np.log1p(x/np.exp(np.log1p(x).mean(1,keepdims=True)))
    keep=~sums.index.str.contains("igg|isotype|control",case=False)
    return x[:,keep],sums.index[keep].to_numpy(str)


def visium(c):
    if "barcodes" in c:
        x,ids,features=mtx(c["matrix"],c["barcodes"],c["features"])
        f=features.rename(columns={0:"id",1:"name",2:"feature_type"})
        if "feature_type" not in f:
            f["feature_type"]="Gene Expression"
    else:
        x,ids,f,_=read_10x(c["matrix"])
    ids=np.asarray(ids,str)
    ge=f.feature_type.eq("Gene Expression").to_numpy()
    ab=f.feature_type.eq("Antibody Capture").to_numpy()
    names=f.loc[ab,"name"].to_numpy(str)
    y=dense(x[:,ab]).astype("f4")
    study=c["section"].split("::")[0]
    if c.get("antibody_hash"):
        require(axis_hash(names)==c["antibody_hash"],"Unrecognized antibody order")
    bio=~pd.Series(names).str.contains("igg|isotype|control",case=False).to_numpy(bool)
    if study=="GSE304749":
        y,names=pla(c["pla"],ids)
    elif study=="GSE263079":
        y,names=clr(np.asfortranarray(y))[:,bio],names[bio]
    elif study=="GSE278662":
        y,names=clr(np.ascontiguousarray(y))[:,bio],names[bio]
    elif study in ("GSE289326","GSE322883"):
        y,names=clr(y[:,bio]),names[bio]
    elif study.startswith("GSE237183") and "pseudospots" in c:
        v=pd.read_csv(c["pseudospots"],index_col="spot_id").reindex(ids)
        y,names=v.to_numpy("f4"),v.columns.to_numpy(str)
    elif study.startswith("GSE237183"):
        cells=pd.read_csv(c["codex"])
        v=cells.groupby("barcode")[c["markers"]].mean().reindex(ids)
        data=np.log1p(v)
        y=((data-data.mean())/data.std(ddof=1).replace(0,np.nan)).to_numpy("f4")
        names=np.asarray(c["markers"],str)
    if "registered" in c:
        xy=pd.read_table(c["registered"],index_col="id").loc[ids,["x","y"]].to_numpy(float)
    else:
        pos=read_positions(c["positions"]).loc[ids]
        xy=pos[["pxl_col_in_fullres","pxl_row_in_fullres"]].to_numpy(float)
        if "scalefactors" in c:
            xy*=float(json.loads(Path(c["scalefactors"]).read_text())["tissue_hires_scalef"])
    return x[:,ge],ids,f.loc[ge,"id"].to_numpy(str),y,names,xy


def xenium(c):
    cells=pd.read_csv(c["cells"]).set_index("cell_id")
    tx=pd.read_parquet(c["transcripts"],columns=["cell_id","feature_name","is_gene"])
    tx=tx[tx.is_gene.fillna(False)&tx.cell_id.isin(cells.index)]
    genes=pd.Index(sorted(tx.feature_name.unique()))
    x=sparse.coo_matrix((np.ones(len(tx),"i4"),(cells.index.get_indexer(tx.cell_id),
                        genes.get_indexer(tx.feature_name))),shape=(len(cells),len(genes))).tocsr()
    q=pd.read_csv(c["comet"]).set_index("cell_id").reindex(cells.index)
    markers=[k for k in q if k.endswith("_mean") and k!="DAPI_mean"]
    ref=cells[["x_centroid","y_centroid"]].to_numpy(float)/.2125
    transform=np.linalg.inv(np.loadtxt(c["he_matrix"],delimiter=","))
    xy=np.c_[ref,np.ones(len(cells))]@transform.T
    return x,cells.index.to_numpy(str),genes.to_numpy(str),q[markers].to_numpy("f4"),np.array(markers),xy[:,:2]/xy[:,2:]


def dbit(c):
    ids,rows=[],[]
    with open(c["matrix"]) as stream:
        genes=stream.readline().rstrip("\r\n").split("\t")[1:]
        for line in stream:
            key,values=line.split("\t",1)
            row=np.fromstring(values,sep="\t",dtype=np.float32)
            require(len(row)==len(genes),"Invalid DBiT row width")
            rows.append(sparse.csr_matrix(row))
            ids.append(key)
    if c["section"].endswith("::GSM9239734"):
        genes=[g.removesuffix("__transcript") if g.endswith("__transcript") and "--" not in g else g for g in genes]
    cells=pd.read_csv(c["codex"])
    markers=c["markers"]
    y=cells.groupby("spotname")[markers].sum(min_count=1).reindex(ids)
    if "registered" in c:
        xy=pd.read_table(c["registered"],index_col="id").loc[ids,["x","y"]].to_numpy(float)
    else:
        require(c.get("paper_registration"),"Supply registered DBiT coordinates")
        xy=np.array([name.split("x") for name in ids],float)
    return sparse.vstack(rows),np.array(ids),np.asarray(genes),y.to_numpy("f4"),np.array(markers),xy


def paired(c):
    x,ids,f=mtx(*c["rna"])
    y,pids,p=mtx(*c["antibody"])
    aligned=pd.Index(pids).get_indexer(ids)
    if "positions" in c:
        xy=read_positions(c["positions"]).reindex(ids)[["pxl_col_in_fullres","pxl_row_in_fullres"]]
    else:
        xy=pd.read_table(c["registered"],index_col="id").reindex(ids)[["x","y"]]
    return x,ids,f[0].to_numpy(str),np.where((aligned>=0)[:,None],dense(y[aligned]),np.nan),p[0].to_numpy(str),xy.to_numpy(float)


def read(c,manifests=Path("manifests")):
    s=c["section"]
    if c.get("paper_rows") and c["format"]=="visium":
        c=dict(c,antibody_hash=load(manifests/"axes.json.gz").get(s,{}).get("antibody"))
    if c["format"]=="canonical":
        blocks=canonical(c["matrix"],s,manifests)
    else:
        blocks={"visium":visium,"paired":paired,"xenium":xenium,"dbit":dbit}[c["format"]](c)
    x,ids,genes,y,proteins,xy=blocks
    x=sparse.csr_matrix(x)
    require(x.shape==(len(ids),len(genes)) and y.shape==(len(ids),len(proteins)) and len(set(ids))==len(ids),"Invalid axes")
    if c.get("paper_registration"):
        require(c.get("paper_rows") and c["format"]!="canonical" and
                not {"registered","scalefactors"}.intersection(c),"Use native full-resolution positions")
    if c.get("paper_rows"):
        spec=load(manifests/"sections.json.gz")[s]
        full=sorted(ids)
        order=spec["order"] if len(full)==spec["n"] else spec["unfiltered"][axis_hash(full)]
        ix=pd.Index(ids).get_indexer(np.asarray(full)[order])
        require(axis_hash(ids[ix])==spec["sha256"],"Section identity mismatch")
        x,ids,y,xy=x[ix],ids[ix],y[ix],xy[ix]
        if c["format"]!="canonical":
            maps=load(manifests/("raw.json.gz" if c.get("paper_registration") else "axes.json.gz"))
            if s in maps:
                spec=maps[s]
                require(axis_hash(genes)==spec["hash"],"Unrecognized raw gene axis")
                x,genes=x[:,spec["cols"]],genes[spec["cols"]]
                x.sort_indices()
                if "targets" in spec:
                    require(axis_hash(proteins)==spec["native_hash"],"Unrecognized protein axis")
                    y=y[:,spec["targets"]]
                    proteins=pd.read_table(manifests/"channels.tsv").query("section == @s").protein.to_numpy(str)
                if c.get("paper_registration") and "grid" in spec:
                    xy=np.column_stack([pd.Series(xy[:,j]).map(dict(p)) for j,p in enumerate(spec["grid"])])
                    require(hashlib.sha256(xy.astype("<f8").tobytes()).hexdigest()==spec["registered_hash"],
                            "Grid registration mismatch")
                elif c.get("paper_registration"):
                    t, correction, expected = spec["alignment"]
                    t = np.asarray(t)
                    xy = xy[:,0:1]*t[0]+xy[:,1:2]*t[1]+t[2]
                    xy = np.ascontiguousarray(xy, dtype="<f8")
                    xy.view("<i8")[:] += np.array(correction,"<i8")
                    require(hashlib.sha256(xy.tobytes()).hexdigest()==expected,"Image registration mismatch")
        if s.startswith("visium_cytAssist_four") and c["format"]=="visium" and y.shape[1]:
            table=pd.read_table(manifests/"channels.tsv")
            targets=table[table.section==s]
            y,proteins=y[:,targets.column_or_id.astype(int)],targets.protein.to_numpy(str)
        if s.startswith("GSE322883") and c["format"]=="visium":
            y=np.asfortranarray(y)
            sd=y.std(0)
            y=np.clip((y-y.mean(0))/np.where(sd>0,sd,1),-10,10)
        if c["format"]=="visium" and s.startswith(("GSE263079","GSE278662","GSE289326","GSE322883")):
            table=pd.read_table(manifests/"channels.tsv")
            labels=table[table.section==s].protein.to_numpy(str)
            require(len(labels)==len(proteins),"Unexpected target count")
            proteins=labels
    require(np.isfinite(x.data).all() and x.data.min(initial=0)>=0 and np.isfinite(xy).all(),"Invalid counts or positions")
    a=dict(ids=ids,data=x.data,indices=x.indices,indptr=x.indptr,genes=genes,coordinates=xy,
           keys=np.char.add(s+"::",ids),section=np.repeat(s,len(ids)),domain=np.tile([s.split("::")[0],c["platform"]],(len(ids),1)))
    if not c.get("query"):
        require(y.shape[1] and np.isfinite(y).any(),"No observed protein")
        a.update(y=y.astype("f4"),mask=np.isfinite(y),proteins=proteins)
    if "embeddings" in c:
        for name,encoder in [("ctranspath","CTransPath"),("optimus","H-Optimus-0")]:
            a[name]=align_scales(ids,[Path(c["embeddings"])/f"{encoder}_S{i}.npz" for i in (1,2,3)])
    return ids,a


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--manifests",type=Path,default=Path("manifests"))
    a=p.parse_args()
    ids,data=read(json.loads(a.config.read_text()),a.manifests)
    with a.output.open("xb") as f:
        np.savez_compressed(f,**data)
    pd.DataFrame(dict(id=ids,x=data["coordinates"][:,0],y=data["coordinates"][:,1])).to_csv(a.output.with_suffix(".points.tsv"),sep="\t",index=False)
    print(len(ids),len(data["genes"]),len(data.get("proteins",[])))
