#!/usr/bin/env python3
"""Native-crash-isolated Scanpy Seurat-v3 HVG worker."""
import argparse
from pathlib import Path
import numpy as np
from scipy import sparse
import anndata as ad
import scanpy as sc

if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--n-select',type=int,required=True);p.add_argument('--span',required=True);a=p.parse_args()
    z=np.load(a.input,allow_pickle=False);shape=tuple(np.asarray(z['shape'],dtype=int));matrix=sparse.csr_matrix((z['data'],z['indices'],z['indptr']),shape=shape);genes=np.asarray(z['gene_ids']).astype(str);obj=ad.AnnData(X=matrix);obj.var_names=genes;kwargs={} if a.span=='DEFAULT' else {'span':float(a.span)}
    sc.pp.highly_variable_genes(obj,flavor='seurat_v3',n_top_genes=a.n_select,subset=False,inplace=True,**kwargs);selected=np.flatnonzero(obj.var['highly_variable'].to_numpy(dtype=bool)).astype(np.int64)
    if len(selected)!=a.n_select:raise RuntimeError(f'HVG_COUNT_MISMATCH:{len(selected)}:{a.n_select}')
    tmp=a.output.with_suffix('.partial.npz');np.savez_compressed(tmp,selected=selected);tmp.replace(a.output)
