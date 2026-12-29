"""Input registration, counts and feature fitting."""
import h5py, numpy as np, pandas as pd
from collections import Counter
from scipy import sparse
from . import require
from .features import fit_pca, rna_projection, split, stored_projection
from .data import _canonical_protein_identifier
def text(x): return x.decode() if isinstance(x,bytes) else str(x)
def read_10x(path):
 with h5py.File(path,'r') as h:
  m=h['matrix']; x=sparse.csc_matrix((m['data'][...],m['indices'][...],m['indptr'][...]),shape=tuple(m['shape'][...])).T.tocsr()
  f=m['features']; z={k:[text(v) for v in f[k][...]] for k in ['id','name','feature_type']}
  z['genome']=[text(v) for v in f['genome'][...]] if 'genome' in f else ['']*len(z['id'])
  bar=[text(v) for v in m['barcodes'][...]]
  schema={'matrix_shape_input_feature_x_barcode':list(m['shape'][...]),'matrix_dtype':str(m['data'].dtype),'storage':'10x CSC','feature_fields':list(f.keys()),'matrix_keys':list(m.keys()),'n_barcodes':len(bar),'n_features':len(z['id']),'feature_type_counts':dict(Counter(z['feature_type']))}
 return x,bar,pd.DataFrame(z),schema
def read_positions(p):
 df=pd.read_csv(p); expected=['barcode','in_tissue','array_row','array_col','pxl_row_in_fullres','pxl_col_in_fullres']
 if not set(expected).issubset(df.columns):
  df=pd.read_csv(p,header=None,names=expected)
 if df.barcode.duplicated().any(): raise RuntimeError('duplicate position barcodes')
 return df.set_index('barcode',drop=False)

def union(values, observed, channels, panel):
    index=pd.Index([_canonical_protein_identifier(k) for k in channels])
    target=pd.Index([_canonical_protein_identifier(k) for k in panel])
    require(index.is_unique and target.is_unique, "Ambiguous protein aliases")
    cols=index.get_indexer(target)
    y=np.full((len(values),len(panel)),np.nan,'f4')
    m=np.zeros(y.shape,bool)
    m[:,cols>=0]=observed[:,cols[cols>=0]]
    y[:,cols>=0]=values[:,cols[cols>=0]]
    require(np.isfinite(y[m]).all(), "Nonfinite measured values")
    return np.where(m,y,np.nan),m


def normalize(raw, columns, mapped=None, aggregation=None):
    """Use all raw columns for library size, or all mapped columns in the B34 assay."""
    z=sparse.csr_matrix(raw,dtype='f4')
    require(np.isfinite(z.data).all() and z.data.min(initial=0)>=0, "Invalid counts")
    libs=np.asarray((z if mapped is None else z[:,mapped]).sum(1)).ravel().astype('f4')
    part=z[:,columns]
    if aggregation is not None:
        part=(part@aggregation).tocsr().astype('f4')
        part.sum_duplicates()
    part=part.multiply((1e4/np.maximum(libs,1))[:,None]).tocsr()
    part.data=np.log1p(part.data).astype('f4')
    return part


def align_scales(ids, files):
    require(len(files)==3, "Expected S1, S2 and S3 in order")
    blocks=[]
    for file in files:
        with np.load(file,allow_pickle=False) as z:
            axis=pd.Index(z['observation_ids' if 'observation_ids' in z else 'spot_ids'].astype(str))
            require(axis.is_unique and len(set(ids))==len(ids), "Duplicate observation")
            ix=axis.get_indexer(ids)
            require((ix>=0).all(), "Missing observation")
            a=z['embeddings'][ix].astype('f4')
            require(np.isfinite(a).all(), "Invalid embedding")
            blocks.append(a)
    return np.concatenate(blocks,axis=1)


def fit_features(counts, ctranspath, optimus, section, coordinates, seed=23):
    bank=split(section,coordinates)[0]==0
    r,rs=rna_projection(counts,bank,seed)
    c,cs=fit_pca(ctranspath,32,bank,seed)
    h,hs=fit_pca(optimus,32,bank,seed)
    state={name+'_'+k:v for name,d in [('RNA',rs),('CTransPath',cs),('HOptimus0',hs)] for k,v in d.items()}
    return r,np.concatenate([c,h],axis=1),stored_projection(state)
