from __future__ import annotations
import numpy as np
from . import require
from sklearn.utils.extmath import randomized_svd

def project(x,keys,proj):
    c,s,p=[proj[keys+'_'+v] for v in ('center','scale','components')]
    return (((x-c)/s)@p.T).astype('f4')

def split(sec,xy):
    role=np.full(len(sec),-1,dtype='i1')
    bounds={}
    for name in sorted(set(sec)):
        ix=np.flatnonzero(sec==name)
        a=xy[ix]
        if len(ix)<140 or not np.isfinite(a).all():
            bounds[name]=dict(status='NO_WITHIN_SECTION_FIVE_ROLE_GEOMETRY',T_rows=len(ix))
            continue
        axis=int(np.argmax(np.ptp(a,axis=0)))
        v=a[:,axis]
        percentiles=(.065,.095,.30,.33,.535,.565,.77,.80) if len(ix)<250 else (.185,.215,.385,.415,.585,.615,.785,.815)
        cuts=np.quantile(v,percentiles)
        lower,upper=cuts[::2],cuts[1::2]
        if not np.all(lower<upper) or not np.all(upper[:-1]<lower[1:]):
            bounds[name]=dict(status='INSUFFICIENT_DISTINCT_COORDINATE_CUTS',T_rows=len(ix))
            continue
        role[ix]=np.select([v<=lower[0],(v>=upper[0])&(v<=lower[1]),(v>=upper[1])&(v<=lower[2]),
                            (v>=upper[2])&(v<=lower[3]),v>=upper[3]],[0,1,2,3,4],default=-1)
        bounds[name]=dict(status='PASS_SECTION_LOCAL_GUARD',axis=axis,left=lower.tolist(),right=upper.tolist(),
                          role_counts=[int((role[ix]==i).sum()) for i in range(5)],guarded_out=int((role[ix]==-1).sum()))
    counts=[int((role==j).sum()) for j in range(5)]
    require(counts[0]>=8 and min(counts[1:])>=30,'NO_LEGAL_FIVE_ROLE_GEOMETRY:'+str(counts))
    return role,bounds

def projected_held(r,h,pre):
    R=project(r,'RNA',pre)
    C=project(h[0],'CTransPath',pre)
    H=project(h[1],'HOptimus0',pre)
    return R,np.concatenate((C,H),axis=1)

def fit_pca(x,n,bank,seed):
    x=np.asarray(x,dtype='f4')
    tr=x[bank]
    center=tr.mean(0,dtype='f8').astype('f4')
    scale=tr.std(0,dtype='f8',ddof=0).astype('f4')
    scale=np.where(scale>0,scale,1)
    rank=min(n,int(bank.sum())-1,x.shape[1])
    _,s,components=randomized_svd((tr-center)/scale,n_components=rank,n_iter=4,random_state=seed)
    require(s[-1]>0 and np.isfinite(s).all(),'T_FIT_PROJECTION_RANK')
    features=((x-center)/scale)@components.T
    require(np.isfinite(features).all(),'PCA_PROJECTION_NONFINITE')
    return features.astype('f4'),dict(center=center,scale=scale,components=components)

def rna_projection(rna,bank,seed):
    t=rna[bank]
    expressed=np.asarray((t>0).sum(0)).ravel()>=max(2,min(10,int(bank.sum()*.01)))
    ind=np.flatnonzero(expressed)
    mean=np.asarray(t[:,ind].mean(0)).ravel()
    var=np.asarray(t[:,ind].power(2).mean(0)).ravel()-mean**2
    hvg=ind[np.lexsort((ind,var))[-2000:]]
    require(len(hvg)>0,'NO_T_EXPRESSED_RNA_FEATURES')
    val,state=fit_pca(rna[:,hvg].toarray(),128,bank,seed)
    return val,dict(HVG=hvg,**state)


def stored_projection(state):
    """Mirror the historical NPZ handoff before per-section matrix products.

    NumPy preserves fully Fortran-contiguous arrays but writes non-contiguous
    SVD slices in C order. Strides affect BLAS dispatch even at equal values.
    """
    return {key: (x if x.flags.f_contiguous else np.ascontiguousarray(x))
            for key, x in state.items()}
