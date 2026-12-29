"""Separate measurement-assisted and permutation experiments."""
import numpy as np, hashlib
from scipy.spatial import cKDTree
from . import require as req
ARMS=('F111_ONLY','IDW_ONLY_REAL','KNN_ONLY_REAL','F111_IDW_REAL','F111_KNN_REAL',
      'IDW_ONLY_PERMUTED','KNN_ONLY_PERMUTED','F111_IDW_PERMUTED','F111_KNN_PERMUTED')
def permutation(section,role,seedscope):
    ids=np.arange(len(section));out=ids.copy()
    seed=int(hashlib.sha256((seedscope+'G2_SHUFFLE_V1').encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed)
    role=role.astype(str)
    for a in sorted(set(role)):
        for sec in sorted(set(section[role==a])):
            ix=ids[(role==a)&(section==sec)]
            if len(ix)==1:raise ValueError('SHUFFLE_STRATUM_TOO_SMALL:'+sec+':'+str(a))
            order=ix.copy();rng.shuffle(order);shift=int(rng.integers(1,len(order)));out[order]=np.roll(order,shift)
    req(not (out==ids).any() and np.array_equal(role[out],role) and np.array_equal(section[out],section),'SHUFFLE_ROLE_OR_FIXED_POINT')
    return out,seed
 
def neighbours(coords,rx,qx,n,power=None):
    size=min(n,len(rx));req(size>=1,'EMPTY_REFERENCE_SET')
    d,j=cKDTree(coords[rx]).query(coords[qx],k=size)
    if d.ndim==1:d=d[:,None];j=j[:,None]
    if power is None:return j,np.full_like(d,1.0/size)
    z=d==0
    w=np.power(np.maximum(d,1e-6),-power)
    use=z.any(1);w[use]=z[use]
    return j,w/w.sum(1,keepdims=True)
 
def interpolate(coords,y,base,ref,query,plan):
    if "seed_perm" in plan:
        ki,w=neighbours(coords,ref,query,plan["knn_k"])
        w=w[...,None]
        p=base[query];z=y[ref];err=z-base[ref]
        perm=np.asarray(plan["seed_perm"])
        req(np.array_equal(np.sort(perm),np.arange(len(ref))),"Invalid reference permutation")
        return dict(F111_ONLY=p,KNN_ONLY_REAL=(z[ki]*w).sum(1),F111_KNN_REAL=p+(err[ki]*w).sum(1),
                    KNN_ONLY_PERMUTED=(z[perm][ki]*w).sum(1),F111_KNN_PERMUTED=p+(err[perm][ki]*w).sum(1))
    mj,wj=neighbours(coords,ref,query,10,plan['idw_power'])
    mk,wk=neighbours(coords,ref,query,plan['knn_k'])
    if np.ndim(y)==2:
        wj,wk=wj[...,None],wk[...,None]
    q=base[query];obs=y[ref];err=obs-base[ref]
    rand=np.random.default_rng(plan['seed']+811).permutation(len(ref))
    return dict(zip(ARMS,[q,(obs[mj]*wj).sum(1),(obs[mk]*wk).sum(1),
        q+(err[mj]*wj).sum(1),q+(err[mk]*wk).sum(1),(obs[rand][mj]*wj).sum(1),(obs[rand][mk]*wk).sum(1),
        q+(err[rand][mj]*wj).sum(1),q+(err[rand][mk]*wk).sum(1)],strict=True))
 

def anchor(err, anchors, queries, measured_anchor_residual, base_query):
    """Fit only on role-4 residuals. Queries and anchors use panel indices."""
    ix,af=np.array(queries),np.array(anchors)
    req(not set(queries).intersection(anchors), "Anchor overlap")
    k=len(af)
    if not k:return base_query.copy()
    ok=np.isfinite(err[:,af]).all(1)
    xs=err[:,af]; co=[];shift=[];counts=[]
    mean=np.nanmedian(xs[ok],axis=0) if ok.any() else np.zeros(k)
    scale=np.nanstd(xs[ok],axis=0) if ok.any() else np.ones(k)
    scale=np.where(scale>1e-10,scale,1.)
    xs=(xs-mean)/scale
    for j in ix:
        keep=ok&np.isfinite(err[:,j]);n=int(keep.sum());counts.append(n)
        if n<max(20,k+2):
            co.append(None);shift.append(None);continue
        xx=xs[keep];yy=err[keep,j]
        cent=xx.mean(0); yc=yy.mean()
        xx=xx-cent
        fit=np.linalg.solve(xx.T@xx+np.eye(k),xx.T@(yy-yc))
        co.append(fit.tolist());shift.append(float(yc-cent@fit))

    x=(measured_anchor_residual-mean)/scale
    fitted=np.full_like(base_query,np.nan,dtype='f4')
    for j,w in enumerate(co):
        if w is not None:
            fitted[:,j]=base_query[:,j]+x@np.array(w)+shift[j]
    return fitted
