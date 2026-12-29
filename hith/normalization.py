from __future__ import annotations
import numpy as np
from . import require
import hashlib
def axis_hash(ids):return hashlib.sha256("\n".join(map(str,ids)).encode()).hexdigest()

EPS = 1e-8

def robust_scale(values: np.ndarray) -> tuple[float, str]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), "NO_SUPPORT"
    candidates = (
        ((np.quantile(values, .75) - np.quantile(values, .25)) / 1.349, "IQR_DIV_1P349"),
        (1.4826 * np.median(np.abs(values - np.median(values))), "MAD_TIMES_1P4826"),
        (np.std(values), "STD"),
    )
    for scale, reason in candidates:
        if np.isfinite(scale) and scale > EPS:
            return float(scale), reason
    return float("nan"), "TRAIN_ZERO_OR_UNSTABLE_SCALE"

def _cofactors(y: np.ndarray, mask: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, list[str]]:
    result = np.full(y.shape[1], np.nan, dtype=np.float64)
    reasons = []
    for j in range(y.shape[1]):
        scale, reason = robust_scale(y[train & mask[:, j], j])
        result[j] = scale
        reasons.append(reason)
    return result, reasons

def opt(x):
    return float(x) if np.isfinite(x) else None

def role_masks(r):
    return dict(OOF_A=np.isin(r,[0,2]),OOF_B=np.isin(r,[0,1]),META_FIT=np.isin(r,[1,2]),FULL_T=np.ones(len(r),bool))

def select_state(rows,domain,j):
    for level,key in [('DATASET',domain[0]),('PLATFORM_ASSAY',domain[1]),('GLOBAL','GLOBAL')]:
        result=rows.get((level,key,j))
        if result is not None and result['valid']:return result
    return None

def fit_compact(y,m,fit,groups,keys,proteins,bank):
    """Exact algebra factored by fitted domain. Oracle parity is checked against imported MAIN H1."""
    yy=np.asarray(y[fit],dtype='f8')
    mm=m[fit]
    require(np.isfinite(yy[mm]).all(),'MARKED_T_TARGET_NONFINITE')
    g=np.asarray(groups,dtype=str)[fit]
    ids=keys[fit]
    c,reasons=_cofactors(yy,mm,np.ones(len(yy),bool))
    transformed=np.zeros_like(yy)
    valid=np.isfinite(c)&(c>EPS)
    transformed[:,valid]=np.arcsinh(yy[:,valid]/c[None,valid])
    result={}
    for level,k in [('DATASET',g[:,0]),('PLATFORM_ASSAY',g[:,1]),('GLOBAL',np.repeat('GLOBAL',len(g)))]:
        for d in sorted(set(k)):
            use=k==d
            stamp=axis_hash(ids[use])
            for j,p in enumerate(proteins):
                current=use & mm[:,j] & np.isfinite(transformed[:,j])
                v=transformed[current,j]
                n=len(v)
                vcenter=float(np.median(v)) if n else np.nan
                s,reason=robust_scale(v)
                if n<10:s=np.nan;reason='INSUFFICIENT_SUPPORT'
                valid_entry=bool(np.isfinite(vcenter) and np.isfinite(s) and s>EPS and n>=10 and valid[j])
                result[level,d,j]=dict(role=bank,level=level,key=d,protein=str(p),cofactor=opt(c[j]),
                    cofactor_method=reasons[j],center=opt(vcenter),scale=opt(s),fit_rows=n,fit_mask_key_SHA256=axis_hash(ids[current]),
                    domain_roster_SHA256=stamp,scale_rule=reason,valid=valid_entry)
    return c,result

def maps(stats,domain,p):
    c=np.full(p,np.nan);s=c.copy();levels=[];counts=[]
    for j in range(p):
        q=select_state(stats,domain,j)
        levels.append(q['level'] if q else 'TRAIN_UNSUPPORTED')
        counts.append(q['fit_rows'] if q else 0)
        if q:c[j],s[j]=q['center'],q['scale']
    return c,s,levels,counts

def encode(v,c,s,k):
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        return ((np.arcsinh(np.asarray(v,'f8')/k)-c)/s).astype('f4')

def decode(z,c,s,k):
    v=np.asarray(z,'f8')*s+c
    with np.errstate(over='ignore',invalid='ignore',divide='ignore',under='ignore'):
        y=np.sinh(v)*k
        # Only fall back when direct sinh overflows intermediate float64.
        q=np.isfinite(v)&(~np.isfinite(y)) & np.isfinite(k)&(k>0)
        if q.any():
            a=np.abs(v[q])
            t=np.log(np.broadcast_to(k,v.shape)[q])+a-np.log(2.)+np.log(-np.expm1(-2*a))
            y[q]=np.copysign(np.exp(t),v[q])
        keep=np.isfinite(y)&(np.abs(y)<=np.finfo('f4').max)
        return np.where(keep,y,np.nan).astype('f4')

def convert(vec,section,domains,panel,state,reverse=False,strict=True):
    k,levels=state;p=len(panel)
    out=np.empty_like(vec,dtype='f4')
    for sec in sorted(set(section)):
        use=section==sec
        center,scale,_,_=maps(levels,domains[sec],p)
        selectors=(slice(None),)+(None,)*(vec.ndim-2)
        if reverse:out[use]=decode(vec[use],center[selectors],scale[selectors],k[selectors])
        else:out[use]=encode(vec[use],center[selectors],scale[selectors],k[selectors])
    if strict:
        require(np.isfinite(out).all(),'H1_INVERSE_OR_ENCODE_NONFINITE; cells='+str((~np.isfinite(out)).sum()))
    return out
