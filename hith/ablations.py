"""Refit encoder or scale subsets on role zero."""
import numpy as np, hashlib
from sklearn.utils.extmath import randomized_svd
from . import require as req
from .auxiliary import permutation
SCALES=('S1','S2','S3')
ENCODERS=('CTransPath','H-Optimus-0')
VIEWS={'CTP32':(32,0,SCALES),'CTP64':(64,0,SCALES),'HOPT32':(0,32,SCALES),'HOPT64':(0,64,SCALES),
    'S1':(32,32,('S1',)),'S2':(32,32,('S2',)),'S3':(32,32,('S3',)),
    'S1_S2':(32,32,('S1','S2')),'S1_S3':(32,32,('S1','S3')),'S2_S3':(32,32,('S2','S3')),
    'SHUFFLED':(32,32,SCALES)}
SEED=23
def hsh(*items):
    q=hashlib.sha256()
    for item in items:
        a=np.ascontiguousarray(item)
        q.update(str(a.shape).encode());q.update(a.dtype.str.encode());q.update(a.view(np.uint8))
    return q.hexdigest()
def apply_blocks(parts,scalers,scales):
    ans=[]
    for encoder,pre in scalers.items():
        for x in (pre['center'],pre['scale'],pre['components']):req(np.isfinite(x).all(),'BAD_FROZEN_PROJECTION')
        v=np.concatenate([parts[encoder,s] for s in scales],axis=1)
        z=((v-pre['center'])/pre['scale'])@pre['components'].T
        req(np.isfinite(z).all(),'BAD_PROJECTED_IMAGE')
        ans.append(z)
    return np.concatenate(ans,axis=1)
 
def projection(v,blocks,bb):
    a,b,sc=VIEWS[v];scalers={};output=[];ranks=[]
    fit=bb['role']==0
    for encoder,n,prefix in zip(ENCODERS,(a,b),('CTransPath','HOptimus0'),strict=True):
        if n==0:continue
        x=np.concatenate([blocks[encoder,s] for s in sc],axis=1)
        if v=='SHUFFLED':
            pre={k:bb['projection'][prefix+'_'+k] for k in ('center','scale','components')}
            p=((x-pre['center'])/pre['scale'])@pre['components'].T
            effective=pre['components'].shape[0]
        else:
            target=x[fit]
            center=target.mean(0,dtype='f8').astype('f4')
            scale=target.std(0,dtype='f8',ddof=0).astype('f4')
            scale=np.where(scale>0,scale,1)
            rank=min(n,int(fit.sum())-1,x.shape[1]);req(rank>=1,'NO_PROJECTION_RANK')
            _, s, comp=randomized_svd((target-center)/scale,n_components=rank,n_iter=4,random_state=SEED)
            req(np.isfinite(s).all() and s[0]>0,'PROJECTION_SINGULAR')
            effective=int((s>s[0]*max(target.shape)*np.finfo('f4').eps).sum())
            req(effective>=1,'ZERO_EFFECTIVE_IMAGE_PCA_RANK')
            pre=dict(center=center,scale=scale,components=comp[:effective])
            p=((x-center)/scale)@pre['components'].T
        ranks.append(dict(encoder=encoder,requested=n,actual=effective,fit_rows=int(fit.sum())))
        scalers[encoder]=pre;output.append(p.astype('f4'))
    X=np.concatenate(output,axis=1)
    shuffle=dict()
    if v=='SHUFFLED':
        ix,seed=permutation(bb['sec'],bb['role'],bb['pub']['META_FIT']['fit_roster_SHA256'])
        X=X[ix];shuffle=dict(seed=seed,permutation_sha256=hsh(ix),historical_rule='G2 seeded random circular derangement within physical section and role, now inner roles separated')
    req(np.isfinite(X).all(),'NONFINITE_T_PROJECTED_IMAGE')
    return X,scalers,ranks,shuffle
