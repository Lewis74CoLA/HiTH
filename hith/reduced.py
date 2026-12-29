"""Predeclared modality and predictor ablation graphs."""
from . import training as pilot, require
import numpy as np, torch
from torch import nn
from torch.nn import functional as tf
import copy,time

class Reduced(nn.Module):
    def __init__(self,arm,p,dr,dh):
        super().__init__()
        self.arm=arm
        d=32
        if arm in ('RNA_ONLY','HISTOLOGY_ONLY'):
            self.mod=True
            self.proj=nn.Linear(dr if arm=='RNA_ONLY' else dh,d)
            self.context=nn.Linear(2*p,d,bias=False)
            self.mix=nn.Linear(d,p)
            self.residual=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,p))
            self.beta=nn.Parameter(torch.zeros(p))
            self.anchor=nn.Parameter(torch.zeros(p))
        else:
            self.mod=False
            self.r=nn.Linear(dr,d)
            self.h=nn.Linear(dh,d)
            self.rs=nn.Linear(p,d,bias=False)
            self.hs=nn.Linear(p,d,bias=False)
            self.context=nn.Linear(p,d,bias=False)
            self.sr,self.sh=nn.Linear(d,d),nn.Linear(d,d)
            self.pr,self.ph=nn.Linear(d,d),nn.Linear(d,d)
            self.dr,self.dh=nn.Linear(2*d,d),nn.Linear(2*d,d)
            self.mix=nn.Linear(3*d,d)
            self.route=nn.Linear(d,p)
    def forward(self,r,h,x,b,cap,scale,negative=None):
        if self.mod:
            t=torch.tanh(self.proj(r if self.arm=='RNA_ONLY' else h)+.25*self.context(b.flatten(1)))
            f=torch.lerp(x[...,0],x[...,1],self.mix(t).sigmoid())
            ds=x[...,1]-x[...,0]
            dg=(ds/scale).tanh()
            z=self.residual(t)+self.beta+.5*dg+self.anchor*f.tanh()
            return f+cap*torch.tanh(.25*z.tanh()*scale*dg/cap),f.new_zeros(()),0
        ctx=self.context(b[...,2].tanh())
        zr=self.r(r)+.25*(self.rs(b[...,0])+ctx)
        zh=self.h(h)+.25*(self.hs(b[...,1])+ctx)
        sr,sh=self.sr(zr),self.sh(zh)
        pr,ph=self.pr(zr),self.ph(zh)
        rr,hh=(sr+sh)*.5+pr,(sr+sh)*.5+ph
        g=self.route(torch.tanh(self.mix(torch.cat((rr,hh,rr*hh),-1)))).sigmoid()
        f=torch.lerp(x[...,0],x[...,1],g)
        loss=f.new_zeros(());n=0
        if self.training:
            ar,ah=tf.normalize(sr,dim=0),tf.normalize(sh,dim=0)
            off=(ar.T@tf.normalize(pr,dim=0)).square().mean()+(ah.T@tf.normalize(ph,dim=0)).square().mean()
            rec=tf.mse_loss(self.dr(torch.cat((sr,pr),-1)),zr.detach())+tf.mse_loss(self.dh(torch.cat((sh,ph),-1)),zh.detach())
            loss=.02*(tf.mse_loss(sr,sh)+off+rec)
            k=len(negative)
            a,c=tf.normalize(sr[:k],dim=-1),tf.normalize(sh[:k],dim=-1)
            logits=a@c.T/.15
            allowed=negative|torch.eye(k,dtype=torch.bool)
            v=allowed.sum(-1)>1
            n=int(v.sum())
            if n:
                target=torch.arange(k)[v]
                z=logits.masked_fill(~allowed,-1e4)
                loss=loss+.025*(tf.cross_entropy(z[v],target)+tf.cross_entropy(z.T[v],target))
        return f,loss,n

def soft_reference(y,m,x,fit,sec):
    vals=[]
    for k in range(2):
        li=[pilot.corr(y[q,j],x[q,j,k]) for z in sorted(set(sec[fit])) for j in range(y.shape[1])
            for q in (fit&m[:,j]&(sec==z),)]
        f=[p for p in li if np.isfinite(p)]
        vals.append(np.mean(f) if f else 0.)
    w=np.exp(np.asarray(vals)-max(vals))
    return (w/w.sum()).tolist()

def context(arm,y,mask,r,h,x,fit,sec,prot):
    norms={}
    def standard(k,v):
        t,c,s=pilot.standard(v,fit)
        norms[k]=(c,s)
        return t
    if arm in ('RNA_ONLY','HISTOLOGY_ONLY'):
        im=int(arm=='HISTOLOGY_ONLY')
        xc=x[:,:,:,im]
        w=soft_reference(y,mask,xc,fit,sec)
        a=(xc.astype('f8')*w).sum(-1)
        cap=np.maximum(.05,np.nanquantile(np.where(mask[fit],abs(a[fit]-y[fit]),np.nan),.95,axis=0)).astype('f4')
        scale=np.maximum(.05,np.nanquantile(np.where(mask[fit],abs(xc[fit,:,1]-xc[fit,:,0]),np.nan),.95,axis=0)).astype('f4')
        xr=np.empty((len(r),0),'f4') if im else standard('r',r)
        xh=standard('h',h) if im else np.empty((len(r),0),'f4')
        b=np.stack((standard('x0',xc[...,0]),standard('x1',xc[...,1])),axis=-1)
        aux=dict(norms=norms,w=w,cap=cap,scale=scale,arm=arm)
    else:
        xc=x[:,:,int(arm=='SK_ONLY'),:]
        yt=np.r_[y[fit],np.full_like(y,np.nan)]
        mt=np.r_[mask[fit],np.zeros_like(mask)]
        f=np.arange(len(yt))<fit.sum()
        z,sel,meta=pilot.select_alpha_s3(yt,mt,f,~f,np.r_[sec[fit],sec],prot,
                                       np.r_[xc[fit,:,0],xc[...,0]],np.r_[xc[fit,:,1],xc[...,1]])
        require(not meta['test_labels_seen_by_selector'],'REDUCED_S3_ROLE')
        anchor=z[~f]
        xr,xh=standard('r',r),standard('h',h)
        b=np.stack((standard('x0',xc[...,0]),standard('x1',xc[...,1]),anchor),axis=-1)
        aux=dict(arm=arm,norms=norms,sel=sel,scale=np.ones(len(prot),'f4'),cap=np.ones(len(prot),'f4'))
    require(all(np.isfinite(v).all() for v in (xc,b,aux['scale'],aux['cap'])),'REDUCED_CONTEXT_NONFINITE')
    return (xr,xh,xc,b),aux

def negatives_factory(r,h,sec,coords,fit):
    near=np.full((len(r),8),-1)
    for k in sorted(set(sec[fit])):
        ix=np.flatnonzero(fit&(sec==k))
        if len(ix)>1:
            _,nb=pilot.cKDTree(coords[ix]).query(coords[ix],k=min(9,len(ix)))
            near[ix,:nb.shape[1]-1]=ix[nb[:,1:]]
    both=np.concatenate((r,h),1)
    both/=np.maximum(np.linalg.norm(both,axis=1,keepdims=True),1e-9)
    def create(ix):
        i=ix[:96]
        nn=(near[i,None,:]==i[None,:,None]).any(-1)
        okay=(both[i]@both[i].T<.90)&~nn&~nn.T
        np.fill_diagonal(okay,False)
        return torch.from_numpy(okay)
    return create

def train(arm,y,m,r,h,x,roles,sec,coord,prot,seed=23):
    fit=roles==1;select=roles==2
    y=np.where(m&(fit|select)[:,None],y,0).astype('f4')
    data,s=context(arm,y,m,r,h,x,fit,sec,prot)
    t=[torch.from_numpy(v) for v in data]
    ys,ms=torch.from_numpy(y),torch.from_numpy(m)
    cap,scale=(torch.from_numpy(s[k]) for k in ('cap','scale'))
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Reduced(arm,len(prot),r.shape[1],h.shape[1])
    cfg=pilot.CONFIG['head']
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    fn=None if net.mod else negatives_factory(r,h,sec,coord,fit)
    fit_ix=np.flatnonzero(fit)
    select_idx=np.flatnonzero(select)
    best=float('inf');state=None;trace=[];nneg=0
    def go(ix,ng=None):return net(*(a[ix] for a in t),cap,scale,ng)
    for epoch in range(1,cfg['max_epochs']+1):
        start=time.monotonic();net.train();fit_loss=0.;n=0;gn=0.
        order=rng.permutation(fit_ix)
        for first in range(0,len(order),cfg['batch']):
            take=order[first:first+cfg['batch']]
            mask=ms[take]
            length=int(mask.sum())
            if not length:continue
            pred,aux,nn=go(take,fn(take) if fn is not None else None)
            loss=(pred[mask]-ys[take][mask]).square().mean()
            opt.zero_grad(set_to_none=True)
            require(bool(torch.isfinite(loss+aux)),'REDUCED_LOSS_NONFINITE')
            (loss+aux).backward()
            g=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
            opt.step()
            gn=max(gn,float(g));nneg+=nn;fit_loss+=float(loss.detach())*length;n+=length
        net.eval()
        with torch.inference_mode():
            mask=ms[select_idx]
            val=float((go(select_idx)[0][mask]-ys[select_idx][mask]).square().mean())
        require(n and np.isfinite(val),'REDUCED_MSE_NONFINITE')
        trace.append(dict(epoch=epoch,fit_mse=fit_loss/n,select_mse=val,grad_norm_max=gn,elapsed_seconds=time.monotonic()-start))
        if val<best:best=val;sel=epoch;state=copy.deepcopy(net.state_dict())
        if epoch>=cfg['minimum_epochs'] and epoch-sel>=cfg['patience']:break
    require(state is not None and (fn is None or nneg),'REDUCED_NO_CHECKPOINT_OR_NEGATIVES')
    return dict(**s,state=state,dr=r.shape[1],dh=h.shape[1]),trace,dict(epochs=len(trace),selected_epoch=sel,
                        n_parameters=sum(v.numel() for v in net.parameters()),contrastive_anchors=nneg)

def alpha_prediction(x,section,prot,sel):
    weights={(a['section_id'],a['protein_id']):a['effective_weight'] for a in sel}
    base={a['protein_id']:a['alpha_p'] for a in sel}
    a=np.array([weights.get((section,p),base[p]) for p in prot])[None,:]
    return ((1-a)*x[...,0]+a*x[...,1]).astype('f4')

def infer(arm,r,h,x,section,prot,p):
    src=arm
    def standard(k,v):
        c,s=p['norms'][k]
        return ((v-c)/s).clip(-8,8).astype('f4')
    if src in ('RNA_ONLY','HISTOLOGY_ONLY'):
        im=int(src=='HISTOLOGY_ONLY');xc=x[:,:,:,im]
        ref=(xc.astype('f8')*p['w']).sum(-1).astype('f4')
        xr=np.empty((len(r),0),'f4') if im else standard('r',r)
        xh=standard('h',h) if im else np.empty((len(r),0),'f4')
        b=np.stack((standard('x0',xc[...,0]),standard('x1',xc[...,1])),axis=-1)
    else:
        xc=x[:,:,int(src=='SK_ONLY'),:]
        ref=alpha_prediction(xc,section,prot,p['sel'])
        xr,xh=standard('r',r),standard('h',h)
        b=np.stack((standard('x0',xc[...,0]),standard('x1',xc[...,1]),ref),axis=-1)
    net=Reduced(src,len(prot),p['dr'],p['dh'])
    net.load_state_dict(p['state'],strict=True);net.eval()
    t=[torch.from_numpy(v) for v in (xr,xh,xc,b,p['cap'],p['scale'])]
    with torch.inference_mode():
        pred=np.concatenate([net(*(a[i:i+512] for a in t[:4]),*t[4:])[0].numpy()
                             for i in range(0,len(x),512)])
    return pred,ref
