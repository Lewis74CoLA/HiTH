from __future__ import annotations
import numpy as np
from . import require
import torch, copy, time
from scipy.spatial import cKDTree
from .fusion import Fusion, VERSION
from .context import select_alpha_s3
from . import kernels
CONFIG={'MLP': {'epochs': 28, 'batch': 1024, 'lr': 0.0001, 'weight_decay': 0.0005, 'grad_clip': 1}, 'SK': {'n_components': 256, 'gamma_multiplier': 1.0, 'alpha': 0.1}, 'head': {'max_epochs': 40, 'patience': 4, 'minimum_epochs': 6, 'batch': 256, 'lr': 0.001, 'weight_decay': 0.0001, 'grad_clip': 5}}

def _mlp_network(input_dim: int, output_dim: int):
    from torch import nn

    return nn.Sequential(
        nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25),
        nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25),
        nn.Linear(128, output_dim),
    )

def standard(x,fit):
    xf=x[fit]
    center=xf.mean(0);scale=xf.std(0,ddof=0)
    scale=np.where(scale>1e-7,scale,1.)
    return ((x-center)/scale).clip(-8,8).astype('f4'),np.asarray(center,dtype='f4'),np.asarray(scale,dtype='f4')

class Cpu:
    device=torch.device('cpu')
    torch=torch
    def chunks(self,ix,n,input_dim=128):
        for a in range(0,len(ix),2048):
            yield ix[a:a+2048]
    def chunk_rows(self,*args): return 2048
    def cleanup(self): pass

def fit_mlp(x,y,mask,fit,seed):
    torch.manual_seed(seed)
    net=_mlp_network(x.shape[1],y.shape[1])
    cfg=CONFIG['MLP']
    tx=torch.from_numpy(x);ty=torch.from_numpy(y);mk=torch.from_numpy(mask)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    ix=np.flatnonzero(fit&mask.any(1));rnd=np.random.default_rng(seed)
    hist=[]
    for epoch in range(cfg['epochs']):
        st=time.monotonic(); val=0.;n=0
        order=rnd.permutation(ix)
        for start in range(0,len(order),cfg['batch']):
            take=order[start:start+cfg['batch']]
            v=mk[take]; fitp=net(tx[take])
            loss=(fitp[v]-ty[take][v]).square().mean()
            require(torch.isfinite(loss).item(),'EXPERT_MLP_LOSS_NONFINITE')
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['grad_clip'],error_if_nonfinite=True);opt.step()
            m=int(v.sum());n+=m;val+=float(loss.detach())*m
        hist.append(dict(epoch=epoch+1,fit_mse=val/n,elapsed_seconds=time.monotonic()-st))
    with torch.inference_mode():
        net.eval()
        p=torch.cat([net(z) for z in tx.split(2048)]).numpy()
    require(np.isfinite(p).all(),'EXPERT_MLP_PREDICTION_NONFINITE')
    return p,net.state_dict(),hist

def fit_sk(x,y,mask,fit,seed):
    cfg=CONFIG['SK'];cpu=Cpu();gamma=kernels._median_gamma(x[fit])*cfg['gamma_multiplier']
    mapper=kernels.fit_nystrom(x[fit],np.repeat('GLOBAL',int(fit.sum())),gamma,cfg['n_components'],cpu,False)
    empty=np.zeros(len(x),bool)
    seen=np.ones(y.shape[1],bool)
    state=dict(gamma=gamma,landmarks=mapper.landmarks.numpy(),normalization=mapper.normalization.numpy(),groups=[])
    allp=np.full(y.shape,np.nan,'f4')
    groups=kernels._groups(mask,fit,empty,seen)
    for cols in groups:
        use=fit&mask[:,cols[0]]
        coeff,bias,_=kernels._fit_group_spectral(mapper,x,y,use,cols,[cfg['alpha']],cpu)
        c,b=coeff[0],bias[0]
        state['groups'].append(dict(columns=cols,coef=c.numpy(),bias=b.numpy()))
        for ix,z in kernels._transformed_parts(mapper,x,np.arange(len(x)),cpu):
            allp[ix[:,None],cols]=(z@c+b).numpy()
    require(np.isfinite(allp).all(),'EXPERT_KRR_PREDICTION_NONFINITE')
    return allp,state

def corr(y,p):
    if len(y)<3 or np.ptp(y)==0 or np.ptp(p)==0:
        return np.nan
    return float(np.corrcoef(y,p)[0,1])

def make_context(y,m,x,fit,sec,prot):
    n=len(x); idx=(np.arange(fit.sum()+n)<fit.sum())
    yt=np.concatenate([y[fit],np.full((n,len(prot)),np.nan,dtype='f4')])
    mt=np.concatenate([m[fit],np.zeros((n,len(prot)),bool)])
    labels=np.r_[sec[fit],sec]
    folds=[]; weight_receipt=[]
    for expert in range(2):
        a,b=x[:,:,expert,0],x[:,:,expert,1]
        result,receipt,meta=select_alpha_s3(yt,mt,idx,~idx,labels,prot,
                           np.r_[a[fit],a],np.r_[b[fit],b])
        require(meta['test_labels_seen_by_selector'] is False,'S3_HELD_TARGET_LEAK')
        folds.append(result[~idx])
        weight_receipt.append(receipt)
    s3=np.stack(folds,-1).astype('f4')
    score=[]
    for k in range(2):
        values=[]
        for name in sorted(set(sec[fit])):
            for p in range(len(prot)):
                use=fit&m[:,p]&(sec==name)
                values.append(corr(y[use,p],s3[use,p,k]))
        finite=[v for v in values if np.isfinite(v)]
        score.append(np.mean(finite) if finite else 0.)
    score=np.asarray(score,'f8'); weights=np.exp(score-score.max());weights/=weights.sum()
    f5=np.sum(s3.astype('f8')*weights,axis=-1).astype('f4')
    cap=np.maximum(.05,np.nanquantile(np.where(m[fit],abs(f5[fit]-y[fit]),np.nan),.95,axis=0)).astype('f4')
    scale=np.maximum(.05,np.nanquantile(np.where(m[fit],abs(s3[fit,:,1]-s3[fit,:,0]),np.nan),.95,axis=0)).astype('f4')
    require(all(np.isfinite(x).all() for x in (s3,f5,cap,scale)), 'T_ONLY_CONTEXT_NONFINITE')
    return s3,f5,cap,scale,dict(S3_selector=weight_receipt,F5_fit_PCC=score.tolist(),F5_weights=weights.tolist())

def fit_head(arm,y,mask,r,h,x,roles,sec,coords,prot,seed,device='cpu'):
    fit=roles==1;sel=roles==2;held=roles==3
    m=mask & (fit|sel)[:,None]
    # Final-held targets are absent from every train/early-stop argument.
    sealed=np.where(m,y,0).astype('f4')
    s3,f5,cap,scale,weights=make_context(sealed,m,x,fit,sec,prot)
    norms={}
    def stat(key,values):
        v,c,s=standard(values,fit)
        norms[key]=dict(mean=c,scale=s)
        return v
    data=[stat('r',r),stat('h',h),x,f5,s3,
          np.stack([stat('bm',s3[...,0]),stat('bk',s3[...,1])],axis=-1)]
    t=[torch.from_numpy(a).to(device) for a in data]
    cap_t=tuple(torch.from_numpy(a).to(device) for a in (cap,scale))
    fit_idx=np.flatnonzero(fit)
    contrastive=arm.endswith('1')
    near=np.full((len(y),8),-1,int)
    for ss in sorted(set(sec[fit])) if contrastive else ():
        ii=np.flatnonzero(fit&(sec==ss))
        if len(ii)>1:
            _,ind=cKDTree(coords[ii]).query(coords[ii],k=min(9,len(ii)))
            nei=ii[ind[:,1:]]
            near[ii,:nei.shape[1]]=nei
    both=np.concatenate((r,h),axis=1) if contrastive else None
    if contrastive:
        both/=np.maximum(np.linalg.norm(both,axis=1,keepdims=True),1e-9)
    def negatives(ix):
        ix=ix[:96];val=both[ix]
        nn=(near[ix,None,:]==ix[None,:,None]).any(-1)
        ok=(val@val.T<.90)&~nn&~nn.T
        np.fill_diagonal(ok,False)
        return torch.from_numpy(ok).to(device)
    cfg=CONFIG['head'];torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Fusion(arm,len(prot),r.shape[1],h.shape[1]).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    def go(ix,neg=None,diag=False):
        return net(*(a[ix] for a in t),*cap_t,neg=neg,diagnostic=diag)
    tg=torch.from_numpy(sealed).to(device)
    m_t=torch.from_numpy(m).to(device)
    trace=[]; selected=0;best=float('inf');best_state=None
    negative_count=0
    asynchronous=str(device).startswith('cuda')
    for epoch in range(1,cfg['max_epochs']+1):
        ts=time.monotonic(); fit_total=0.;fit_count=0
        net.train();order=rng.permutation(fit_idx)
        if asynchronous:
            loss_sum=torch.zeros((),dtype=torch.float64,device=device)
            negative_sum=torch.zeros((),dtype=torch.int64,device=device)
            valid_epoch=torch.ones((),dtype=torch.bool,device=device)
        for a in range(0,len(order),cfg['batch']):
            ix=order[a:a+cfg['batch']]
            keep=m_t[ix]
            n=int(m[ix].sum()) if asynchronous else int(keep.sum())
            if not n:
                continue
            p,aux,info=go(ix,negatives(ix) if contrastive else None)
            error=(p[keep]-tg[ix][keep]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            if not asynchronous:
                require(torch.isfinite(error+aux).item(),'F111_TRAIN_NONFINITE')
            (error+aux).backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['grad_clip'],error_if_nonfinite=not asynchronous)
            optimizer.step()
            if asynchronous:
                valid_epoch&=torch.isfinite(norm)&torch.isfinite(error.detach()+aux.detach())
                loss_sum+=n*error.detach().double()
                negative_sum+=info.get('negative_anchors',0)
            else:
                fit_total+=n*float(error.detach())
                negative_count+=int(info.get('negative_anchors',0))
            fit_count+=n
        if asynchronous:
            require(bool(valid_epoch),'NONFINITE_GPU_HEAD_OR_GRADIENT')
            fit_total=float(loss_sum)
            negative_count+=int(negative_sum)
        net.eval()
        with torch.inference_mode():
            q,_,_=go(np.flatnonzero(sel))
            val=float((q[m_t[sel]]-tg[sel][m_t[sel]]).square().mean())
        require(fit_count>0 and np.isfinite(val),'META_SELECT_EMPTY_OR_NONFINITE')
        trace.append(dict(epoch=epoch,fit_mse=fit_total/fit_count,select_mse=val,elapsed_seconds=time.monotonic()-ts))
        if val<best:
            best=val;selected=epoch;best_state=copy.deepcopy(net.state_dict())
        if epoch>=cfg['minimum_epochs'] and epoch-selected>=cfg['patience']:
            break
    require(best_state is not None and (not net.c or negative_count>0),'NO_LEGAL_C09_NEGATIVES_OR_CHECKPOINT')
    net.load_state_dict(best_state)
    net.eval()
    with torch.inference_mode():
        idx=np.flatnonzero(held); p=[];caps=[];route=[]
        for a in range(0,len(idx),512):
            pred,_,m=go(idx[a:a+512],diag=True)
            p.append(pred.cpu().numpy()); caps.append(float(m['max_cap_fraction']));route.append(float(m['weight_mass_error']))
        out=np.concatenate(p)
    require(np.isfinite(out).all() and max(caps)<=1.000001 and max(route)<1e-6,'F111_HELD_NUMERIC_OR_GRAPH_MATH')
    return out,dict(state={k:v.cpu() for k,v in best_state.items()},normalization=norms,cap=cap,scale=scale,selectors=weights,
                seed=seed,phase8_graph=VERSION,expert_order=['MLP','SK'],modality_order=['RNA','Image']),trace,dict(
                selected_epoch=selected,epochs=len(trace),C09_negative_anchors=negative_count,
                max_B15_cap_fraction=max(caps),max_C09_weight_mass_error=max(route),
                A18_B15_C09_active=[int(net.a),int(net.b),int(net.c)],
                n_parameters=sum(p.numel() for p in net.parameters()),training_backend=device), f5[held]

def experts(r,h,state,p):
    answers=np.empty((len(r),p,2,2),dtype='f4')
    for i,(x,k) in enumerate(((r,'RNA'),(h,'Histology'))):
        net=_mlp_network(x.shape[1],p)
        net.load_state_dict(state['MLP_'+k],strict=True)
        net.eval()
        xp=torch.from_numpy(x)
        with torch.inference_mode():
            answers[:,:,0,i]=torch.cat([net(v) for v in xp.split(2048)]).numpy()
        d=state['SK_'+k]
        phi=kernels.NystromMap(torch.from_numpy(d['landmarks']),torch.from_numpy(d['normalization']),d['gamma'],{})
        for ix,z in kernels._transformed_parts(phi,x,np.arange(len(x)),Cpu()):
            for d2 in d['groups']:
                answers[ix[:,None],d2['columns'],1,i]=(z@torch.from_numpy(d2['coef'])+torch.from_numpy(d2['bias'])).numpy()
    require(np.isfinite(answers).all(),'NONFINITE_E_EXPERT')
    return answers

def heads(r,h,x,fit,section,p):
    s3=[]
    for k,rr in enumerate(fit['selectors']['S3_selector']):
        effective={(z['section_id'],z['protein_id']):z['effective_weight'] for z in rr}
        alpha_p={z['protein_id']:z['alpha_p'] for z in rr}
        alpha=np.array([effective.get((section,name),alpha_p[name]) for name in p])[None,:]
        s3.append((alpha*x[:,:,k,1]+(1-alpha)*x[:,:,k,0]).astype('f4'))
    b=np.stack(s3,-1)
    f5=(b.astype('f8')*np.asarray(fit['selectors']['F5_weights'])).sum(-1).astype('f4')
    def norm(k,x):
        z=fit['normalization'][k]
        return ((x-z['mean'])/z['scale']).clip(-8,8).astype('f4')
    values=[norm('r',r),norm('h',h),x,f5,b,np.stack([norm('bm',b[:,:,0]),norm('bk',b[:,:,1])],axis=-1)]
    inputs=[torch.from_numpy(t) for t in values]
    net=Fusion(fit.get('arm','F111'),len(p),r.shape[1],h.shape[1])
    net.load_state_dict(fit['state'],strict=True)
    net.eval()
    cap,scale=[torch.from_numpy(fit[k]) for k in ('cap','scale')]
    with torch.inference_mode():
        answers=[net(*(t[i:i+512] for t in inputs),cap,scale)[0].numpy() for i in range(0,len(r),512)]
    return np.concatenate(answers)
