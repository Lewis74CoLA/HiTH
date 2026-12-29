from . import training, require as req
import numpy as np, torch
def ordered(rng,indices,n):
    return np.concatenate([rng.permutation(indices) for _ in range((n+len(indices)-1)//len(indices))])[:n]

def expert(x,y,mask,train,seed,device, *, source=None, source_mode=False, initial=None, draw=None, weight=1.):
    cfg=training.CONFIG['MLP']
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    n=training._mlp_network(x.shape[1],y.shape[1]).to(device)
    if initial:
        was={k:v for k,v in initial.items() if not k.startswith(f'{len(n)-1}.')}
        missing,unexpected=n.load_state_dict(was,strict=False)
        req(set(missing)=={f'{len(n)-1}.weight',f'{len(n)-1}.bias'} and not unexpected,'F111_MLP_TRUNK_SHAPE_CHANGED')
    s_head=None
    if source is not None:
        s_head=torch.nn.Linear(n[-1].in_features,source.y.shape[1]).to(device)
        sx,sy,sm=[torch.as_tensor(x,device=device) for x in (source.x,source.y,source.mask)]
        si=np.flatnonzero(source.fit&source.mask.any(1))
        req(len(si)>0,'NO_SOURCE_SUPERVISION')
    tx,ty,tm=[torch.as_tensor(v,device=device) for v in (x,y,mask)]
    indices=np.flatnonzero(train&mask.any(1))
    req(len(indices)>0,'NO_TARGET_SUPERVISION')
    trainable=list(n.parameters())+(list(s_head.parameters()) if s_head is not None else [])
    optimizer=torch.optim.AdamW(trainable,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    history=[]
    for _ in range(cfg['epochs']):
        target_order=ordered(rng,indices,draw if source_mode and draw is not None else len(indices))
        source_order=ordered(rng,si,draw) if source is not None else None
        losses=[]
        for start in range(0,len(target_order),cfg['batch']):
            at=target_order[start:start+cfg['batch']]
            p=n(tx[at]);m=tm[at]
            loss=(p[m]-ty[at][m]).square().mean()
            if source_order is not None:
                lo=round(start*len(source_order)/len(target_order));hi=round((start+len(at))*len(source_order)/len(target_order))
                sub=source_order[lo:hi]
                if len(sub):
                    b=s_head(n[:-1](sx[sub]));smask=sm[sub]
                    loss=loss+weight*(b[smask]-sy[sub][smask]).square().mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,cfg['grad_clip'],error_if_nonfinite=True)
            optimizer.step();losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
    return {k:v.detach().cpu() for k,v in n.state_dict().items()},history

def inf(w,x,p,device):
    n=training._mlp_network(x.shape[1],p).to(device)
    n.load_state_dict(w,strict=True);n.eval()
    with torch.inference_mode():
        out=torch.cat([n(z) for z in torch.as_tensor(x,device=device).split(2048)]).cpu().numpy()
    req(np.isfinite(out).all(),'PTFT_NONFINITE_MLP')
    return out

