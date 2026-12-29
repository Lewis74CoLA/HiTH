import torch, math
from torch import nn
from torch.nn import functional as F

GRID=[f'F{i:03b}' for i in range(8)]

SPECIAL=['F111-NOCON','F111-NOALIGN','F111-LINEARRES','F111-CAPACITY','F111-F5ANCHOR']

CONTROLS=['CONCAT_LOW','CONCAT_ENH']

METHODS=GRID+SPECIAL+CONTROLS

SEEDS=(23,29,37)

WIDTH=32

VERSION='PHASE7_FACTORIAL_H1_FUSED_ANCHOR_V2'

class Fusion(nn.Module):
    def __init__(self, name, proteins, rd, hd):
        super().__init__()
        self.name=name
        self.p=proteins
        self.a,self.b,self.c=(tuple(map(int,name[1:4])) if name.startswith('F') and name!='F111-CAPACITY' else (0,0,0))
        p=proteins
        d=WIDTH
        if name.startswith('CONCAT'):
            self.weights=nn.Parameter(torch.full((p,7),1/7))
            self.bias=nn.Parameter(torch.zeros(p))
            if name=='CONCAT_ENH':
                self.affine=nn.Linear(rd+hd+2*p,p,bias=False)
                nn.init.zeros_(self.affine.weight)
            return
        if name=='F111-CAPACITY':
            ref=Fusion('F111',p,rd,hd)
            target=sum(v.numel() for v in ref.parameters())
            width=max(1,round((target-9*p)/(rd+hd+2*p+p+1)))
            self.local=nn.Parameter(torch.full((p,7),1/7))
            self.local_bias=nn.Parameter(torch.zeros(p))
            self.generic=nn.Sequential(nn.Linear(rd+hd+2*p,width),nn.Tanh(),nn.Linear(width,p))
            return
        self.r,self.h=nn.Linear(rd,d),nn.Linear(hd,d)
        self.s3r,self.s3h=nn.Linear(proteins,d,bias=False),nn.Linear(proteins,d,bias=False)
        self.anchor_projection=nn.Linear(proteins,d,bias=False)
        if self.a:
            self.sr,self.sh=nn.Linear(d,d),nn.Linear(d,d)
            self.pr,self.ph=nn.Linear(d,d),nn.Linear(d,d)
            self.dr,self.dh=nn.Linear(2*d,d),nn.Linear(2*d,d)
        else:
            self.plain_r,self.plain_h=nn.Linear(d,d),nn.Linear(d,d)
        if self.c:
            self.mix=nn.Linear(3*d,d)
            self.route=nn.Linear(d,3*p)
        else:
            self.route=nn.Linear(2*d,3*p)
        if self.b:
            if name=='F111-LINEARRES':
                self.linear_res=nn.Linear(2,1)
            else:
                self.br,self.bh=nn.Linear(p,d),nn.Linear(p,d)
                self.bmix=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,p))
                self.beta=nn.Parameter(torch.zeros(p))
            self.anchor_context=nn.Parameter(torch.zeros(p))

    def forward(self,r,h,x,f5,s3,bctx,cap,scale,neg=None,diagnostic=False):
        n=len(r)
        zero=x.new_zeros(())
        info={}
        aux=zero
        if self.name.startswith('CONCAT'):
            flat=torch.cat((x.flatten(-2),s3,f5[...,None]),-1)
            pred=(flat*self.weights).sum(-1)+self.bias
            if self.name=='CONCAT_ENH':
                pred=pred+self.affine(torch.cat((r,h,s3.flatten(1)),-1))
            return pred,aux,info
        if self.name=='F111-CAPACITY':
            local=torch.cat((x.flatten(-2),s3,f5[...,None]),-1)
            pred=(local*self.local).sum(-1)+self.local_bias+self.generic(torch.cat((r,h,bctx.flatten(1)),-1))
            return pred,aux,info
        a0=self.anchor_projection(f5.tanh())
        zr=self.r(r)+.25*(self.s3r(bctx[...,0])+a0)
        zh=self.h(h)+.25*(self.s3h(bctx[...,1])+a0)
        if self.a:
            sr,sh=self.sr(zr),self.sh(zh)
            pr,ph=self.pr(zr),self.ph(zh)
            rr=(sr+sh)*.5+pr
            hh=(sr+sh)*.5+ph
            if self.training or diagnostic:
                ar,ah=F.normalize(sr,dim=0),F.normalize(sh,dim=0)
                off=(ar.T@F.normalize(pr,dim=0)).square().mean()+(ah.T@F.normalize(ph,dim=0)).square().mean()
                align=F.mse_loss(sr,sh)
                recon=F.mse_loss(self.dr(torch.cat((sr,pr),-1)),zr.detach())+F.mse_loss(self.dh(torch.cat((sh,ph),-1)),zh.detach())
                aux=.02*(off+recon+(0 if self.name=='F111-NOALIGN' else align))
                if diagnostic:
                    info.update(align_mse=align,private_cos=F.cosine_similarity(pr,ph).mean(),
                                shared_cos=F.cosine_similarity(sr,sh).mean(),decorrelation=off,
                                shared_feature_sd=(sr.std(0,unbiased=False).mean()+sh.std(0,unbiased=False).mean())*.5,
                                private_feature_sd=(pr.std(0,unbiased=False).mean()+ph.std(0,unbiased=False).mean())*.5)
        else:
            rr,hh=torch.tanh(self.plain_r(zr)),torch.tanh(self.plain_h(zh))
            sr,sh=rr,hh
        if self.c:
            ctx=torch.tanh(self.mix(torch.cat((rr,hh,rr*hh),-1)))
            logits=self.route(ctx).reshape(n,self.p,3)
            g=logits.sigmoid()
            lower=torch.lerp(x[...,0],x[...,1],g[...,:2])
            fused=torch.lerp(lower[...,0],lower[...,1],g[...,2])
            weights=torch.stack((1-g[...,:2],g[...,:2]),-1)*torch.stack((1-g[...,2],g[...,2]),-1)[...,None]
            if self.training and self.name!='F111-NOCON':
                k=len(neg)
                a,b=F.normalize(sr[:k],dim=-1),F.normalize(sh[:k],dim=-1)
                score=a@b.T/.15
                allowed=neg|torch.eye(k,dtype=torch.bool,device=x.device)
                valid=allowed.sum(-1)>1
                if valid.any():
                    j=torch.arange(k,device=x.device)[valid]
                    v=score.masked_fill(~allowed,-1e4)
                    aux=aux+.025*(F.cross_entropy(v[valid],j)+F.cross_entropy(v.T[valid],j))
                info['negative_anchors']=valid.sum()
        else:
            logits=self.route(torch.cat((rr,hh),-1)).reshape(n,self.p,3)
            weights=torch.cat((logits,torch.zeros_like(logits[...,:1])),-1).softmax(-1).reshape(n,self.p,2,2)
            fused=(x*weights).sum((-1,-2))
        anchor=f5 if self.name=='F111-F5ANCHOR' else fused
        residual=torch.zeros_like(fused)
        if self.b:
            dis=s3[...,1]-s3[...,0]
            if self.name=='F111-LINEARRES':
                logit=self.linear_res(s3).squeeze(-1)
            else:
                logit=self.bmix(torch.cat((self.br(bctx[...,0]),self.bh(bctx[...,1])),-1))+self.beta+.5*(dis/scale).tanh()
            # The same upstream context term is present with either additive anchor.
            logit=logit+self.anchor_context*fused.tanh()
            residual=cap*torch.tanh(.25*logit.tanh()*scale*torch.tanh(dis/scale)/cap)
        if diagnostic:
            w=weights.flatten(-2)
            info.update(route_entropy=-(w*w.clamp_min(1e-12).log()).sum(-1).mean(),
                        route_peak=w.max(-1).values.mean(),route_over_95=(w.max(-1).values>.95).float().mean(),
                        weight_mass_error=(w.sum(-1)-1).abs().max(),weight_mean=w.mean((0,1)),
                        residual=residual,anchor=anchor,
                        max_cap_fraction=(residual.abs()/cap).max())
        return anchor+residual,aux,info
