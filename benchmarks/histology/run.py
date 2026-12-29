"""Fit one image comparator on registered sections with explicit outer roles."""
import argparse
import copy
import random
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import torchvision.transforms.functional as TF

from hith import require
from hith.evaluation import score
from hith.normalization import fit_compact, convert
from .inputs import resize_rgb_bilinear_antialias, _cached_patch
from .patch import padded_crop_pil, padded_crop_array
from .spot_model import SpotModel, organization_proxy
from .spotws_contract import NonnegativeAffineAdapter, aggregate_dense, circular_weights, masked_mse
from .bounded_target_adapter import BoundedTargetAdapter, inverse_variance_marker_weights
from .spot_supervision import circular_physical_footprint, aggregate_dense_to_spots, masked_marker_weighted_mse

# Field in micrometres, raster side, batch, epochs, patience, learning rate.
SETTINGS = {"hipi":(128.1885,256,128,200,60,.000128),
            "miphei":(112.,224,16,15,15,.0002),
            "histoplexer":(256.,1024,16,30,8,.004),
            "hist2prot":(128.1885,96,32,16,16,.0001)}


class Fields:
    def __init__(self, data, method, upstream, smoke):
        self.z, self.method, self.stain = data, method, None
        self.images = {}
        self.augment = None
        if method=="miphei" and not smoke:
            sys.path.insert(0,str(upstream/"MIPHEI-ViT"))
            from src.dataset import get_augmentations
            self.augment=get_augmentations(224,224,return_nuclei=False,training=True)
        if method=="hipi" and not smoke:
            sys.path.insert(0,str(upstream/"HIPI"))
            from RandStainNA.randstainna import RandStainNA
            self.stain=RandStainNA(yaml_file=str(upstream/"HIPI/RandStainNA/CRC_LAB_randomTrue_n0.yaml"),
                                   std_hyper=-.3,probability=1.,distribution="normal",is_train=True)

    def one(self, i, train):
        z, method = self.z, self.method
        field, side = SETTINGS[method][:2]
        size = int(round(field/float(z["mpp"][i])))
        if method=="hipi" and str(z["domain"][i,0])=="GSE322883":
            size=255
        x,y = z["coordinates"][i]
        path = str(z["paths"][i])
        require(size>=2 and np.isfinite([x,y]).all(),"Invalid registration")
        if "patch_paths" in z and z["patch_paths"][i]:
            patch = _cached_patch(str(z["patch_paths"][i]),size)[0]
        else:
            if path not in self.images:
                self.images[path] = Image.open(path)
            im = self.images[path]
            if method=="histoplexer":
                patch = Image.fromarray(padded_crop_array(np.asarray(im),x,y,size)[0])
            else:
                patch = padded_crop_pil(im,x,y,size)[0]
        if method=="miphei":
            raw = resize_rgb_bilinear_antialias(np.asarray(patch))
            if train and self.augment:
                spatial,colour=self.augment
                raw=np.clip(colour(image=spatial(image=raw)["image"])["image"],0,255).astype(np.uint8)
            v = torch.from_numpy(raw.copy()).permute(2,0,1).float()
            return TF.normalize(v,[123.675,116.28,103.53],[58.395,57.12,57.375])
        v = (TF.resize(TF.pil_to_tensor(patch),[side,side],antialias=True) if method=="hipi"
             else TF.pil_to_tensor(patch.resize((side,side),Image.Resampling.BILINEAR)))
        if train and method=="histoplexer":
            mode=random.randrange(8)
            if mode&1:
                v=TF.hflip(v)
            if mode&2:
                v=TF.vflip(v)
            if mode&4:
                v=torch.rot90(v,1,(1,2))
        if train and method=="hipi":
            if torch.rand(())<.5:
                v=TF.hflip(v)
            if torch.rand(())<.5:
                v=TF.vflip(v)
            v=torch.rot90(v,int(torch.randint(4,()).item()),(1,2))
            if self.stain is not None:
                im=self.stain(TF.to_pil_image(v))
                v=TF.pil_to_tensor(Image.fromarray(np.clip(np.asarray(im),0,255).astype('u1')))
        v=v.float()/255
        return 2*v-1 if method=="hipi" else v


def construct(method,p,a):
    base=None
    if method=="hipi":
        from .hipi import HIPITaskMLP,backbone
        base=backbone(a.weight,a.device)
        net=HIPITaskMLP(p)
    elif method=="miphei":
        sys.path.insert(0,str(a.upstream/"MIPHEI-ViT"))
        from src.generators.mipheivit import get_mipheivit
        net=get_mipheivit("hoptimus0",224,p,use_lora=True,ckpt_path=str(a.weight),drop_path_rate=0.)
    elif method=="histoplexer":
        sys.path.insert(0,str(a.upstream/"HistoPlexer"))
        from src.models.generator import unet_translator
        net=unet_translator(input_nc=3,output_nc=p,use_high_res=True,use_multiscale=True,ngf=32,
                            depth=6,device=torch.device(a.device))
        net.init_weights(init_type="xavier")
    else:
        net=SpotModel(p)
    return net.to(a.device),base


def run(a,z):
    method=a.method
    seed=42 if method=="hist2prot" else 23
    if method=="histoplexer":
        require(a.source_group or a.smoke,"Specify the archived source group")
        seed=20261108+int(hashlib.sha256(a.source_group.encode()).hexdigest()[:8],16)+1000*(a.target=="H1")
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    random.seed(seed)
    _,_,bs,epochs,patience,lr=SETTINGS[method]
    t,v,e=[np.flatnonzero(z["roles"]==s) for s in ("train","validation","test")]
    require(min(len(t),len(v),len(e))>0 and len(set(z["keys"]))==len(z["roles"])==len(t)+len(v)+len(e),"Invalid split")
    if method=="hist2prot" and a.small_batch:
        bs=16
    if a.smoke:
        bs,epochs=2,1
        v,e=v[:2],e[:2]
    fields=Fields(z,method,a.upstream,a.smoke)
    y,mask,sec,groups,panel=[z[k] for k in ("y","mask","section","domain","proteins")]
    domains={s:tuple(d) for s,d in zip(sec,groups,strict=True)}
    require(all(domains[s]==tuple(d) for s,d in zip(sec,groups)),"Ambiguous domain")
    m=mask.copy()
    m[z["roles"]=="test"]=False
    h1=None
    if a.target=="H1":
        h1=fit_compact(y,m,z["roles"]=="train",groups,z["keys"],panel,"TRAIN")
        values=convert(np.where(m,y,np.nan),sec,domains,panel,h1,strict=False)
    else:
        values=z["adapted"]
    m &= np.isfinite(values)
    adapt=None
    if method in ("miphei","histoplexer"):
        factory=BoundedTargetAdapter if method=="miphei" else NonnegativeAffineAdapter
        adapt=factory.fit(values[t],m[t])
        values,m=adapt.transform_numpy(values,m)
    if method=="miphei":
        weights=torch.as_tensor(inverse_variance_marker_weights(values[t],m[t]),device=a.device)
    cut=None
    if method=="hist2prot" and a.organization:
        sample=t[np.linspace(0,len(t)-1,min(256,len(t)),dtype=int)]
        proxy=organization_proxy(torch.stack([fields.one(i,False) for i in sample])).numpy()
        if .15<=(proxy>np.median(proxy)).mean()<=.85 and np.ptp(proxy)>1e-4:
            cut=float(np.median(proxy))
    net,base=construct(method,len(panel),a)
    ema=copy.deepcopy(net).eval().requires_grad_(False) if method=="histoplexer" else None
    params=[p for p in net.parameters() if p.requires_grad]
    options={"hipi":dict(betas=(.5,.9)),"miphei":dict(betas=(.5,.999),eps=1e-7),
             "histoplexer":dict(betas=(.5,.999))}
    opt=torch.optim.Adam(params,lr=lr,**options.get(method,{}))

    if method=="hipi":
        from .hipi import HIPITaskMLP
        # Run both heads on the same augmented features when both labels are available.
        targets={}
        support=mask.copy()
        support[e]=False
        if "adapted" in z:
            targets["adapted"]=z["adapted"]
        if h1 is None:
            state=fit_compact(y,support,z["roles"]=="train",groups,z["keys"],panel,"TRAIN")
            targets["H1"]=convert(np.where(support,y,np.nan),sec,domains,panel,state,strict=False)
        else:
            targets["H1"]=values
        heads,optimizers,losses={},{},{}
        for k in targets:
            torch.manual_seed(seed+int(k=="H1"))
            heads[k]=HIPITaskMLP(len(panel)).to(a.device)
            optimizers[k]=torch.optim.Adam(heads[k].parameters(),lr=lr,**options["hipi"])
            losses[k]=float("inf")
        net=heads[a.target]
        generator=torch.Generator().manual_seed(seed)
        require(len(t)>=bs,"HIPI needs at least one complete batch")

    def step(ix,train=False,query=False):
        x=torch.stack([fields.one(i,train) for i in ix]).to(a.device)
        model=net if train or ema is None else ema
        if method=="hipi":
            from .hipi import feat
            features=feat(base,x)
            if not query:
                results={}
                for k,h in heads.items():
                    used=torch.as_tensor(support[ix]&np.isfinite(targets[k][ix]),device=a.device)
                    if not used.any():
                        continue
                    loss=masked_mse(h(features),torch.as_tensor(targets[k][ix],device=a.device),used)
                    require(bool(torch.isfinite(loss)),"Invalid HIPI loss")
                    if train:
                        optimizers[k].zero_grad(set_to_none=True)
                        loss.backward()
                        optimizers[k].step()
                    results[k]=(float(loss.detach()),int(used.sum()))
                return results
            out=model(features)
        else:
            out=model(x)
        if method=="histoplexer":
            ps=[aggregate_dense(o,circular_weights(*o.shape[-2:],27.5)) for o in out]
            pred=ps[-1]
        elif method=="miphei":
            footprint=circular_physical_footprint(*out.shape[-2:],device=out.device)
            pred=adapt.model_to_bounded(aggregate_dense_to_spots(out,footprint))
        elif method=="hist2prot":
            pred,aux=out
        else:
            pred=out
        if query:
            return pred.cpu().numpy()
        target=torch.as_tensor(values[ix],device=a.device)
        used=torch.as_tensor(m[ix],device=a.device)
        if method=="histoplexer":
            loss=torch.stack([masked_mse(o,target,used) for o in ps]).mean()
        elif method=="miphei":
            loss=masked_marker_weighted_mse(pred,target,used,weights)
        else:
            loss=masked_mse(pred,target,used)
            if train and cut is not None:
                loss=loss+.2*F.cross_entropy(aux,(organization_proxy(x)>cut).long())
        require(bool(torch.isfinite(loss)),"Invalid objective")
        return loss,int(used.sum())

    best=float("inf")
    best_epoch=last_any=0
    for epoch in range(1,epochs+1):
        net.train()
        if method=="miphei":
            for layer in net.modules():
                if isinstance(layer,torch.nn.BatchNorm2d):
                    layer.eval()
        if method=="hipi":
            for h in heads.values():
                h.train()
            ix=torch.cat(list(torch.utils.data.DataLoader(t,batch_size=bs,shuffle=True,
                         drop_last=True,generator=generator))).numpy()
        elif method=="hist2prot":
            loader=torch.utils.data.DataLoader(t,batch_size=bs,shuffle=True,
                generator=torch.Generator().manual_seed(42+epoch-1))
            ix=torch.cat(list(loader)).numpy()
        else:
            ix=np.random.permutation(t)
        for start in range(0,len(ix),bs):
            rows=ix[start:start+bs]
            if method=="hipi":
                step(rows,True)
                if a.smoke:
                    break
                continue
            if not m[rows].any():
                continue
            opt.zero_grad(set_to_none=True)
            if method=="miphei":
                for row in rows:
                    if m[row].any():
                        loss,_=step([row],True)
                        (loss/len(rows)).backward()
            else:
                loss,_=step(rows,True)
                loss.backward()
            if method!="hipi":
                torch.nn.utils.clip_grad_norm_(params,10. if method=="histoplexer" else 1.,error_if_nonfinite=True)
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for q,p in zip(ema.parameters(),net.parameters()):
                        q.lerp_(p,.001)
                    for q,p in zip(ema.buffers(),net.buffers()):
                        q.copy_(p)
            if a.smoke:
                break
        net.eval()
        with torch.no_grad():
            eligible=True
            if method=="hipi":
                for h in heads.values():
                    h.eval()
                batches=[step(v[j:j+bs]) for j in range(0,len(v),bs)]
                for k in heads:
                    pairs=[b[k] for b in batches if k in b]
                    require(bool(pairs),"No HIPI validation support")
                    value=sum(l*n for l,n in pairs)/sum(n for l,n in pairs)
                    if value<losses[k]:
                        losses[k],last_any=value,epoch
                    if k==a.target:
                        val=value
            else:
                pairs=[step(v[j:j+bs]) for j in range(0,len(v),bs) if m[v[j:j+bs]].any()]
                require(bool(pairs),"No validation support")
                val=sum(float(l)*n for l,n in pairs)/sum(n for l,n in pairs)
                if method=="histoplexer":
                    preds=np.concatenate([step(v[j:j+bs],query=True) for j in range(0,len(v),bs)])
                    sd=np.nanstd(preds,axis=0)
                    eligible=bool(np.isfinite(sd).all() and (sd>1e-8).all())
        if eligible and val<best-(1e-4 if method=="histoplexer" else 0.):
            best,best_epoch=val,epoch
            chosen=ema if ema is not None else net
            keys={k for k,p in chosen.named_parameters() if p.requires_grad} | set(dict(chosen.named_buffers()))
            state={k:p.detach().cpu().clone() for k,p in chosen.state_dict().items() if method!="miphei" or k in keys}
            torch.save(dict(method=method,epoch=epoch,weights=state,h1=h1,adapter=adapt,panel=panel,
                            loss=val,organization=cut,smoke=a.smoke),a.checkpoint)
        if epoch>=5 and epoch-(last_any if method=="hipi" else best_epoch)>=patience:
            break
    chosen=ema if ema is not None else net
    require(best_epoch>0,"No eligible validation checkpoint")
    chosen.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=False)["weights"],strict=method!="miphei")
    with torch.no_grad():
        pred=np.concatenate([step(e[j:j+bs],query=True) for j in range(0,len(e),bs)])
    if adapt:
        pred=adapt.inverse_numpy(pred)
    if h1:
        pred=convert(pred,sec[e],domains,panel,h1,reverse=True,strict=False)
    else:
        pred=pred*z["inverse_scale"][e]+z["inverse_shift"][e]
    used=mask[e]&np.isfinite(y[e])&np.isfinite(pred)
    metrics=[score(u[k].astype(float),x[k].astype(float)) for u,x,k in zip(y[e].T,pred.T,used.T)]
    require(used.any(),"No test support")
    np.savez(a.output,pred=pred,keys=z["keys"][e],proteins=panel,mask=used,metrics=metrics)
    print(method,best_epoch,best,pred.shape,int(used.sum()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=SETTINGS)
    for key in ("input","output","checkpoint"):
        p.add_argument(key,type=Path)
    p.add_argument("--weight",type=Path)
    p.add_argument("--upstream",type=Path,default=Path("upstream"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--source-group",default="")
    p.add_argument("--small-batch",action="store_true",help="Hist2Prot fallback batch of 16")
    p.add_argument("--organization",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--target",choices=["H1","adapted"],default="H1")
    a=p.parse_args()
    if a.method == "hipi" and not Path(__file__).with_name("hipi.py").is_file():
        p.error("The optional HIPI adapter is required. See docs/external_resources.md")
    if a.method in ("hipi","miphei") and not a.weight:
        p.error("A trusted --weight checkpoint is required")
    with np.load(a.input) as f:
        run(a,dict(f))
