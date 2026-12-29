import argparse
from pathlib import Path
import numpy as np
import torch
from .api import train, predict
from .evaluation import score


def main():
    parser=argparse.ArgumentParser(description='HiTH projected feature interface')
    parser.add_argument('command',choices=['train','predict','score'])
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument("--config",type=Path)
    parser.add_argument('--arm',default='F111')
    parser.add_argument('--seed',type=int,default=23)
    args=parser.parse_args()
    if args.config:
        import json
        from .training import CONFIG
        for k,v in json.loads(args.config.read_text())["training"].items():
            if k not in CONFIG or set(v)-CONFIG[k].keys():parser.error("Unknown option")
            CONFIG[k].update(v)
    torch.set_num_threads(1)
    if args.output.exists():parser.error('Use a fresh output path')
    tmp=args.output.with_suffix(args.output.suffix+'.part')
    with np.load(args.input,allow_pickle=False) as z, tmp.open('xb') as f:
        if args.command=='train':
            domains={s:tuple(d) for s,d in zip(z['section'],z['domain'],strict=True)}
            if any(domains[s]!=tuple(d) for s,d in zip(z['section'],z['domain'])):parser.error('Ambiguous domain')
            model=train(*(z[k] for k in ['rna','image','y','mask','section','coordinates','proteins','keys']),domains,args.seed,arm=args.arm)
            torch.save(model,f)
        elif args.command=='predict':
            if not args.checkpoint:parser.error('--checkpoint is required')
            model=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
            p=predict(model,z['rna'],z['image'],str(z['section'].item()),tuple(z['domain']))
            np.savez_compressed(f,pred=p,keys=z['keys'],proteins=model['panel'])
        else:
            metric=[]
            for y,p,m in zip(z['y'].T,z['pred'].T,z['mask'].T,strict=True):
                use=m & np.isfinite(y) & np.isfinite(p)
                metric.append(score(y[use].astype(float),p[use].astype(float)))
            np.savez(f,metrics=metric,proteins=z['proteins'])
    tmp.replace(args.output)

if __name__=='__main__':main()
