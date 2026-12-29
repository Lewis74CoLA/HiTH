"""Compute frozen S1, S2 and S3 embeddings for registered points."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import require
from .encoders import CTransPath, encode, load_optimus
from .image_sources import ImageSource


def load_ctp(weight, device):
    """Translate the old Swin end-of-stage merging convention to timm."""
    import timm
    from torch import nn
    net = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=0)
    net.patch_embed.proj = nn.Sequential(
        nn.Conv2d(3, 12, 3, 2, 1, bias=False), nn.BatchNorm2d(12), nn.ReLU(True),
        nn.Conv2d(12, 24, 3, 2, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(True),
        nn.Conv2d(24, 96, 1))
    state = {}
    for key, value in torch.load(weight, map_location="cpu", weights_only=True)["model"].items():
        if key.endswith(("relative_position_index", "attn_mask")) or key.startswith('head.'):
            continue
        if ".downsample." in key:
            fields = key.split('.')
            fields[1] = str(int(fields[1])+1)
            key = '.'.join(fields)
        state[key] = value
    net.load_state_dict(state, strict=True)
    for layer in net.modules():
        if hasattr(layer, "fused_attn"):
            layer.fused_attn = False
    return CTransPath(net, device)


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def content(path):
    if path.is_file():
        return digest(path)
    files = sorted(p for p in path.rglob('*') if p.is_file())
    return hashlib.sha256(json.dumps([(str(p.relative_to(path)),digest(p)) for p in files]).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["image","points","weight","output"]:
        p.add_argument(field, type=Path)
    p.add_argument("--encoder", choices=["CTransPath","H-Optimus-0"], required=True)
    p.add_argument("--size", nargs=2, type=int, required=True, metavar=("WIDTH","HEIGHT"))
    p.add_argument("--crops", nargs=3, type=int, required=True)
    p.add_argument("--padding", choices=["reflect","black","white"], required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    pts = pd.read_table(a.points, dtype={"id":str}, keep_default_na=False)
    require(len(pts) and pts.id.is_unique and np.isfinite(pts[["x","y"]].values).all(), "Invalid point table")
    require(min(a.crops)>0 and a.batch>0, "Invalid crop or batch")
    src = ImageSource(a.image,*a.size,a.padding)
    spec = dict(image=content(a.image), points=digest(a.points), weight=digest(a.weight),
                backend=src.backend, version=1, **{k:v for k,v in vars(a).items() if not isinstance(v,Path)})
    a.output.mkdir(parents=True,exist_ok=True)
    model = None
    for i,size in enumerate(a.crops,1):
        out = a.output/f"{a.encoder}_S{i}.npz"
        stamp = out.with_suffix(".json")
        if out.exists() and stamp.exists():
            require(json.loads(stamp.read_text())==dict(spec=spec,sha256=digest(out)), "Cache changed. Use a fresh output directory.")
            continue
        if model is None:
            model = (load_ctp if a.encoder=="CTransPath" else load_optimus)(a.weight,a.device)
        chunks = []
        for start in range(0,len(pts),a.batch):
            arr = np.stack([np.asarray(src.crop(r.x,r.y,size,224)) for r in pts.iloc[start:start+a.batch].itertuples()])
            chunks.append(encode(model,a.encoder,torch.from_numpy(arr).permute(0,3,1,2).contiguous(),a.device))
        values = np.concatenate(chunks).astype('f2')
        require(np.isfinite(values).all(), "Invalid embedding")
        with out.open('xb') as f:
            np.savez(f, observation_ids=np.array(pts.id.tolist(),str), embeddings=values)
        stamp.write_text(json.dumps(dict(spec=spec,sha256=digest(out)),indent=2))
        print(out.name,values.shape)
    src.close()


if __name__=="__main__":
    main()
