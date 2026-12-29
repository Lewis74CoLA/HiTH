"""Frozen encoder adapters. Users supply locally licensed weights."""
from pathlib import Path
from typing import Any
import torch
import numpy as np

def load_optimus(weight, device):
    import timm
    import torch
    model = timm.create_model("vit_giant_patch14_reg4_dinov2", img_size=224, drop_path_rate=0.0,
                              num_classes=0, global_pool="", pretrained=False, init_values=1e-5,
                              dynamic_img_size=False)
    state = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
    info = model.load_state_dict(state, strict=True)
    del state
    if info.missing_keys or info.unexpected_keys:
        raise RuntimeError("HOPT_STRICT_LOAD_FAILED")
    model.set_input_size(img_size=(224, 224))
    return model.eval().to(device)


def encode(model: Any, encoder: str, batch: Any, device: Any) -> np.ndarray:
    import torch
    if encoder == "H-Optimus-0":
        tensor = batch.to(device=device, dtype=torch.float32, non_blocking=True).div_(255.0)
        mean = torch.tensor((0.707223, 0.578729, 0.703617), device=device).view(1, 3, 1, 1)
        std = torch.tensor((0.211883, 0.230117, 0.177517), device=device).view(1, 3, 1, 1)
        tensor.sub_(mean).div_(std)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=torch.device(device).type=="cuda", dtype=torch.float16):
            value = model.forward_features(tensor)[:, 0]
        return value.float().cpu().numpy()
    if getattr(model, "processor", None) is None:
        tensor = batch.to(dtype=torch.float32).div_(255.0)
        mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        tensor.sub_(mean).div_(std)
        return model.encode(tensor)
    from PIL import Image
    images = [Image.fromarray(value.permute(1, 2, 0).numpy(), mode="RGB") for value in batch]
    return model.encode(model.preprocess(images))



class CTransPath:
    processor=None
    def __init__(self, model, device):
        self.model=model.eval().to(device)
        self.device=device
    def encode(self, batch):
        with torch.inference_mode(), torch.autocast(device_type="cuda",enabled=torch.device(self.device).type=="cuda",dtype=torch.float16):
            out=self.model(batch.to(self.device))
        if isinstance(out,(tuple,list)):out=out[0]
        if out.ndim==3:out=out[:,0]
        return out.float().cpu().numpy()
