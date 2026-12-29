"""Synthetic inference inputs, without optimization."""
from benchmarks.histology.inputs import *
from benchmarks.histology.patch import ensure_rgb
from benchmarks.histology.spot_model import SpotModel
a=np.arange(1024,dtype='uint16').reshape(32,32)
rgb,_=ensure_rgb(a)
assert ensure_rgb(np.zeros((32,32,4),'uint8'))[0].shape==(32,32,3)
im=Image.fromarray(rgb)
data=dict(sections=[dict(nominal_mpp=1,crop_pixels=128)],section_index=[0],coords=np.array([[0.,1.]]),patch_paths=[''],_image=lambda i:im,train=False,targets={},masks={})
x=RelaxedHIPIDataset();vars(x).update(data)
assert x[0][0].shape==(3,256,256)
x=RelaxedHistoDataset();vars(x).update(data)
x.split='v';x.arrays={'v_section_index':[0],'v_coords':x.coords};x.augment=False;x.targets=x.masks=np.ones((1,3));x._image=lambda i:rgb
assert x[0]['image'].shape==(3,1024,1024)
class Slide:
    width=height=32
    def crop(self,*args):return torch.tensor(rgb)
x=RelaxedMIPMixin();vars(x).update(data);x._slide=lambda i:Slide()
assert x._read_registered_patch(0).shape==(224,224,3)
patch,pad=padded_crop_pil(im,0,1,128)
tensor=TF.pil_to_tensor(patch.resize((96,96),Image.Resampling.BILINEAR)).float()/255
with torch.no_grad():
    assert SpotModel(3).eval()(tensor[None])[0].shape==(1,3)
assert 0<pad<1
print("Four synthetic image interfaces passed")
