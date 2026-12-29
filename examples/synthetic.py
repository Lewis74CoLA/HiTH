"""Synthetic example with a partially measured protein panel."""
import torch, tempfile
import numpy as np
from hith.api import train, predict
from hith.features import split, fit_pca, rna_projection
from scipy.sparse import csr_matrix
from hith.evaluation import score

import argparse

parser = argparse.ArgumentParser(description=__doc__)
args = parser.parse_args()
torch.set_num_threads(1)
rng=np.random.default_rng(23)
n=350
s=np.repeat('sample',n)
coords=rng.normal(size=(n,2))
fit=split(s,coords)[0]==0
counts=rng.poisson(3,(n,60)).astype('f4')
r,_=rna_projection(csr_matrix(np.log1p(counts*1e4/counts.sum(1,keepdims=True))),fit,23)
h=np.hstack([fit_pca(rng.normal(size=(n,48)),32,fit,23)[0] for _ in range(2)])
y=rng.lognormal(size=(n,3)).astype('f4')
y[::7,2]=np.nan
domain=('study','assay')
def run():
    return train(r,h,y,np.isfinite(y),s,coords,np.array(list('abc')),np.arange(n).astype(str),{'sample':domain})
def infer(m):
    return predict(m,r[:9],h[:9],'new',domain)
with tempfile.TemporaryFile() as f:
    model=run()
    torch.save(model,f)
    f.seek(0)
    a=infer(torch.load(f,weights_only=False))
    assert np.isfinite(a).all() and a.shape==(9,3)
    np.testing.assert_array_equal(a,infer(run()))
    assert np.isnan(score(np.ones(3),np.arange(3.))[0])
    print('Synthetic example passed',a.shape)
