"""Synthetic checks for data axes, domain transforms and assisted experiments."""
import numpy as np
from hith.preprocessing import union,normalize
from hith.normalization import encode,decode
from hith.data import canonical_train_only_zscore
from hith.ablations import projection
from hith.auxiliary import anchor,permutation,interpolate
from hith.spatial.metrics import moran_i
x=np.arange(60,dtype='f4').reshape(30,2)
y,m=union(x,np.isfinite(x),['CD3','CD8'],['CD8','CD4','CD3'])
assert np.isnan(y[:,1]).all() and not m[:,1].any()
np.testing.assert_array_equal(y[:,0],x[:,1])
np.testing.assert_allclose(normalize([[1,3]],[0]).toarray(),[[np.log1p(2500)]])
np.testing.assert_allclose(decode(encode(x,0.,1.,2.),0.,1.,2.),x,rtol=1e-6)
z=canonical_train_only_zscore(x,np.isfinite(x),['train']*20+['test']*10)
np.testing.assert_allclose(z.mean,x[:20].mean(0))
s=np.repeat('a',30)
i,_=permutation(s,np.arange(30)%3,'synthetic')
assert (i!=np.arange(30)).all()
assert np.isfinite(anchor(x,[0],[1],x[:2,:1],x[:2,1:])).all()
assert len(interpolate(x,x[:,1],x[:,0],np.arange(10),np.arange(10,20),dict(idw_power=2,knn_k=4,seed=23)))==9
blocks={(k,'S1'):x for k in ('CTransPath','H-Optimus-0')}
assert projection('S1',blocks,{'role':np.zeros(30)})[0].shape==(30,2)
print('Synthetic contracts passed')
from io import BytesIO
from hith.features import stored_projection
a=np.arange(100,dtype='f4').reshape(10,10)
state=dict(c=a,f=a.T,slice=a.T[:4])
with BytesIO() as buf:
    np.savez_compressed(buf,**state)
    buf.seek(0)
    with np.load(buf) as saved:
        for name,arr in stored_projection(state).items():
            np.testing.assert_array_equal(arr,saved[name])
            assert arr.strides==saved[name].strides
print('Projection layout passed')
