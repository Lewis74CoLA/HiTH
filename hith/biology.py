import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from scipy.linalg import orth
def rk(x):return rankdata(x,axis=0)/len(x)
def cor(x,y):
 good=np.isfinite(x)&np.isfinite(y);x,y=np.asarray(x)[good],np.asarray(y)[good]
 return np.corrcoef(x,y)[0,1] if len(x)>9 and min(x.std(),y.std())>1e-9 else np.nan
def resid(x,z):
 q=orth(z);return x-q@(q.T@x)
def adj(x,y,z):
 u,v=resid(np.c_[x,y],z).T;return cor(u,v)
def meanrank(t):return rk(t).mean(axis=1)
def mat(i,j,n):
 m=csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n));return m.multiply((1/np.maximum(1,m.sum(1).A1))[:,None]).tocsr()
rng=np.random.default_rng(20261215)
def test(x,y,xy,L):
 ix=np.unique(xy//L,axis=0,return_inverse=True)[1].ravel();w=np.bincount(ix,(x-x.mean())*(y-y.mean()))
 return (1+sum(abs((rng.integers(2,size=(9999,len(w)),dtype='i1')*2-1)@w)>=abs(w.sum())-1e-11))/10000
