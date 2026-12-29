import numpy as np
from scipy.stats import rankdata
def score(y,x):
    if len(y)==0:return np.full(4,np.nan)
    d=x-y
    ans=np.array([np.nan,np.nan,np.sqrt(np.mean(d*d)),np.mean(np.abs(d))],dtype='f8')
    if len(y)>=2 and np.ptp(y)>0 and np.ptp(x)>0:
        a,b=y-y.mean(),x-x.mean()
        ans[0]=np.clip((a@b)/np.sqrt((a@a)*(b@b)),-1.,1.)
        a,b=rankdata(y),rankdata(x)
        a-=a.mean();b-=b.mean()
        ans[1]=np.clip((a@b)/np.sqrt((a@a)*(b@b)),-1.,1.)
    return ans
