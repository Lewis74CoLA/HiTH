"""Render Fig. S3 using cross.tsv and summary.tsv from the same cohort run."""
from pathlib import Path
from hith import require
from hith.statistics import donor_values, inference
import numpy as np,pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.font_manager import fontManager
from scipy.stats import gaussian_kde
import argparse

parser = argparse.ArgumentParser(description=__doc__)
args = parser.parse_args()
root=Path.cwd()
t=pd.read_csv(root/'cross.tsv',sep='\t')
font=next(x for x in ['Liberation Sans','Arial','DejaVu Sans'] if x in {f.name for f in fontManager.ttflist})
mpl.rcParams.update({'font.family':font,'font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.55,'xtick.major.width':.55,'xtick.major.size':2.3,'xtick.major.pad':3,'axes.labelsize':8.5,'axes.labelweight':'bold'})
col=['#68a8e1','#e07f80','#31988e']
fig=plt.figure(figsize=(496/72,514/72))
def axes(x,y,w,h):
 a=fig.add_axes([x/496,1-(y+h)/514,w/496,h/514])
 for sp in ['top','left','right']:a.spines[sp].set_visible(False)
 a.spines['bottom'].set_color('#777777')
 a.set_yticks([])
 a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('-','−')))
 return a
def label(x,y,txt,size=8,weight='normal',align='left',rot=0):
 return fig.text(x/496,1-y/514,txt,ha=align,va='center',fontsize=size,weight=weight,rotation=rot)
def title(x,y,txt):label(x,y,txt,11,'bold')
title(4,10,'a');title(218,10,'b');title(4,185,'c')
a=axes(86,14,120,130);b=axes(313,14,174,130)
a.set(xlim=(0,.56),xticks=np.arange(0,.51,.1),xlabel='Mean AUPRC',ylim=(0,130))
b.set(xlim=(-.26,.76),xticks=[-.25,0,.25,.5,.75],xlabel='ΔAUPRC',ylim=(0,130))
b.axvline(0,color='#858585',ls=(0,(3,2)),lw=.65)
for ax in [a,b]:ax.axhline(65,color='#d4d9da',lw=.55)
dlabels=['RNA = 0','RNA > 0']
stats=[]
summary=pd.read_csv(root/'summary.tsv',sep='\t').set_index('endpoint')
require(summary.index.is_unique, "Expected one summary per endpoint")
for j,key in enumerate(["RNA0 high-Q classification", "RNA+ low-Q classification"]):
 row=summary.loc[key]
 ci=[row.donor_ci_low,row.donor_ci_high]
 g=t[t.endpoint==key].copy()
 n=len(g)
 wins=(g.delta>0).sum()
 require(n==row.n_instances and wins==row.counts_HiTH_improved, "Inconsistent S3 support")
 np.testing.assert_allclose(g.delta,g.HiTH-g[['RNA_only','Histology_only']].max(axis=1),atol=2e-8)
 m=g[['RNA_only','Histology_only','HiTH']].mean().values
 label(12,46.5+65*j,dlabels[j],8.5,'bold','center',90)
 for i,(name,ref,v,c,u) in enumerate(zip(['RNA-only','Histology-only','HiTH'],['HiTH − RNA-only','HiTH − Histology-only','HiTH − Best unimodal'],m,col,[g.HiTH-g.RNA_only,g.HiTH-g.Histology_only,g.delta])):
  y=115.5-18*i-65*j
  a.text(-.023,y,name,ha='right',va='center',clip_on=False)
  a.barh(y,v,height=10,color=c)
  a.text(v+.012,y,f'{v:.4f}',ha='left',va='center',fontsize=7.5)
  b.text(-.29,y,ref,ha='right',va='center',clip_on=False,fontsize=8)
  x=np.linspace(u.min(),u.max(),600)
  width=gaussian_kde(u)(x);width=6.75*width/width.max()
  b.fill_between(x,y-width,y+width,facecolor=mpl.colors.to_rgba(c,.35),edgecolor=c,lw=.65)
  q1,mid,q3=np.quantile(u,[.25,.5,.75])
  b.plot([q1,q3],[y,y],lw=1.9,color='#202020',solid_capstyle='butt')
  b.vlines(mid,y-2.9,y+2.9,color='black',lw=1.1)
 donor=donor_values(g)
 require(len(donor)==row.n_donors and len(donor)>=3, "Inconsistent or insufficient donor count")
 require(g.task.nunique()==1, "Expected a single task per endpoint")
 sample_key=f"{(g.task.iloc[0],key,'AUPRC',0.8)}/single/eligible/delta_vs_best"
 np.testing.assert_allclose(donor.mean(),row.mean_donor_delta,rtol=0,atol=1e-10)
 np.testing.assert_allclose(inference(donor,sample_key)[:2],ci,rtol=0,atol=1e-10)
 stats.append((donor,ci))
 print(key,len(g),wins,m,donor.mean(),ci)
require(stats[0][0].index.equals(stats[1][0].index), "S3 requires the same donors for both endpoints")
size=len(stats[0][0])
mean_y=size+.6
names=[(dataset.split("_")[0],f"D{i:02d}") for i,(dataset,_) in enumerate(stats[0][0].index,1)]
y0=202; step=min(11.1,278/(size+2))
for x,name in [(48,'Dataset'),(110,'Donor'),(232,dlabels[0]),(407,dlabels[1])]:label(x,188,name,8.6,'bold','center')
def line(y,col='#d6dada'):
 fig.add_artist(mpl.lines.Line2D([21/496,489/496],[1-y/514]*2,color=col,lw=.5,zorder=-1,transform=fig.transFigure))
for i,(k,r) in enumerate(names):
 if i==0 or k!=names[i-1][0]:
  line(y0+(i-.5)*step)
  count=sum(1 for item in names if item[0]==k)
  label(48,y0+(i+(count-1)*.5)*step,k,8,'normal','center')
 label(110,y0+step*i,r,8,'normal','center')
line(y0+(size-.5)*step,'#999999')
label(110,y0+mean_y*step,'Mean',8.3,'bold','center')
for j,(do,ci) in enumerate(stats):
 ax=axes(151+j*175,y0-step*.5,162,(size+2)*step)
 ax.set(xlim=(-.083,.043),xticks=[-.08,-.06,-.04,-.02,0,.02,.04],ylim=(size+1.5,-.5),xlabel='ΔAUPRC')
 ax.patch.set_alpha(0)
 ax.axvline(0,color='#858585',ls=(0,(3,2)),lw=.7)
 ax.scatter(do.values,np.arange(size),s=16,c=col[2],lw=0)
 ax.plot(ci,[mean_y,mean_y],color='black',lw=1)
 ax.vlines(ci,mean_y-.25,mean_y+.25,color='black',lw=.9)
 ax.scatter([do.mean()],[mean_y],s=24,marker='D',c=col[2],edgecolors='black',linewidths=.7,zorder=5)
pd.DataFrame({'RNA0':stats[0][0].values,'RNApos':stats[1][0].values},index=[n for _,n in names]).to_csv(root/'donor_check.tsv',sep='\t')
for fmt in ['pdf','svg','png']:fig.savefig(root/('Supplementary_FigS3.'+fmt),dpi=600)
