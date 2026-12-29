import numpy as np,pandas as pd,sys,json
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pymupdf as fitz
S=Path('source_data')
def read(p):return pd.read_table(S/p,float_precision='round_trip')
mpl.rcParams.update({'font.family':'Liberation Sans','pdf.fonttype':42,'text.color':'#141414','image.composite_image':False,'pdf.compression':7})
pt=72/25.4
V={};qa=[]
class Field:
 def __init__(s,k,d,cols,lims,raw=None,wh=(1,1),pad=1,he=None):
  s.k=k;s.d=d;s.cols=cols;s.lim=tuple(lims);s.he=he;s.xy=d[['x','y']].values.astype(float);s.raw=s.xy if raw is None else raw
  s.low=s.raw.min(0);s.range=np.ptp(s.raw,axis=0);s.mid=s.low+s.range/2
  w,h=wh;s.unit=max(s.range/wh)*pad;s.wh=np.array(wh)*s.unit
  if he is not None:
   s.low=np.zeros(2);s.range=np.ones(2)*len(he);s.mid=s.range/2;s.wh=s.range;s.diam=len(he)*.305/23.5
  elif k.startswith(('C9','EP')):s.diam=2.3**.5*s.unit
  else:
   step=np.median(cKDTree(s.xy).query(s.xy,2)[0][:,1])
   s.diam=(np.clip(step/s.unit*.8,.66,4.8) if k.startswith('H') else np.clip(step/s.unit*.91,.24,2.2))*s.unit
  V[k]=s
 def box(s,roi):
  if roi is None:return np.r_[s.mid-s.wh/2,s.mid+s.wh/2]
  v=s.low+np.array(roi).reshape(2,2)*s.range
  return (v.round() if s.he is not None else v).flatten()
 def stat(s,col,metric,exp):
  v=s.d[col].values;t=s.d.Measured.values
  a=np.corrcoef(t,v)[0,1] if metric=='PCC' else np.mean(abs(v-t))
  assert abs(a-exp)<.000001,(s.k,col,a,exp)
  qa.append([s.k,col,len(t),metric,a,exp,*s.lim])
for k in ['IGD','Breast','CD90.1','Dental']:
 d=read(k+'.tsv.gz').drop(columns='Histology-only HiTH',errors='ignore');id=d.candidate_id.iloc[0]
 r=read('Fig02g_shared_colorbar_ranges.tsv').query("candidate_id==@id and series=='Pooled'").iloc[0]
 cols=list(d.loc[:,'Measured':'y'])[:-2]
 s=Field(k,d,cols,[r.vmin,r.vmax],wh=(64.37333333333333,69) if k=='Dental' else (42.11555555555556,54),pad=1.075)
 assert np.allclose(np.quantile(d[cols],[.02,.98]),s.lim)
 for col in cols[1:]:s.stat(col,'PCC',read('Fig02g_selected_cases_metrics.tsv').query('candidate_id==@id and model==@col').PCC.item())
for k in ['H214-001','H075-015']:
 d=read(k+'.tsv.gz');r=read(k+'_metrics.tsv').iloc[0]
 d['H1']=d.H1.astype('f4').astype(float)
 assert len(d)==(9686 if k=='H214-001' else 4194)
 if k=='H075-015':assert set(d.unit)=={'A2_3ff9f502417e9c'} and set(d.protein)=={'CXCR5'}
 s=Field(k,d,['Measured','Z','H1'],[r.lo,r.hi],wh=(115.2,115.2),pad=1.08)
 for l in ['Z','H1']:s.stat(l,'MAE',r['MAE_'+l])
for i,f in enumerate([1,5,10,0]):
 k='C9_'+str(f) if f else 'EPCAM';z=np.load(S/('CD9.npz' if f else 'EPCAM.npz'));xy=z['coordinates']
 if f:
  m=np.load(S/'masks.npz');assert np.array_equal(z['observation_ids'],m['observation_ids'])
  ix=m['query_'+str(i)];ref=m['reference_'+str(i)];assert sorted(np.r_[ix,ref])==list(range(len(xy)))
  cols=['Measured','HiTH','Direct IDW','HiTH + IDW'];k2='_'+str(i);id='S6G014';met=read('Fig06_panel_f_sparse_absolute_metrics.tsv').query('fraction==@f/100')
 else:
  ix=z['query'];cols=['Measured','HiTH','+5 anchors','+10 anchors','+20 anchors'];k2='';id='A6G012';met=read('Fig06_panel_f_anchor_absolute_metrics.tsv')
 d=pd.DataFrame(np.c_[z['truth'+k2],z['predictions'+k2].T,xy[ix]],columns=cols+['x','y'])
 r=read('Fig06_panel_f_color_scale_audit.tsv').query("candidate_id==@id").iloc[0]
 s=Field(k,d,cols,[r.vmin,r.vmax],xy,wh=(82.6,56 if f else 70),pad=1.04);s.ref=ref if f else None
 for l in cols[1:]:s.stat(l,'PCC',met[met.condition==l].PCC.item())
reg=[]
for k in ['tonsil','tonsil_add']:
 d=read(k+'.tsv');im=np.asarray(Image.open(S/(k+'.png')));r=read('registration.tsv').query('sample==@k').iloc[0]
 assert im.shape[:2]==(r['size'],)*2
 er=np.abs(d[['full_x','full_y']].values*r.scale-[r.left,r.top]-d[['x','y']].values).max()
 cols=['MAC2','CD68','PECAM1','TOX','CXCR5','CD19','MS4A1']
 dr=max(abs(rankdata(d[l])/len(d)-d[l+'_rank']).max() for l in cols)
 reg.append([k,len(d),er,dr]);assert er<1e-5 and dr<1e-5 and d.barcode.is_unique
 d[['x','y']]=d[['x','y']]+.5
 Field(k,d,cols,[0,1],he=im)
pd.DataFrame(reg,columns='sample n max_abs_px max_abs_rank'.split()).to_csv('QA/registration.tsv',sep='\t',index=False)
Q=pd.DataFrame(qa,columns='case method n metric recalculated original lo hi'.split());Q.to_csv('QA/globals.tsv',sep='\t',index=False)
# Windows in unpadded section coordinates, or in H&E crop units
windows={
 'upper':('IGD',(.017,.065,.746,.495),'Upper band'),
 'lower':('IGD',(.19,.625,.59,1.025),'Lower'),
 'transition':('Dental',(.265,.215,.755,.768),'Transition'),
 'mouse':('H214-001',(.195,.565,.685,.955),'Lower'),
 'human':('H075-015',(.345,.296,.799,.703),'Central'),
 'central':('EPCAM',(.302,.245,.742,.735),'Central'),
 'band':('C9',(.285,.013,.775,.418),'Upper band'),
 'oval':('C9',(.394,.618,.766,1.015),'Lower'),
 'right':('tonsil',(.665,.125,.999,.469),'Upper right'),
 'sweep':('tonsil_add',(.033,.213,.415,.655),'Left side'),
 'pair':('tonsil',(.331,.265,.789,.665),'Central pair'),
 'edge':('tonsil',(.516,.349,.798,.638),'Lower edge'),
 'left':('tonsil_add',(.002,.363,.307,.668),'Left middle')}
def win(name):return windows[name][1] if name else None
def label(name):return windows[name][2] if name else 'Whole'
alias={'Z':'Z-score','MAC2':'Galectin-3','MS4A1':'CD20','Ref':'Reference spots'}
def png(path,dpi=320):
 doc=fitz.open(str(path)+'.pdf');a=doc[0];a.get_pixmap(dpi=dpi).save(str(path)+'.png');doc.close()
class Canvas:
 def __init__(s,w,h):
  s.geom=[];s.w=w;s.h=h;s.fig=plt.figure(figsize=(w/25.4,h/25.4));s.base=s.ax(0,0,w,h);s.base.set(xlim=(0,w),ylim=(h,0));s.base.set_zorder(5);s.base.patch.set_visible(False)
 def ax(s,x,y,w,h):
  a=s.fig.add_axes([x/s.w,1-(y+h)/s.h,w/s.w,h/s.h]);a.set_axis_off();return a
 def text(s,x,y,t,fs=7,b=False,al='center'):
  return s.base.text(x,y,t,fontsize=fs,weight='bold' if b else 'normal',ha=al,va='center',linespacing=1.03)
 def bar(s,x,y,w,h):
  a=s.ax(x,y,w,h);v=np.linspace(0,1,256)[None,:];a.imshow(v if w>h else v.T[::-1],aspect='auto',interpolation='nearest',cmap='viridis')
 def draw(s,k,col,x,y,w,h,name=None):
  t=V[k];l,u,r,b=t.box(win(name));z=min(w/(r-l),h/(b-u));ww=z*(r-l);hh=z*(b-u)
  a=s.ax(x+(w-ww)/2,y+(h-hh)/2,ww,hh)
  s.geom.append([k,col,name or 'all',x+(w-ww)/2,y+(h-hh)/2,ww,hh,l,u,r,b,z])
  if col=='H&E':a.imshow(np.asarray(Image.open(S/(name+'.png'))) if name and (S/(name+'.png')).exists() else t.he[int(u):int(b),int(l):int(r)],extent=(l,r,b,u),interpolation='none',origin='upper')
  else:
   def dots(xy,c,d,**kw):
    m=(xy[:,0]>=l-d)&(xy[:,0]<=r+d)&(xy[:,1]>=u-d)&(xy[:,1]<=b+d)
    a.scatter(*xy[m].T,c=c if isinstance(c,str) else c[m],s=(d*z*pt)**2,lw=0,edgecolors='none',rasterized=False,**kw)
   if col=='Ref':
    dots(t.xy,'#D7DCDF',1.5*t.unit);dots(t.raw[t.ref],'#E07F80',3.35**.5*t.unit)
   else:dots(t.xy,t.d[col+('_rank' if t.he is not None else '')].values,t.diam,cmap='viridis',vmin=t.lim[0],vmax=t.lim[1])
  a.set(xlim=(l,r),ylim=(b,u),aspect='equal')
  return z
 def save(s,name):
  if s.geom:pd.DataFrame(s.geom,columns='sample channel roi x y w h l t r b z'.split()).to_csv('QA/'+Path(name).name+'_xy.tsv',sep='\t',index=False)
  s.fig.savefig(name+'.pdf',dpi=520);plt.close(s.fig)
