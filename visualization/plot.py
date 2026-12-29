"""Rebuild the article figure and six panels from source_data only."""
from pathlib import Path
import sys,os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
R=Path.cwd();D=R/'source_data'
O=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else R
for sub in ['panels','QA']:(O/sub).mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','DejaVu Sans'],'font.size':7.4,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'HiTH5','axes.linewidth':.45,'savefig.dpi':600,'pdf.compression':9,'image.composite_image':False})
samples=['tonsil','tonsil_add'];refs=['CD68','PECAM1','CXCR5','CD19','MS4A1']
alias={'MAC2':'Galectin-3','MS4A1':'CD20'}
teal='#31988E';ink='#171717';gray='#82888b'
div=LinearSegmentedColormap.from_list('adjusted',['#28589b','#85b6df','#ffffff','#ed9884','#ac2339'],257)
tab=pd.read_table(D/'actual_summary.tsv').set_index(['sample','protein','ref'])
src=pd.read_table(D/'supervision.tsv');spots=[pd.read_table(D/(a+'.tsv')) for a in samples]
he=[np.asarray(Image.open(D/(a+'.png'))) for a in samples]
def text(x,y,t,sz=7.4,b=False,align='center',color=ink):
 return ax.text(x,y,t,fontsize=sz,ha=align,va='center',weight='bold' if b else 'normal',color=color)
def line(x,y,x1,y1,c=gray,lw=.45):
 ax.plot([x,x1],[y,y1],color=c,lw=lw,solid_capstyle='butt',zorder=1)
def dot(x,y,c=ink,empty=False):
 ax.plot(x,y,'o',ms=4.1,mew=.7,mec=c,mfc='white' if empty else c)
def arrow(x,x1,y):
 ax.annotate('',(x1,y),(x,y),arrowprops=dict(arrowstyle='-|>',mutation_scale=8,color=ink,lw=.75,shrinkA=0,shrinkB=0))
def bar(x,y,w,name,cmap,start,end):
 text(x-10 if name=="Adjusted r" else x-6,y,name,7.2,True,'right');text(x-1.3,y,start,7,False,'right')
 ax.imshow(np.linspace(0,1,512)[None,:],extent=(x,x+w,y+.88,y-.88),cmap=cmap,aspect='auto',interpolation='nearest')
 text(x+w+1.3,y,end,7,False,'left')
def diagram():
 text(23,3.4,'Measured',7.8,True);text(71,3.4,'Target',7.8,True);text(132,3.4,'Predicted',7.8,True)
 for x1,x2 in [(7,39),(48,94),(116,148)]:line(x1,6,x2,6)
 for i,(p,x) in enumerate([('MAC2',22),('TOX',35)]):
  for pos in (x,82+10*i,132+12*i):text(pos,9.3,alias.get(p,p),7.1)
  g=src[(src['sample']==samples[0])&(src.protein==p)].sort_values('source')
  for j,n in enumerate(g.available_labels):
   if i==0:text(10,14+j*4.9,'S'+str(j+1))
   dot(x,14+j*4.9,ink if n else gray,not n)
 for x,t in [(61,'RNA'),(70,'H&E')]:text(x,9.3,t,7.1)
 for j in range(2):
  y=16+j*6
  for x in [51,120]:text(x,y,'Tonsil '+str(j+1),7.1)
  for x in [61,70]:dot(x,y)
  for x in [82,92]:dot(x,y,gray,True)
  for x in [132,144]:dot(x,y,teal)
 text(104.5,19,'HiTH',8.6,True,color='#217970')
 arrow(95,100,19);arrow(109,114,19)
 line(39,13,39,24);line(39,18.5,42,18.5,ink,.7);line(42,18.5,42,27,ink,.7);line(42,27,104.5,27,ink,.7)
 ax.annotate('',(104.5,21.5),(104.5,27),arrowprops=dict(arrowstyle='-|>',mutation_scale=8,color=ink,lw=.75,shrinkA=0,shrinkB=0))
def maps(p):
 keys=['H&E',p,*refs[:2]] if p=='MAC2' else [p,*refs[2:]]
 for name,lo,hi in [('Predicted',keys.index(p),keys.index(p)),('Measured',keys.index(p)+1,3)]:
  x=13.2+24.4*lo;end=13.2+24.4*hi+23.5
  text((x+end)/2,3.6,name,7.5,True);line(x,6.1,end,6.1)
 for i,key in enumerate(keys):
  x=13.2+24.4*i;text(x+11.75,9.1,alias.get(key,key),7.5,True)
  for j,df in enumerate(spots):
   y=11.6+j*24.5;n=len(he[j])
   if i==0:text(6.2,y+11.75,'Tonsil '+str(j+1),7.2)
   if key=='H&E':
    ax.imshow(he[j],extent=(x,x+23.5,y+23.5,y),aspect='auto',interpolation='none')
   else:
    m=23.5/n
    ax.scatter(x+(df.x+.5)*m,y+(df.y+.5)*m,c=df[key+'_rank'],cmap='viridis',vmin=0,vmax=1,s=(.305*72/25.4)**2,lw=0,edgecolors='none',rasterized=True)
 if p=='MAC2':bar(51,63.6,19,'Rank','viridis','0','1')
def change(p):
 keys=refs[:2] if p=='MAC2' else refs[2:]
 def xx(v):return 13.4+v*21/220
 for j,a in enumerate(samples):
  y=14.7+j*24.5;text(1.6,y,'Tonsil '+str(j+1),7.4,True,'left')
  for i,k in enumerate(keys):
   yy=y+5.2+i*5.15+(2.5 if len(keys)==2 else 0)
   text(12.1,yy,alias.get(k,k),7.1,False,'right')
   v=tab.loc[(a,p,k),'pct_change'];line(xx(0),yy,xx(v),yy,'#bec4c5',.65);dot(xx(v),yy,teal)
 line(xx(0),57.6,xx(220),57.6)
 for v in [0,100,200]:
  x=xx(v);line(x,57.6,x,58.6);text(x,60.6,str(v),7)
 text(xx(110),64.2,'Change (%)',7.3)
def heat():
 for i,r in enumerate(refs):text(48.5+22*i,4.3,alias.get(r,r),7.6,True)
 for k,p in enumerate(['MAC2','TOX']):
  y=7.4+15.6*k;text(15.8,y+7.5,alias.get(p,p),7.6,True)
  for j,a in enumerate(samples):
   yy=y+j*7.5;text(29,yy+3.75,'Tonsil '+str(j+1))
   for i,r in enumerate(refs):
    v=tab.loc[(a,p,r),'adjusted_rank_r'];x=37.5+22*i
    ax.add_patch(Rectangle((x,yy),22,7.5,facecolor=div((v+.7)/1.4),edgecolor='white',lw=.55))
    text(x+11,yy+3.75,f'{v:.2f}'.replace('-','−'),7.6,color='white' if abs(v)>.48 else ink)
 bar(73,42,23,'Adjusted r',div,'−0.7','0.7')
boxes={'a':(0,0,150,29),'b':(0,30,112,66),'c':(113,30,37,66),'d':(0,97,112,66),'e':(113,97,37,66),'f':(0,164,150,46)}
def build(key):
 global ax
 W,H=(150,210) if not key else boxes[key][2:]
 fig=plt.figure(figsize=(W/25.4,H/25.4),dpi=300)
 for name in key or 'abcdef':
  x,y,w,h=boxes[name]
  if key:x=y=0
  ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H],label=name)
  ax.set(xlim=(0,w),ylim=(h,0));ax.set_axis_off()
  text(1.4,3.6,name,11,True,'left')
  if name=='a':diagram()
  elif name=='f':heat()
  elif name in 'bd':maps('MAC2' if name=='b' else 'TOX')
  else:change('MAC2' if name=='c' else 'TOX')
 if not key:
  fig.canvas.draw()
  for i,j in [(1,2),(3,4)]:
   assert np.allclose(fig.axes[i].get_position().get_points()[:,1],fig.axes[j].get_position().get_points()[:,1])
  for i,j in [(1,3),(2,4)]:
   assert np.allclose(fig.axes[i].get_position().get_points()[:,0],fig.axes[j].get_position().get_points()[:,0])
 dest=O/'panels'/key if key else O/'HiTH_New_Fig5'
 fig.savefig(str(dest)+'.pdf',dpi=600,facecolor='white')
 fig.savefig(str(dest)+'.svg',dpi=600,facecolor='white')
 fig.savefig(str(dest)+'.png',dpi=600,facecolor='white')
 if not key:
  for image in fig.axes[1].images[:2]:image.set_interpolation('antialiased')
  fig.savefig(O/'QA/HiTH_New_Fig5_Review.pdf',dpi=350,facecolor='white')
 plt.close(fig)
if __name__=='__main__':
 for k in ['']+list('abcdef'):build(k)
