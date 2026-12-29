from draw import *
# Discard only the excess empty plotting margins of whole fields, never the data or ROI bounds.
pads=[]
for k in ['IGD','Breast','CD90.1','Dental','EPCAM','C9_1','C9_5','C9_10']:
 t=V[k];old=t.wh.copy();t.wh=np.minimum(old,t.range+t.diam*1.65)
 assert np.all(t.wh-t.range>=t.diam)
 pads.append([k,*old,*t.wh,t.diam])
pd.DataFrame(pads,columns='key original_w original_h w h diameter'.split()).to_csv('QA/padding.tsv',sep='\t',index=False)
c=Canvas(170,85);c.text(1.6,2,'f',10.5,True,'left')
x=21.5
for k,y,h,n,v,hh in [('IGD',3.85,11.5,'lower',18.7,9.2),('Breast',28.7,11.4,None,0,0),('CD90.1',43.85,11.35,None,0,0),('Dental',62.6,10.35,'transition',76.2,8.55)]:
 cols=V[k].cols;w=138/len(cols);prot,sample=info[k]
 if k in ['IGD','Dental']:centers(c,cols,x,y-2,w,6.35)
 z0=row(c,k,cols,None,x,y,w,h,.75)
 c.text(1.2,y+h/2-1.55,prot,7.7,True,'left');c.text(1.2,y+h/2+1.6,sample,6.15,False,'left')
 for j,m in enumerate(cols):globalstat(c,k,m,x+(j+.5)*w,y+h+1.52,6.23)
 c.bar(160,y+.85,1.25,h-1.7)
 for val,yy in zip(V[k].lim,[y+h-.95,y+.95]):c.text(161.9,yy,f'{val:.4g}',6.05,False,'left')
 if n:
  z=row(c,k,cols,n,x,v,w,hh,.8);record('2f','final',k,n,cols,z,z0)
c.save('panels/Fig2f')
c=Canvas(170,42.05);c.text(1.2,2.25,'e',10.5,True,'left')
def bar(k,x,y):
 c.bar(x,y-.68,12.5,1.36)
 for a,h,align in [(0,x-.65,'right'),(1,x+13.15,'left')]:c.text(h,y,f'{V[k].lim[a]:.3f}',6.15,False,align)
c.text(7,2.24,'EPCAM   /   GSE289326   P6-S2_D',7.05,True,'left');bar('EPCAM',58,2.24)
c.text(85,2.24,'CD9   /   GSE304749   D1',7.05,True,'left');bar('C9_1',125,2.24)
for i,(color,name) in enumerate([('#E07F80','Reference'),('#D7DCDF','Query')]):
 xx=146+i*13.7;c.base.scatter([xx],[2.2],s=9,c=[color],lw=0);c.text(xx+1.35,2.24,name,6.18,False,'left')
k='EPCAM';cols=V[k].cols;x=9.4-51*170/2872;w=14.4
centers(c,cols,x,6.25-170/2872,w,6.42)
z0=row(c,k,cols,None,x,8.8-170/2872,w,13.7,.55)
for j,m in enumerate(cols):globalstat(c,k,m,x+(j+.5)*w,23.92-170/2872,6.16)
z=row(c,k,cols,'central',x,26-170/2872,w,14.05,.55);record('4e','final',k,'central',cols,z,z0)
x=91.65;w=15.58;cols=V['C9_1'].cols.copy();cols.insert(1,'Ref')
for j,m in enumerate(cols):c.text(x+(j+.5)*w,6.25,alias.get(m,m).replace('Reference spots','Reference\nspots'),6.19 if m=='Ref' else 6.4,m in ['Measured','HiTH','HiTH + IDW'])
for i,k in enumerate(['C9_1','C9_5','C9_10']):
 y=8.95+i*11.36;c.text(87.85,y+4.08,k[3:]+'%',6.75,True)
 z=row(c,k,cols,None,x,y,w,8.13,.6)
 if i==1:base=z
 for j,m in enumerate(cols):globalstat(c,k,m,x+(j+.5)*w,y+9.53,6.16)
c.save('components/Fig4etop')
a=fitz.open('input/assets/Fig4e_V35.pdf')[0]
s=170/2872;c=Canvas(170,1032*s)
k='C9_5'
for i,im in enumerate(a.get_image_info()[3:]):
 j=i%5;n=('band' if i<5 else 'oval') if j else None
 rect=fitz.Rect(im['bbox'])*(170/a.rect.width)
 if j==0:
  # Restore the margins of the 233 by 146 source crop around the original 5% field.
  rect=fitz.Rect(rect.x0+(rect.width-13.353786317554187)/2,rect.y0+(rect.height-8.13)/2,rect.x1-(rect.width-13.353786317554187)/2,rect.y1-(rect.height-8.13)/2)
 col=V[k].cols[max(0,j-1)]
 c.draw(k,col,rect.x0,rect.y0,rect.width,rect.height,n)
c.save('components/Fig4ebottom')
from small import design
design()
three('A')
c=Canvas(639/5,392/5);c.text(63.3,5.7,'Biological feature analysis',23.15,True)
centers(c,bcols,3.3,15.6,30,14.5)
for i,k in enumerate(['tonsil','tonsil_add']):row(c,k,bcols,None,3.3,19.4+i*28.8,30,27.9,.9)
c.save('components/Fig1b_task')
import full
full.fixed(True)
for p in 'bd':full.compact(p)
full.full('compact')
