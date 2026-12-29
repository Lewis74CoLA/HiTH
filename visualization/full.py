from draw import *
# Use the archived plotting primitives and numeric summary, with the compact headings.
import importlib.util
spec=importlib.util.spec_from_file_location('original5',Path(__file__).with_name('plot.py'));old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def fixed(small=False):
 for name in ['a','f']:
  c=Canvas(178,26 if name=='a' else 41) if small else Canvas(*old.boxes[name][2:])
  if small:c.base.set(xlim=(0,150),ylim=(old.boxes[name][3],0))
  old.ax=c.base;c.text(1.4,3.6,name,11,True,'left')
  if name=='a':
   old.diagram()
   for t in c.base.texts:
    key=t.get_text()
    if key in {'Measured','Predicted','S1','S2','S3'}:t.set_text({'Measured':'Source','Predicted':'Prediction','S1':'1','S2':'2','S3':'3'}[key])
  else:old.heat()
  c.save('components/Fig5'+name+('_small' if small else ''))
def changes(v,p,hh,starts,glob):
 c=Canvas(41,hh);c.text(1,3,p,11,True,'left')
 keys=old.refs[:2] if p=='c' else old.refs[2:]
 def X(z):return 14.5+z*24/220
 for i,k in enumerate(['tonsil','tonsil_add']):
  y=starts[i]+glob*.46-6
  c.text(1,y,'Tonsil '+str(i+1),7.5,True,'left')
  for j,l in enumerate(keys):
   Y=y+5.2+j*5.3;z=old.tab.loc[(k,'MAC2' if p=='c' else 'TOX',l),'pct_change']
   c.text(13,Y,alias.get(l,l),7,False,'right')
   c.base.plot([X(0),X(z)],[Y,Y],color='#b5bebe',lw=.69);c.base.plot(X(z),Y,'o',ms=4.2,color=old.teal)
 y+=5.3*len(keys)+3.9
 c.base.plot([X(0),X(220)],[y,y],color='#9eaaaa',lw=.5)
 for t in [0,100,200]:
  c.base.plot([X(t)]*2,[y,y+1],color='#9eaaaa',lw=.5);c.text(X(t),y+3.2,str(t),6.8)
 c.text(X(110),y+7,'Increase (%)',7)
 assert y+8<hh
 c.save('components/Fig5'+p+'_'+v)
def compact(p):
 b=p=='b';cols=bcols if b else dcols
 pairs=[(1,None),(1,'right'),(2,None),(2,'sweep')] if b else [(1,None),(1,'pair'),(1,'edge'),(2,None),(2,'left')]
 w=113/len(cols);x=18;hh=14+len(pairs)*16.5
 c=Canvas(135,hh);c.text(1,3,p,11,True,'left');heheads(c,cols,x,.3,w)
 for i,(idx,n) in enumerate(pairs):
  y=8.6+16.5*i;k='tonsil' if idx==1 else 'tonsil_add'
  if not n:c.text(8.8,y+7.7,'Tonsil '+str(idx),7.1,True)
  if n=='edge':c.draw('tonsil','H&E',1.18,y-0.08,15.4,15.4)
  row(c,k,cols,n,x,y,w,15.4)
 rankbar(c,hh-3);c.save('panels/Fig5'+p+'_compact')
def full(v):
 C=v=='compact';wid=178;wp=178;parts=[];y=0
 def add(path,x,w,y):
  d=fitz.open(path+'.pdf');bb=d[0].rect;h=w*bb.height/bb.width
  parts.append((d,fitz.Rect(x*pt,y*pt,(x+w)*pt,(y+h)*pt)));return h
 y+=add('components/Fig5a'+('_small' if C else ''),0,wp,y)+1
 for p,q in [('b','c'),('d','e')]:
  h=add('panels/Fig5'+p+'_'+v,0,135,y);glob=28 if p=='b' else 22.2
  if C:glob=15.4;starts=[8.6,8.6+(2 if p=='b' else 3)*16.5]
  else:starts=[9,9+glob+1.35+(((glob+1)*.86+1.35)*(1 if p=='b' else 2) if v=='A' else 0)]
  changes(v,q,h,starts,glob);add('components/Fig5'+q+'_'+v,137,41,y);y+=h+1
 y+=add('components/Fig5f'+('_small' if C else ''),0,wp,y)+1
 doc=fitz.open();a=doc.new_page(width=wid*pt,height=y*pt)
 for d,box in parts:a.show_pdf_page(box,d,0)
 dest='figures/Fig5_'+v;doc.save(dest+'.pdf',deflate=True,garbage=3);png(dest,300);print(v,y)
if __name__=='__main__':
 fixed();fixed(True);compact('b');compact('d')
 for v in ['A','B','compact']:full(v)
