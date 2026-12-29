from fields import *
bcols=['H&E','MAC2','CD68','PECAM1'];dcols=['H&E','TOX','CXCR5','CD19','MS4A1'];cross=['H&E','MAC2','PECAM1','TOX','CXCR5','CD19','MS4A1']
info={'IGD':('IGD','Human tonsil'),'Breast':('ITGAX','Human breast'),'CD90.1':('CD90.1','Mouse embryo'),'Dental':('ITGAX','Human dental pulp'),'H214-001':('CD140a','5M_20um'),'H075-015':('CXCR5','Human tonsil'),'EPCAM':('EPCAM','P6-S2_D')}
for l in [1,5,10]:info['C9_'+str(l)]=('CD9','D1')
places=[]
def record(p,v,k,n,cols,z,z0):
 t=V[k];box=t.box(win(n));x,y=t.xy.T;a,b,c,d=box
 count=((x>=a)&(x<c)&(y>=b)&(y<d)).sum()
 places.append([p,v,k,n,'|'.join(cols),count,z/z0,*box,*t.lim])
def colorbar(c,k,x,y,w):
 l,h=V[k].lim;c.bar(x,y,w,1.35)
 for a,f,ali in [(l,0,'left'),(h,1,'right')]:c.text(x+f*w,y+3.4,(f'{a:.5g}' if k.startswith('H') else (f'{a:.3f}' if k.startswith(('EP','C9')) else f'{a:.4g}')),6.2,False,ali)
def centers(c,cols,x,y,w,fs=7):
 for i,m in enumerate(cols):c.text(x+(i+.5)*w,y,alias.get(m,m),fs,m in ['HiTH','Measured','H1','HiTH + IDW'])
def globalstat(c,k,col,x,y,fs=6.3):
 r=Q[(Q.case==k)&(Q.method==col)]
 if len(r):
  a=r.iloc[0];q=Q[Q.case==k].original
  c.text(x,y,f'{a.metric} {a.original:.3f}',fs,a.original==(q.min() if a.metric=='MAE' else q.max()))
def row(c,k,cols,n,x,y,w,h,gap=1):
 zz=[c.draw(k,m,x+i*w+gap/2,y,w-gap,h,n) for i,m in enumerate(cols)]
 assert max(zz)==min(zz)
 return zz[0]
def heheads(c,cols,x,y,w):
 for i,k in enumerate(cols):
  c.text(x+(i+.5)*w,y+5.3,alias.get(k,k),7.7,True)
  if k in ['MAC2','TOX']:c.text(x+(i+.5)*w,y+1.6,'Predicted',7.1)
  if k in ['PECAM1','CD68','CXCR5','CD19','MS4A1'] and len(cols)==7:c.text(x+(i+.5)*w,y+1.6,'Measured',7.1)
 if len(cols)<=5:c.text(x+w*(2+len(cols))/2,y+1.6,'Measured',7.1)
def rankbar(c,y):
 x=c.w/2;c.bar(x-7,y-.8,21,1.6);c.text(x-14,y,'Rank',7,True,'right');c.text(x-9,y,'0',7);c.text(x+16,y,'1',7)
def five(v,p):
 b=p=='5b';cols=bcols if b else dcols
 pairs=[(1,None),(1,'right'),(2,None),(2,'sweep')] if b else [(1,None),(1,'pair'),(1,'edge'),(2,None),(2,'left')]
 if v=='B':pairs.sort(key=lambda a:a[1]!=None)
 w=29 if b else 23.2;W=135;x=18
 heights=[w-1 if not n or v=='B' else w*.86 for i,n in pairs];h=9+sum(heights)+1.35*len(pairs)+5
 c=Canvas(W,h);c.text(1,3,p[1],11,True,'left');heheads(c,cols,x,.3,w);y=9;z0={}
 for (i,n),hh in zip(pairs,heights):
  k='tonsil'+('_add' if i==2 else '')
  if n and v=='A':c.text(8.8,y+hh/2,label(n).replace(' ','\n'),7.1)
  else:
   c.text(8.8,y+hh/2-(1.85 if n else 0),'Tonsil '+str(i),7.2,True)
   if n:c.text(8.8,y+hh/2+2,label(n),6.9)
  z=row(c,k,cols,n,x,y,w,hh)
  if n:record(p,v,k,n,cols,z,z0[k])
  else:z0[k]=z
  y+=hh+1.35
 rankbar(c,h-3);c.save('panels/Fig'+p+'_'+v)
def three(v):
 a=v=='A';c=Canvas(178,65-62*178/2400 if a else 109);c.text(1,3,'e',11,True,'left')
 for i,(k,n) in enumerate([('H214-001','mouse'),('H075-015','human')]):
  t=V[k];x=i*89+3;w=24.6;protein,sample=info[k];c.text(x+36.9,2.7,sample+'   /   '+protein,8.2,True)
  centers(c,t.cols,x,7.3,w,7.3);z0=row(c,k,t.cols,None,x,9,w,24)
  for j,m in enumerate(t.cols):globalstat(c,k,m,x+(j+.5)*w,34.6,6.75)
  c.bar(x+74.4,11,1.55,19)
  for h,u in zip(t.lim,[30,11]):c.text(x+76.7,u,f'{h:.5g}',6.3,False,'left')
  if a:
   z=row(c,k,t.cols,n,x,42-62*178/2400,w,22)
  else:
   y=39+i*35;c.text(2,y+8,protein,8.2,True,'left');c.text(2,y+13,label(n)+' region',7,False,'left')
   centers(c,t.cols,32,y+1.5,46,7.3);z=row(c,k,t.cols,n,32,y+4,46,29)
   colorbar(c,k,2,y+20,24)
  record('3e',v,k,n,t.cols,z,z0)
 c.save('panels/Fig3e_'+v)
def two(v):
 a=v=='A';c=Canvas(178,165-62*178/2400 if a else 220);c.text(.9,2.9,'f',11,True,'left');y=1;z0={}
 def unit(k,n=None,head=False):
  nonlocal y
  cols=V[k].cols;w=144/len(cols);x=23;prot,sample=info[k]
  if not a and n:
   w=155/len(cols);x=21
   if n=='upper':
    for subset in [cols[:5],cols[5:]]:
     centers(c,subset,x,y+1.9,31,7)
     c.text(1,y+10,'IGD',7.4,True,'left');c.text(1,y+14,'Upper band',6.8,False,'left')
     z=row(c,k,subset,n,x,y+5,31,16,1.3);y+=23
    record('2f',v,k,n,cols,z,z0[k]);return
  if head:centers(c,cols,x,y+2,w,6.4 if k!='Dental' else 6.35);y+=5.3
  if not n:
   h=19.4 if k!='Dental' else 24
   z0[k]=row(c,k,cols,None,x,y,w,h,.65)
   c.text(1,y+h/2-2,prot,8.4,True,'left');c.text(1,y+h/2+2,sample,6.25,False,'left')
   for j,m in enumerate(cols):globalstat(c,k,m,x+(j+.5)*w,y+h+1.15,6.1)
   c.bar(168,y+3,1.35,h-6)
   for val,yy in zip(V[k].lim,[y+h-3,y+3]):c.text(170.1,yy,f'{val:.4g}',6.05,False,'left')
   y+=h+4.5
  else:
   h={'upper':10,'lower':15,'transition':22}[n] if a else {'upper':16,'lower':18,'transition':26}[n]
   if not a:c.text(1,y+h/2-2,prot,7.5,True,'left')
   c.text(1,y+h/2+(0 if a else 2),label(n),6.8,False,'left')
   z=row(c,k,cols,n,x,y,w,h,.8);record('2f',v,k,n,cols,z,z0[k]);y+=h+1.9
 unit('IGD',head=True)
 if a:unit('IGD','upper');unit('IGD','lower')
 unit('Breast');unit('CD90.1');unit('Dental',head=True)
 if a:unit('Dental','transition')
 else:
  y+=2;unit('IGD','upper',True);unit('IGD','lower',True);unit('Dental','transition',True)
 print('two',v,y,c.h);c.save('panels/Fig2f_'+v)
def four(v):
 a=v=='A';c=Canvas(178,210 if a else 240);c.text(.8,2.8,'e',11,True,'left');x=29;w=29.4;z0={};y=1
 def unit(k,n=None,head=False):
  nonlocal y
  ep=k=='EPCAM';cols=V[k].cols.copy()
  if not ep:cols.insert(1,'Ref')
  if head:centers(c,cols,x,y+1.7,w,7.1);y+=5
  if not n:
   h=24 if ep else 19.5
   z0[k]=row(c,k,cols,None,x,y,w,h,1.1)
   for j,m in enumerate(cols):globalstat(c,k,m,x+(j+.5)*w,y+h+1.7,6.5)
   if ep or k=='C9_1':
    for i,t in enumerate(['EPCAM','GSE289326','P6-S2_D'] if ep else ['CD9','GSE304749','D1']):c.text(2,y+2.2+4*i,t,8.1 if not i else 6.65,not i,'left')
    colorbar(c,k,2,y+13.5,20)
   if not ep:c.text(26,y+h/2,k[3:]+'%',7.2,True)
   y+=h+5
  else:
   h=(23 if a else 27) if ep else ((13.7 if n=='band' else 17.5) if a else (17.5 if n=='band' else 22))
   if ep:z=row(c,k,cols,n,x,y,w,h)
   elif a:z=row(c,k,cols,n,x,y,w,h)
   else:z=row(c,k,V[k].cols,n,x,y,w*1.25,h)
   if ep:c.text(2,y+h/2,'EPCAM  /  Central' if not a else 'Central',7,True,'left')
   else:
    c.text(2,y+h/2,'CD9   '+k[3:]+'%' + ('\n'+label(n)),6.9,True,'left')
   record('4e',v,k,n,cols if a else V[k].cols,z,z0[k]);y+=h+2
 unit('EPCAM',head=True)
 if a:unit('EPCAM','central')
 unit('C9_1',head=True)
 c.base.scatter([3,3],[y+1,y+5],s=10,c=['#E07F80','#D7DCDF'],lw=0)
 c.text(5,y+1,'Reference',6.6,False,'left');c.text(5,y+5,'Query',6.6,False,'left')
 for k in ['C9_5','C9_10']:
  unit(k)
  if a:
   for n in ['band','oval']:unit(k,n)
 if not a:
  unit('EPCAM','central',True);centers(c,V['C9_5'].cols,x,y+2,w*1.25,7.1);y+=5.3
  for k in ['C9_5','C9_10']:
   for n in ['band','oval']:unit(k,n)
 print('four',v,y,c.h);c.save('panels/Fig4e_'+v)
def components():
 for p,v,k,n,cs,*rest in places:
  if v!='A':continue
  cols=[col for col in cs.split('|') if col!='Ref'];w=min(42,176/len(cols));box=V[k].box(win(n));h=(w-1)*(box[3]-box[1])/(box[2]-box[0]);he=p.startswith('5')
  c=Canvas(w*len(cols)+2,17+h)
  if he:heheads(c,cols,1,.25,w)
  else:
   title,case=info[k];c.text(c.w/2,2.15,case+'   /   '+title+('   '+k[3:]+'%' if k.startswith('C9') else '')+'   /   '+label(n),7.8,True);centers(c,cols,1,6.1,w,6.9)
  row(c,k,cols,n,1,8.5,w,h)
  if he:rankbar(c,h+13)
  else:colorbar(c,k,c.w/2-13,h+10.6,26)
  c.save('components/Fig'+p+'_'+k+'_'+n)
 c=Canvas(178,41);heheads(c,cross,1,.4,25);row(c,'tonsil_add',cross,'sweep',1,8.6,25,27.5);rankbar(c,38.2);c.save('components/Tonsil2_cross_5b_5d_review')
if __name__=='__main__':
 for v in ['A','B']:
  five(v,'5b');five(v,'5d');three(v);two(v);four(v)
 pd.DataFrame(places,columns='panel version key region columns n factor x0 y0 x1 y1 lo hi'.split()).to_csv('QA/views.tsv',sep='\t',index=False)
 components()
