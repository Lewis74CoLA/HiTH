from draw import *
from matplotlib.ticker import MaxNLocator
import matplotlib.font_manager as fm
def design(old=False):
 q=pd.read_table('QA/Fig2e_units.tsv')
 assert len(q)==157 and (q.expected==q.test_spots).all() and not q.shared_sections.any()
 d=read('Fig02_panel_e_all_models_metrics.tsv');ref=read('Fig02_panel_e_selected_comparisons.tsv').set_index('group')
 colors=json.load(open(S/'model_colors.json'));rna=['HiTH']+list(colors)[4:11]
 assert set(d.model)==set(rna) and len(d)==40
 c=Canvas(178,39);c.text(1.25,3,'e',10,True)
 labels=['Within-dataset\npooled spatial CV','Within-dataset\nbiological group holdout','Cross-dataset\npooled spatial CV','Cross-dataset\nbiological group holdout','Per-section spatial CV']
 for i,t in enumerate(labels):c.text(3.7,8.85+i*5.95,t if old else t.replace('biological group','section'),6.9,False,'left')
 for j,m in enumerate(['PCC','Spearman','RMSE','MAE']):
  x=39.9+j*34.45;w=31.25;mx=1.08*d[m].max()
  c.text(x+w/2,2.7,m+(' ↑' if j<2 else ' ↓'),7.65,True)
  def xx(a):return x+w*a/mx
  def ln(a,b,y,Y,color='#dee6e6',lw=.42):c.base.plot([a,b],[y,Y],color=color,lw=lw,zorder=0)
  for t in MaxNLocator(nbins=3).tick_values(0,mx):
   if 0<=t<=mx:
    ln(xx(t),xx(t),5.88,35.62)
    c.text(xx(t),37.45,f'{t:g}' if j<2 else f'{t:,.0f}',6.5)
  ln(x,x+w,35.62,35.62,'#bcc9ca',.55)
  for i,g in enumerate(d.group.unique()):
   v=d[d.group==g].set_index('model');b=ref.loc[g,'model'];y=8.85+i*5.95;ln(x,x+w,y,y)
   ln(xx(v.loc['HiTH',m]),xx(v.loc[b,m]),y,y,'#6e8988',1.05)
   for model in rna[1:]+rna[:1]:
    yy=y+(0 if model in [b,'HiTH'] else (rna.index(model)-3.5)*.305)
    c.base.scatter(xx(v.loc[model,m]),yy,s=16 if model=='HiTH' else 6.2,c=colors[model],lw=0,zorder=2 if model=='HiTH' else 1)
 c.save('QA/Fig2e_baseline' if old else 'panels/Fig2e')
def one():
 font=fm.findfont(fm.FontProperties(family='Liberation Sans',weight='bold'))
 native=np.asarray(Image.open('input/V29_Fig1.png'));h,w=native.shape[:2]
 X,Y,W,H=2530,1280,639,392
 rect=fitz.Rect(1870,20,3180,1710)
 def write(a,path,dpi):
  Image.fromarray(a).save(path+'.png',dpi=(dpi,dpi))
  doc=fitz.open();p=doc.new_page(width=a.shape[1]*72/dpi,height=a.shape[0]*72/dpi);p.insert_image(p.rect,filename=path+'.png');doc.save(path+'.pdf',deflate=True)
 def sub(a):return a[int(rect.y0):int(rect.y1),int(rect.x0):int(rect.x1)]
 for alt in [False,True]:
  suf='_all' if alt else '';c=Canvas(W/5,H/5);c.text(63.3,5.7,'Biological feature analysis',23.15,True)
  if alt:
   for j,idx in enumerate([1,2]):
    x=3+(idx-1)*62;c.text(x+29.75,15,'Tonsil '+str(idx),13.7,True)
    centers(c,bcols,x,20,14.9,8)
    for rowid,n in enumerate([None,('right','sweep')[j]]):
     row(c,'tonsil' if idx==1 else 'tonsil_add',bcols,n,x,23+rowid*27,14.9,22,.55)
     c.text(x+29.75,44+rowid*27,'Whole' if not n else label(n),10)
  else:
   centers(c,bcols,3.3,15.6,30,14.5)
   for i,k in enumerate(['tonsil','tonsil_add']):row(c,k,bcols,None,3.3,19.4+i*28.8,30,27.9,.9)
  dest='components/Fig1b_task'+suf;c.save(dest)
  doc=fitz.open(dest+'.pdf');p=doc[0];pix=p.get_pixmap(matrix=fitz.Matrix((W-.01)/p.rect.width,(H-.01)/p.rect.height));tile=np.frombuffer(pix.samples,dtype=np.uint8).reshape(H,W,3)
  a=native.copy();a[Y:Y+H,X:X+W]=tile
  yy,xx=np.where((a!=native).any(2));assert min(xx)>=X and min(yy)>=Y and max(xx)<X+W and max(yy)<Y+H
  write(a,'figures/Fig1'+suf,3200*25.4/178);write(sub(a),'panels/Fig1b'+suf,3200*25.4/178)
  print(suf,'diff bbox',xx.min(),xx.max(),yy.min(),yy.max())
  if not alt:
   cmp=np.concatenate([sub(native),np.full((1690,52,3),255,np.uint8),sub(a)],axis=1)
   write(cmp,'panels/Fig1b_before_after',380)
if __name__=='__main__':
 design(True);design(False);one()
