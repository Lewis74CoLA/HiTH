import pymupdf as f, pandas as pd,numpy as np,re,sys
from pathlib import Path
R=f.Rect
rows=pd.read_table('input/reference/figures.tsv')
def put(doc,box,clip=None):
 if isinstance(doc,str):doc=f.open(doc)
 out.show_pdf_page(R(box)*scale,doc,0,clip=clip,keep_proportion=False)
def old(i):return f.open('input/historical/V%d_Fig0%d.pdf'%(19 if i==1 else 18,i))
def stream(p,b):
 p.parent.update_stream(p.get_contents()[0],b)
def clean(d,clip=None):
 p=d[0]
 if clip:p.clip_to_rect(R(clip))
 p.clean_contents()
 return f.open(stream=d.tobytes(garbage=4,deflate=True),filetype='pdf')
def mask(p,rect):
 p.add_redact_annot(R(rect),fill=False,cross_out=False)
def text(p,x,y,t,sz,b=False,align=0):
 fname='data/fonts/LiberationSans-'+('Bold' if b else 'Regular')+'.ttf'
 font=f.Font(fontfile=fname)
 p.insert_text((x-align*font.text_length(t,fontsize=sz),y),t,fontfile=fname,fontname='v35'+str(int(b)),fontsize=sz,color=(0,0,0))
def strip(p):
 raw=p.read_contents().replace(b'BT /F1 12 Tf 14.4 TL ET',b'')
 raw=re.sub(rb'q\s+[\d. -]+ cm\s+/FormXob\.\w+ Do\s+Q',b'',raw)
 assert b'/FormXob' not in raw
 stream(p,raw)
def place(d,box,x,y,s,t):
 a,b,c,e=box
 put(clean(d,box),(x+s*a,y+t*b,x+s*c,y+t*e),R(box))
def one():
 d=old(1);p=d[0]
 sparse=[f.Rect(t['bbox']) for t in p.get_image_info() if 305<t['bbox'][0]<390 and t['bbox'][1]>220]
 assert len(sparse)==6
 for r in sparse:mask(p,r+ (2,2,-2,-2))
 mask(p,(393,87,495,133));mask(p,(394,198.4,495,264));mask(p,(9,281,480,453))
 p.apply_redactions(images=1,graphics=2)
 put(clean(d),(0,0,W,H))
 for j,r in enumerate(sparse):put('components/Sparse%d_%d.pdf'%([1,10][j%2],j//2),r*6.4506)
 d=f.open('data/sketch.pdf');p=d[0]
 a=p.read_contents()
 a=a.replace(b'121.351 308.268 m',b'121.351 303.23 m')
 a=a.replace(b'737.49 360.935 m',b'747.92 360.935 m').replace(b'748.035 360.907 l',b'758.465 360.907 l').replace(b'754.526 360.879 m',b'q 1 0 0 1 10.43 0 cm 754.526 360.879 m').replace(b'754.526 360.879 l h\nf*',b'754.526 360.879 l h\nf* Q')
 xs=iter([174.55,199.4,516.7,520.85,655.087,684.1,885.487,933.6,1037.991,1049.7])
 def title(m):
  return ('%.3f %.3f Td /F1 16 Tf'%(next(xs),434.7 if float(m[1])>430 else 415.6)).encode()
 a=re.sub(rb'[0-9.]+ (4[13][0-9.]+) Td /F1 14.003 Tf',title,a)
 stream(p,a)
 for s in ('H1 Inverse','Concat'):
  for r in p.search_for(s):
   if s=='Concat' and r.x0>500:continue
   mask(p,r)
 p.apply_redactions(images=0,graphics=0)
 text(p,1114,332.7,'Inverse transform',10.006)
 text(p,404.2,274.8,'PCA',10.006,.0,.5);text(p,404.2,286.6,'Concat.',10.006,False,.5)
 put(clean(d),(41.1,1792.9,3159.1,2940.7))
 put('components/Fig1b_task.pdf',(2530,1280,3169,1672))
 put('components/Target.pdf',(2530,600,3160,850))
def two():
 d=old(2);p=d[0];r=W/p.rect.width
 mask(p,(252,87,492,138));mask(p,(160,251,177.4,257.7));mask(p,(250,251,269,257.7))
 p.apply_redactions(images=0,graphics=1)
 text(p,176.87,256.365,'Worse',5.698,False,1);text(p,251.35,256.365,'Better',5.698)
 df=pd.read_table('data/imageResults.tsv').query("scope=='all' & by=='group' & value=='total'").set_index('model')
 for j,(name,ymax) in enumerate(zip(['PCC','Spearman','RMSE','MAE'],[.4,.4,2.5,1.2])):
  x=1301+280*j
  for v in (0,.5,1):
   y=652-210*v
   if v:p.draw_line((x/r,y/r),((x+195)/r,y/r),width=1.62/r,color=(.76,.82,.86))
   text(p,(x-10)/r,(y+9)/r,'%g'%(v*ymax),5.698,False,1)
  for i,(m,h) in enumerate(zip(['F111','HIPI','MIPHEI-ViT','HistoPlexer-SpotWS','Hist2Prot-SpotWS'],['31988E','527BA7','D49A45','927BB7','83A45C'])):
   a=x+3+i*38
   p.draw_rect(R(a,652-210*df.loc[m,name]/ymax,a+34,652)/r,color=None,fill=tuple(k/255 for k in bytes.fromhex(h)))
  p.draw_line((x/r,652/r),((x+195)/r,652/r),width=1.85/r,color=(.35,.4,.41))
 place(d,(0,0,496.06,257.8),0,0,r,r)
 put('panels/Fig2e.pdf',(0,1265,W,1265+39*W/178))
 put('panels/Fig2f.pdf',(0,1803,W,3003))
def three():
 d=f.open('input/assets/Fig3a_red.pdf');strip(d[0])
 place(d,(9,0,249.44,115.9),6.615,102.415,5.25194,5.25317)
 for box,x,y,u,v in [((6,15.6,239,100),1345.826,2.747,4.14479,4.15102),((242,15.55,495,112),332.923,335.502,4.17648,4.1807),((0,114,496,328),0,254.91,4.83816,4.83848)]:
  d=old(3);p=d[0]
  for ref,file in {7:'F09/overview',15:'F09/S3',40:'G06/overview'}.items():
   p.replace_image(ref,filename='data/'+file+'.png')
  for yy in [122,256]:mask(p,(7,yy,15,yy+2))
  p.apply_redactions(images=0,graphics=0)
  place(d,box,x,y,u,v)
 for letter,x,y in [('a',39,63),('b',1339,63),('c',39,864.3),('d',39,1514)]:
  text(out,x*scale,y*scale,letter,49.8*scale,True)
 put('panels/Fig3e_A.pdf',(0,1872,W,1872+65*W/178-62))
def four():
 d=old(5);p=d[0];r=W/p.rect.width
 updates=[]
 for b in p.get_text('dict',flags=0)['blocks']:
  for l in b['lines']:
   for s in l['spans']:
    if s['origin'][1]<82 and 'Bold' in s['font'] and re.fullmatch(r'\d\.\d{4}',s['text']):
     mask(p,s['bbox']);updates.append(s)
 assert len(updates)==12
 p.apply_redactions(images=0,graphics=0)
 for s in updates:text(p,*s['origin'],s['text'],s['size'])
 place(d,(0,0,496.06,446.25),0,0,r,5.78929)
 put('components/Fig4ebottom.pdf',(0,2584,W,H))
 put('components/Fig4etop.pdf',(0,2603,W,2603+W*42.05/170))
 d=f.open('input/assets/Fig4e_V35.pdf');p=d[0];strip(p);put(clean(d),(0,2584,W,H))
def five():put('figures/Fig5_compact.pdf',(0,0,W,H))
for i,fn in enumerate([one,two,three,four,five],1):
 if len(sys.argv)>1 and str(i) not in sys.argv[1:]:continue
 z=rows.iloc[i-1];W,H=z.width_px,z.height_px;scale=z.width_pt/W
 doc=f.open();out=doc.new_page(width=z.width_pt,height=z.height_pt)
 fn()
 if i in (2,3,5):put('input/overlays/Fig%d_ROI.pdf'%i,(0,0,W,H))
 doc.subset_fonts()
 doc.save('final/Fig%d.pdf'%i,garbage=4,deflate=True)
 p=f.open('final/Fig%d.pdf'%i)[0]
 pix=p.get_pixmap(matrix=f.Matrix((W-.01)/p.rect.width,(H-.01)/p.rect.height))
 pix.save('QA/render%d.png'%i)
 print(i,len(p.get_text()),pix.width,pix.height,flush=True)
