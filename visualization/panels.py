from pathlib import Path
import pymupdf as f, re,sys
from xml.etree import ElementTree as et
import pandas as pd
boxes=[
[(0,0,1870,1690),(1870,0,3200,1690),(0,1690,3200,2983)],
[(0,0,2400,310),(0,310,1200,760),(1200,310,2400,760),(0,760,2400,1255),(0,1255,2400,1795),(0,1795,2400,3003)],
[(0,0,1324,805),(1324,0,2400,805),(0,805,2400,1460),(0,1460,2400,1860),(0,1860,2400,2686)],
[(0,0,2872,532),(0,532,2872,1174),(0,1174,2872,1863),(0,1863,2872,2584),(0,2584,2872,3616)],
[(0,0,2103,314),(0,314,1605,1270),(1605,314,2103,1270),(0,1270,1605,2422),(1605,1270,2103,2422),(0,2422,2103,2924)]]
keep=[[[0],[0,1,2,3,4,5,6,8,9],[0,7]],[[0],[0],[0],[0],[1],[2,3]],[[0],[1,2],[3],[3],[4,5]],[[0],[0],[0],[0],[1,2,3]],[[0],[0,6],[0],[0,6],[0],[0]]]
if __name__=='__main__':
 folder=Path('standalone');folder.mkdir(exist_ok=True)
 for i,rec in enumerate(boxes,1):
  for j,box in enumerate(rec):
   key=str(i)+chr(97+j)
   if len(sys.argv)>1 and key not in sys.argv[1:]:continue
   name=str(folder/('Fig'+key))
   d=f.open(f'final/Fig{i}.pdf');p=d[0];s=p.rect.width/[0,3200,2400,2400,2872,2103][i]
   for ref,tag,parent,_ in p.get_xobjects():
    if tag.startswith('fzFrm') and int(tag[5:]) not in (keep[i-1][j] if not parent else [j] if i==5 else range(100)):
     d.update_stream(ref,b' ');d.xref_set_key(ref,'Resources','<<>>')
   p.set_cropbox((f.Rect(box)*s) & (p.rect + (0,0,-.001,-.001)))
   d.save(name+'.pdf',garbage=3,deflate=True);d.close()
   d=f.open(name+'.pdf');p=d[0]
   assert chr(97+j) in p.get_text().split(),(key,p.get_text()[:30])
   p.get_pixmap(matrix=f.Matrix(1.8,1.8)).save('QA/p'+key+'.png')
   svg=p.get_svg_image(text_as_path=1)
   Path(name+'.svg').write_text(svg)
   print(key,len(svg),flush=True)
   del svg
   for _,element in et.iterparse(name+'.svg'):element.clear()
