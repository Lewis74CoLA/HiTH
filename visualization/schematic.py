from pathlib import Path
from decimal import Decimal
from PIL import Image,ImageChops
import pymupdf as f
import shutil
base=Path('source')
slide=f.open(base/'Sketch41.pdf')
stream=slide[0].read_contents()
target=Decimal('655.087')+Decimal('1049.613')-Decimal('1037.991')
old=b'\n684 415.389 Td /F1 15.987 Tf'
new=b'\n'+str(target).encode()+b' 415.389 Td /F1 15.987 Tf'
assert stream.count(old)==1
updated=stream.replace(old,new)
def render(p,scale,clip=None):
    pix=p.get_pixmap(matrix=f.Matrix(scale,scale),clip=clip)
    return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
files=['Fig1.pdf','Fig1a.pdf','Fig1b.pdf','Fig1c.pdf','Sketch41.pdf']
for name in files:
    if name in ('Fig1a.pdf','Fig1b.pdf'):
        shutil.copyfile(base/name,name)
        assert (base/name).read_bytes()==Path(name).read_bytes()
        print(name,'unchanged')
        continue
    d=f.open(base/name)
    ids=d[0].get_contents() if name=='Sketch41.pdf' else [i for i,t,parent,r in d[0].get_xobjects() if t=='fullpage']
    x,=[i for i in ids if d.xref_stream(i)==stream]
    d.update_stream(x,updated)
    d.save(name,deflate=True)
    a=f.open(base/name)
    b=f.open(name)
    assert len(b)==1 and not b.is_repaired and a[0].rect==b[0].rect
    assert a[0].get_text()==b[0].get_text() and b.xref_stream(x)==updated
    def coord(s):return b[0].search_for(s)[-1].x0
    indent3=coord('Representation Learning')-coord('iii. Contextual Fusion and')
    indent5=coord('Output Reconstruction')-coord('v. Fusion, Correction and')
    assert abs(indent3-indent5)<0.0002
    scale=3 if name=='Sketch41.pdf' else 8
    diff=ImageChops.difference(render(a[0],scale),render(b[0],scale))
    box=f.Rect(diff.getbbox())/scale
    expected=a[0].search_for('Representation Learning')[-1]|b[0].search_for('Representation Learning')[-1]
    assert not box.is_empty and (expected+(-.5,-.5,.5,.5)).contains(box)
    print(name,'iii,v indents (pt)',indent3,indent5,'all differences inside second line',box,flush=True)
    if name=='Sketch41.pdf':
        render(b[0],2.5,f.Rect(639,0,1210,50)).save('QA/titles.png')
    if name=='Fig1c.pdf':render(b[0],3.2).save('QA/1c.png')
