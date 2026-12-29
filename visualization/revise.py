from pathlib import Path
from decimal import Decimal
from PIL import Image,ImageChops
from collections import Counter
import pymupdf as f,re
src=Path('final').resolve()
import os
Path('revision/QA').mkdir(parents=True,exist_ok=True)
os.chdir('revision')
def remove_tags(a):
    for i,x in [(36,b'20.948'),(85,b'267.846')]:
        start=a.index(b'/P<</MCID %d>>BDC'%i)
        end=a.index(b' EMC',start)+4
        assert x+b' 544.223 TD' in a[start:end] and end-start<200
        a=a[:start]+a[end:]
    return a
def remove_key(a):
    for x in (b'413.858268',b'452.692913'):
        start=a.index(x+b' 111.46063 m')
        end=a.index(b'h\n\nf\n',start)+5
        assert a[start:end].count(b' c\n')==8 and end-start<650
        a=a[:start]+a[end:]
    for x,label in [('417.6850393701','Reference'),('456.5196850394','Query')]:
        start=a.index(('q\n1 0 -0 1 '+x+' 111.2534940945 cm').encode())
        end=a.index(b'ET\nQ\n',start)+5
        assert label.encode('utf-16be') in a[start:end] and end-start<110
        a=a[:start]+a[end:]
    return a
def copy_axis(a):
    # Extract all 4 lines plus the last 4 text blocks. Translate by paired marker pitch.
    groups=re.findall(rb'q\n1 0 -0 1 [^\n]+ cm\nBT\n.*?ET\nQ\n',a,re.S)
    y=lambda g:Decimal(g.split(b' cm')[0].split()[-1].decode())
    shift=y(groups[1])-y(groups[-5-(len(groups)-7)//2])
    # Confirm using the last protein in each tissue.
    assert abs(shift-(y(groups[(len(groups)-5)//2])-y(groups[-5])))<Decimal('.00001')
    tick=a.index(b'1 j 0.5 w')
    start=a.rindex(b'q 0 0 ',0,tick)
    end=a.index(b'Q q 0.0784313725 g',tick)+1
    paths=a[start:end]
    assert paths.count(b'\nS\n')==4
    labelstyle=a[end+1:a.index(groups[0],end)]
    assert b'Increase'.decode().encode('utf-16be') in groups[-1]
    print('axis shift',shift)
    return a+b'\nq 1 0 0 1 0 '+str(shift).encode()+b' cm\n'+paths+b'\n'+labelstyle+b''.join(groups[-4:])+b'Q\nQ\n'
def render(p,scale,clip=None):
    pix=p.get_pixmap(matrix=f.Matrix(scale,scale),clip=clip)
    return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
regions={2:[(19,64,35,74),(259,64,290,74)],4:[(411,438,475,447)],5:[(374,126,441,149),(374,341,441,365)]}
previews={2:[(0,62,481,153)],4:[(237,434,481,494)],5:[(339,65,443,266),(339,266,443,510)]}
for n in (2,4,5):
    fn='Fig%d.pdf'%n
    d=f.open(src/fn)
    mods={2:{55:remove_tags},4:{106:remove_key},5:{54:copy_axis,90:copy_axis}}[n]
    for ref,fnc in mods.items():d.update_stream(ref,fnc(d.xref_stream(ref)))
    d.save(fn,deflate=True)
    d.close()
    old=f.open(src/fn);new=f.open(fn)
    assert len(new)==1 and not new.is_repaired and old[0].rect==new[0].rect
    assert old[0].get_fonts()==new[0].get_fonts()
    text=lambda d: Counter(d[0].get_text().split())
    before,after=text(old),text(new)
    print(fn,'removed',before-after,'added',after-before)
    assert before-after==Counter({2:['RNA','Histology'],4:['Reference','Query'],5:[]}[n])
    assert after-before==Counter(['0','100','200','Increase','(%)']*2 if n==5 else [])
    sc=5
    a,b=render(old[0],sc),render(new[0],sc)
    diff=ImageChops.difference(a,b)
    for r in regions[n]:
        box=tuple(v*sc for v in r)
        assert diff.crop(box).getbbox()
        diff.paste((0,0,0),box)
    assert diff.getbbox() is None,diff.getbbox()
    print('No pixel changes outside target boxes',flush=True)
    for j,r in enumerate(previews[n]):render(new[0],3,f.Rect(r)).save(f'QA/detail{n}_{j}.png')
    b.thumbnail((960,1400));b.save(f'QA/view{n}.png')
    print('verified',fn,flush=True)
