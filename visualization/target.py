from draw import *
c=Canvas(63,25)
for i,col in enumerate(V['H214-001'].cols):
 x=2.15+i*20.3
 c.text(x+9.3,2.17,alias.get(col,col),8.7,True).set_color('black')
 c.draw('H214-001',col,x-.65,4.35,19.9,19.9)
c.save('components/Target')
for i in [1,10]:
 for j,col in enumerate(['Measured','Direct IDW','HiTH + IDW']):
  c=Canvas(68.8,46.6);c.draw('C9_'+str(i),col,0,0,68.8,46.6)
  c.save(f'components/Sparse{i}_{j}')
