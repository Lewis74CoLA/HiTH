from fields import *
e=pd.read_table('input/checks/ROI_manifest.tsv')
paths=json.load(open('input/overlays/ROI_paths.json'));audit=[]
for name,xscale,offset in [('Fig2f',2400/170,1803),('Fig3e_A',2400/178,1872),('Fig4etop',2872/170,2603),('Fig4ebottom',2872/170,2584),('Fig5b_compact',2103/178,27*2924/247.5),('Fig5d_compact',2103/178,108*2924/247.5)]:
 d=pd.read_table('QA/'+name+'_xy.tsv')
 for n,g in d.query("roi!='all'").groupby('roi'):
  q=g.iloc[0];k=q['sample'];c=V[k];roi=c.box(win(n));r=e[e.region==n].iloc[0]
  assert np.allclose(roi,[r.native_xmin,r.native_ymin,r.native_xmax,r.native_ymax],atol=.0001),(n,roi,r.native_xmin)
  a,b,u,v=roi;x,y=c.xy.T;count=((x>=a)&(x<u)&(y>=b)&(y<v)).sum()
  assert count==r.spot_count
  assert np.allclose(c.lim,list(map(float,r.color_limits.split('..'))))
  assert np.allclose(g[['l','t','r','b']].values,roi)
  A=d[(d['sample']==k)&(d.roi=='all')&(d.channel==q.channel)].iloc[1 if n in ('edge','oval') else 0]
  box=(np.array([A.x,A.y]*2)+(roi-np.array([A.l,A.t]*2))*A.z)*xscale+[0,offset]*2
  local=np.array([q.x,q.y,q.x+q.w,q.y+q.h])*xscale+[0,offset]*2
  path=[w for w in paths[name[:4]]['paths'] if w['id'].endswith('/'+n)]
  assert len(path)==6
  frame=path[0]['xy_px'];endpts=np.array([w['xy_px'][2:] for w in path[1:3]]).flatten()
  side=n in ('edge','band','oval')
  expected=local[[0,1,0,3] if side else [0,1,2,1]]
  audit.append([name[:5],n,k,r.protein,q.channel,count,r.color_limits,'|'.join(g.channel),*[','.join('%.2f'%v for v in vs) for vs in (box,frame,local,endpts)],max(abs(box-frame)),max(abs(expected-endpts))])
  print(n,count, np.round(box-frame,1),np.round(expected-endpts,1),flush=True)
pd.DataFrame(audit,columns='panel region sample protein origin n limits columns projected_px frame_px local_px endpoints_px frame_max_delta_px endpoint_max_delta_px'.split()).to_csv('review/ROI.tsv',sep='\t',index=False)
