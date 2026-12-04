import os,sys,json,numpy as np
sid,view=sys.argv[1:3]; z0,z1=float(sys.argv[3]),float(sys.argv[4])
AX={'front':(0,2),'right':(1,2),'top':(0,1)}
d=os.environ['SKILL3D_HOME']+'/runs/%s/ref/'%sid; fr=json.load(open(d+'frame.json'))
R=np.load(d+'masks.npz')[view+'_mask']; res=R.shape[0]; px=fr['view_width']/res; hi,vi=AX[view]; c=fr['center']
for row in range(res):
  z=c[vi]+(res/2-row-0.5)*px
  if not(z0<=z<=z1): continue
  cols=np.nonzero(R[row])[0]; runs=[]
  if len(cols):
    st=pv=cols[0]
    for q in cols[1:]:
      if q!=pv+1: runs.append((st,pv)); st=q
      pv=q
    runs.append((st,pv))
  print('%.4f'%z,' '.join('%.4f..%.4f'%(c[hi]+(a-res/2)*px,c[hi]+(b+1-res/2)*px) for a,b in runs))
