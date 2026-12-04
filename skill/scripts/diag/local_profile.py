# usage: localprof.py ID view AZ  -> prints, for top view: n-range per t bin; for front/right: z-range per world-h bin
import numpy as np, json, math, sys, os
sid,view=sys.argv[1:3]; az=float(sys.argv[3]); step=float(sys.argv[4]) if len(sys.argv)>4 else 0.02
d=os.environ['SKILL3D_HOME']+'/runs/%s/ref/'%sid; fr=json.load(open(d+'frame.json')); R=np.load(d+'masks.npz')[view+'_mask']
res=R.shape[0]; px=fr['view_width']/res; c=fr['center']
ys,xs=np.nonzero(R); X=c[0]+(xs+0.5-res/2)*px; Y=c[1]-(ys+0.5-res/2)*px
a=math.radians(az); t=X*math.cos(a)+Y*math.sin(a); n=-X*math.sin(a)+Y*math.cos(a)
print('t range %.4f %.4f  n range %.4f %.4f px %.4f'%(t.min(),t.max(),n.min(),n.max(),px))
for t0 in np.arange(t.min(),t.max()+step,step):
    m=(t>=t0)&(t<t0+step)
    if not m.any(): continue
    nn=np.sort(np.unique(np.round(n[m]/px).astype(int)))
    runs=[];st=pv=nn[0]
    for q in nn[1:]:
        if q!=pv+1: runs.append((st,pv)); st=q
        pv=q
    runs.append((st,pv))
    print('t %.3f '%t0+' '.join('%.3f..%.3f'%(a_*px,b_*px) for a_,b_ in runs))
