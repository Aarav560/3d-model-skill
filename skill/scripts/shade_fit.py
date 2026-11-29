# coordinate descent on shading error (sum |ref-ours| gray over shared mask, /1000) + XW * silhouette XOR, all four views
import sys,cv2,numpy as np,tempfile,re,os
sys.path.insert(0,'/home/claude/3d-model-skill/skill/scripts')
from common import capture
sid,code,params,out=sys.argv[1:5]; rounds=int(sys.argv[5]) if len(sys.argv)>5 else 2; XW=float(sys.argv[6]) if len(sys.argv)>6 else 0.3
d=os.environ['SKILL3D_HOME']+'/runs/%s/ref/'%sid; RM=np.load(d+'masks.npz'); VW=('front','right','top','iso')
REF={v:cv2.imread(d+'view_%s.png'%v,0).astype(float) for v in VW}
src=open(code).read()
def cur(k): return float(re.search(r'(?m)^%s = (.*)$'%k,src).group(1))
def sub(s,kv):
    for k,v in kv.items(): s=re.sub(r'(?m)^%s = .*$'%k,'%s = %r'%(k,round(v,6)),s)
    return s
def ev(kv):
    s=sub(src,kv); f=tempfile.mktemp(suffix='.py'); open(f,'w').write(s); cap=tempfile.mkdtemp()
    try: capture(f,cap,frame=d+'frame.json',occupancy=False); V=np.load(cap+'/views.npz')
    except Exception: os.system('rm -rf %s %s'%(cap,f)); return (1e9,0,0)
    x=0; sh=0
    for v in VW:
        A=cv2.imread(cap+'/view_%s.png'%v,0).astype(float); m=RM[v+'_mask']&V[v+'_mask']
        x+=int((RM[v+'_mask']^V[v+'_mask']).sum()); sh+=np.abs(REF[v]-A)[m].sum()/1000
    os.system('rm -rf %s %s'%(cap,f)); return (round(sh+XW*x,2),round(sh,1),x)
P={}
for p in params.split(','): k,st=p.split(':'); P[k]=[cur(k),float(st)]
kv={k:v[0] for k,v in P.items()}; best=ev(kv); print('start',best,flush=True)
for r in range(rounds):
    for k in P:
        for sg in (1,-1):
            while True:
                t=dict(kv); t[k]=kv[k]+sg*P[k][1]; e=ev(t)
                if e[0]<best[0]: kv,best=t,e; print(k,round(kv[k],6),best,flush=True)
                else: break
    for k in P: P[k][1]/=2
    print('round',r,best,{k:round(v,6) for k,v in kv.items()},flush=True)
open(out,'w').write(sub(src,kv)); print('written',out,best,flush=True)
