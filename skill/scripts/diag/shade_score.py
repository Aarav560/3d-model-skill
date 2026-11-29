import sys,cv2,numpy as np,tempfile,re,os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from common import capture
sid,code=sys.argv[1],sys.argv[2]; subs=sys.argv[3:]
d=os.environ['SKILL3D_HOME']+'/runs/%s/ref/'%sid; src=open(code).read()
RM=np.load(d+'masks.npz')
for sub in subs:
  s=src
  for kv in sub.split(','):
    if not kv: continue
    k,v=kv.split('='); s=re.sub(r'(?m)^%s = .*$'%k,'%s = %s'%(k,v),s)
  f=tempfile.mktemp(suffix='.py'); open(f,'w').write(s); cap=tempfile.mkdtemp(); capture(f,cap,frame=d+'frame.json',occupancy=False)
  V=np.load(cap+'/views.npz'); out=[]
  for v in ('front','right','top','iso'):
    R=cv2.imread(d+'view_%s.png'%v,0).astype(float); A=cv2.imread(cap+'/view_%s.png'%v,0).astype(float)
    both=RM[v+'_mask']&V[v+'_mask']; xor=(RM[v+'_mask']^V[v+'_mask']).sum()
    out.append('%s sh%.0f x%d'%(v[0],np.abs(R-A)[both].sum()/1000,xor))
  print(sub or 'base',' | '.join(out),flush=True)
