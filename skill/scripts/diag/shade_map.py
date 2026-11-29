# shading error map: prints error mass per 16x16 block for one view, writes /tmp/shmap.png
import sys,cv2,numpy as np,tempfile,re,os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from common import capture
sid,code,view=sys.argv[1:4]; kvs=sys.argv[4] if len(sys.argv)>4 else ''
d=os.environ['SKILL3D_HOME']+'/runs/%s/ref/'%sid; RM=np.load(d+'masks.npz'); s=open(code).read()
for kv in kvs.split(','):
    if kv: k,v=kv.split('='); s=re.sub(r'(?m)^%s = .*$'%k,'%s = %s'%(k,v),s)
f=tempfile.mktemp(suffix='.py'); open(f,'w').write(s); cap=tempfile.mkdtemp(); capture(f,cap,frame=d+'frame.json',occupancy=False)
V=np.load(cap+'/views.npz'); R=cv2.imread(d+'view_%s.png'%view,0).astype(float); A=cv2.imread(cap+'/view_%s.png'%view,0).astype(float)
m=RM[view+'_mask']&V[view+'_mask']; E=np.abs(R-A)*m; Sg=(A-R)*m
B=E.reshape(16,16,16,16).sum((1,3))/1000
for i in range(16): print('%3d '%(i*16)+' '.join('%4.1f'%x if x>=0.5 else '   .' for x in B[i]))
cv2.imwrite('/tmp/shmap.png',np.clip(128+Sg,0,255).astype(np.uint8))
