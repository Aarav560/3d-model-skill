import os,sys,tempfile,re
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from common import capture
sid,code,kv,out=sys.argv[1:5]
s=open(code).read()
for p in [x for x in kv.split(',') if x]:
    k,v=p.split('='); s=re.sub(r'(?m)^%s = .*$'%k,'%s = %s'%(k,v),s)
f=tempfile.mktemp(suffix='.py'); open(f,'w').write(s)
d=os.environ['SKILL3D_HOME']+'/runs/%s/ref/'%sid
cap=out if out.endswith('/') else tempfile.mkdtemp()
os.makedirs(cap,exist_ok=True); capture(f,cap,frame=d+'frame.json',occupancy=False); print(cap)
if not out.endswith('/'): os.system('cp %s/view_iso.png %s'%(cap,out))
