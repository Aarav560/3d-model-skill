import os
import sys,cv2,numpy as np,tempfile
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from common import capture
sid,code,v=sys.argv[1:4]
d=os.environ['SKILL3D_HOME']+'/runs/%s/ref/'%sid; cap=tempfile.mkdtemp(); capture(code,cap,frame=d+'frame.json',occupancy=False)
R=np.load(d+'masks.npz')[v+'_mask']; A=np.load(cap+'/views.npz')[v+'_mask']
img=np.full(R.shape+(3,),255,np.uint8); img[R&A]=(180,180,180); img[R&~A]=(0,0,255); img[A&~R]=(255,0,0)
print('missing',(R&~A).sum(),'extra',(A&~R).sum(),'both',(R&A).sum())
cv2.imwrite('/tmp/xor.png',cv2.resize(img,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST))
