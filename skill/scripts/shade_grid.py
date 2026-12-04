"""Shade mismatch count per view for an attempt (no scored round).
Usage: shade_grid.py ID CODE front,right,top,iso  -> one integer per view: pixels inside both silhouettes whose
grey level differs from the reference by more than 8. Use it to grid-search hidden parameters (thicknesses,
groove depths) once the silhouettes fit. Reads only the visible reference renders. Needs SKILL3D_HOME."""
import sys,os,tempfile,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import capture
sid,code=sys.argv[1],sys.argv[2]; views=sys.argv[3].split(',')
d=os.path.join(os.environ.get('SKILL3D_HOME','.'),'runs',sid,'ref')+'/'
cap=tempfile.mkdtemp(); capture(code,cap,frame=d+'frame.json',occupancy=False)
out=[]
for v in views:
  R=cv2.imread(d+'view_%s.png'%v,0).astype(int); A=cv2.imread(cap+'/view_%s.png'%v,0).astype(int)
  both=np.load(d+'masks.npz')[v+'_mask'].astype(bool)&np.load(cap+'/views.npz')[v+'_mask'].astype(bool)
  out.append(int((both&(np.abs(R-A)>8)).sum()))
print(*out)
