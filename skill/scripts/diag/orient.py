import numpy as np,json,cv2,sys,os
sid=sys.argv[1]; d=os.environ['SKILL3D_HOME']+'/runs/%s/ref/'%sid; fr=json.load(open(d+'frame.json')); M=np.load(d+'masks.npz')
res=M['top_mask'].shape[0]; px=fr['view_width']/res; c=fr['center']; print('px %.5f center'%px,[round(x,4) for x in c],'dims',[round(x,4) for x in fr['dims']])
m=M['top_mask'].astype(np.uint8)
cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cn=max(cs,key=cv2.contourArea)
r=cv2.minAreaRect(cn); print('minAreaRect angle %.2f size %.4f x %.4f'%(r[2],r[1][0]*px,r[1][1]*px),'center %.4f %.4f'%(c[0]+(r[0][0]-res/2)*px, c[1]+(res/2-r[0][1])*px))
ys,xs=np.nonzero(m); X=xs-xs.mean(); Y=-(ys-ys.mean()); C=np.cov(np.vstack([X,Y])); w,v=np.linalg.eigh(C); a=np.degrees(np.arctan2(v[1,1],v[0,1])); print('PCA major axis angle %.2f'%a)
