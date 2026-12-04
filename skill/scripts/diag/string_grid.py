import numpy as np, json, math, sys, os
sid=sys.argv[1]; az=float(sys.argv[2]); tc=float(sys.argv[3]); ia=float(sys.argv[4]); ib=float(sys.argv[5])
d=os.environ['SKILL3D_HOME']+'/runs/%s/ref/'%sid; fr=json.load(open(d+'frame.json')); R=np.load(d+'masks.npz')['top_mask']
res=R.shape[0]; px=fr['view_width']/res; c=fr['center']
ys,xs=np.nonzero(R); X=c[0]+(xs+0.5-res/2)*px; Y=c[1]-(ys+0.5-res/2)*px
a=math.radians(az); t=X*math.cos(a)+Y*math.sin(a)-tc; n=-X*math.sin(a)+Y*math.cos(a)
m=(t/ia)**2+(n/ib)**2<0.55
# mains: n-positions; crosses: t-positions. Use pixels away from crossings? just histogram
for name,v,w in (('n(main)',n[m],t[m]),('t(cross)',t[m],n[m])):
    h,e=np.histogram(v,bins=np.arange(-0.13,0.13,0.0016))
    peaks=[(e[i]+0.0008,h[i]) for i in range(1,len(h)-1) if h[i]>=h[i-1] and h[i]>=h[i+1] and h[i]>h.mean()*1.3]
    print(name,' '.join('%.4f:%d'%p for p in peaks))
