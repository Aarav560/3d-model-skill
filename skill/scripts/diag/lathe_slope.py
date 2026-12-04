"""Recover a lathe (driver/knob) depth profile z(r) from a reference shaded view.
Calibrates shade = c0 + c1*max(0, n.L) on our own render (normals known), then for the reference
pixels around a known axis fits the slope dz/dr per radius bin and integrates from the rim inward.
Works for the front view (axis roughly toward the camera) and the top view (vertical axis).
Usage: lathe_slope.py ID render_dir view Cx Cy Cz Ax Ay Az Ux Uy Uz rmax z_rim
 (C = axis point, A = outward axis, U = a unit vector across the axis, rmax = rim radius, z_rim = height at the rim)
 render_dir = output of render_views.py for your current program (used to calibrate the light).
 Set SELF=1 to run it on your own render: compare the two printouts bin by bin, since steep walls and steps
 are invisible to this method and show up the same way in both.
Prints r, slope dz/dr and integrated z per 1 mm bin. Reads only the reference images, never ground truth."""
import sys, json, math, os
import numpy as np
from PIL import Image
ID, RD, V = sys.argv[1:4]
C = np.array([float(x) for x in sys.argv[4:7]]); A = np.array([float(x) for x in sys.argv[7:10]]); Uv = np.array([float(x) for x in sys.argv[10:13]])
RMAX = float(sys.argv[13]); ZRIM = float(sys.argv[14])
H = os.environ.get('SKILL3D_HOME', '.')
f = json.load(open(f'{H}/runs/{ID}/ref/frame.json')); cx, cy, cz = f['center']; vw = f['view_width']
a = np.load(f'{RD}/views.npz'); m = a[V + '_mask']; nrm = a[V + '_normal']
s = np.array(Image.open(f'{RD}/view_{V}.png').convert('L')).astype(float)
X = nrm[m]; y = s[m]; ok = y > 60
A1 = np.c_[np.ones(ok.sum()), X[ok]]; c, *_ = np.linalg.lstsq(A1, y[ok], rcond=None); L = c[1:] / np.linalg.norm(c[1:])
B = np.c_[np.ones(ok.sum()), np.maximum(X[ok] @ L, 0)]; c2, *_ = np.linalg.lstsq(B, y[ok], rcond=None)
print('light', L.round(3), 'c', c2.round(1), 'rms', (y[ok] - B @ c2).std().round(1))
R = s.copy() if os.environ.get('SELF') else np.array(Image.open(f'{H}/runs/{ID}/ref/view_{V}.png').convert('L')).astype(float)
Zv = np.cross(A, Uv)  # in-face vertical (sign fixed below)
if V == 'front' and Zv[2] < 0: Zv = -Zv
ex = np.array([1.0, 0, 0]); ez = np.array([0, 0, 1.0]) if V == 'front' else np.array([0, 1.0, 0])
H_, W_ = R.shape
yy, xx = np.mgrid[0:H_, 0:W_]
Xw = (xx + 0.5 - W_ / 2) / W_ * vw + cx; Zw = (cz if V == 'front' else cy) - (yy + 0.5 - H_ / 2) / H_ * vw
nb = int(RMAX / 0.001) + 1; rb = (np.arange(nb) + 0.5) * 0.001
zr = np.full(nb, ZRIM)
for it in range(6):
    # pixel -> (r, phi) given current z(r): solve dot(C + r cos U + r sin Zv + z A, ex) = Xw etc. iterate
    dX = Xw - C @ ex; dZ = Zw - C @ ez
    rr = np.zeros_like(Xw); zz = np.full_like(Xw, ZRIM)
    for k in range(4):
        # unknowns p = r cos, q = r sin: p*Uv.ex + q*Zv.ex = dX - zz*A.ex ; p*Uv.ez + q*Zv.ez = dZ - zz*A.ez
        M = np.array([[Uv @ ex, Zv @ ex], [Uv @ ez, Zv @ ez]]); Mi = np.linalg.inv(M)
        bx = dX - zz * (A @ ex); bz = dZ - zz * (A @ ez)
        p = Mi[0, 0] * bx + Mi[0, 1] * bz; q = Mi[1, 0] * bx + Mi[1, 1] * bz
        rr = np.hypot(p, q); zz = np.interp(rr, rb, zr)
    ph = np.arctan2(q, p)
    sel = (rr < RMAX) & (R < 250) & (R > 60)
    sl = np.zeros(nb); cnt = np.zeros(nb, int)
    cand = np.linspace(-3, 3, 601)
    for b in range(nb):
        ii = sel & (np.abs(rr - rb[b]) < 0.0005)
        cnt[b] = ii.sum()
        if cnt[b] < 4: sl[b] = np.nan; continue
        cp, sp, sh = np.cos(ph[ii]), np.sin(ph[ii]), R[ii]
        best = None
        for sv in cand:
            n = (-sv * cp[:, None] * Uv - sv * sp[:, None] * Zv + A) / math.sqrt(1 + sv * sv)
            pr = c2[0] + c2[1] * np.maximum(n @ L, 0)
            e = np.mean((pr - sh) ** 2)
            if best is None or e < best[0]: best = (e, sv)
        sl[b] = best[1]
    sf = np.where(np.isnan(sl), 0, sl)
    z = np.zeros(nb); z[-1] = ZRIM
    for b in range(nb - 2, -1, -1): z[b] = z[b + 1] - sf[b + 1] * 0.001
    zr = z
print('r_mm slope z_mm n')
for b in range(nb): print(f'{rb[b]*1000:5.1f} {sl[b]:6.2f} {zr[b]*1000:7.2f} {cnt[b]}')
