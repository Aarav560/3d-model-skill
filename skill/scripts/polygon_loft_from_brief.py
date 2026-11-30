"""Rounded n-gon loft from the brief (jars, bottles, posts with flats): per row apothem from the flat-facing view,
corner extent from the corner-facing view, corner radius solved per row.

    python polygon_loft_from_brief.py runs/ID/ref/ attempt.py N SMOOTH
"""
view, corner radius solved per row. n-gon with a corner on +Y (corner_axis 'y')."""
import sys, json, numpy as np
R, out, n, smooth = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
f = json.load(open(R + 'frame.json')); m = np.load(R + 'masks.npz'); res = m['front_mask'].shape[0]; px = f['view_width'] / res; c = f['center']
F, Rm = m['front_mask'], m['right_mask']
rows = np.where(F.any(1))[0]
z = c[2] + (res / 2 - rows - 0.5) * px
a = F[rows].sum(1) * px / 2           # apothem (front sees flats)
v = Rm[rows].sum(1) * px / 2          # corner extent (right sees corners)
a *= (f['bbox_max'][0] - f['bbox_min'][0]) / 2 / a.max(); v *= (f['bbox_max'][1] - f['bbox_min'][1]) / 2 / v.max()
k = 1 / np.cos(np.pi / n)
rho = np.clip((a * k - v) / (k - 1), 0, a)
def sm(x):
    if not smooth: return x
    o = x.copy()
    for i in range(len(x)):
        lo, hi = max(0, i - smooth), min(len(x), i + smooth + 1)
        o[i] = np.polyval(np.polyfit(z[lo:hi] - z[i], x[lo:hi], 2), 0) if hi - lo >= 5 else x[i]
    return o
a, rho = sm(a), sm(rho); rho = np.clip(rho, 0, a)
o = np.argsort(z); z, a, rho = z[o], a[o], rho[o]
z = np.r_[f['bbox_min'][2], z, f['bbox_max'][2]]; a = np.r_[a[0], a, a[-1]]; rho = np.r_[rho[0], rho, rho[-1]]
prof = [(round(float(x), 6), round(float(y), 6), round(float(w), 6)) for x, y, w in zip(a, rho, z)]
prog = f'''"""Plan: rounded {n}-gon loft (jar body + round lid): per row apothem from front, corner extent from right,
corner radius solved per row (ratio 1 -> circle), smoothed; corners on +-Y."""
import bpy, bmesh, math
N = {n}
ARC = 8
PROFILE = {prof!r}   # (apothem, corner radius, z)
def ring(ap, rho):
    pts = []
    for i in range(N):
        th = math.pi / 2 + 2 * math.pi * i / N          # corner direction (first corner on +Y)
        cr = (ap - rho) / math.cos(math.pi / N)          # corner-circle centre distance
        cx, cy = cr * math.cos(th), cr * math.sin(th)
        for j in range(ARC + 1):
            t = th - math.pi / N + (2 * math.pi / N) * j / ARC
            pts.append((cx + rho * math.cos(t), cy + rho * math.sin(t)))
    return pts
bm = bmesh.new()
rings = [[bm.verts.new((x, y, zz)) for x, y in ring(ap, rho)] for ap, rho, zz in PROFILE]
M = len(rings[0])
for A, B in zip(rings[:-1], rings[1:]):
    for k in range(M):
        k2 = (k + 1) % M
        bm.faces.new((A[k], A[k2], B[k2], B[k]))
bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
me = bpy.data.meshes.new("jar"); bm.to_mesh(me)
bpy.context.scene.collection.objects.link(bpy.data.objects.new("jar", me))
'''
open(out, 'w').write(prog)
