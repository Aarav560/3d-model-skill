"""Extrude one view's silhouette along that view's axis (open-through or prismatic objects; brief-only).

    python extrude_from_brief.py runs/ID/ref/ attempt.py right|front|top
"""
import sys, json, numpy as np
R, out, view = sys.argv[1], sys.argv[2], sys.argv[3]
f = json.load(open(R + 'frame.json')); m = np.load(R + 'masks.npz'); M = m[view + '_mask']; res = M.shape[0]
px = f['view_width'] / res; c = f['center']
# merge rows with identical run patterns into rectangles
runs = []
for r in range(res):
    row = M[r]
    if not row.any(): runs.append(()); continue
    idx = np.where(row)[0]; starts = idx[np.r_[True, np.diff(idx) > 1]]; ends = idx[np.r_[np.diff(idx) > 1, True]]
    runs.append(tuple(zip(starts.tolist(), ends.tolist())))
rects = []; r = 0
while r < res:
    if not runs[r]: r += 1; continue
    r2 = r
    while r2 + 1 < res and runs[r2 + 1] == runs[r]: r2 += 1
    for a, b in runs[r]: rects.append((a, b + 1, r, r2 + 1))
    r = r2 + 1
if view == 'right':   # screen right=+Y, up=+Z, extrude along X
    lo, hi = f['bbox_min'][0], f['bbox_max'][0]
    boxes = [(lo, hi, c[1] + (a - res / 2) * px, c[1] + (b - res / 2) * px, c[2] + (res / 2 - r1) * px, c[2] + (res / 2 - r0) * px) for a, b, r0, r1 in rects]
elif view == 'front':  # right=+X, up=+Z, extrude along Y
    lo, hi = f['bbox_min'][1], f['bbox_max'][1]
    boxes = [(c[0] + (a - res / 2) * px, c[0] + (b - res / 2) * px, lo, hi, c[2] + (res / 2 - r1) * px, c[2] + (res / 2 - r0) * px) for a, b, r0, r1 in rects]
if view == 'top':   # right=+X, up=+Y, extrude along Z
    lo, hi = f['bbox_min'][2], f['bbox_max'][2]
    boxes = [(c[0] + (a - res / 2) * px, c[0] + (b - res / 2) * px, c[1] + (res / 2 - r1) * px, c[1] + (res / 2 - r0) * px, lo, hi) for a, b, r0, r1 in rects]
boxes = [tuple(round(v, 6) for v in bx) for bx in boxes]
prog = f'''"""Plan: {view}-view silhouette extruded across the full depth (open-through shelf: the {view} view sees
background inside every cell). {len(boxes)} boxes from merged pixel runs."""
import bpy, bmesh
BOXES = {boxes!r}
bm = bmesh.new()
for x0, x1, y0, y1, z0, z1 in BOXES:
    r = bmesh.ops.create_cube(bm, size=1.0)
    for v in r["verts"]:
        v.co.x = x0 if v.co.x < 0 else x1
        v.co.y = y0 if v.co.y < 0 else y1
        v.co.z = z0 if v.co.z < 0 else z1
me = bpy.data.meshes.new("shelf"); bm.to_mesh(me)
bpy.context.scene.collection.objects.link(bpy.data.objects.new("shelf", me))
'''
open(out, 'w').write(prog); print(len(boxes))
