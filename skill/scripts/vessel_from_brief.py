"""Open vessel (cup, bowl, vase, pot) from the brief: outer lathe from silhouette rows, inner surface = outer
profile offset inward by the wall thickness along its 2-D normal, flat inner floor at --floor-z
(default: bbox_min.z + wall, or foot top + wall when --foot-z is given). Brief-only.

    python vessel_from_brief.py --id ID --out attempt.py --wall 0.004 [--foot-z Z] [--floor-z Z]
        [--smooth 4] [--segments 96]
The outer profile is a local-quadratic smoothing of per-row radii (raw rows terrace; see patterns.md),
split at real steps larger than --jump.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402

PROGRAM = '''"""Plan: open vessel. Outer = lathe of the front/right silhouette rows (smoothed); inner = outer offset by
WALL along the profile normal; flat inner floor at FLOOR_Z (unseen: prior = bottom + wall)."""
import bpy, bmesh, math
SEG = {seg}
CX = {cx!r}
CY = {cy!r}
WALL = {wall!r}
FLOOR_Z = {floor!r}
SECTION = {sec!r}   # closed (r, z) section: outer bottom->rim, inner rim->floor, floor->axis
bm = bmesh.new()
rings = []
for r, z in SECTION:
    rings.append([bm.verts.new((CX + r * math.cos(2 * math.pi * k / SEG), CY + r * math.sin(2 * math.pi * k / SEG), z))
                  for k in range(SEG)])
for a, b in zip(rings[:-1], rings[1:]):
    for k in range(SEG):
        k2 = (k + 1) % SEG
        bm.faces.new((a[k], a[k2], b[k2], b[k]))
bm.faces.new(list(reversed(rings[0])))
bm.faces.new(rings[-1])
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
me = bpy.data.meshes.new("vessel"); bm.to_mesh(me)
bpy.context.scene.collection.objects.link(bpy.data.objects.new("vessel", me))
'''


def outer_profile(frame, masks, smooth, jump, bbox_scale=True, cx=None, z_top=None):
    res = masks["front_mask"].shape[0]
    px = frame["view_width"] / res
    c = frame["center"]
    F, R = masks["front_mask"], masks["right_mask"]
    rows = np.where(F.any(1) | R.any(1))[0]
    res = F.shape[0]

    def central(M, r):
        """Width of the run containing the centre column (ignores handles and spouts)."""
        on = np.where(M[r])[0]
        if len(on) == 0:
            return 0
        runs = np.split(on, np.where(np.diff(on) > 1)[0] + 1)
        mid = res / 2 if (cx is None or M is R) else (cx - frame["center"][0]) / px + res / 2
        best = min(runs, key=lambda q: 0 if q[0] <= mid <= q[-1] else min(abs(q[0] - mid), abs(q[-1] - mid)))
        return len(best)
    cF = np.array([central(F, k) for k in rows]); cR = np.array([central(R, k) for k in rows])
    r = (np.minimum(cF, cR) if not bbox_scale else (cF + cR) / 2) / 2 * px
    z = c[2] + (res / 2 - rows - 0.5) * px
    o = np.argsort(z); z, r = z[o], r[o]
    if bbox_scale:
        rmax = (frame["bbox_max"][0] - frame["bbox_min"][0]) / 2
        r = r * rmax / r.max()
    cuts = [0] + [i for i in range(1, len(r)) if abs(r[i] - r[i - 1]) > jump] + [len(r)]
    out = r.copy()
    if smooth:
        for a, b in zip(cuts[:-1], cuts[1:]):
            for i in range(a, b):
                lo, hi = max(a, i - smooth), min(b, i + smooth + 1)
                if hi - lo >= 5:
                    out[i] = np.polyval(np.polyfit(z[lo:hi] - z[i], r[lo:hi], 2), 0)
    z0, z1 = frame["bbox_min"][2], frame["bbox_max"][2]
    if z_top is not None:
        keep = z <= z_top
        out, z = out[keep], z[keep]
        z1 = z_top
    pts = [(out[0], z0)] + list(zip(out, z)) + [(out[-1], z1)]
    return np.array(pts)


def inner_offset(prof, wall, floor_z):
    """Offset the outer (r, z) polyline inward (toward the axis / inside) by wall along its normal."""
    r, z = prof[:, 0], prof[:, 1]
    dr, dz = np.gradient(r), np.gradient(z)
    n = np.hypot(dr, dz) + 1e-12
    nr, nz = dz / n, -dr / n                 # outward normal of a profile running bottom -> top
    ri, zi = r - wall * nr, z - wall * nz
    keep = (zi >= floor_z) & (ri > 0)
    ri, zi = ri[keep], zi[keep]
    zi = np.maximum.accumulate(zi)            # no folds
    return np.stack([ri, zi], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wall", type=float, required=True)
    ap.add_argument("--foot-z", type=float, default=None)
    ap.add_argument("--floor-z", type=float, default=None)
    ap.add_argument("--smooth", type=int, default=4)
    ap.add_argument("--jump", type=float, default=None, help="radius step treated as real (default 2 px)")
    ap.add_argument("--segments", type=int, default=96)
    ap.add_argument("--z-top", type=float, default=None, help="rim height when handles/knobs rise above it")
    ap.add_argument("--cx", type=float, default=None, help="body axis x when a handle makes the bbox off-centre")
    ap.add_argument("--no-bbox-scale", action="store_true", help="handles/spouts widen the bbox: keep measured radii")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    px = frame["view_width"] / masks["front_mask"].shape[0]
    prof = outer_profile(frame, masks, a.smooth, a.jump or 2 * px, not a.no_bbox_scale, a.cx, a.z_top)
    floor = a.floor_z if a.floor_z is not None else (a.foot_z if a.foot_z is not None else frame["bbox_min"][2]) + a.wall
    inner = inner_offset(prof, a.wall, floor)
    rim = (prof[-1, 0] + inner[-1, 0]) / 2 if len(inner) else prof[-1, 0]
    sec = [(float(r), float(z)) for r, z in prof]
    sec += [(float(r), float(z)) for r, z in inner[::-1]]
    sec += [(float(inner[0, 0]) if len(inner) else 0.0, float(floor))]   # floor disc is the cap face
    sec = [(round(r, 6), round(z, 6)) for r, z in sec]
    # drop consecutive duplicates
    clean = [sec[0]]
    for p in sec[1:]:
        if abs(p[0] - clean[-1][0]) > 1e-7 or abs(p[1] - clean[-1][1]) > 1e-7:
            clean.append(p)
    cx = a.cx if a.cx is not None else (frame["bbox_min"][0] + frame["bbox_max"][0]) / 2
    cy = (frame["bbox_min"][1] + frame["bbox_max"][1]) / 2
    open(a.out, "w").write(PROGRAM.format(seg=a.segments, cx=round(cx, 6), cy=round(cy, 6), wall=a.wall,
                                          floor=round(float(floor), 6), sec=clean))
    print(json.dumps({"section_points": len(clean), "floor_z": round(float(floor), 5), "rim_r": round(float(rim), 5)}))


if __name__ == "__main__":
    main()
