"""Lathe attempt straight from the brief: one (r, z) profile vertex per silhouette row.

For an object round about the vertical axis through the bbox centre: radius per row = half the mean
of the front and right silhouette widths (pixel counts x pixel size), z = the row's centre, end caps
at the bbox's z extremes. The profile is scaled so its widest radius touches the bbox. Brief-only.

    python lathe_from_brief.py --id ID --out attempt.py [--segments 96] [--smooth 0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402

PROGRAM = '''"""Lathe from the brief's silhouettes: radius per pixel row (front/right mean), {seg} segments."""
import bpy, bmesh, math
SEGMENTS = {seg}
CX = {cx!r}
CY = {cy!r}
PROFILE = {prof!r}   # (r, z) bottom to top
bm = bmesh.new()
rings = []
for r, z in PROFILE:
    ring = []
    for k in range(SEGMENTS):
        a = 2 * math.pi * k / SEGMENTS
        ring.append(bm.verts.new((CX + r * math.cos(a), CY + r * math.sin(a), z)))
    rings.append(ring)
for i in range(len(rings) - 1):
    for k in range(SEGMENTS):
        k2 = (k + 1) % SEGMENTS
        bm.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
bm.faces.new(list(reversed(rings[0])))
bm.faces.new(rings[-1])
me = bpy.data.meshes.new("lathe")
bm.to_mesh(me)
ob = bpy.data.objects.new("lathe", me)
bpy.context.scene.collection.objects.link(ob)
'''


def profile(frame, masks, smooth=0):
    res = masks["front_mask"].shape[0]
    px = frame["view_width"] / res
    c = frame["center"]
    rows = None
    widths = []
    for v in ("front", "right"):
        M = masks[f"{v}_mask"]
        widths.append(M.sum(1) * px)
        rows = np.where(M.any(1))[0] if rows is None else np.union1d(rows, np.where(M.any(1))[0])
    w = (widths[0] + widths[1]) / 2
    z = c[2] + (res / 2 - (rows + 0.5)) * px
    r = w[rows] / 2
    if smooth:
        k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
        r = np.convolve(np.pad(r, smooth, mode="edge"), k, mode="valid")
    rmax = (frame["bbox_max"][0] - frame["bbox_min"][0]) / 2
    r = r * (rmax / r.max())
    order = np.argsort(z)
    z, r = z[order], r[order]
    z0, z1 = frame["bbox_min"][2], frame["bbox_max"][2]
    pts = [(0.0, z0), (float(r[0]), z0)] + [(float(a), float(b)) for a, b in zip(r, z)] + [(float(r[-1]), z1), (0.0, z1)]
    # drop the zero-radius poles (caps are faces) and round
    pts = [(round(a, 6), round(b, 6)) for a, b in pts[1:-1]]
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", type=int, default=96)
    ap.add_argument("--smooth", type=int, default=0)
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    pts = profile(frame, masks, a.smooth)
    cx = (frame["bbox_min"][0] + frame["bbox_max"][0]) / 2
    cy = (frame["bbox_min"][1] + frame["bbox_max"][1]) / 2
    open(a.out, "w").write(PROGRAM.format(seg=a.segments, cx=round(cx, 6), cy=round(cy, 6), prof=pts))
    print(json.dumps({"profile_points": len(pts)}))


if __name__ == "__main__":
    main()
