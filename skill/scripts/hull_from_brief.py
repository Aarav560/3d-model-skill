"""Baseline attempt from the brief only: carve a visual hull from the four reference silhouettes.

Uses only attempt-visible files (ref/frame.json, ref/masks.npz). Every voxel centre that projects
inside all four silhouette masks is kept; marching cubes turns the grid into a mesh, which is
embedded (zlib + base64) in a self-contained Blender program. No ground truth is read.

The hull matches silhouettes by construction, so IoU is not evidence of skill here: depth
agreement, chamfer and F-score are the real test (the hull over-fills every concavity).

    python hull_from_brief.py --id ID --out attempt_hull.py [--sub 2] [--erode 0]
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402

VIEWS = {"front": (0.0, 0.0), "right": (90.0, 0.0), "top": (0.0, 90.0), "iso": (45.0, 35.264)}

PROGRAM = '''"""Visual-hull baseline carved from the brief's four silhouettes (no ground truth used)."""
import base64, zlib, struct
import bpy
V_N = {nv}
F_N = {nf}
DATA = "{data}"
raw = zlib.decompress(base64.b64decode(DATA))
verts = struct.unpack("<%df" % (V_N * 3), raw[:V_N * 12])
faces = struct.unpack("<%di" % (F_N * 3), raw[V_N * 12:])
me = bpy.data.meshes.new("hull")
me.from_pydata([verts[i:i + 3] for i in range(0, len(verts), 3)], [],
               [faces[i:i + 3] for i in range(0, len(faces), 3)])
me.update()
ob = bpy.data.objects.new("hull", me)
bpy.context.scene.collection.objects.link(ob)
'''


def basis(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    cam = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    fwd = -cam
    up_w = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(fwd, up_w)) > 0.999:
        up_w = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up_w); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return fwd, right, up


def carve(frame, masks, sub=2, pad=1):
    res = masks["front_mask"].shape[0]
    px = frame["view_width"] / res
    vs = px / sub
    lo = np.array(frame["bbox_min"]) - pad * vs
    hi = np.array(frame["bbox_max"]) + pad * vs
    n = np.ceil((hi - lo) / vs).astype(int) + 1
    xs = [lo[i] + vs * np.arange(n[i]) for i in range(3)]
    c = np.array(frame["center"])
    occ = np.ones(tuple(n), bool)
    X, Y = np.meshgrid(xs[0] - c[0], xs[1] - c[1], indexing="ij")
    for k, z in enumerate(xs[2]):
        P = np.stack([X, Y, np.full_like(X, z - c[2])], -1)
        for v, (az, el) in VIEWS.items():
            if not masks[f"{v}_mask"].any():
                continue  # object thinner than the pixel pitch edge-on: this view carves nothing
            _, r, u = basis(az, el)
            col = np.floor(P @ r / px + res / 2).astype(int)
            row = np.floor(res / 2 - P @ u / px).astype(int)
            ok = (col >= 0) & (col < res) & (row >= 0) & (row < res)
            m = masks[f"{v}_mask"]
            inside = np.zeros_like(ok)
            inside[ok] = m[row[ok], col[ok]]
            occ[:, :, k] &= inside
    return occ, lo, vs


def mesh(occ, lo, vs, sigma=0.0):
    from skimage.measure import marching_cubes

    g = np.pad(occ.astype(np.float32), 1)
    if sigma:
        from scipy import ndimage

        g = ndimage.gaussian_filter(g, sigma)
    import os
    verts, faces, _, _ = marching_cubes(g, float(os.environ.get("MESH_LEVEL", "0.5")))
    verts = (verts - 1) * vs + lo
    return verts.astype(np.float32), faces.astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sub", type=int, default=2, help="voxels per pixel")
    ap.add_argument("--sigma", type=float, default=0.0, help="Gaussian smoothing of the hull (voxels)")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    occ, lo, vs = carve(frame, masks, a.sub)
    v, f = mesh(occ, lo, vs, a.sigma)
    data = base64.b64encode(zlib.compress(v.tobytes() + f.tobytes(), 9)).decode()
    open(a.out, "w").write(PROGRAM.format(nv=len(v), nf=len(f), data=data))
    print(json.dumps({"voxels": int(occ.sum()), "grid": list(occ.shape), "verts": len(v), "faces": len(f),
                      "program_kb": round(os.path.getsize(a.out) / 1024)}))


if __name__ == "__main__":
    main()
