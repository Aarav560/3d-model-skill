"""Refine the visual hull by shading-consistent space carving (brief-only, no ground truth).

The rig's shading is known exactly: val = 0.18 + 0.55 * max(0, n.L) + 0.27 * |n.fwd| (normals face the
camera), with depth edges darkened. For every reference view we cast rays into the current voxel grid,
take the first occupied voxel, estimate its normal from the smoothed occupancy, predict the shade and
compare it with the reference image. A voxel whose predicted shade is off by more than --tol is carved,
unless it is the last voxel on some view's silhouette ray (that would break a silhouette). Repeat.

Fills of concavities (between leaves, inside open boxes seen at an angle) show up as wrong shading on
the hull's surface; carving them moves the visible surface towards the true depth.

    python carve_shading.py --id ID --out attempt.py [--sub 1.5] [--iters 40] [--tol 0.08]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import zlib

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM, VIEWS, basis, mesh  # noqa: E402

LIGHT = np.array([-0.45, -0.6, 0.66]); LIGHT /= np.linalg.norm(LIGHT)


def load_png(p):
    from PIL import Image

    return np.asarray(Image.open(p).convert("L"), np.float32) / 255.0


class Grid:
    def __init__(self, frame, res, sub):
        self.px = frame["view_width"] / res
        self.vs = self.px / sub
        self.lo = np.array(frame["bbox_min"]) - 1.5 * self.vs
        hi = np.array(frame["bbox_max"]) + 1.5 * self.vs
        self.n = np.ceil((hi - self.lo) / self.vs).astype(int) + 1
        self.c = np.array(frame["center"])
        self.res = res

    def centres(self):
        return [self.lo[i] + self.vs * np.arange(self.n[i]) for i in range(3)]

    def project(self, P, view):
        _, r, u = basis(*VIEWS[view])
        Q = P - self.c
        col = np.floor(Q @ r / self.px + self.res / 2).astype(int)
        row = np.floor(self.res / 2 - Q @ u / self.px).astype(int)
        return row, col


def carve_hull(g, masks):
    xs = g.centres()
    occ = np.ones(tuple(g.n), bool)
    X, Y = np.meshgrid(xs[0], xs[1], indexing="ij")
    for k, z in enumerate(xs[2]):
        P = np.stack([X, Y, np.full_like(X, z)], -1)
        for v in VIEWS:
            row, col = g.project(P, v)
            ok = (col >= 0) & (col < g.res) & (row >= 0) & (row < g.res)
            ins = np.zeros_like(ok)
            ins[ok] = masks[f"{v}_mask"][row[ok], col[ok]]
            occ[:, :, k] &= ins
    return occ


def voxel_views(g, occ):
    """Per occupied voxel: flat pixel index and depth along fwd, for each view."""
    idx = np.argwhere(occ)
    P = g.lo + idx * g.vs
    out = {}
    for v in VIEWS:
        fwd = basis(*VIEWS[v])[0]
        row, col = g.project(P, v)
        ok = (row >= 0) & (row < g.res) & (col >= 0) & (col < g.res)
        pix = np.where(ok, row * g.res + col, -1)
        out[v] = (pix, (P - g.c) @ fwd)
    return idx, out


def first_hits(idx, pix, dep, res):
    """Index (into idx) of the nearest voxel per pixel, and voxel count per pixel."""
    ok = pix >= 0
    order = np.lexsort((dep[ok], pix[ok]))
    sel = np.where(ok)[0][order]
    p = pix[sel]
    firstmask = np.r_[True, p[1:] != p[:-1]]
    first = np.full(res * res, -1, int)
    first[p[firstmask]] = sel[firstmask]
    count = np.bincount(p, minlength=res * res)
    return first, count


def normals(occ, sigma):
    s = ndimage.gaussian_filter(occ.astype(np.float32), sigma)
    gx, gy, gz = np.gradient(s)
    n = -np.stack([gx, gy, gz], -1)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(nn, 1e-9)


def to_program(occ, g, out):
    v, f = mesh(occ, g.lo, g.vs)
    data = base64.b64encode(zlib.compress(v.tobytes() + f.tobytes(), 9)).decode()
    open(out, "w").write(PROGRAM.format(nv=len(v), nf=len(f), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes",
        "Visual hull + shading-consistent carving from the brief's four views"))
    return len(v), len(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sub", type=float, default=1.5)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--tol", type=float, default=0.08)
    ap.add_argument("--sigma", type=float, default=1.2)
    ap.add_argument("--keep-good", type=int, default=1, help="keep voxels whose shade matches in any view")
    ap.add_argument("--views", default="front,right,top,iso")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["front_mask"].shape[0]
    imgs = {v: load_png(os.path.join(ref, f"view_{v}.png")) for v in VIEWS}
    g = Grid(frame, res, a.sub)
    occ = carve_hull(g, masks)
    n0 = int(occ.sum())
    views = a.views.split(",")
    hist = []
    for it in range(a.iters):
        N = normals(occ, a.sigma)
        idx, vv = voxel_views(g, occ)
        protect = np.zeros(len(idx), bool)
        hits = {}
        for v in VIEWS:
            first, count = first_hits(idx, *vv[v], res)
            hits[v] = first
            lone = (first >= 0) & (count <= 1)
            protect[first[lone]] = True
        carve = np.zeros(len(idx), bool)
        good = np.zeros(len(idx), bool)
        nbad = 0
        for v in views:
            fwd = basis(*VIEWS[v])[0]
            first = hits[v]
            m = (first >= 0) & masks[f"{v}_mask"].ravel()
            hv = first[m]
            nv = N[idx[hv, 0], idx[hv, 1], idx[hv, 2]]
            nv = np.where((nv @ fwd)[:, None] > 0, -nv, nv)
            pred = 0.18 + 0.55 * np.clip(nv @ LIGHT, 0, 1) + 0.27 * np.clip(-(nv @ fwd), 0, 1)
            obs = imgs[v].ravel()[m]
            edge = obs < 0.17  # depth-edge darkened pixels carry no normal information
            wrong = (np.abs(pred - obs) > a.tol) & ~edge
            carve[hv[wrong]] = True
            good[hv[~wrong & ~edge]] = True
            nbad += int(wrong.sum())
        carve &= ~protect & ~(good if a.keep_good else False)
        k = int(carve.sum())
        hist.append((it, nbad, k))
        print(f"iter {it}: mismatched px {nbad}, carved {k}", flush=True)
        if k == 0:
            break
        c = idx[carve]
        occ[c[:, 0], c[:, 1], c[:, 2]] = False
    nv_, nf_ = to_program(occ, g, a.out)
    print(json.dumps({"voxels_hull": n0, "voxels_final": int(occ.sum()), "iters": len(hist), "verts": nv_}))


if __name__ == "__main__":
    main()
