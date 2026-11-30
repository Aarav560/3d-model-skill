"""Shape from shading on the top view (brief-only): a height-field solid z = h(x, y) over the top mask.

The rig's shading is known exactly (render_rig.shade): val = 0.18 + 0.55*max(0, n.L) + 0.27*n_z for the
top view, with depth-edge pixels darkened by 0.55. We solve for h on the pixel grid by least squares:
  shading residual (non-edge pixels) + w_smooth * second differences + w_anchor * (h - anchor) on pixels
  given in --anchor (rim height etc.). Pixels darker than --edge are treated as depth edges (no shading term,
  smoothness weakened) so jumps can form there.
The solid is the region between z = --base and h, meshed as a closed height field (top grid + walls +
bottom). Use when the object is a height field seen from above (sinks, tubs, trays, cushions, terrain).

    python sfs_top.py --id ID --out attempt.py --anchor-z 0.231 [--base 0] [--w-smooth 0.05]
         [--plate "x0,x1,y0,y1,z"] [--init-depth 0.1]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import zlib

import numpy as np
from scipy import ndimage, sparse
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM  # noqa: E402

L = np.array([-0.45, -0.6, 0.66]); L = L / np.linalg.norm(L)


def load_png(p):
    from PIL import Image

    return np.asarray(Image.open(p).convert("L"), np.float64) / 255.0


def solve(obs, mask, px, anchor_mask, anchor_val, h0, edge_thr, w_s, w_a):
    H, W = mask.shape
    idx = -np.ones(mask.shape, int)
    rr, cc = np.where(mask)
    idx[rr, cc] = np.arange(len(rr))
    n = len(rr)
    edge = mask & (obs < edge_thr)
    # neighbours (clamped inside mask: use own value when outside)
    def nb(dr, dc):
        r2, c2 = np.clip(rr + dr, 0, H - 1), np.clip(cc + dc, 0, W - 1)
        j = idx[r2, c2]
        return np.where(j >= 0, j, np.arange(n))
    E, Wn, N, S = nb(0, 1), nb(0, -1), nb(-1, 0), nb(1, 0)
    shade_rows = np.where(~edge[rr, cc])[0]
    sm_w = np.where(edge[rr, cc], 0.2, 1.0) * w_s
    o = obs[rr, cc]
    an = np.where(anchor_mask[rr, cc])[0]

    def resid(h):
        p = (h[E] - h[Wn]) / ((E != Wn) * 1.0 + (E == Wn) * 1.0) / (2 * px)
        q = (h[N] - h[S]) / (2 * px)          # rows increase toward -y, so N is +y
        nn = np.sqrt(p * p + q * q + 1)
        nx, ny, nz = -p / nn, -q / nn, 1 / nn
        val = 0.18 + 0.55 * np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1) + 0.27 * nz
        r1 = (val - o)[shade_rows]
        lap = (h[E] + h[Wn] + h[N] + h[S] - 4 * h) * sm_w / px
        r3 = w_a * (h[an] - anchor_val[rr[an], cc[an]])
        return np.concatenate([r1, lap, r3])

    rows_s = len(shade_rows)
    J = sparse.lil_matrix((rows_s + n + len(an), n), dtype=np.int8)
    for k, i in enumerate(shade_rows):
        for j in (E[i], Wn[i], N[i], S[i]):
            J[k, j] = 1
    for i in range(n):
        for j in (E[i], Wn[i], N[i], S[i], i):
            J[rows_s + i, j] = 1
    for k, i in enumerate(an):
        J[rows_s + n + k, i] = 1
    sol = least_squares(resid, h0[rr, cc], jac_sparsity=J.tocsr(), method="trf", x_scale="jac",
                        max_nfev=60, verbose=0)
    h = np.full(mask.shape, np.nan)
    h[rr, cc] = sol.x
    return h, float(np.sqrt(np.mean(resid(sol.x)[:rows_s] ** 2)))


def heightfield_mesh(h, mask, x_of, y_of, base):
    """Closed solid: top vertices at pixel centres, flat bottom at base, walls on the mask border."""
    H, W = mask.shape
    vid = -np.ones((H, W), int)
    rr, cc = np.where(mask)
    vid[rr, cc] = np.arange(len(rr))
    inside = ndimage.distance_transform_edt(mask)
    gy, gx = np.gradient(ndimage.gaussian_filter(inside, 1.0))
    border = mask & ~ndimage.binary_erosion(mask)
    g = np.hypot(gx, gy) + 1e-9
    du = np.where(border, -gx / g * 0.5, 0.0)          # columns: +x
    dv = np.where(border, gy / g * 0.5, 0.0)           # rows grow toward -y
    px_ = x_of(1) - x_of(0)
    X = x_of(cc) + du[rr, cc] * px_
    Y = y_of(rr) + dv[rr, cc] * px_
    top = np.stack([X, Y, h[rr, cc]], 1)
    bot = np.stack([X, Y, np.full(len(rr), base)], 1)
    V = np.concatenate([top, bot]); nb_ = len(rr)
    F = []
    for r in range(H - 1):
        for c in range(W - 1):
            a, b, d, e = vid[r, c], vid[r, c + 1], vid[r + 1, c], vid[r + 1, c + 1]
            if min(a, b, d, e) >= 0:
                F += [(a, d, e), (a, e, b), (a + nb_, b + nb_, e + nb_), (a + nb_, e + nb_, d + nb_)]
    # walls along boundary edges of the quad grid
    quad = np.zeros((H - 1, W - 1), bool)
    quad[:] = (vid[:-1, :-1] >= 0) & (vid[:-1, 1:] >= 0) & (vid[1:, :-1] >= 0) & (vid[1:, 1:] >= 0)
    edges = {}
    for r in range(H - 1):
        for c in range(W - 1):
            if not quad[r, c]:
                continue
            a, b, d, e = vid[r, c], vid[r, c + 1], vid[r + 1, c], vid[r + 1, c + 1]
            for u, v in ((a, d), (d, e), (e, b), (b, a)):
                k = (min(u, v), max(u, v))
                edges[k] = None if k in edges else (u, v)
    for k, uv in edges.items():
        if uv is None:
            continue
        u, v = uv
        F += [(u, u + nb_, v + nb_), (u, v + nb_, v)]
    return V.astype(np.float32), np.array(F, np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor-z", type=float, required=True, help="height of flat outer rim pixels")
    ap.add_argument("--base", type=float, default=None)
    ap.add_argument("--w-smooth", type=float, default=0.05)
    ap.add_argument("--w-anchor", type=float, default=50.0)
    ap.add_argument("--edge", type=float, default=0.17)
    ap.add_argument("--init-depth", type=float, default=0.1)
    ap.add_argument("--rim-px", type=int, default=3, help="anchor flat pixels within this many px of the outline")
    ap.add_argument("--plate", action="append", default=[], help="x0,x1,y0,y1,z: fixed raised plate")
    ap.add_argument("--save-h")
    ap.add_argument("--hmax", type=float, default=None, help="cap outside plates (e.g. the rim height)")
    ap.add_argument("--anchor-rim-region", type=int, default=1, help="anchor every flat pixel connected to the outline rim")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["top_mask"].shape[0]
    px = frame["view_width"] / res
    c = frame["center"]
    x_of = lambda col: c[0] + (col + 0.5 - res / 2) * px
    y_of = lambda row: c[1] + (res / 2 - row - 0.5) * px
    mask = masks["top_mask"]
    obs = load_png(os.path.join(ref, "view_top.png"))
    flat = np.abs(obs - (0.18 + 0.55 * L[2] + 0.27)) < 0.01
    inner = ndimage.binary_erosion(mask, iterations=a.rim_px)
    anchor = mask & ~inner & flat
    if a.anchor_rim_region:
        lab, _ = ndimage.label(flat & mask)
        for l in np.unique(lab[anchor]):
            if l:
                anchor |= lab == l
    anchor_val = np.full(mask.shape, a.anchor_z)
    RR, CC = np.mgrid[0:res, 0:res]
    X, Y = x_of(CC), y_of(RR)
    for pl in a.plate:
        x0, x1, y0, y1, z = map(float, pl.split(","))
        sel = mask & (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        anchor |= sel; anchor_val[sel] = z
    # initial guess: anchor height on flat-shaded connected rim, lowered elsewhere
    h0 = np.full(mask.shape, a.anchor_z - a.init_depth)
    rimcc, _ = ndimage.label(flat & mask)
    for lab in np.unique(rimcc[anchor]):
        if lab:
            h0[rimcc == lab] = a.anchor_z
    h0[anchor] = anchor_val[anchor]
    h, rms = solve(obs, mask, px, anchor, anchor_val, h0, a.edge, a.w_smooth, a.w_anchor)
    hmax = np.full(mask.shape, frame["bbox_max"][2] if a.hmax is None else a.hmax)
    for pl in a.plate:
        x0, x1, y0, y1, z = map(float, pl.split(","))
        hmax[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)] = z
    h = np.clip(h, frame["bbox_min"][2], hmax)
    if a.save_h:
        np.save(a.save_h, h)
    base = frame["bbox_min"][2] if a.base is None else a.base
    V, F = heightfield_mesh(h, mask, x_of, y_of, base)
    data = base64.b64encode(zlib.compress(V.tobytes() + F.tobytes(), 9)).decode()
    open(a.out, "w").write(PROGRAM.format(nv=len(V), nf=len(F), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes",
        "Height field from top-view shape-from-shading (known rig shading)"))
    print(json.dumps({"rms_shade": round(rms, 4), "h_min": round(float(np.nanmin(h)), 4),
                      "h_max": round(float(np.nanmax(h)), 4), "verts": len(V)}))


if __name__ == "__main__":
    main()
