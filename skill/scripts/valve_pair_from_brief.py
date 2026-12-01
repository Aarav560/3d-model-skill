"""Fit an open two-valve shell (clam-like: a bowl and a hinged lid) to the brief's silhouettes.

The visual hull fills the gap between the valves, so its depth and F-score stay low on these.
This tool models each valve as a thin elliptical cap, z = -c (1 - r^2)^k with thickness t; the
bottom valve sits concave up on the ground, the top valve is the same cap flipped (convex up),
scaled by s and opened by angle theta about a hinge at one end of the major axis. Parameters
are fitted by maximising silhouette IoU over the four reference masks (ref/masks.npz only,
never ground truth), from several starts.

    python valve_pair_from_brief.py --id ID --out attempt.py [--starts 8] [--log fit.json]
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
from scipy import ndimage
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM, VIEWS, basis  # noqa: E402

_g = [(i / 7, j / 7) for i in range(8) for j in range(8 - i)]
W_SPLAT = np.array([[u, v, 1 - u - v] for u, v in _g])    # 36 barycentric samples per triangle
NAMES = ["cx", "cy", "yaw", "a", "b", "c", "k", "t", "s", "theta", "hz", "ux", "uy", "ribs", "amp", "phase", "nseg", "fphase"]


def cap(a, b, c, k, t, nr=40, nf=96, ux=0.0, uy=0.0, ribs=0, amp=0.0, phase=0.0, fphase=0.0):
    """Thin elliptical cap, concave up, rim at z=0, deepest point (apex) at (ux a, uy b).
    Returns verts, faces (closed shell)."""
    r = np.linspace(0, 1, nr)
    f = np.linspace(0, 2 * np.pi, nf, endpoint=False) + fphase   # nf may be coarse: flat facets
    R, F = np.meshgrid(r, f, indexing="ij")
    x = a * (ux * (1 - R) + R * np.cos(F)); y = b * (uy * (1 - R) + R * np.sin(F))
    zi = -c * np.clip(1 - R * R, 0, None) ** k
    if ribs and amp:                                   # radial ribs: relative dome height, zero at apex and rim
        zi = zi * (1 + amp * R * np.cos(ribs * F + phase))
    inner = np.stack([x, y, zi], -1).reshape(-1, 3)
    outer = np.stack([x, y, zi - t], -1).reshape(-1, 3)
    V = np.concatenate([inner, outer])
    n0 = nr * nf

    def vid(i, j):
        return i * nf + (j % nf)
    faces = []
    for i in range(nr - 1):
        for j in range(nf):
            q = [vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)]
            faces += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
            faces += [[q[0] + n0, q[2] + n0, q[1] + n0], [q[0] + n0, q[3] + n0, q[2] + n0]]
    i = nr - 1
    for j in range(nf):
        a0, a1 = vid(i, j), vid(i, j + 1)
        faces += [[a0, a0 + n0, a1 + n0], [a0, a1 + n0, a1]]
    return V, np.array(faces, np.int32)


def place(p, nr=40, nf=96):
    """Both valves in world coordinates for parameter vector p."""
    cx, cy, yaw, a, b, c, k, t, s, th, hz = p[:11]
    ux, uy = (p[11], p[12]) if len(p) > 11 else (0.0, 0.0)
    ribs, amp = (int(round(p[13])), p[14]) if len(p) > 14 else (0, 0.0)
    phase = p[15] if len(p) > 15 else 0.0
    nseg, fph = (int(round(p[16])), p[17]) if len(p) > 17 else (0, 0.0)
    if ribs:
        nf = max(nf, 8 * ribs)
    if nseg >= 3:                                     # match a coarse source mesh: one facet per segment
        nf = nseg
    Vb, Fb = cap(a, b, c, k, t, nr, nf, ux, uy, ribs, amp, phase, fph)
    Vt, Ft = cap(a * s, b * s, c * s, k, t, nr, nf, ux, uy, ribs, amp, phase, fph)
    Vt = Vt * np.array([1, 1, -1.0])                  # dome convex up, opening down
    Ft = Ft[:, ::-1]
    hx = a                                           # hinge at +x end (yaw covers the other end)
    Vt = Vt + np.array([hx - a * s, 0, 0])           # top valve shares the hinge end
    ca, sa = math.cos(th), math.sin(th)
    d = Vt - np.array([hx, 0, 0])
    Vt = np.stack([hx + d[:, 0] * ca - d[:, 2] * sa, d[:, 1], d[:, 0] * sa + d[:, 2] * ca], 1)
    Vt[:, 2] += hz                                    # hinge height above the bottom rim
    V = np.concatenate([Vb, Vt]); F = np.concatenate([Fb, Ft + len(Vb)])
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    V = np.stack([V[:, 0] * cy_ - V[:, 1] * sy_, V[:, 0] * sy_ + V[:, 1] * cy_, V[:, 2]], 1)
    V += np.array([cx, cy, 0.0])
    V[:, 2] -= V[:, 2].min()                          # resting on the ground
    return V, F


class Fit:
    def __init__(self, frame, masks):
        self.fr = frame; self.m = masks
        self.res = masks["front_mask"].shape[0]
        self.px = frame["view_width"] / self.res
        self.c = np.array(frame["center"])
        self.B = {v: basis(*VIEWS[v]) for v in VIEWS}

    def render(self, V, F):
        """Rasterise triangle samples into masks (barycentric splats dense enough to close)."""
        A, Bv, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        w = W_SPLAT
        P = np.concatenate([w[i, 0] * A + w[i, 1] * Bv + w[i, 2] * C for i in range(len(w))]) - self.c
        out = {}
        for v in VIEWS:
            _, r, u = self.B[v]
            col = np.floor(P @ r / self.px + self.res / 2).astype(int)
            row = np.floor(self.res / 2 - P @ u / self.px).astype(int)
            ok = (col >= 0) & (col < self.res) & (row >= 0) & (row < self.res)
            m = np.zeros((self.res, self.res), bool); m[row[ok], col[ok]] = True
            out[v] = ndimage.binary_closing(m, iterations=1) | m
        return out

    def cost(self, p):
        if p[3] <= 0.01 * self.fr["diag"] or p[4] <= 0.01 * self.fr["diag"] or p[5] <= 0 or p[6] <= 0.2 \
                or p[7] <= 0 or p[8] <= 0.3 or (len(p) > 11 and max(abs(p[11]), abs(p[12])) > 0.8):
            return 4.0
        V, F = place(p, 24, 64)
        mm = self.render(V, F); tot = 0
        for v in VIEWS:
            r = self.m[f"{v}_mask"]; a = mm[v]
            u = (r | a).sum()
            tot += 1 - ((r & a).sum() / u if u else 1)
        return tot


def starts(frame, masks, n):
    dims = np.array(frame["dims"]); bmin = np.array(frame["bbox_min"]); bmax = np.array(frame["bbox_max"])
    cx, cy = (bmin[:2] + bmax[:2]) / 2
    a0, b0 = dims[0] / 2, dims[1] / 2
    out = []
    for yaw in (0, math.pi / 2, math.pi, -math.pi / 2):
        aa, bb = (a0, b0) if yaw in (0, math.pi) else (b0, a0)
        for th in (0.5, 0.9):
            out.append([cx, cy, yaw, aa * 0.95, bb * 0.95, dims[2] * 0.25, 0.5, 0.002 * frame["diag"] / 0.25,
                        1.0, th, 0.0, 0.0, 0.0, 0.0, 0.0])
    return out[:n] if n < len(out) else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--log", default=None)
    ap.add_argument("--fix-t", type=float, default=None, help="hold shell thickness (world units); "
                    "free thickness trades off against cap depth and drifts thick")
    ap.add_argument("--init", default=None, help="refine from a previous --log instead of the start grid")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    fit = Fit(frame, masks)
    if a.fix_t is not None:
        full = fit.cost
        fit.cost = lambda q: full(np.insert(q, 7, a.fix_t))
    best = None
    p0s = [(list(json.load(open(a.init))["params"].values()) + [0.0] * 7)[:len(NAMES)]] if a.init else starts(frame, masks, a.starts)
    for p0 in p0s:
        if a.fix_t is not None:
            p0 = list(p0); del p0[7]
        r = minimize(fit.cost, np.array(p0, float), method="Powell",
                     options={"maxiter": 3000, "xtol": 1e-5, "ftol": 1e-6})
        r = minimize(fit.cost, r.x, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-7})
        print(json.dumps({"start_yaw": round(p0[2], 2), "start_theta": p0[-2], "cost": round(float(r.fun), 4)}),
              flush=True)
        if a.fix_t is not None:
            r.x = np.insert(r.x, 7, a.fix_t)
        if best is None or r.fun < best.fun:
            best = r
    V, F = place(best.x)
    data = base64.b64encode(zlib.compress(V.astype(np.float32).tobytes() + F.astype(np.int32).tobytes(), 9)).decode()
    open(a.out, "w").write(PROGRAM.format(nv=len(V), nf=len(F), data=data)
                           .replace("Visual-hull baseline carved from the brief's four silhouettes",
                                    "Two-valve shell fitted to the brief's four silhouettes"))
    res = {"cost": round(float(best.fun), 4), "params": dict(zip(NAMES, [round(float(x), 5) for x in best.x]))}
    print(json.dumps(res))
    if a.log:
        json.dump(res, open(a.log, "w"), indent=1)


if __name__ == "__main__":
    main()
