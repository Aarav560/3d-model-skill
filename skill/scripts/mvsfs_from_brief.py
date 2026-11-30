"""Hull carved by shape from shading in every view (rocks, shells, dented or cupped organic shapes).

    python mvsfs_from_brief.py --id ID --out attempt.py [--sub 2] [--w-smooth 0.05] [--margin 1.0]
        [--views front,right,top,iso] [--iters 2]

The visual hull fills every concavity a silhouette cannot see (dents, cups, the inside of a shell). The
rig's shading is known (val = 0.18 + 0.55*max(0, n.L) + 0.27*max(0, n.c), c towards the camera), so each
view's image constrains the visible surface. For each view this solves a depth map by least squares
(shading residual + smoothness), starting from the hull's own depth map and bounded so the surface never
comes in front of the hull (the hull is an outer bound), with the silhouette rim pinned to the hull. Then
every voxel lying in front of a solved surface by more than --margin voxels is carved away. --iters
repeats with the carved shape as the new bound. Reads only the brief.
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
from hull_from_brief import PROGRAM, VIEWS, basis, carve, mesh  # noqa: E402
from render_rig import LIGHT_DIR  # noqa: E402


def load_gray(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("L"), np.float32) / 255.0


def view_frame(frame, view, res, px):
    fwd, r, u = basis(*VIEWS[view])
    c = np.array(frame["center"])
    cols = (np.arange(res) + 0.5 - res / 2) * px; rows = (res / 2 - np.arange(res) - 0.5) * px
    Q = c + rows[:, None, None] * u + cols[None, :, None] * r        # (row, col, 3) on the plane through c
    return fwd, r, u, Q


def depth_map(occ, lo, vs, frame, view, res, px):
    """t along fwd (from the plane through the centre) of the first occupied voxel per pixel; nan if none."""
    fwd, r, u, Q = view_frame(frame, view, res, px)
    R = frame["diag"]
    ts = np.arange(-R, R, vs * 0.5)
    hit = np.full((res, res), np.nan)
    todo = np.ones((res, res), bool)
    n = np.array(occ.shape)
    for t in ts:
        P = Q + t * fwd
        ijk = np.floor((P - lo) / vs + 0.5).astype(int)
        ok = np.all((ijk >= 0) & (ijk < n), -1) & todo
        if not ok.any():
            continue
        o = np.zeros((res, res), bool)
        o[ok] = occ[ijk[ok][:, 0], ijk[ok][:, 1], ijk[ok][:, 2]]
        hit[o] = t; todo &= ~o
    return hit


def projected_lm(fun, jac, x0, lb, ub, iters, lam=1e-3):
    """Levenberg-Marquardt with a direct sparse solve, clipped to the bounds.
    Much faster here than scipy's trf (whose iterative inner solver dominated)."""
    from scipy.sparse.linalg import spsolve
    x = np.clip(x0, lb, ub); r = fun(x); c = r @ r
    for _ in range(iters):
        J = jac(x); A = (J.T @ J).tocsc(); g = J.T @ r
        D = sparse.diags(A.diagonal() + 1e-12)
        while True:
            step = spsolve((A + lam * D).tocsc(), -g)
            xn = np.clip(x + step, lb, ub); rn = fun(xn); cn = rn @ rn
            if cn < c:
                lam = max(lam / 3, 1e-9); break
            lam *= 10
            if lam > 1e8:
                return x
        rel = (c - cn) / max(c, 1e-12); x, r, c = xn, rn, cn
        if rel < 1e-6:
            break
    return x


def solve_view(obs, mask, px, Lv, h_hull, w_s, rim_w=50.0, iters=60):
    H, W = mask.shape
    rr, cc = np.where(mask)
    n = len(rr)
    idx = -np.ones(mask.shape, int); idx[rr, cc] = np.arange(n)
    def nb(dr, dc):
        r2, c2 = np.clip(rr + dr, 0, H - 1), np.clip(cc + dc, 0, W - 1)
        j = idx[r2, c2]
        return np.where(j >= 0, j, np.arange(n))
    E, Wn, N, S = nb(0, 1), nb(0, -1), nb(-1, 0), nb(1, 0)
    inner = ndimage.binary_erosion(mask, iterations=2)
    rim = mask & ~ndimage.binary_erosion(mask, iterations=1)
    edge = mask & (obs < 0.175)                       # depth-edge darkened pixels carry no shading
    use = np.where(inner[rr, cc] & ~edge[rr, cc])[0]
    pin = np.where(rim[rr, cc])[0]
    o = obs[rr, cc]
    hh = h_hull[rr, cc]
    def resid(h):
        p = (h[E] - h[Wn]) / (2 * px); q = (h[N] - h[S]) / (2 * px)
        nn = np.sqrt(p * p + q * q + 1)
        nx, ny, nz = -p / nn, -q / nn, 1 / nn
        val = 0.18 + 0.55 * np.clip(nx * Lv[0] + ny * Lv[1] + nz * Lv[2], 0, 1) + 0.27 * nz
        r1 = (val - o)[use]
        lap = (h[E] + h[Wn] + h[N] + h[S] - 4 * h) * w_s / px
        r3 = rim_w * (h[pin] - hh[pin]) / max(px, 1e-9) * px
        return np.concatenate([r1, lap, r3])
    nu = len(use); npn = len(pin)
    rows_l = np.repeat(np.arange(n), 5) + nu
    cols_l = np.stack([E, Wn, N, S, np.arange(n)], 1).ravel()
    vals_l = np.tile(np.array([1, 1, 1, 1, -4.0]), n) * w_s / px
    rows_p = np.arange(npn) + nu + n; cols_p = pin; vals_p = np.full(npn, rim_w)
    def jac(h):
        """exact derivatives (the numeric Jacobian made this tool take ~40 min a sample)"""
        u_ = use
        p = (h[E[u_]] - h[Wn[u_]]) / (2 * px); q = (h[N[u_]] - h[S[u_]]) / (2 * px)
        nn = np.sqrt(p * p + q * q + 1); n3 = nn ** 3
        nx, ny, nz = -p / nn, -q / nn, 1 / nn
        d = nx * Lv[0] + ny * Lv[1] + nz * Lv[2]
        act = ((d > 0) & (d < 1)).astype(float)
        dnx_p = -1 / nn + p * p / n3; dnx_q = p * q / n3
        dny_p = p * q / n3; dny_q = -1 / nn + q * q / n3
        dnz_p = -p / n3; dnz_q = -q / n3
        dv_p = 0.55 * act * (Lv[0] * dnx_p + Lv[1] * dny_p + Lv[2] * dnz_p) + 0.27 * dnz_p
        dv_q = 0.55 * act * (Lv[0] * dnx_q + Lv[1] * dny_q + Lv[2] * dnz_q) + 0.27 * dnz_q
        k = np.arange(nu); g = 1 / (2 * px)
        rows = np.concatenate([k, k, k, k, rows_l, rows_p])
        cols = np.concatenate([E[u_], Wn[u_], N[u_], S[u_], cols_l, cols_p])
        vals = np.concatenate([dv_p * g, -dv_p * g, dv_q * g, -dv_q * g, vals_l, vals_p])
        return sparse.coo_matrix((vals, (rows, cols)), shape=(nu + n + npn, n)).tocsr()
    ub = hh + 1e-6; lb = hh - 0.6 * np.nanmax(hh) - 10   # never in front of the hull
    x0 = np.minimum(hh, ub - 1e-7)
    x = projected_lm(resid, jac, x0, lb, ub, iters)
    out = np.full(mask.shape, np.nan); out[rr, cc] = x
    rms = float(np.sqrt(np.mean(resid(x)[:len(use)] ** 2)))
    return out, rms


def restore_outline(before, after, lo, vs, frame, masks, res, px):
    """Put back removed voxels that some view needs to keep its outline."""
    Gc = np.argwhere(before & ~after); Pc = Gc * vs + lo
    Gn = np.argwhere(after); Pn = Gn * vs + lo; c = np.array(frame["center"])
    need = np.zeros(len(Gc), bool)
    for w in VIEWS:
        _, r, u = basis(*VIEWS[w])
        cn = np.floor((Pn - c) @ r / px + res / 2).astype(int); rn = np.floor(res / 2 - (Pn - c) @ u / px).astype(int)
        okn = (cn >= 0) & (cn < res) & (rn >= 0) & (rn < res)
        cov = np.zeros((res, res), bool); cov[rn[okn], cn[okn]] = True
        cc = np.floor((Pc - c) @ r / px + res / 2).astype(int); rc = np.floor(res / 2 - (Pc - c) @ u / px).astype(int)
        okc = (cc >= 0) & (cc < res) & (rc >= 0) & (rc < res)
        lost = masks[f"{w}_mask"] & ~cov
        need[okc] |= lost[rc[okc], cc[okc]]
    out = after.copy(); out[tuple(Gc[need].T)] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sub", type=int, default=2)
    ap.add_argument("--w-smooth", type=float, default=0.05)
    ap.add_argument("--keep-outline", action="store_true", help="restore carved voxels any view needs for its outline")
    ap.add_argument("--margin", type=float, default=1.0, help="voxels kept in front of each solved surface")
    ap.add_argument("--views", default="front,right,top,iso")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--nfev", type=int, default=60)
    ap.add_argument("--sigma", type=float, default=0.6)
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    occ, lo, vs = carve(frame, masks, a.sub)
    n0 = int(occ.sum()); info = {"hull_voxels": n0, "views": {}}
    G = np.argwhere(np.ones(occ.shape, bool)).reshape(occ.shape + (3,)) if False else None
    for it in range(a.iters):
        cut = np.zeros_like(occ)
        for v in a.views.split(","):
            fwd, r, u, Q = view_frame(frame, v, res, px)
            Lv = np.array([LIGHT_DIR @ r, LIGHT_DIR @ u, LIGHT_DIR @ (-fwd)])
            t_h = depth_map(occ, lo, vs, frame, v, res, px)
            m = masks[f"{v}_mask"] & ~np.isnan(t_h)
            obs = load_gray(os.path.join(ref, f"view_{v}.png"))
            h, rms = solve_view(obs, m, px, Lv, np.where(m, -t_h, 0.0), a.w_smooth, iters=a.nfev)
            t_s = -h
            # carve voxels in front of the solved surface
            idx = np.argwhere(occ); P = idx * vs + lo; c = np.array(frame["center"])
            col = np.floor((P - c) @ r / px + res / 2).astype(int); row = np.floor(res / 2 - (P - c) @ u / px).astype(int)
            ok = (col >= 0) & (col < res) & (row >= 0) & (row < res)
            tv = (P - c) @ fwd
            ts = np.full(len(P), np.nan); ts[ok] = t_s[row[ok], col[ok]]
            front = ok & ~np.isnan(ts) & (tv < ts - a.margin * vs)
            cut[tuple(idx[front].T)] = True
            dd = (t_s - t_h)[m]
            info["views"][v] = {"rms": round(rms, 4), "mean_push": round(float(np.nanmean(dd)), 5),
                                "max_push": round(float(np.nanmax(dd)), 5), "carved": int(front.sum())}
        prev = occ
        occ = occ & ~cut
        occ = ndimage.binary_opening(occ, iterations=1) | (occ & ndimage.binary_erosion(occ))  # drop flecks
        if a.keep_outline:
            occ = restore_outline(prev, occ, lo, vs, frame, masks, res, px)
    info["final_voxels"] = int(occ.sum())
    v, f = mesh(occ, lo, vs, a.sigma)
    data = base64.b64encode(zlib.compress(v.tobytes() + f.tobytes(), 9)).decode()
    src = PROGRAM.format(nv=len(v), nf=len(f), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes (no ground truth used).",
        "Visual hull carved by per-view shape from shading (mvsfs_from_brief); no ground truth used.")
    open(a.out, "w").write(src)
    print(json.dumps(info))


if __name__ == "__main__":
    sys.exit(main())
