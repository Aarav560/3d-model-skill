"""Hull with its biggest upper lump replaced by a fitted open cone shell (desk-lamp and pendant shades).

    python cone_part_from_brief.py --id ID --out attempt.py [--sub 3] [--open-r 0.012] [--wall 0.002] [--solid]

The visual hull of a cone seen from four orthographic views keeps "ghost" volume around it and fills the
shade's inside. This finds the shade as the largest blob that survives a morphological opening (rods do
not), fits apex, axis, half-angle and length so that the cone's projections match the four silhouettes in
the shade's neighbourhood, cuts the blob out of the hull and adds the cone as an open shell (the inside is
unseen in most briefs: the shell is a prior, `--solid` closes the mouth instead). Reads only the brief.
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
from scipy import ndimage, optimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM, VIEWS, basis, carve, mesh  # noqa: E402


def ball(r):
    g = np.arange(-r, r + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    return X ** 2 + Y ** 2 + Z ** 2 <= r * r


def project(P, frame, view, res, px):
    c = np.array(frame["center"]); _, r, u = basis(*VIEWS[view])
    Q = P - c
    return np.floor(Q @ r / px + res / 2).astype(int), np.floor(res / 2 - Q @ u / px).astype(int)


def raster_convex(P, frame, view, res, px):
    """Pixels whose centre lies inside the projected convex hull of P (how the rig covers pixels)."""
    from scipy.spatial import Delaunay
    c = np.array(frame["center"]); _, r, u = basis(*VIEWS[view])
    Q = P - c
    x = Q @ r / px + res / 2; y = res / 2 - Q @ u / px          # continuous pixel coords (col, row)
    m = np.zeros((res, res), bool)
    c0, c1 = max(int(np.floor(x.min())), 0), min(int(np.ceil(x.max())), res - 1)
    r0, r1 = max(int(np.floor(y.min())), 0), min(int(np.ceil(y.max())), res - 1)
    if c1 < c0 or r1 < r0:
        return m
    try:
        tri = Delaunay(np.stack([x, y], 1)[::max(1, len(x) // 4000)])
    except Exception:
        return raster(P, frame, view, res, px)
    R_, C_ = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    inside = tri.find_simplex(np.stack([C_.ravel() + 0.5, R_.ravel() + 0.5], 1)) >= 0
    m[R_.ravel()[inside], C_.ravel()[inside]] = True
    return m


def raster(P, frame, view, res, px):
    col, row = project(P, frame, view, res, px)
    ok = (col >= 0) & (col < res) & (row >= 0) & (row < res)
    m = np.zeros((res, res), bool); m[row[ok], col[ok]] = True
    return ndimage.binary_closing(m, iterations=1) | m


def cone_points(A, d, alpha, L, n_s=60, n_t=96, solid=True):
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(d, a); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
    s = np.linspace(0, L, n_s)[:, None]; t = np.linspace(0, 2 * np.pi, n_t, endpoint=False)[None, :]
    rr = s * math.tan(alpha)
    pts = [A + s[..., None] * d + rr[..., None] * (np.cos(t)[..., None] * e1 + np.sin(t)[..., None] * e2)]
    if solid:   # mouth disc so the silhouette is filled
        for f in np.linspace(0, 1, 12)[:-1]:
            pts.append((A + L * d + f * L * math.tan(alpha) * (np.cos(t)[..., None] * e1 + np.sin(t)[..., None] * e2))[None])
    return np.concatenate([p.reshape(-1, 3) for p in pts]), e1, e2


def dir_from(th, ph):
    return np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])


def cone_mesh(A, d, alpha, L, wall, solid, seg=72, rings=24, s0=None):
    d = d / np.linalg.norm(d)
    _, e1, e2 = cone_points(A, d, alpha, L, 2, 3)
    t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ca, sa = math.cos(alpha), math.sin(alpha)
    V, F = [], []
    def ring(s, off):
        r = s * math.tan(alpha) - off / ca    # inner surface: offset along the normal
        return [A + s * d + max(r, 0) * (math.cos(x) * e1 + math.sin(x) * e2) for x in t]
    ss = np.linspace(s0 if s0 else L * 0.02, L, rings)
    outer = [ring(s, 0) for s in ss]
    inner = [ring(s, wall) for s in ss] if not solid else None
    def add_grid(G, flip=False):
        base = len(V)
        for rr in G:
            V.extend(rr)
        for i in range(len(G) - 1):
            for j in range(seg):
                a_, b_ = base + i * seg + j, base + i * seg + (j + 1) % seg
                c_, d_ = a_ + seg, b_ + seg
                F.extend([(a_, c_, b_), (b_, c_, d_)] if not flip else [(a_, b_, c_), (b_, d_, c_)])
        return base
    bo = add_grid(outer)
    tip = len(V); V.append(A + (s0 or 0) * d)
    for j in range(seg):
        F.append((tip, bo + (j + 1) % seg, bo + j))
    lastO = bo + (rings - 1) * seg
    if solid:
        cen = len(V); V.append(A + L * d)
        for j in range(seg):
            F.append((cen, lastO + j, lastO + (j + 1) % seg))
    else:
        bi = add_grid(inner, flip=True)
        tipi = len(V); V.append(A + d * ((s0 or 0) + wall / sa))
        for j in range(seg):
            F.append((tipi, bi + j, bi + (j + 1) % seg))
        lastI = bi + (rings - 1) * seg
        for j in range(seg):   # rim
            a_, b_ = lastO + j, lastO + (j + 1) % seg
            c_, d_ = lastI + j, lastI + (j + 1) % seg
            F.extend([(a_, b_, c_), (b_, d_, c_)])
    return np.array(V, np.float32), np.array(F, np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sub", type=int, default=None,
                    help="voxels per pixel; default 3 at 256 px and 1 at 512 px (3 at 512 px needed over 12 GB)")
    ap.add_argument("--open-r", type=float, default=0.012, help="opening radius in metres (rods thinner than 2x this vanish)")
    ap.add_argument("--wall", type=float, default=0.002)
    ap.add_argument("--solid", action="store_true")
    ap.add_argument("--rods", action="store_true", help="also refit straight thin parts as round rods")
    ap.add_argument("--voxel-shade", action="store_true", help="shade = hull clipped to the fitted cone, hollowed; keeps the hull outline")
    ap.add_argument("--shade-delta", type=float, default=1.5, help="outer cone slack in voxels for --voxel-shade")
    ap.add_argument("--sigma", type=float, default=0.6, help="smoothing of the remaining hull mesh (voxels)")
    ap.add_argument("--fit", default=None, help="reuse a fit: 'ax,ay,az,dx,dy,dz,half_angle_deg,length' from a previous run")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    if a.sub is None:
        a.sub = min(3, max(1, 768 // res))
    occ, lo, vs = carve(frame, masks, a.sub)
    # find the lump on a coarse grid (the opening is the slow part), then bring it back to full size
    k_ = max(1, a.sub)
    sh = tuple(int(np.ceil(t / k_)) for t in occ.shape)
    pad = [(0, sh[i] * k_ - occ.shape[i]) for i in range(3)]
    coarse = np.pad(occ, pad).reshape(sh[0], k_, sh[1], k_, sh[2], k_).mean((1, 3, 5)) >= 0.5
    rv_c = max(1, int(round(a.open_r / (vs * k_))))
    op_c = ndimage.binary_opening(coarse, structure=ball(rv_c))
    opened = np.repeat(np.repeat(np.repeat(op_c, k_, 0), k_, 1), k_, 2)[:occ.shape[0], :occ.shape[1], :occ.shape[2]] & occ
    rv = rv_c * k_
    lab, n = ndimage.label(opened)
    if n == 0:
        print(json.dumps({"error": "nothing survives the opening"})); return 1
    idx = np.arange(1, n + 1)
    vol = ndimage.sum(opened, lab, idx)
    zc = np.array(ndimage.center_of_mass(opened, lab, idx))[:, 2]
    Zi = np.broadcast_to(np.arange(occ.shape[2])[None, None, :], occ.shape)
    zmin = np.array(ndimage.minimum(Zi, lab, idx))
    cand = [i for i in range(n) if vol[i] >= 0.05 * vol.max() and zmin[i] > 2]
    if not cand:
        print(json.dumps({"error": "no raised blob"})); return 1
    k = max(cand, key=lambda i: (zc[i], vol[i])) + 1
    comp = lab == k
    comp_c = np.zeros(sh, bool)
    comp_c[tuple(np.unique(np.argwhere(comp) // k_, axis=0).T)] = True
    blob_c = ndimage.binary_dilation(comp_c, structure=ball(rv_c + 1))
    blob = np.repeat(np.repeat(np.repeat(blob_c, k_, 0), k_, 1), k_, 2)[:occ.shape[0], :occ.shape[1], :occ.shape[2]] & occ
    P = np.argwhere(blob) * vs + lo
    # PCA init
    m = P.mean(0); _, _, vt = np.linalg.svd(P - m, full_matrices=False); d0 = vt[0]
    s = (P - m) @ d0
    rad = np.linalg.norm((P - m) - s[:, None] * d0, axis=1)
    lo_s, hi_s = np.percentile(s, 2), np.percentile(s, 98)
    r_lo = np.percentile(rad[s < lo_s + 0.2 * (hi_s - lo_s)], 90); r_hi = np.percentile(rad[s > hi_s - 0.2 * (hi_s - lo_s)], 90)
    if r_lo > r_hi:
        d0 = -d0; s = -s; lo_s, hi_s = -hi_s, -lo_s; r_lo, r_hi = r_hi, r_lo
    L0 = hi_s - lo_s; A0 = m + lo_s * d0; al0 = math.atan2(max(r_hi, vs), L0)
    th0 = math.acos(np.clip(d0[2], -1, 1)); ph0 = math.atan2(d0[1], d0[0])
    # silhouette regions near the blob in each view
    regs = {v: ndimage.binary_dilation(raster(P, frame, v, res, px), iterations=4) for v in VIEWS}
    def loss(x):
        A = x[:3]; d = dir_from(x[3], x[4]); al = abs(x[5]); L = abs(x[6])
        if not (0.05 < al < 1.4):
            return 2.0
        pts, _, _ = cone_points(A, d, al, L, 12, 48, solid=False)
        tot = 0
        for v in VIEWS:
            cm = raster_convex(pts, frame, v, res, px) & regs[v]; rm = masks[f"{v}_mask"] & regs[v]
            tot += 1 - (cm & rm).sum() / max((cm | rm).sum(), 1)
        return tot / 4
    x0 = np.r_[A0, th0, ph0, al0, L0]
    if a.fit:
        q = [float(t) for t in a.fit.split(",")]; dd = np.array(q[3:6]) / np.linalg.norm(q[3:6])
        x0 = np.r_[q[:3], math.acos(np.clip(dd[2], -1, 1)), math.atan2(dd[1], dd[0]), math.radians(q[6]), q[7]]
    best = optimize.minimize(loss, x0, method="Nelder-Mead",
                             options={"maxiter": 0 if a.fit else 1500, "xatol": 1e-5, "fatol": 1e-5})
    starts = {"pca": round(float(best.fun), 4)}
    if not a.fit:
        # the blob's main axis and which end is wide are guesses (an arm joint on the blob tips both): also start
        # from the flipped axis and from the other two principal axes, both ways, and keep the best fit
        for name, dd in (("flip", -d0), ("pc2", vt[1]), ("pc2-", -vt[1]), ("pc3", vt[2]), ("pc3-", -vt[2])):
            ss = (P - m) @ dd; l_s, h_s = np.percentile(ss, 2), np.percentile(ss, 98)
            rr_ = np.linalg.norm((P - m) - ss[:, None] * dd, axis=1)
            r_h = np.percentile(rr_[ss > h_s - 0.2 * (h_s - l_s)], 90)
            Ls = max(h_s - l_s, 4 * vs); As = m + l_s * dd
            xs = np.r_[As, math.acos(np.clip(dd[2], -1, 1)), math.atan2(dd[1], dd[0]), math.atan2(max(r_h, vs), Ls), Ls]
            rs = optimize.minimize(loss, xs, method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-5, "fatol": 1e-5})
            starts[name] = round(float(rs.fun), 4)
            if rs.fun < best.fun - 1e-6:
                best = rs
    x = best.x
    for _ in range(0 if a.fit else 2):   # restart to escape the simplex collapsing
        r2 = optimize.minimize(loss, x, method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-5, "fatol": 1e-5})
        if r2.fun < best.fun - 1e-6:
            best, x = r2, r2.x
        else:
            break
    A = x[:3]; d = dir_from(x[3], x[4]); al = abs(x[5]); L = abs(x[6])
    # cut the blob (and anything inside the fitted cone) out of the hull, keep the rods
    G = np.argwhere(occ); W = G * vs + lo
    rel = W - A; sa = rel @ d; ra = np.linalg.norm(rel - sa[:, None] * d, axis=1)
    inside_cone = (sa > -vs) & (sa < L + 2 * vs) & (ra < sa * math.tan(al) + 2 * vs)
    cut = np.zeros_like(occ); cut[tuple(G[inside_cone].T)] = True
    # the whole lump goes, except voxels some view needs outside the cone's outline (rods, joints);
    # hull slivers around the cone project inside the cone in every view and stay cut
    pts_c, _, _ = cone_points(A, d, al, L)
    crast = {v: ndimage.binary_dilation(raster_convex(pts_c, frame, v, res, px), iterations=1) for v in VIEWS}
    bi = np.argwhere(blob & ~cut); Pb = bi * vs + lo
    need = np.zeros(len(bi), bool)
    for v in VIEWS:
        col, row = project(Pb, frame, v, res, px)
        ok = (col >= 0) & (col < res) & (row >= 0) & (row < res)
        out = np.ones(len(bi), bool); out[ok] = ~crast[v][row[ok], col[ok]]
        need |= out
    cut |= blob
    cut[tuple(bi[need].T)] = False
    occ2 = occ & ~cut
    if a.voxel_shade:
        # keep the shade inside the hull: hull-clipped outer cone (keeps the hull's exact outline),
        # minus the hollow inside the inner wall; no separate shell mesh
        B = np.argwhere(blob); Wb = B * vs + lo
        relb = Wb - A; sb = relb @ d; rb = np.linalg.norm(relb - sb[:, None] * d, axis=1)
        dl = a.shade_delta * vs
        keep = (sb > -dl) & (rb < np.maximum(sb, 0) * math.tan(al) + dl)
        occ2 = occ2.copy(); occ2[tuple(B[keep].T)] = True
        Ga = np.argwhere(occ2); Wa = Ga * vs + lo
        rela = Wa - A; sa2 = rela @ d; ra2 = np.linalg.norm(rela - sa2[:, None] * d, axis=1)
        s_in = a.wall / math.sin(al) if al > 1e-3 else L
        cav = (sa2 > s_in) & (ra2 < sa2 * math.tan(al) - a.wall / math.cos(al))
        occ2[tuple(Ga[cav].T)] = False
    rinfo = []; rod_meshes = []
    if a.rods:
        from rod_parts import replace_rods
        occ2, rod_meshes, rinfo = replace_rods(occ2, occ2 & ~opened, lo, vs, frame, masks)
    v1, f1 = mesh(occ2, lo, vs, a.sigma)
    for rv_, rf_ in rod_meshes:
        f1 = np.vstack([f1, rf_ + len(v1)]); v1 = np.vstack([v1, rv_])
    # truncate the tip where the cone leaves the hull (shades end in a collar, not a point)
    # trim the tip: smallest start s0 whose truncated cone adds (almost) no pixels outside any silhouette
    s0 = None; best_e = None
    pts_f, _, _ = cone_points(A, d, al, L, 40, 48, solid=False)
    ss_ = (pts_f - A) @ d
    full = {v: raster_convex(pts_f, frame, v, res, px) for v in VIEWS}
    for sv in np.linspace(0, 0.5 * L, 41):
        e = 0
        for v in VIEWS:
            mt = raster_convex(pts_f[ss_ >= sv - 1e-9], frame, v, res, px)
            # pixels added outside the silhouette, plus silhouette pixels the cut tip used to cover
            # and nothing else in the hull covers (approximated by the cone's own coverage)
            e += int((mt & ~masks[f"{v}_mask"]).sum()) + int((full[v] & ~mt & masks[f"{v}_mask"]).sum())
        if best_e is None or e < best_e:
            best_e, s0 = e, (sv if sv > 0 else None)
    if a.voxel_shade:
        v2, f2 = np.zeros((0, 3)), np.zeros((0, 3), int)
    else:
        v2, f2 = cone_mesh(A, d, al, L, a.wall, a.solid, s0=s0)
    V = np.vstack([v1, v2]).astype(np.float32); F = np.vstack([f1, f2 + len(v1)]).astype(np.int32)
    data = base64.b64encode(zlib.compress(V.tobytes() + F.tobytes(), 9)).decode()
    src = PROGRAM.format(nv=len(V), nf=len(F), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes (no ground truth used).",
        "Hull plus a fitted open cone shade (cone_part_from_brief); no ground truth used.")
    open(a.out, "w").write(src)
    print(json.dumps({"blob_vox": int(comp.sum()), "sil_loss": round(float(best.fun), 4),
                      "starts": starts, "apex": [round(float(t), 4) for t in A], "axis": [round(float(t), 3) for t in d],
                      "half_angle_deg": round(math.degrees(al), 2), "length": round(float(L), 4),
                      "tip_cut": round(float(s0 or 0), 4), "rods": rinfo, "shell": not a.solid, "wall": a.wall}))


if __name__ == "__main__":
    sys.exit(main())
