"""Sinks, bathtubs, trays, troughs: the visual hull with a basin carved into its top, basin depth searched by rendering.

The basin outline is read from the top view (the non-flat region enclosed by the flat rim, its flat floor
included). Its surface is a height field below the rim height:
    h(x, y) = RIM - DEPTH * min(1, d / WALLW) ** GAMMA        d = distance inside the basin outline
DEPTH, WALLW and GAMMA are searched (coordinate descent) on the top and iso shading: the top view fixes the
wall slope, the iso view sees the far wall and floor and fixes the depth. Parts on the rim (taps) and the
outside come from the hull unchanged. Brief-only.

    python basin_from_brief.py --id ID --out attempt.py [--rim-z Z] [--rounds 3] [--no-search]
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import sys
import tempfile
import zlib

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import capture, sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM, carve  # noqa: E402

FLAT = 0.18 + 0.55 * (0.66 / np.linalg.norm([-0.45, -0.6, 0.66])) + 0.27


def load_gray(p):
    from PIL import Image

    return np.asarray(Image.open(p).convert("L"), np.float64) / 255.0


def basin_region(top, mask, min_px=40):
    nonflat = mask & (np.abs(top - FLAT) > 4 / 255)
    border = mask & ~ndimage.binary_erosion(mask, iterations=2)
    lab, n = ndimage.label(nonflat)
    best, bs = None, 0
    for i in range(1, n + 1):
        comp = lab == i
        if (comp & border).any():
            continue
        filled = ndimage.binary_fill_holes(comp)
        if filled.sum() > bs:
            best, bs = filled, filled.sum()
    return best if bs >= min_px else None


def radial_coord(B):
    """s = 0 at the basin centroid, 1 on its outline, along rays (star-shaped basins: sinks, tubs, bowls)."""
    rr, cc = np.nonzero(B); r0, c0 = rr.mean(), cc.mean()
    edge = B & ~ndimage.binary_erosion(B)
    er, ec = np.nonzero(edge)
    th = np.arctan2(er - r0, ec - c0); rad = np.hypot(er - r0, ec - c0) + 0.5
    nb = 360; bins = ((th + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    Rb = np.zeros(nb)
    for b in range(nb):
        sel = bins == b
        Rb[b] = rad[sel].max() if sel.any() else np.nan
    ok = ~np.isnan(Rb); idx = np.arange(nb)
    Rb = np.interp(idx, idx[ok], Rb[ok], period=nb)
    Rb = ndimage.uniform_filter1d(Rb, 5, mode="wrap")
    Y, X = np.mgrid[0:B.shape[0], 0:B.shape[1]]
    t = np.arctan2(Y - r0, X - c0); f = (t + np.pi) / (2 * np.pi) * nb
    Rp = np.interp(f, np.arange(nb + 1), np.r_[Rb, Rb[0]])
    return np.clip(np.hypot(Y - r0, X - c0) / Rp, 0, 1.5)


def superellipse_coord(B):
    """Like radial_coord, but s comes from a fitted superellipse |u/a|^n + |v/b|^n = 1 (rounded-rectangle
    basins), so a ragged outline read from shading does not streak the wall."""
    rr, cc = np.nonzero(B); P = np.c_[cc, rr].astype(float); c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    Y, X = np.mgrid[0:B.shape[0], 0:B.shape[1]]
    Q = np.stack([X - c[0], Y - c[1]], -1) @ V
    best = None
    for n in np.arange(2.0, 10.01, 0.5):
        for fa in np.linspace(0.9, 1.1, 9):
            for fb in np.linspace(0.9, 1.1, 9):
                # start from the extent along each axis
                ea = np.abs((P - c) @ V[:, 0]).max() + 0.5; eb = np.abs((P - c) @ V[:, 1]).max() + 0.5
                a_, b_ = ea * fa, eb * fb
                s = ((np.abs(Q[..., 0]) / a_) ** n + (np.abs(Q[..., 1]) / b_) ** n) ** (1 / n)
                iou = ((s <= 1) & B).sum() / ((s <= 1) | B).sum()
                if best is None or iou > best[0]:
                    best = (iou, s, np.clip(Q[..., 0] / a_, -1.5, 1.5), (c, V, a_, b_, n))
    superellipse_coord.u = best[2]          # signed position along the long axis, -1..1 (for --tilt)
    superellipse_coord.params = best[3]     # centre (col,row), axes, half-axes in px, exponent (for --exact-inset)
    return np.clip(best[1], 0, 1.5), round(float(best[0]), 4)


def rim_height(frame, masks):
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    best = None
    for v in ("front", "right"):
        w = masks[f"{v}_mask"].sum(1); rows = np.where(w >= 0.6 * w.max())[0]
        z = frame["center"][2] + (res / 2 - rows.min()) * px
        best = z if best is None else min(best, z)
    return best


def prism_outline(frame, masks, tol_px=2.0):
    """If the side views are full rectangles (a straight-sided block), return the top outline as a world
    polygon (straight edges, sub-pixel) so the walls come out flat instead of voxel-striped; else None."""
    from skimage.measure import approximate_polygon, find_contours

    res = masks["top_mask"].shape[0]; px = frame["view_width"] / res; c = frame["center"]
    ztop = frame["bbox_max"][2]
    for v in ("front", "right"):
        m = masks[f"{v}_mask"]; rows = np.flatnonzero(m.any(1))
        if len(rows) < 4:
            return None
        L = np.array([np.flatnonzero(m[r])[0] for r in rows]); R = np.array([np.flatnonzero(m[r])[-1] for r in rows])
        # the block is the run of full-width rows up from the bottom; narrower rows above it are parts
        # standing on the top (a tap, a knob) and are left to the hull
        w = R - L + 1; body = w >= 0.9 * w.max()
        k = len(rows) - 1
        while k > 0 and body[k - 1]:
            k -= 1
        if body[:k].any() or len(rows) - k < 4:
            return None
        rows, L, R = rows[k:], L[k:], R[k:]
        inner = slice(1, -1)
        if np.ptp(L[inner]) > tol_px or np.ptp(R[inner]) > tol_px or (m[rows[1]: rows[-1]].sum(1) < (R - L + 1)[1:-1] - tol_px).any():
            return None
        if k > 0:
            ztop = min(ztop, c[2] + (res / 2 - rows[0]) * px)
    t = masks["top_mask"].astype(float)
    cs = find_contours(np.pad(t, 1), 0.5)
    if not cs:
        return None
    ct = max(cs, key=len) - 1
    poly = approximate_polygon(ct, tolerance=1.2)[:-1]
    # refit each edge by least squares to its contour points, then intersect neighbours: sharp, exact corners
    idx = [int(np.argmin(((ct - q) ** 2).sum(1))) for q in poly]
    lines = []
    for i in range(len(idx)):
        a_, b_ = idx[i], idx[(i + 1) % len(idx)]
        seg = ct[a_:b_ + 1] if b_ > a_ else np.vstack([ct[a_:], ct[:b_ + 1]])
        if len(seg) < 4:
            lines.append(None); continue
        m_ = seg.mean(0); _, _, vt = np.linalg.svd(seg - m_); lines.append((m_, vt[0], len(seg)))
    def corners(ls):
        pts = []
        for i in range(len(ls)):
            (p1, d1, _), (p2, d2, _) = ls[i - 1], ls[i]
            A = np.array([d1, -d2]).T
            if abs(np.linalg.det(A)) < 1e-6:
                return None
            tt = np.linalg.solve(A, p2 - p1); pts.append(p1 + tt[0] * d1)
        return np.array(pts)
    if sum(l is not None for l in lines) < 3:
        pass
    else:
        lines = [l for l in lines if l is not None]   # edges of under 4 contour points are corner steps
        # a short edge between two long ones is usually pixel stepping at a corner of a rotated block,
        # not a real chamfer: drop it when the corner it leaves stays within 2 px of the outline
        # (practice tub 7: a 6-sided fit cut each corner and lost a pixel of front-view width each side)
        while len(lines) > 3:
            k = int(np.argmin([l[2] for l in lines]))
            if lines[k][2] > max(6, 0.03 * len(ct)):
                break
            trial = lines[:k] + lines[k + 1:]
            pts_ = corners(trial)
            if pts_ is None:
                break
            q = pts_[k % len(trial)]
            if np.sqrt(((ct - q) ** 2).sum(1)).min() > 2.0:
                break
            lines = trial
        pts_ = corners(lines)
        if pts_ is not None:
            poly = pts_
    xy = np.stack([(poly[:, 1] + 0.5 - res / 2) * px + c[0], (res / 2 - poly[:, 0] - 0.5) * px + c[1]], 1)
    return xy, ztop


def grow_polygon(xy, d):
    """Offset a simple polygon outward by d (world units), keeping straight edges and sharp corners."""
    if not d:
        return xy
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    sgn = 1.0 if area > 0 else -1.0          # counter-clockwise: outward normal is (dy, -dx)
    out = []
    for i in range(len(xy)):
        e1 = xy[i] - xy[i - 1]; e2 = xy[(i + 1) % len(xy)] - xy[i]
        n1 = sgn * np.array([e1[1], -e1[0]]) / max(np.linalg.norm(e1), 1e-12)
        n2 = sgn * np.array([e2[1], -e2[0]]) / max(np.linalg.norm(e2), 1e-12)
        out.append(xy[i] + d * (n1 + n2) / max(1 + n1 @ n2, 0.2))
    return np.array(out)


def polygon_sdf(xy, X, Y):
    """Signed distance (positive inside) from points to a closed polygon."""
    P = np.stack([X.ravel(), Y.ravel()], 1)
    A = xy; Bv = np.roll(xy, -1, 0)
    d2 = np.full(len(P), np.inf); inside = np.zeros(len(P), bool)
    for a, b in zip(A, Bv):
        e = b - a; w = P - a
        t = np.clip((w @ e) / max(e @ e, 1e-12), 0, 1)
        q = w - t[:, None] * e
        d2 = np.minimum(d2, (q * q).sum(1))
        cond = ((a[1] > P[:, 1]) != (b[1] > P[:, 1]))
        xint = a[0] + (P[:, 1] - a[1]) * e[0] / np.where(e[1] == 0, 1e-12, e[1])
        inside ^= cond & (P[:, 0] < xint)
    return (np.sqrt(d2) * np.where(inside, 1, -1)).reshape(X.shape)


def build(frame, masks, occ, lo, vs, B, dist_px, px, rim, depth, wallw, gamma, hmap=None, scoord=None, prism=None,
          tilt=0.0, ucoord=None, ease=False, sdf_poly=None):
    """Occupancy as a continuous field: hull, minus the region above the basin surface inside the basin."""
    from skimage.measure import marching_cubes

    res = B.shape[0]; c = frame["center"]
    n = occ.shape
    xs = lo[0] + vs * np.arange(n[0]); ys = lo[1] + vs * np.arange(n[1]); zs = lo[2] + vs * np.arange(n[2])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    col = np.clip(np.floor((X - c[0]) / px + res / 2).astype(int), 0, res - 1)
    row = np.clip(np.floor(res / 2 - (Y - c[1]) / px).astype(int), 0, res - 1)
    # bilinear distance for a smooth surface
    fc = (X - c[0]) / px + res / 2 - 0.5; fr = res / 2 - (Y - c[1]) / px - 0.5
    d = ndimage.map_coordinates(ndimage.gaussian_filter(dist_px, 1.0), [fr, fc], order=1, mode="nearest") * px
    inb = ndimage.map_coordinates(B.astype(float), [fr, fc], order=1, mode="nearest") > 0.5
    if sdf_poly is not None:   # exact inset from the fitted outline curve: no raster staircase, so no wall streaks
        key = (id(sdf_poly), X.shape)
        if getattr(build, "_sdf_key", None) != key:
            build._sdf_key, build._sdf = key, polygon_sdf(sdf_poly, X, Y)
        d = np.maximum(build._sdf, 0.0); inb = build._sdf > 0
    h = rim - depth * np.minimum(1.0, d / max(wallw, 1e-6)) ** gamma
    if ease:    # steep at the rim, easing into a flat floor of the same outline inset by wallw (bathtubs)
        wl = wallw
        if ucoord is not None and tilt:     # wider wall at one end (a tub's sloped backrest)
            wl = wallw * np.exp(tilt * ndimage.map_coordinates(ucoord, [fr, fc], order=1, mode="nearest"))
        h = rim - depth * (1 - (1 - np.minimum(1.0, d / np.maximum(wl, 1e-6))) ** gamma)
    if scoord is not None:   # radial profile: wallw is the exponent u, gamma the exponent v
        sv = ndimage.map_coordinates(scoord, [fr, fc], order=1, mode="nearest")
        we = wallw
        if ucoord is not None and tilt:     # one end's wall gentler than the other (a tub's sloped backrest)
            we = wallw * np.exp(tilt * ndimage.map_coordinates(ucoord, [fr, fc], order=1, mode="nearest"))
        h = rim - depth * np.clip(1 - np.clip(sv, 0, 1) ** we, 0, 1) ** gamma
    if hmap is not None:   # refined per-pixel heights (rim outside the basin)
        h = ndimage.map_coordinates(np.where(np.isnan(hmap), rim, hmap), [fr, fc], order=1, mode="nearest")
    if prism is not None:   # straight-sided block: exact flat walls, top and bottom
        poly, z1 = prism
        sd = polygon_sdf(poly, X, Y)
        fxy = np.clip(sd / (2 * vs) + 0.5, 0, 1)   # linear over two voxels so marching cubes lands exactly
        z0 = frame["bbox_min"][2]
        fz = np.minimum(np.clip((zs - z0) / (2 * vs) + 0.5, 0, 1), np.clip((z1 - zs) / (2 * vs) + 0.5, 0, 1))
        field = np.minimum(fxy[:, :, None], fz[None, None, :]).astype(np.float32)
        if z1 < frame["bbox_max"][2] - vs:        # parts standing on the block's top keep the hull
            hull = ndimage.gaussian_filter(occ.astype(np.float32), 0.6)
            field = np.where((zs > z1 - vs)[None, None, :], np.maximum(field, hull), field)
    else:
        field = ndimage.gaussian_filter(occ.astype(np.float32), 0.6)   # planar sides without voxel steps
    gy, gx = np.gradient(h, vs)   # scale by the slope so steep walls stay a clean distance field
    gs = np.sqrt(1 + gx ** 2 + gy ** 2)
    below = np.clip((h[:, :, None] - zs[None, None, :]) / (2 * vs * gs[:, :, None]) + 0.5, 0, 1)
    field = np.where(inb[:, :, None], np.minimum(field, below), field)
    g = np.pad(field, 1)
    verts, faces, _, _ = marching_cubes(g, 0.5)
    verts = (verts - 1) * vs + lo
    return verts.astype(np.float32), faces.astype(np.int32)


def write(path, v, f, note):
    data = base64.b64encode(zlib.compress(v.tobytes() + f.tobytes(), 9)).decode()
    src = PROGRAM.format(nv=len(v), nf=len(f), data=data)
    src = src.replace('"""Visual-hull baseline carved from the brief\'s four silhouettes (no ground truth used)."""',
                      '"""Plan: visual hull with a basin carved into the top (basin_from_brief). %s"""' % note)
    open(path, "w").write(src)


def shade_cost(sid, code, views=("top", "iso"), region=None, floor_up=None):
    d = sample_dirs(sid)["ref"]
    cap = tempfile.mkdtemp(prefix="bas_")
    st = capture(code, cap, frame=os.path.join(d, "frame.json"), occupancy=False)
    if not st.get("ok"):
        shutil.rmtree(cap, ignore_errors=True); return 1e9
    RM = np.load(os.path.join(d, "masks.npz")); AM = np.load(os.path.join(cap, "views.npz"))
    tot = 0.0
    for v in views:
        a = load_gray(os.path.join(d, f"view_{v}.png")); b = load_gray(os.path.join(cap, f"view_{v}.png"))
        m = RM[v + "_mask"] & AM[v + "_mask"]
        x = RM[v + "_mask"] ^ AM[v + "_mask"]
        if region is not None and v in region:
            m = m & region[v]; x = x & region[v]
        tot += float(np.abs(a - b)[m].sum()) + float(x.sum())
        if floor_up is not None and v == "iso" and region is not None:
            # the reference hides its floor: every floor pixel the attempt shows is a contradiction
            tot += 2.0 * max(0, floor_pixels_iso(b, region["iso"], floor_up) - 30)
    shutil.rmtree(cap, ignore_errors=True)
    return tot


def iso_basin_region(sid, hull_code, dilate=3, thr=6 / 255):
    """Iso pixels where the reference differs from the plain hull (no basin): the visible inside."""
    d = sample_dirs(sid)["ref"]
    cap = tempfile.mkdtemp(prefix="bas_")
    st = capture(hull_code, cap, frame=os.path.join(d, "frame.json"), occupancy=False)
    if not st.get("ok"):
        shutil.rmtree(cap, ignore_errors=True); return None
    RM = np.load(os.path.join(d, "masks.npz"))
    a = load_gray(os.path.join(d, "view_iso.png")); b = load_gray(os.path.join(cap, "view_iso.png"))
    shutil.rmtree(cap, ignore_errors=True)
    r = RM["iso_mask"] & (np.abs(a - b) > thr)
    r = ndimage.binary_opening(r, iterations=1)
    lab, n = ndimage.label(r)
    if n == 0:
        return None
    sz = ndimage.sum(r, lab, range(1, n + 1)); keep = np.isin(lab, 1 + np.flatnonzero(sz >= 0.2 * sz.max()))
    return ndimage.binary_dilation(keep, iterations=dilate) & RM["iso_mask"]


def up_shade_iso(sid, hull_code, region):
    """Gray level of an up-facing flat face in the iso view (read off the plain hull's top)."""
    d = sample_dirs(sid)["ref"]
    cap = tempfile.mkdtemp(prefix="bas_")
    capture(hull_code, cap, frame=os.path.join(d, "frame.json"), occupancy=False)
    b = load_gray(os.path.join(cap, "view_iso.png")); shutil.rmtree(cap, ignore_errors=True)
    core = ndimage.binary_erosion(region, iterations=4)
    v = np.round(b[core] * 255).astype(int)
    return np.bincount(v).argmax() / 255 if v.size else None


def floor_pixels_iso(gray, region, up):
    """Pixels inside the visible basin (away from its rim) shaded like an up-facing floor."""
    core = ndimage.binary_erosion(region, iterations=5)
    return int((core & (np.abs(gray - up) <= 3 / 255)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rim-z", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no-prism", action="store_true", help="never treat the outside as a straight-sided block")
    ap.add_argument("--prism-grow", type=float, default=0.0, help="grow the block outline outward by this many pixels")
    ap.add_argument("--iso-region", action="store_true", help="score iso only where the inside shows (drops outer-wall noise)")
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--free-depth", action="store_true", help="search the depth by shading even when the iso view shows no floor (curved bowls: the wall slopes carry the depth)")
    ap.add_argument("--depth", type=float, default=None); ap.add_argument("--wallw", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--sub", type=int, default=2)
    ap.add_argument("--profile", default="radial", choices=["radial", "inset", "ease", "superellipse"], help="radial: h = RIM - DEPTH*(1-s^U)^V; inset: by distance from the outline")
    ap.add_argument("--round-parts", action="store_true", help="parts standing on a flat-sided block (taps, knobs) are round in the top view: keep the ellipse inscribed in each one's square hull footprint")
    ap.add_argument("--exact-inset", action="store_true", help="ease and inset: measure the inset as the exact distance to the fitted outline curve, not from the pixel mask (removes wall streaks)")
    ap.add_argument("--tilt", action="store_true", help="superellipse only: also search a wall exponent that changes "
                    "along the long axis (tubs with one sloped end)")
    ap.add_argument("--refine", action="store_true", help="per-pixel top-view shape from shading after the fit")
    ap.add_argument("--edge", type=float, default=0.17); ap.add_argument("--w-smooth", type=float, default=0.05)
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["top_mask"].shape[0]; px = frame["view_width"] / res
    top = load_gray(os.path.join(ref, "view_top.png"))
    B = basin_region(top, masks["top_mask"])
    if B is None:
        print(json.dumps({"error": "no basin found in the top view"})); return 1
    dist_px = ndimage.distance_transform_edt(B)
    rim = a.rim_z if a.rim_z is not None else rim_height(frame, masks)
    occ, lo, vs = carve(frame, masks, a.sub)
    z0 = frame["bbox_min"][2]
    S = radial_coord(B) if a.profile == "radial" else None
    se_iou = None; U = None; se_poly = None
    if a.profile == "ease" or (a.profile == "inset" and a.exact_inset):
        # steep walls show every ragged pixel of an outline read from shading as a vertical streak: take the
        # outline from a fitted superellipse (rounded rectangle or oval) and measure the inset from that
        S2, se_iou = superellipse_coord(B)
        B = S2 <= 1.0; dist_px = ndimage.distance_transform_edt(B)
        if a.exact_inset:
            (cc_, V_, a_, b_, n_) = superellipse_coord.params
            t = np.linspace(0, 2 * np.pi, 361)[:-1]
            uu = a_ * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / n_); vv = b_ * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / n_)
            pc = cc_[None, :] + uu[:, None] * V_[:, 0][None, :] + vv[:, None] * V_[:, 1][None, :]   # (col, row)
            cw = frame["center"]
            se_poly = np.c_[cw[0] + (pc[:, 0] + 0.5 - res / 2) * px, cw[1] + (res / 2 - pc[:, 1] - 0.5) * px]
    if a.profile == "superellipse":
        S, se_iou = superellipse_coord(B)
        if a.tilt:
            U = superellipse_coord.u
        B = S <= 1.0; dist_px = ndimage.distance_transform_edt(B)
    prism = None if a.no_prism else prism_outline(frame, masks)
    if prism is not None and a.prism_grow:
        prism = (grow_polygon(prism[0], a.prism_grow * frame["view_width"] / masks["top_mask"].shape[0]), prism[1])
    if prism is not None and a.rim_z is None:
        rim = prism[1]
    round_info = {}
    if a.round_parts and prism is not None:
        # parts standing on the block (taps, knobs) come from the hull as square columns, since front and right
        # silhouettes cannot round them; when the top view shows them as discs, keep only the inscribed ellipse
        zs_ = lo[2] + vs * np.arange(occ.shape[2]); up_ = zs_ > prism[1] + vs
        foot = occ[:, :, up_].any(2); lab_, nl_ = ndimage.label(foot); rounded = 0
        for k in range(1, nl_ + 1):
            ii, jj = np.nonzero(lab_ == k)
            if len(ii) < 4:
                continue
            ci, cj = (ii.min() + ii.max()) / 2, (jj.min() + jj.max()) / 2
            ri, rj = (ii.max() - ii.min() + 1) / 2, (jj.max() - jj.min() + 1) / 2
            I, J = np.mgrid[0:occ.shape[0], 0:occ.shape[1]]
            E = ((I - ci) / ri) ** 2 + ((J - cj) / rj) ** 2 <= 1.0
            cut = (lab_ == k) & ~E
            occ[:, :, up_] &= ~cut[:, :, None]; rounded += 1
        round_info["rounded_parts"] = rounded
    if S is None:
        P = {"depth": a.depth or 0.5 * (rim - z0), "wallw": a.wallw or 0.35 * dist_px.max() * px,
             "gamma": a.gamma if a.profile != "ease" or a.gamma != 1.0 else 2.5}
        if a.profile == "ease" and a.tilt:
            U = superellipse_coord.u; P["tilt"] = 0.0
    else:
        P = {"depth": a.depth or 0.5 * (rim - z0), "wallw": a.wallw or 2.0, "gamma": a.gamma if a.gamma != 1.0 else 0.6}
        if U is not None:
            P["tilt"] = 0.0
    def make(p, path):
        v, f = build(frame, masks, occ, lo, vs, B, dist_px, px, rim, p["depth"], p["wallw"], p["gamma"], scoord=S, prism=prism,
                     tilt=p.get("tilt", 0.0), ucoord=U, ease=a.profile == "ease", sdf_poly=se_poly)
        write(path, v, f, "RIM=%.5f DEPTH=%.5f WALLW=%.5f GAMMA=%.3f TILT=%.3f" % (rim, p["depth"], p["wallw"], p["gamma"],
                                                                              p.get("tilt", 0.0)))
    region = None; fixed_depth = False; up = None
    if a.iso_region:
        f = tempfile.mktemp(suffix=".py"); make(dict(P, depth=1e-4), f)
        reg = iso_basin_region(a.id, f)
        if reg is not None:
            region = {"iso": reg}; up = up_shade_iso(a.id, f, reg)
        os.remove(f)
    floor_info = {}
    if region is not None and up is not None and a.depth is None:
        n_ref = floor_pixels_iso(load_gray(os.path.join(ref, "view_iso.png")), region["iso"], up)
        floor_info["iso_floor_px_ref"] = n_ref
        if n_ref < 30:
            # The floor never shows: no view measures it. Prior: the floor is as thick as the rim is wide.
            dm = ndimage.distance_transform_edt(masks["top_mask"])
            edge = B & ~ndimage.binary_erosion(B)
            t = float(np.median(dm[edge])) * px
            P["depth"] = max(rim - (z0 + t), 0.05 * (rim - z0)); fixed_depth = not a.free_depth
            floor_info.update(floor="unseen: prior floor = bottom + rim width", rim_width=round(t, 5))
    def cost(p):
        f = tempfile.mktemp(suffix=".py"); make(p, f)
        c = shade_cost(a.id, f, region=region); os.remove(f); return c
    info = {**floor_info, **round_info, "prism_sides": 0 if prism is None else len(prism[0]), "block_top": None if prism is None else round(float(prism[1]), 5), "rim_z": round(rim, 5), "basin_px": int(B.sum()), "superellipse_iou": se_iou, "max_inset": round(float(dist_px.max() * px), 5)}
    if not a.no_search:
        best = cost(P)
        steps = {"depth": 0.25 * P["depth"], "wallw": 0.3 * P["wallw"], "gamma": 0.3 if S is None else 0.15}
        lim = {"depth": (0.02 * (rim - z0), rim - z0 - vs), "wallw": (px, dist_px.max() * px * 1.5),
               "gamma": (0.3, 3.0) if a.profile != "ease" else (1.0, 8.0)}
        if S is not None:
            steps["wallw"] = 0.8; lim["wallw"] = (0.3, 40.0); lim["gamma"] = (0.1, 4.0)
        keys = ["wallw", "gamma"] if fixed_depth else ["depth", "wallw", "gamma"]
        if "tilt" in P:
            steps["tilt"] = 0.6; lim["tilt"] = (-3.0, 3.0); keys.append("tilt")
            for tv in (-1.5, -0.75, 0.75, 1.5):     # which end slopes is unknown: try both before the descent
                q = dict(P, tilt=tv); c = cost(q)
                if c < best:
                    best, P = c, q
        for _ in range(a.rounds):
            for k in keys:
                improved = True
                while improved:
                    improved = False
                    for sgn in (1, -1):
                        q = dict(P); q[k] = min(max(P[k] + sgn * steps[k], lim[k][0]), lim[k][1])
                        if q[k] == P[k]:
                            continue
                        c = cost(q)
                        if c < best:
                            best, P, improved = c, q, True
                            break
                steps[k] /= 2
        info["cost"] = round(best, 1)
        # Unseen floor: keep the prior even if this dish family would then show some floor in iso.
        # (Practice tub 3: deepening until the floor hid overshot by 0.06; the prior was off by 0.012.)
    hmap = None
    if a.refine:
        from sfs_top import solve
        res_ = B.shape[0]
        h0 = rim - P["depth"] * np.minimum(1.0, dist_px * px / P["wallw"]) ** P["gamma"] if S is None else \
            rim - P["depth"] * np.clip(1 - np.clip(S, 0, 1) ** P["wallw"], 0, 1) ** P["gamma"]
        ring = ndimage.binary_dilation(B, iterations=3) & ~B & masks["top_mask"]
        mk = B | ring
        hh, rms = solve(top, mk, px, ring, np.full(B.shape, rim), np.where(mk, h0, rim), a.edge, a.w_smooth, 50.0)
        hmap = np.where(B, hh, np.nan)
        def cost_h(hm):
            f = tempfile.mktemp(suffix=".py")
            v, fc_ = build(frame, masks, occ, lo, vs, B, dist_px, px, rim, P["depth"], P["wallw"], P["gamma"], hm, S, prism)
            write(f, v, fc_, ""); c = shade_cost(a.id, f); os.remove(f); return c
        c_ref = cost_h(hmap); c_par = cost(P)
        info.update(refine_rms=round(rms, 4), cost_refined=round(c_ref, 1), cost_param=round(c_par, 1))
        if c_ref >= c_par:
            hmap = None
    if hmap is not None:
        v, f = build(frame, masks, occ, lo, vs, B, dist_px, px, rim, P["depth"], P["wallw"], P["gamma"], hmap, S, prism)
        write(a.out, v, f, "refined by top-view shape from shading")
    else:
        make(P, a.out)
    info.update({k: round(v, 5) for k, v in P.items()})
    print(json.dumps(info))


if __name__ == "__main__":
    sys.exit(main())
