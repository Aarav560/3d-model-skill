"""Round object with appendages (cup + handle, vase + spout, lamp + arm) from the brief, brief-only.

1. Axis: circle fitted to the top silhouette with outliers trimmed (a handle does not move it).
2. Outer profile r(z): per front/right row, the four half-widths from the axis; half-widths more than
   1.5 px above the smallest are dropped (they run into a handle), the rest averaged, then smoothed.
3. Open top (--open top, default for vessels): wall thickness and floor radius read from the top view's
   radial shading (flat rim and flat floor both shade 0.813; the inner wall between them does not), then
   the floor height is searched by rendering: the inner wall/floor junction moves in the top and iso views.
   --open none makes a solid lathe; --open bottom makes a shell open at the bottom (shades, domes, bells)
   with --wall as the unseen thickness.
4. Appendages: visual-hull voxels outside the outer profile (plus a margin) are kept as a second mesh.

    python lathe2_from_brief.py --id ID --out attempt.py [--open top|none|bottom] [--wall W]
        [--floor-z Z] [--no-search] [--smooth 4] [--segments 96] [--margin 1.5]
Prints the measured axis, wall, floor radius and the chosen floor height.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import shutil
import sys
import tempfile
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import capture, sample_dirs  # noqa: E402
from hull_from_brief import carve, mesh  # noqa: E402

FLAT = 0.18 + 0.55 * (0.66 / np.linalg.norm([-0.45, -0.6, 0.66])) + 0.27  # shade of an up-facing face, top view

PROGRAM = '''"""Plan: body of revolution about a vertical axis at (CX, CY): outer section from the front/right rows
(handle side dropped), {kind}. Appendages outside the body (handle, spout, arm) come from the visual hull."""
import bpy, bmesh, math, base64, zlib, struct
SEG = {seg}
CX = {cx!r}
CY = {cy!r}
WALL = {wall!r}
FLOOR_Z = {floor!r}
OPEN = {open!r}
INNER_CONE = {cone!r}   # (r at the rim's inner edge, rim height, r at the floor) or None: straight inner wall
OUTER = {outer!r}   # (r, z) bottom -> top
def offset_in(prof, w):
    out = []
    n = len(prof)
    for i, (r, z) in enumerate(prof):
        r0, z0 = prof[max(i - 1, 0)]; r1, z1 = prof[min(i + 1, n - 1)]
        dr, dz = r1 - r0, z1 - z0; L = math.hypot(dr, dz) or 1.0
        out.append((r - w * dz / L, z + w * dr / L))
    return out
DENSE = []
for (r0, z0), (r1, z1) in zip(OUTER[:-1], OUTER[1:]):
    n = max(1, int(math.hypot(r1 - r0, z1 - z0) / 0.001))
    DENSE += [(r0 + (r1 - r0) * i / n, z0 + (z1 - z0) * i / n) for i in range(n)]
OUTER = DENSE + [OUTER[-1]]
if OPEN == "top" and INNER_CONE:
    r_in, z_in, r_fl = INNER_CONE
    inner = [(r_fl, FLOOR_Z + 1e-6), (r_in, z_in)]
    rf = r_fl
    SECTION = [(0.0, OUTER[0][1])] + OUTER + inner[::-1] + [(rf, FLOOR_Z), (0.0, FLOOR_Z)]
elif OPEN == "top":
    allin = offset_in(OUTER, WALL)
    inner = [(r, z) for r, z in allin if z > FLOOR_Z and r > 0]
    below = [(r, z) for r, z in allin if z <= FLOOR_Z]
    if below and inner:   # exact inner radius at the floor height
        (ra, za), (rb, zb) = below[-1], inner[0]
        inner = [(ra + (rb - ra) * (FLOOR_Z - za) / ((zb - za) or 1.0), FLOOR_Z + 1e-6)] + inner
    zs = [z for _, z in inner]
    inner = [(r, max(z, max(zs[:i + 1]))) for i, (r, z) in enumerate(inner)]
    rf = inner[0][0] if inner else 0.0
    SECTION = [(0.0, OUTER[0][1])] + OUTER + [(OUTER[-1][0] - WALL, OUTER[-1][1])] * 0 + inner[::-1] + [(rf, FLOOR_Z), (0.0, FLOOR_Z)]
elif OPEN == "bottom":
    # shell open at the bottom: outer rim -> outer top -> axis, back down the inner surface to the inner rim
    inner = [(r, z) for r, z in offset_in(OUTER, WALL) if r > 0]
    top_in = min(max(z for _, z in inner), OUTER[-1][1] - WALL) if inner else OUTER[-1][1] - WALL
    inner = [(r, z) for r, z in inner if z <= top_in]
    SECTION = OUTER + [(0.0, OUTER[-1][1]), (0.0, top_in)] + inner[::-1]
else:
    SECTION = [(0.0, OUTER[0][1])] + OUTER + [(0.0, OUTER[-1][1])]
bm = bmesh.new()
rings = []
for r, z in SECTION:
    if r < 1e-6:
        rings.append([bm.verts.new((CX, CY, z))])
    else:
        rings.append([bm.verts.new((CX + r * math.cos(2 * math.pi * k / SEG), CY + r * math.sin(2 * math.pi * k / SEG), z))
                      for k in range(SEG)])
for a, b in zip(rings[:-1], rings[1:]):
    for k in range(SEG):
        if len(a) == 1 and len(b) == 1:
            continue
        if len(a) == 1:
            bm.faces.new((a[0], b[(k + 1) % SEG], b[k]))
        elif len(b) == 1:
            bm.faces.new((a[k], a[(k + 1) % SEG], b[0]))
        else:
            bm.faces.new((a[k], a[(k + 1) % SEG], b[(k + 1) % SEG], b[k]))
if OPEN != "bottom" and len(rings[0]) > 1 and len(rings[-1]) > 1:
    bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
me = bpy.data.meshes.new("body"); bm.to_mesh(me)
bpy.context.scene.collection.objects.link(bpy.data.objects.new("body", me))
EXTRA_V = {nv}
EXTRA_F = {nf}
EXTRA = "{data}"
if EXTRA_V:
    raw = zlib.decompress(base64.b64decode(EXTRA))
    vv = struct.unpack("<%df" % (EXTRA_V * 3), raw[:EXTRA_V * 12]); ff = struct.unpack("<%di" % (EXTRA_F * 3), raw[EXTRA_V * 12:])
    me2 = bpy.data.meshes.new("extra")
    me2.from_pydata([vv[i:i + 3] for i in range(0, len(vv), 3)], [], [ff[i:i + 3] for i in range(0, len(ff), 3)])
    me2.update(); bpy.context.scene.collection.objects.link(bpy.data.objects.new("extra", me2))
'''


def load_gray(p):
    from PIL import Image

    return np.asarray(Image.open(p).convert("L"), np.float64) / 255.0


def fit_axis(top, frame, px, res):
    """Trimmed algebraic circle fit to the top silhouette's boundary; returns cx, cy, R (world)."""
    from scipy import ndimage

    edge = top & ~ndimage.binary_erosion(top)
    rr, cc = np.nonzero(edge)
    c = frame["center"]
    x = c[0] + (cc + 0.5 - res / 2) * px
    y = c[1] - (rr + 0.5 - res / 2) * px
    keep = np.ones(len(x), bool)
    for _ in range(8):
        A = np.stack([x[keep], y[keep], np.ones(keep.sum())], 1)
        b = x[keep] ** 2 + y[keep] ** 2
        s = np.linalg.lstsq(A, b, rcond=None)[0]
        cx, cy = s[0] / 2, s[1] / 2
        R = math.sqrt(s[2] + cx * cx + cy * cy)
        d = np.abs(np.hypot(x - cx, y - cy) - R)
        new = d < max(1.5 * px, np.percentile(d[keep], 70) * 2)
        if (new == keep).all():
            break
        keep = new
    # radius from area inside the fitted circle (+2 px), unbiased by the boundary-pixel offset
    Y, X = np.mgrid[0:res, 0:res]
    wx = c[0] + (X + 0.5 - res / 2) * px
    wy = c[1] - (Y + 0.5 - res / 2) * px
    inside = top & (np.hypot(wx - cx, wy - cy) <= R + 2 * px)
    R_area = math.sqrt(inside.sum() / math.pi) * px
    return cx, cy, R_area, keep.mean()


def outer_profile(frame, masks, cx, cy, px, res, tol):
    c = frame["center"]
    F, Rm = masks["front_mask"], masks["right_mask"]
    acol_f = (cx - c[0]) / px + res / 2      # axis position in pixel units (front: col ~ x)
    acol_r = (cy - c[1]) / px + res / 2      # right view: col ~ y
    zs, rs = [], []
    for row in range(res):
        hw = []
        for M, a in ((F, acol_f), (Rm, acol_r)):
            cols = np.nonzero(M[row])[0]
            if len(cols) == 0:
                continue
            ai = int(math.floor(a))
            if not M[row, min(max(ai, 0), res - 1)]:
                continue
            # contiguous run through the axis column
            l = ai
            while l - 1 >= 0 and M[row, l - 1]:
                l -= 1
            r = ai
            while r + 1 < res and M[row, r + 1]:
                r += 1
            hw += [a - l, r + 1 - a]
        if not hw:
            continue
        hw = np.sort(hw)
        good = hw[hw <= hw[0] + 1.5]
        zs.append(c[2] + (res / 2 - row - 0.5) * px)
        rs.append(float(good.mean()) * px)
    z = np.array(zs); r = np.array(rs)
    o = np.argsort(z); z, r = z[o], r[o]
    out = piecewise_linear(z, r, max(tol, 0.05) * px)
    one = piecewise_linear(z, r, max(tol, 1.0) * px)
    if len(one) <= 2 and len(out) > 2:
        # the whole side fits one straight taper within a pixel: extra knots only follow row quantisation and
        # show as terraces (practice cup: front depth .957 with ridges, .971 straight)
        out = one
    z0, z1 = frame["bbox_min"][2], frame["bbox_max"][2]
    return np.array([(out[0][0], z0)] + [p for p in out if z0 < p[1] < z1] + [(out[-1][0], z1)])


def piecewise_linear(z, r, tol):
    """Douglas-Peucker knots on the raw rows, then least-squares radii at the knots (row quantisation averages out).
    Returns [(r, z)] at the knots; a straight taper comes out as one segment instead of terraces."""
    def dp(i, j, out):
        if j <= i + 1:
            return
        t = (z[i + 1:j] - z[i]) / (z[j] - z[i] + 1e-12)
        d = np.abs(r[i + 1:j] - (r[i] + t * (r[j] - r[i])))
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            dp(i, m, out); out.append(m); dp(m, j, out)
    knots = [0]; dp(0, len(z) - 1, knots); knots.append(len(z) - 1); knots = sorted(set(knots))
    zk = z[knots]
    A = np.zeros((len(z), len(zk)))
    for a, b in zip(range(len(zk) - 1), range(1, len(zk))):
        sel = (z >= zk[a]) & (z <= zk[b])
        t = (z[sel] - zk[a]) / (zk[b] - zk[a] + 1e-12)
        A[sel, a] = 1 - t; A[sel, b] = t
    rk = np.linalg.lstsq(A, r, rcond=None)[0]
    return [(float(a), float(b)) for a, b in zip(rk, zk)]


def radial_shading(topimg, top, frame, cx, cy, R, px, res):
    """Median top-view grey per radius (0.5 px bins), angles where the silhouette runs past R+2px dropped."""
    c = frame["center"]
    Y, X = np.mgrid[0:res, 0:res]
    wx = c[0] + (X + 0.5 - res / 2) * px - cx
    wy = c[1] - (Y + 0.5 - res / 2) * px - cy
    rad = np.hypot(wx, wy); ang = np.arctan2(wy, wx)
    bad_ang = ang[top & (rad > R + 2 * px)]
    ok = top.copy()
    for a in bad_ang:
        ok &= np.abs(np.angle(np.exp(1j * (ang - a)))) > 0.25
    bins = np.arange(0, R + px, px / 2)
    prof = []
    for b0 in bins:
        sel = ok & (rad >= b0) & (rad < b0 + px / 2)
        prof.append(np.median(topimg[sel]) if sel.sum() >= 3 else np.nan)
    return bins + px / 4, np.array(prof), ok, rad


def tube_from_voxels(comp, lo, vs, seg=24):
    """Planar handle/arm from its appendage voxels: PCA plane, 2-D skeleton in that plane, elliptic tube along it
    (in-plane half-width from the distance transform, out-of-plane half-width from the voxel spread).
    Returns (verts, tris) or None when the part is not a planar strand."""
    from scipy import ndimage
    from skimage.morphology import skeletonize

    idx = np.argwhere(comp)
    if len(idx) < 30:
        return None
    P = lo + idx * vs
    m = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - m).T))
    nrm, e2, e1 = V[:, 0], V[:, 1], V[:, 2]
    if w[0] > 0.5 * w[1]:
        return None                                    # not planar
    u = (P - m) @ e1; v = (P - m) @ e2; t = (P - m) @ nrm
    pad = 3
    iu = np.round((u - u.min()) / vs).astype(int) + pad; iv = np.round((v - v.min()) / vs).astype(int) + pad
    img = np.zeros((iu.max() + pad + 1, iv.max() + pad + 1), bool); img[iu, iv] = True
    img = ndimage.binary_closing(img, iterations=1) | img
    img = ndimage.binary_fill_holes(img) & ndimage.binary_dilation(img, iterations=1) if False else img
    dt = ndimage.distance_transform_edt(img)
    sk = skeletonize(img)
    pts = np.argwhere(sk)
    if len(pts) < 5:
        return None
    # longest path through the skeleton graph (BFS twice)
    key = {tuple(p): i for i, p in enumerate(pts)}
    nb = [[key[(a + da, b + db)] for da in (-1, 0, 1) for db in (-1, 0, 1)
           if (da or db) and (a + da, b + db) in key] for a, b in pts]
    def bfs(s0):
        dist = {s0: 0}; prev = {s0: None}; q = [s0]
        for x in q:
            for y in nb[x]:
                if y not in dist:
                    dist[y] = dist[x] + 1; prev[y] = x; q.append(y)
        far = max(dist, key=dist.get)
        return far, prev
    a0, _ = bfs(0); b0, prev = bfs(a0)
    path = [b0]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    C = pts[path].astype(float)
    if len(C) < 5:
        return None
    k = 4
    Cs = np.array([C[max(0, i - k):i + k + 1].mean(0) for i in range(len(C))]); Cs[0], Cs[-1] = C[0], C[-1]
    hw = np.array([dt[int(a), int(b)] for a, b in C]) * vs
    hw = ndimage.uniform_filter1d(ndimage.median_filter(hw, 5, mode="nearest"), 7, mode="nearest")
    # out-of-plane half width from voxels near each centre-line point
    ht = []
    for a, b in C:
        sel = (np.abs(iu - a) <= 1.5) & (np.abs(iv - b) <= 1.5)
        ht.append((t[sel].max() - t[sel].min()) / 2 + vs / 2 if sel.sum() > 2 else np.nan)
    ht = np.array(ht); ht = np.where(np.isnan(ht), np.nanmedian(ht), ht); ht = ndimage.uniform_filter1d(ndimage.median_filter(ht, 5, mode="nearest"), 7, mode="nearest")
    tc = np.array([np.median(t[(np.abs(iu - a) <= 1.5) & (np.abs(iv - b) <= 1.5)]) if ((np.abs(iu - a) <= 1.5) & (np.abs(iv - b) <= 1.5)).sum() else 0.0 for a, b in C])
    tc = ndimage.uniform_filter1d(tc, 7, mode="nearest")
    # extend both ends along the tangent by the half width, so the strand reaches what it is attached to
    W = m + ((Cs[:, 0] - pad) * vs + u.min())[:, None] * e1 + ((Cs[:, 1] - pad) * vs + v.min())[:, None] * e2 + tc[:, None] * nrm
    for end in (0, -1):
        j = 1 if end == 0 else -2
        d = W[end] - W[j * 3 if abs(j * 3) < len(W) else j]; d /= np.linalg.norm(d) + 1e-12
        ext = W[end] + d * hw[end]
        if end == 0:
            W = np.vstack([ext, W]); hw = np.r_[hw[0], hw]; ht = np.r_[ht[0], ht]
        else:
            W = np.vstack([W, ext]); hw = np.r_[hw, hw[-1]]; ht = np.r_[ht, ht[-1]]
    verts, tris = [], []
    n = len(W)
    for i in range(n):
        tg = W[min(i + 1, n - 1)] - W[max(i - 1, 0)]; tg /= np.linalg.norm(tg) + 1e-12
        a1 = np.cross(nrm, tg); a1 /= np.linalg.norm(a1) + 1e-12
        for j in range(seg):
            ang = 2 * math.pi * j / seg
            verts.append(W[i] + hw[i] * math.cos(ang) * a1 + ht[i] * math.sin(ang) * nrm)
    for i in range(n - 1):
        for j in range(seg):
            j2 = (j + 1) % seg
            a, b, c, d = i * seg + j, i * seg + j2, (i + 1) * seg + j2, (i + 1) * seg + j
            tris += [(a, b, c), (a, c, d)]
    c0 = len(verts); verts.append(W[0]); c1 = len(verts); verts.append(W[-1])
    for j in range(seg):
        j2 = (j + 1) % seg
        tris.append((c0, j2, j)); tris.append((c1, (n - 1) * seg + j, (n - 1) * seg + j2))
    return np.array(verts, np.float32), np.array(tris, np.int32)


def handle_from_views(masks, bsil, frame, cx, cy, outer, px, res, margin, seg=24):
    """A handle or spout in a vertical plane through the axis, read from the silhouettes (not the hull):
    azimuth from the top view's residual, in-plane shape from the front or right residual (de-foreshortened),
    out-of-plane thickness from the top residual's width. Returns (verts, tris, info) or None."""
    from scipy import ndimage
    from skimage.morphology import skeletonize

    c = frame["center"]
    dil = int(math.ceil(margin))
    res_top = masks["top_mask"] & ~ndimage.binary_dilation(bsil["top"], iterations=dil)
    if res_top.sum() < 4:
        return None
    rr, cc = np.nonzero(res_top)
    x = c[0] + (cc + 0.5 - res / 2) * px - cx; y = c[1] - (rr + 0.5 - res / 2) * px - cy
    ang = np.arctan2(y, x); zc = np.exp(1j * ang).mean()
    if abs(zc) < 0.85:
        return None                                   # residual spread over several azimuths: not one handle
    phi = float(np.angle(zc)); d = np.array([math.cos(phi), math.sin(phi)]); nrm = np.array([-d[1], d[0], 0.0])
    perp = x * nrm[0] + y * nrm[1]
    half_t = max((np.percentile(perp, 97) - np.percentile(perp, 3)) / 2 + px / 2, px)
    tc = float(np.median(perp))
    view, f, axcol = ("front", d[0], (cx - c[0]) / px + res / 2) if abs(d[0]) >= abs(d[1]) else \
        ("right", d[1], (cy - c[1]) / px + res / 2)
    if abs(f) < 0.5:
        return None
    resid = masks[f"{view}_mask"] & ~ndimage.binary_dilation(bsil[view], iterations=dil)
    step = px / 2
    rho_max = (np.abs(np.nonzero(resid)[1] + 0.5 - axcol).max() + 2) * px / abs(f) if resid.any() else 0
    if rho_max <= 0:
        return None
    rho = np.arange(0, rho_max, step)
    zz = np.arange(frame["bbox_min"][2], frame["bbox_max"][2] + step, step)
    Rg, Zg = np.meshgrid(rho, zz, indexing="ij")
    col = np.floor(axcol + Rg * f / px).astype(int); row = np.floor(res / 2 - (Zg - c[2]) / px).astype(int)
    ok = (col >= 0) & (col < res) & (row >= 0) & (row < res)
    img = np.zeros_like(ok); img[ok] = resid[row[ok], col[ok]]
    bodyg = Rg <= np.interp(Zg, outer[:, 1], outer[:, 0]) + margin * px
    img &= ~bodyg
    lab, n = ndimage.label(img)
    if n == 0:
        return None
    img = lab == (1 + int(np.argmax(ndimage.sum(img, lab, range(1, n + 1)))))
    if os.environ.get("L2_DEBUG"):
        import cv2; cv2.imwrite("/tmp/l2_img.png", (img.T[::-1] * 255).astype(np.uint8))
    dt = ndimage.distance_transform_edt(img | bodyg) * step   # the body side is not an edge of the handle
    sk = skeletonize(img)
    pts = np.argwhere(sk)
    if len(pts) < 5:
        return None
    key = {tuple(p): i for i, p in enumerate(pts)}
    nb = [[key[(a + da, b + db)] for da in (-1, 0, 1) for db in (-1, 0, 1)
           if (da or db) and (a + da, b + db) in key] for a, b in pts]
    def bfs(s0):
        dist = {s0: 0}; prev = {s0: None}; q = [s0]
        for xx in q:
            for yy in nb[xx]:
                if yy not in dist:
                    dist[yy] = dist[xx] + 1; prev[yy] = xx; q.append(yy)
        return max(dist, key=dist.get), prev
    a0, _ = bfs(0); b0, prev = bfs(a0)
    path = [b0]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    C = pts[path].astype(float)
    hw = np.array([dt[int(i), int(j)] for i, j in C]) + step / 2
    k = 4
    Cs = np.array([C[max(0, i - k):i + k + 1].mean(0) for i in range(len(C))]); Cs[0], Cs[-1] = C[0], C[-1]
    hw = ndimage.uniform_filter1d(ndimage.median_filter(hw, 5, mode="nearest"), 7, mode="nearest")
    hmed = float(np.median(hw))
    keep_ = np.ones(len(hw), bool)          # skeleton spurs into corners: thin points at the ends
    i = 0
    while i < len(hw) // 3 and hw[i] < 0.6 * hmed:
        keep_[i] = False; i += 1
    i = len(hw) - 1
    while i > 2 * len(hw) // 3 and hw[i] < 0.6 * hmed:
        keep_[i] = False; i -= 1
    Cs, hw = Cs[keep_], hw[keep_]
    R2 = list(Cs[:, 0] * step); Z2 = list(zz[0] + Cs[:, 1] * step); hw = list(hw)
    skel = (np.array(R2), np.array(Z2), float(np.median(hw)))
    rb_ = lambda z: float(np.interp(z, outer[:, 1], outer[:, 0]))
    # skeleton ends stop short: an end near the body is extended along its tangent until it is inside the body;
    # a free end (spout tip) by its half width
    for end in (0, -1):
        j = min(4, len(R2) - 1)
        i0 = 0 if end == 0 else len(R2) - 1; i1 = j if end == 0 else len(R2) - 1 - j
        dv = np.array([R2[i0] - R2[i1], Z2[i0] - Z2[i1]]); dv /= np.linalg.norm(dv) + 1e-12
        h = max(hw[i0], 0.6 * hmed); p = np.array([R2[i0], Z2[i0]])
        near = p[0] - rb_(p[1]) < 3 * hmed + 2 * px
        if near:
            dv = np.array([-1.0, 0.0])      # attachments meet the body radially
        new = []
        for k in range(1, 400):
            q = p + dv * step * k
            new.append(q)
            if near and q[0] < rb_(q[1]) - 0.5 * h:
                break
            if not near and step * k >= h or step * k > 6 * h + 10 * px:
                break
        if end == 0:
            R2 = [q[0] for q in new[::-1]] + R2; Z2 = [q[1] for q in new[::-1]] + Z2; hw = [h] * len(new) + hw
        else:
            R2 = R2 + [q[0] for q in new]; Z2 = Z2 + [q[1] for q in new]; hw = hw + [h] * len(new)
    R2, Z2, hw = np.array(R2), np.array(Z2), np.array(hw)
    if os.environ.get("L2_DEBUG"):
        print("ends", [(round(R2[i], 4), round(Z2[i], 4), round(rb_(Z2[i]), 4)) for i in (0, 1, -2, -1)], len(R2), file=sys.stderr)
    hp = {"R2": R2, "Z2": Z2, "hw": hw, "half_t": half_t, "phi": phi, "tc": tc, "skel": skel, "outer": outer}
    verts, tris = tube_mesh(cx, cy, hp, seg)
    return verts, tris, {"phi_deg": round(math.degrees(phi), 1), "view": view, "half_t": round(half_t, 5),
                         "hw_med": round(float(np.median(hw)), 5)}, hp


def arc_handle(hp):
    """The same handle as one circular arc of round tube (the usual cup handle): a circle fitted to the free part
    of the skeleton, kept where it is outside the body and run a tube radius into it at both ends."""
    R, Z, hmed = hp["skel"]; outer = hp["outer"]
    rb = lambda z: np.interp(z, outer[:, 1], outer[:, 0])
    free = R > rb(Z) + hmed
    if free.sum() < 6:
        return None
    x, y = R[free], Z[free]
    A = np.stack([x, y, np.ones_like(x)], 1); bb = x ** 2 + y ** 2
    sol = np.linalg.lstsq(A, bb, rcond=None)[0]
    rc, zc = sol[0] / 2, sol[1] / 2; Ra = math.sqrt(max(sol[2] + rc ** 2 + zc ** 2, 1e-12))
    th = np.linspace(-math.pi, math.pi, 721)
    ar, az = rc + Ra * np.cos(th), zc + Ra * np.sin(th)
    out = ar > rb(az) - hmed
    i = int(np.argmax(ar))
    if not out[i]:
        return None
    lo = i
    while out[(lo - 1) % len(th)] and (i - lo) < len(th) - 1:
        lo -= 1
    hi = i
    while out[(hi + 1) % len(th)] and (hi - lo) < len(th) - 1:
        hi += 1
    idx = np.arange(lo, hi + 1) % len(th)
    if len(idx) < 10 or len(idx) > len(th) - 10:
        return None
    q = dict(hp); q["R2"] = ar[idx]; q["Z2"] = az[idx]; q["hw"] = np.full(len(idx), hmed)
    q["arc"] = (round(float(rc), 5), round(float(zc), 5), round(Ra, 5))
    return q


def tube_mesh(cx, cy, hp, seg=24, k_hw=1.0, k_t=1.0, dphi=0.0, dtc=0.0, k_r=1.0, k_z=1.0, dz=0.0):
    """Sweep an elliptic section along a handle's centre line (R2, Z2) in the vertical plane at azimuth phi, offset
    tc sideways; k_* scale the in-plane half width, the out-of-plane half thickness and the reach beyond the body."""
    phi = hp["phi"] + dphi; d = np.array([math.cos(phi), math.sin(phi)]); nrm = np.array([-d[1], d[0], 0.0])
    R2 = np.asarray(hp["R2"]); r0 = float(R2.min()); R2 = r0 + (R2 - r0) * k_r
    Z2 = np.asarray(hp["Z2"]); zm = float(Z2.mean()); Z2 = zm + dz + (Z2 - zm) * k_z
    hw = np.asarray(hp["hw"]) * k_hw; half_t = hp["half_t"] * k_t; tc = hp["tc"] + dtc
    W = np.stack([cx + R2 * d[0] + tc * nrm[0], cy + R2 * d[1] + tc * nrm[1], Z2], 1)
    verts, tris = [], []
    n = len(W)
    for i in range(n):
        tg = W[min(i + 1, n - 1)] - W[max(i - 1, 0)]; tg /= np.linalg.norm(tg) + 1e-12
        a1 = np.cross(nrm, tg); a1 /= np.linalg.norm(a1) + 1e-12
        for jj in range(seg):
            an = 2 * math.pi * jj / seg
            verts.append(W[i] + hw[i] * math.cos(an) * a1 + half_t * math.sin(an) * nrm)
    for i in range(n - 1):
        for jj in range(seg):
            j2 = (jj + 1) % seg
            a_, b_, c_, d_ = i * seg + jj, i * seg + j2, (i + 1) * seg + j2, (i + 1) * seg + jj
            tris += [(a_, b_, c_), (a_, c_, d_)]
    c0 = len(verts); verts.append(W[0]); c1 = len(verts); verts.append(W[-1])
    for jj in range(seg):
        j2 = (jj + 1) % seg
        tris.append((c0, j2, jj)); tris.append((c1, (n - 1) * seg + jj, (n - 1) * seg + j2))
    return np.array(verts, np.float32), np.array(tris, np.int32)


def write(path, frame, cx, cy, outer, wall, floor, open_, extra, seg, cone=None):
    v, f = extra if extra is not None else (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32))
    data = base64.b64encode(zlib.compress(v.astype(np.float32).tobytes() + f.astype(np.int32).tobytes(), 9)).decode()
    kind = {"top": "open at the top: inner = outer offset by WALL, flat floor at FLOOR_Z",
            "bottom": "open at the bottom (shell of thickness WALL, unseen prior)",
            "none": "solid"}[open_]
    open(path, "w").write(PROGRAM.format(kind=kind, seg=seg, cx=round(float(cx), 6), cy=round(float(cy), 6), wall=round(float(wall), 6),
                                         floor=round(float(floor), 6), open=open_,
                                         cone=None if cone is None else tuple(round(float(t), 6) for t in cone),
                                         outer=[(round(float(r), 6), round(float(z), 6)) for r, z in outer],
                                         nv=len(v), nf=len(f), data=data))


def shade_cost(sid, code, views=("top", "iso"), regions=None, keep_masks=None):
    """Grey difference inside both masks plus mask XOR, summed over views; regions limits each view to a
    pixel mask; keep_masks (a dict) receives this render's masks."""
    d = sample_dirs(sid)["ref"]
    cap = tempfile.mkdtemp(prefix="l2_")
    st = capture(code, cap, frame=os.path.join(d, "frame.json"), occupancy=False)
    if not st.get("ok"):
        return 1e9
    RM = np.load(os.path.join(d, "masks.npz")); AM = np.load(os.path.join(cap, "views.npz"))
    tot = 0.0
    for v in views:
        a = load_gray(os.path.join(d, f"view_{v}.png")); b = load_gray(os.path.join(cap, f"view_{v}.png"))
        g = regions[v] if regions is not None else np.ones(a.shape, bool)
        m = RM[v + "_mask"] & AM[v + "_mask"] & g
        tot += float(np.abs(a - b)[m].sum()) + float(((RM[v + "_mask"] ^ AM[v + "_mask"]) & g).sum())
        if keep_masks is not None:
            keep_masks[v] = AM[v + "_mask"].copy()
    shutil.rmtree(cap, ignore_errors=True)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--open", default="top", choices=["top", "none", "bottom"])
    ap.add_argument("--wall", type=float, default=None)
    ap.add_argument("--inner", choices=("auto", "cone", "offset"), default="auto", help="inner wall: offset of the outer wall, or one straight cone between the rim's inner edge and the floor disc (auto: cone when that ring is 2 px or wider)")
    ap.add_argument("--flat-tol", type=float, default=0.03, help="floor-grid costs within this fraction of the best count as one flat band")
    ap.add_argument("--floor-prior", type=float, default=0.1, help="floor height above the outer bottom, as a share of the height, used when the top view cannot place the floor (0 keeps the bottom + half-wall guess)")
    ap.add_argument("--floor-z", type=float, default=None)
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--tol", type=float, default=0.5, help="profile knots: Douglas-Peucker tolerance in px")
    ap.add_argument("--segments", type=int, default=96)
    ap.add_argument("--margin", type=float, default=1.5, help="voxels kept as appendage start this many px outside")
    ap.add_argument("--min-voxels", type=int, default=200)
    ap.add_argument("--handle", choices=("auto", "trace", "arc"), default="auto",
                    help="handle model: the traced skeleton, a round C arc, or whichever fits the views better")
    ap.add_argument("--no-handle-refine", action="store_true", help="keep the handle as read from the silhouettes")
    ap.add_argument("--hull-parts", action="store_true", help="keep appendages as hull voxels (no tube fit)")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    cx, cy, R, inl = fit_axis(masks["top_mask"], frame, px, res)
    outer = outer_profile(frame, masks, cx, cy, px, res, a.tol)
    info = {"cx": round(cx, 5), "cy": round(cy, 5), "R_top": round(R, 5), "R_prof_max": round(float(outer[:, 0].max()), 5),
            "circle_inliers": round(float(inl), 3)}
    # profile max should equal the top-view radius
    if outer[:, 0].max() > 0:
        outer[:, 0] *= R / outer[:, 0].max()
    z0, z1 = frame["bbox_min"][2], frame["bbox_max"][2]
    wall = a.wall
    floor = a.floor_z
    r_in_m = r_floor_m = None
    if a.open == "top":
        topimg = load_gray(os.path.join(ref, "view_top.png"))
        rb, g, okm, rad = radial_shading(topimg, masks["top_mask"], frame, cx, cy, R, px, res)
        flat = np.abs(g - FLAT) < 6 / 255
        rim_r = float(outer[-1, 0])
        # rim: flat zone just inside the rim radius
        i = len(rb) - 1
        while i > 0 and (np.isnan(g[i]) or rb[i] > rim_r - px * 0.5 or not flat[i]):
            if rb[i] <= rim_r - px * 0.5 and not np.isnan(g[i]) and not flat[i] and rb[i] < rim_r - 2 * px:
                break
            i -= 1
        j = i
        while j > 0 and flat[j]:
            j -= 1
        r_in = rb[j] + px / 4
        k = 0
        while k < len(rb) and (flat[k] or np.isnan(g[k])):
            k += 1
        r_floor = rb[k] - px / 4 if k < len(rb) else 0.0
        # sub-pixel radii from pixel areas (renders are point-sampled, so a disc's pixel count is unbiased)
        fpix = np.abs(topimg - FLAT) < 6 / 255
        disc = okm & (rad < R - 2 * px)
        frac = disc.sum() / (math.pi * ((R - 2 * px) / px) ** 2)
        if r_floor > 2 * px:
            n_floor = (okm & fpix & (rad < r_floor + 1.5 * px)).sum()
            r_floor = math.sqrt(n_floor / frac / math.pi) * px
        n_in = (okm & (rad < r_in + 1.5 * px) & ~(fpix & (rad > r_in - 1.5 * px))).sum()
        r_in = math.sqrt(n_in / frac / math.pi) * px
        info.update(rim_r=round(rim_r, 5), r_inner_edge=round(float(r_in), 5), r_floor=round(float(r_floor), 5))
        r_in_m, r_floor_m = float(r_in), float(r_floor)
        if wall is None:
            wall = max(rim_r - r_in, px)
        if floor is None:
            # geometric guess: the inner wall reaches r_floor at the floor height
            zz = np.linspace(z0, z1, 2000)
            ro = np.interp(zz, outer[:, 1], outer[:, 0]); dr = np.gradient(ro, zz)
            ri = ro - wall * np.sqrt(1 + dr ** 2); zi = zz + wall * dr / np.sqrt(1 + dr ** 2)   # normal offset
            cand = zi[ri <= r_floor]
            floor = float(cand.max()) if len(cand) and cand.max() < z1 - 2 * px else z0 + wall
            floor = max(floor, z0 + 0.5 * wall)
            info["floor_guess"] = round(floor, 5)
            # a gentle taper moves the floor disc's radius by well under a pixel per centimetre of floor
            # height, so the top view cannot place the floor; if the guess lands at the bottom (a base
            # thinner than the wall), fall back to the prior (thick base, a share of the height)
            if a.floor_prior > 0 and floor <= z0 + wall + 0.5 * px:
                floor = z0 + max(wall, a.floor_prior * (z1 - z0))
                info["floor_prior"] = round(floor, 5)
    elif wall is None:
        wall = max(0.004, 2 * px)
    if floor is None:
        floor = z0 + wall
    # appendages
    occ, lo, vs = carve(frame, masks, 2)
    n = occ.shape
    xs = lo[0] + vs * np.arange(n[0]); ys = lo[1] + vs * np.arange(n[1]); zsv = lo[2] + vs * np.arange(n[2])
    X, Y = np.meshgrid(xs - cx, ys - cy, indexing="ij"); RR = np.hypot(X, Y)
    rz = np.interp(zsv, outer[:, 1], outer[:, 0])
    body = RR[:, :, None] <= rz[None, None, :]
    from scipy import ndimage

    # body silhouettes per view; an appendage voxel must project outside them in at least one view
    from hull_from_brief import VIEWS, basis
    c = np.array(frame["center"])
    proj = {}
    for v, (az, el) in VIEWS.items():
        _, rv, uv = basis(az, el)
        proj[v] = (rv, uv)
    bsil = {v: np.zeros((res, res), bool) for v in VIEWS}
    def pix(k, v):
        rv, uv = proj[v]
        P = np.stack([X + cx - c[0], Y + cy - c[1], np.full_like(X, zsv[k] - c[2])], -1)
        col = np.floor(P @ rv / px + res / 2).astype(int); row = np.floor(res / 2 - P @ uv / px).astype(int)
        return np.clip(row, 0, res - 1), np.clip(col, 0, res - 1)
    for k in range(n[2]):
        if not body[:, :, k].any():
            continue
        for v in VIEWS:
            row, col = pix(k, v)
            bsil[v][row[body[:, :, k]], col[body[:, :, k]]] = True
    resid = {v: masks[f"{v}_mask"] & ~ndimage.binary_dilation(bsil[v], iterations=int(math.ceil(a.margin))) for v in VIEWS}
    app = np.zeros_like(occ)
    for k in range(n[2]):
        cand = occ[:, :, k] & ~body[:, :, k]
        if not cand.any():
            continue
        hit = np.zeros_like(cand)
        for v in VIEWS:
            row, col = pix(k, v)
            hit |= resid[v][row, col]
        app[:, :, k] = cand & hit
    lab, nl = ndimage.label(app)
    sizes = ndimage.sum(app, lab, range(1, nl + 1)) if nl else []
    keep = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= a.min_voxels])
    extra = None
    hv = None if a.hull_parts else handle_from_views(masks, bsil, frame, cx, cy, outer, px, res, a.margin)
    hp = None
    if hv is not None:
        extra = (hv[0], hv[1]); info["handle"] = hv[2]; hp = hv[3]
    elif keep.any():
        keep = ndimage.binary_dilation(keep, iterations=int(math.ceil(a.margin * 2)) + 1) & occ
        extra = mesh(keep, lo, vs)
    info["appendage_voxels"] = int(keep.sum())
    cone = None
    if a.open == "top" and a.inner != "offset" and r_floor_m is not None and (a.inner == "cone" or r_in_m - r_floor_m >= 2 * px):
        # the inner wall shows from above as a ring between the rim's inner edge and the floor disc; model it as
        # one straight cone between the two measured radii, so the floor height sets its slope and with it the
        # ring's shading in the top view (an offset of the outer wall leaves the top view blind to the floor)
        cone = (r_in_m, z1, r_floor_m)
        info["inner"] = "cone"
    write(a.out, frame, cx, cy, outer, wall, floor, a.open, extra, a.segments, cone)
    if a.open == "top" and a.floor_z is None and not a.no_search and cone is not None:
        src = open(a.out).read()
        def ctop(fz):
            s2 = re.sub(r"(?m)^FLOOR_Z = .*$", "FLOOR_Z = %r" % float(fz), src)
            f = tempfile.mktemp(suffix=".py"); open(f, "w").write(s2)
            c = shade_cost(a.id, f); os.remove(f); return c
        lo_z, hi_z = z0 + 0.3 * wall, z1 - 2 * wall
        grid = {float(z): ctop(z) for z in np.linspace(lo_z, hi_z, 12)}
        best = min(grid, key=grid.get); bc = grid[best]; step = (hi_z - lo_z) / 11
        flat = [z for z, c in grid.items() if c <= bc * (1 + a.flat_tol)]
        hidden = max(flat) - min(flat) >= 0.3 * (hi_z - lo_z)
        info["floor_hidden"] = bool(hidden)
        if hidden:
            # a wide band of floor heights all render alike: the floor is out of sight in every view, so the shading
            # cannot place it; keep the prior guess (clamped into the band it must lie in) instead of the band's
            # arbitrary minimum
            best = float(np.clip(floor, lo_z, max(flat)))
        for _ in range(0 if hidden else 8):
            step /= 2
            for cnd in (best - step, best + step):
                if lo_z <= cnd <= hi_z:
                    cc = ctop(cnd)
                    if cc < bc:
                        best, bc = cnd, cc
        floor = best
        info["floor_search"] = round(best, 5); info["floor_grid"] = {round(z, 4): round(c, 1) for z, c in grid.items()}
        write(a.out, frame, cx, cy, outer, wall, floor, a.open, extra, a.segments, cone)
    elif a.open == "top" and a.floor_z is None and not a.no_search:
        src = open(a.out).read()
        def cost(fz):
            s = re.sub(r"(?m)^FLOOR_Z = .*$", "FLOOR_Z = %r" % float(fz), src)
            f = tempfile.mktemp(suffix=".py"); open(f, "w").write(s)
            c = shade_cost(a.id, f); os.remove(f); return c
        lo_z, hi_z = z0 + 0.3 * wall, z1 - 2 * wall
        g0 = floor
        def ciso(fz):
            s2 = re.sub(r"(?m)^FLOOR_Z = .*$", "FLOOR_Z = %r" % float(fz), src)
            f = tempfile.mktemp(suffix=".py"); open(f, "w").write(s2)
            c = shade_cost(a.id, f, ("iso",)); os.remove(f); return c
        # probe the whole height range, not only near the guess: a floor guessed at the bottom sits below
        # what the iso view can see, so nearby probes all look alike even when a higher floor would show
        zs = sorted({min(max(g0 + d, lo_z), hi_z) for d in (-6 * px, 0.0, 6 * px)}
                    | {float(z) for z in np.linspace(lo_z, lo_z + 0.5 * (hi_z - lo_z), 6)})
        probe = {z: ciso(z) for z in zs}
        info["iso_sees_floor"] = bool(max(probe.values()) - min(probe.values()) > 2.0)
        info["floor_probe"] = {round(z, 5): round(c, 1) for z, c in probe.items()}
        best, bc = g0, None
        if info["iso_sees_floor"]:
            # the iso view sees the floor/wall junction: search there (top only moves it by the taper)
            step = 4 * px
            # a floor below what the iso view can see gives the same cost at every height (a plateau):
            # that bounds the floor from above but does not place it, so keep the guess unless some
            # probe is clearly lower than it (the floor showing over the near rim, as in the brief)
            lowest = min(probe, key=probe.get)
            if g0 not in probe:
                probe[g0] = ciso(g0)
            if probe[lowest] < probe[g0] - 0.5:
                # move to the low-cost height nearest the guess (on a plateau, its top edge)
                near = [z for z in probe if probe[z] < probe[lowest] + 0.5]
                best = min(near, key=lambda z: abs(z - g0)); bc = probe[best]
            else:
                best, bc = g0, probe[g0]
            for _ in range(7):
                for cnd in (best - step, best + step):
                    if lo_z <= cnd <= hi_z:
                        cc = ciso(cnd)
                        if cc < bc:
                            best, bc = cnd, cc
                step /= 2
        floor = best
        info["floor_search"] = round(best, 5)
        write(a.out, frame, cx, cy, outer, wall, floor, a.open, extra, a.segments)
    if hp is not None and not a.no_handle_refine:
        # the handle read from the silhouettes is right in outline but its tube section and reach are rough:
        # refine section, reach, azimuth and side offset together against all four views
        prm = {"k_hw": 1.0, "k_t": 1.0, "k_r": 1.0, "dphi": 0.0, "dtc": 0.0, "k_z": 1.0, "dz": 0.0}
        steps = {"k_hw": 0.15, "k_t": 0.15, "k_r": 0.04, "dphi": 0.03, "dtc": px, "k_z": 0.06, "dz": px}
        def hcost(q):
            v, f = tube_mesh(cx, cy, hp, 24, **q)
            tmp = tempfile.mktemp(suffix=".py")
            write(tmp, frame, cx, cy, outer, wall, floor, a.open, (v, f), a.segments, cone)
            c = shade_cost(a.id, tmp, ("front", "right", "top", "iso")); os.remove(tmp); return c
        V4 = ("front", "right", "top", "iso")
        # score only around the handle: the body's own small shading errors would drown the handle's signal
        bm, hm = {}, {}
        tmp = tempfile.mktemp(suffix=".py"); write(tmp, frame, cx, cy, outer, wall, floor, a.open, None, a.segments, cone)
        shade_cost(a.id, tmp, V4, keep_masks=bm); os.remove(tmp)
        tmp = tempfile.mktemp(suffix=".py"); write(tmp, frame, cx, cy, outer, wall, floor, a.open, extra, a.segments, cone)
        shade_cost(a.id, tmp, V4, keep_masks=hm); os.remove(tmp)
        RMk = np.load(os.path.join(sample_dirs(a.id)["ref"], "masks.npz"))
        regions = {v: ndimage.binary_dilation((RMk[v + "_mask"] | hm[v]) & ~ndimage.binary_erosion(bm[v], iterations=2),
                                              iterations=6) for v in V4}
        def hcost(q):
            v, f = tube_mesh(cx, cy, hp, 24, **q)
            tmp = tempfile.mktemp(suffix=".py")
            write(tmp, frame, cx, cy, outer, wall, floor, a.open, (v, f), a.segments, cone)
            c = shade_cost(a.id, tmp, V4, regions); os.remove(tmp); return c
        def refine(prm, bc):
            st = dict(steps)
            for _ in range(4):
                moved = True
                while moved:
                    moved = False
                    for k in prm:
                        for sg in (-1, 1):
                            q = dict(prm); q[k] += sg * st[k]
                            # a handle pulled into the body or squashed flat is never the answer, however the
                            # region cost scores it (practice cup: reach 0.56 left a detached stub)
                            if q["k_hw"] <= 0.2 or q["k_t"] <= 0.2 or q["k_r"] < 0.8 or q["k_z"] < 0.6:
                                continue
                            cc = hcost(q)
                            if cc < bc:
                                prm, bc, moved = q, cc, True
                                break
                st = {k: v / 2 for k, v in st.items()}
            return prm, bc
        c0 = hcost(prm)
        prm_s, bc_s = refine(dict(prm), c0) if a.handle != "arc" else (dict(prm), 1e18)
        ha = arc_handle(hp) if a.handle != "trace" else None
        if ha is not None:
            hp0 = hp; hp = ha; ca = hcost(prm)
            prm_a, bc_a = refine(dict(prm), ca)
            info["handle_arc"] = {"arc": ha["arc"], "cost0": round(ca, 1), "cost": round(bc_a, 1)}
            if a.handle == "arc" or (a.handle == "auto" and bc_a < bc_s):
                prm, bc = prm_a, bc_a
            else:
                hp = hp0; prm, bc = prm_s, bc_s
        else:
            prm, bc = prm_s, bc_s
        info["handle_refine"] = {"cost0": round(c0, 1), "cost": round(bc, 1), **{k: round(v, 4) for k, v in prm.items()}}
        extra = tube_mesh(cx, cy, hp, 24, **prm)
        write(a.out, frame, cx, cy, outer, wall, floor, a.open, extra, a.segments, cone)
    info.update(wall=round(wall, 5), floor_z=round(floor, 5))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
