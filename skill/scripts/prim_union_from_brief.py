"""Fit a union of exact primitives (round rods, a disc base, an open cone shade, boxes) to the brief.

For objects built from a few turned or straight parts (desk lamps, floor lamps, stands, stools) whose
voxel hull leaves diamond-sectioned arms, banded discs and noisy shades: those are off by more than
the depth tolerance in oblique views even when every outline matches.

1. carve the visual hull;
2. optional shade: the cone that cone_part_from_brief fitted (--cone its log), cut out of the hull;
3. base: the bottom run of slices whose section stays near its widest becomes a vertical disc
   (centre and radius from the section) or a box (when the section fills its bounding box);
4. the rest is skeletonised; each branch is split into straight runs, and each run becomes a rod
   whose radius is the median distance to the hull surface along it;
5. every primitive is ray-cast exactly in the four views and scored as box_union_from_brief does
   (outline pixels missed or added, mismatched depth-edge lines); parameters move in pixel steps
   and primitives are dropped when that lowers the cost;
6. the result is written as separate closed meshes (rods capped, shade as an open shell).

No ground truth is read.

    python prim_union_from_brief.py --id ID --out a.py [--cone cone_log.json] [--time 1500]
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
import zlib

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM, carve  # noqa: E402
from box_union_from_brief import Judge  # noqa: E402

# primitive = (kind, params)
#   rod:  [ax, ay, az, bx, by, bz, r]            capped cylinder
#   disc: [cx, cy, z0, z1, r]                    vertical capped cylinder
#   box:  [x0, x1, y0, y1, z0, z1]
#   cone: [Ax, Ay, Az, th, ph, alpha, L, s0]     open shell, apex A, axis dir(th, ph), tip cut s0


def dir_from(th, ph):
    return np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])


def _cyl_hit(O, f, a, b, r):
    d = b - a; h = np.linalg.norm(d)
    if h < 1e-9 or r <= 0:
        return np.full(len(O), np.inf)
    d = d / h; w = O - a
    fd = f @ d; wd = w @ d
    fp = f - fd * d; wp = w - wd[:, None] * d
    A = fp @ fp; B = 2 * (wp @ fp); C = (wp * wp).sum(1) - r * r
    t = np.full(len(O), np.inf)
    if A > 1e-12:
        disc = B * B - 4 * A * C
        ok = disc >= 0
        t1 = np.where(ok, (-B - np.sqrt(np.where(ok, disc, 0))) / (2 * A), np.inf)
        s = wd + t1 * fd
        t = np.where(ok & (s >= 0) & (s <= h), t1, t)
    if abs(fd) > 1e-12:
        for sc in (0.0, h):
            tc = (sc - wd) / fd
            P = w + tc[:, None] * f
            rr = (P * P).sum(1) - (P @ d) ** 2
            t = np.where((rr <= r * r) & (tc < t), tc, t)
    return t


def _cone_hit(O, f, A, d, alpha, s0, s1):
    c2 = math.cos(alpha) ** 2
    w = O - A; fd = f @ d; wd = w @ d
    a = fd * fd - c2; b = 2 * (fd * wd - c2 * (w @ f)); c = wd * wd - c2 * (w * w).sum(1)
    t = np.full(len(O), np.inf)
    if abs(a) > 1e-12:
        disc = b * b - 4 * a * c; ok = disc >= 0
        sq = np.sqrt(np.where(ok, disc, 0))
        for sgn in (-1, 1):
            tt = np.where(ok, (-b + sgn * sq) / (2 * a), np.inf)
            s = wd + tt * fd
            t = np.where(ok & (s >= s0) & (s <= s1) & (tt < t), tt, t)
    if abs(fd) > 1e-12:  # closed tip
        tc = (s0 - wd) / fd
        P = w + tc[:, None] * f
        rr = (P * P).sum(1) - (P @ d) ** 2
        t = np.where((rr <= (s0 * math.tan(alpha)) ** 2) & (tc < t), tc, t)
    return t


def _box_hit(O, f, b):
    lo = np.array([b[0], b[2], b[4]]); hi = np.array([b[1], b[3], b[5]])
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / f
        t1 = (lo - O) * inv; t2 = (hi - O) * inv
        tn = np.minimum(t1, t2); tf = np.maximum(t1, t2)
        for ax in range(3):
            if f[ax] == 0:
                inside = (O[:, ax] >= lo[ax]) & (O[:, ax] <= hi[ax])
                tn[:, ax] = np.where(inside, -np.inf, np.inf); tf[:, ax] = np.where(inside, np.inf, -np.inf)
    near = tn.max(1); far = tf.min(1)
    return np.where(near <= far, near, np.inf)


def hit(kind, p, O, f):
    p = np.asarray(p, float)
    if kind == "rod":
        return _cyl_hit(O, f, p[0:3], p[3:6], p[6])
    if kind == "disc":
        return _cyl_hit(O, f, np.array([p[0], p[1], p[2]]), np.array([p[0], p[1], p[3]]), p[4])
    if kind == "box":
        return _box_hit(O, f, p)
    if kind == "cone":
        d = dir_from(p[3], p[4])
        return _cone_hit(O, f, p[0:3], d, p[5], max(p[7], 1e-4), p[6])
    raise ValueError(kind)


class PrimJudge(Judge):
    def depth(self, prims, v):
        O, f = self.rays[v]
        zb = np.full(len(O), np.inf)
        for kind, p in prims:
            zb = np.minimum(zb, hit(kind, p, O, f))
        return zb.reshape(self.res, self.res)


def inside(kind, p, P):
    """Which points lie inside the primitive (the cone counts as solid here)."""
    p = np.asarray(p, float)
    if kind in ("rod", "disc"):
        a, b, r = ((p[0:3], p[3:6], p[6]) if kind == "rod" else
                   (np.array([p[0], p[1], p[2]]), np.array([p[0], p[1], p[3]]), p[4]))
        d = b - a; h = np.linalg.norm(d); d = d / max(h, 1e-12); w = P - a; s = w @ d
        return (s >= 0) & (s <= h) & ((w * w).sum(1) - s * s <= r * r)
    if kind == "box":
        return ((P[:, 0] >= p[0]) & (P[:, 0] <= p[1]) & (P[:, 1] >= p[2]) & (P[:, 1] <= p[3]) &
                (P[:, 2] >= p[4]) & (P[:, 2] <= p[5]))
    if kind == "cone":
        d = dir_from(p[3], p[4]); w = P - p[0:3]; s = w @ d
        return (s >= p[7]) & (s <= p[6]) & ((w * w).sum(1) - s * s <= (s * math.tan(p[5])) ** 2)
    return np.zeros(len(P), bool)


def residual_rods(prims, occ_pts, J, vs, min_vox=40, k=3):
    """Rods for hull voxels that no primitive covers and that fill outline pixels the model misses."""
    P = occ_pts
    cov = np.zeros(len(P), bool)
    for kind, p in prims:
        cov |= inside(kind, p, P)
    cand = ~cov
    votes = np.zeros(len(P), int)
    from hull_from_brief import basis, VIEWS
    c = np.array(J.frame["center"])
    for v in J.views:
        zb = J.depth(prims, v); miss = J.masks[f"{v}_mask"] & ~np.isfinite(zb)
        miss = ndimage.binary_dilation(miss)
        _, r, u = basis(*VIEWS[v]); Q = P - c
        col = np.floor(Q @ r / J.px + J.res / 2).astype(int); row = np.floor(J.res / 2 - Q @ u / J.px).astype(int)
        ok = (col >= 0) & (col < J.res) & (row >= 0) & (row < J.res)
        hitm = np.zeros(len(P), bool); hitm[ok] = miss[row[ok], col[ok]]
        votes += hitm
    sel = cand & (votes >= 2)
    if sel.sum() < min_vox:
        return []
    from scipy.spatial import cKDTree
    pts = P[sel]
    pairs = cKDTree(pts).query_pairs(vs * 1.8, output_type="ndarray")
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(pts)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    nc, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab, minlength=nc)
    out = []
    for ci in np.argsort(-sizes)[:k]:
        if sizes[ci] < min_vox:
            break
        Q = pts[lab == ci]; m = Q.mean(0)
        w, V = np.linalg.eigh(np.cov((Q - m).T)); ax = V[:, -1]
        s = (Q - m) @ ax; L = max(s.max() - s.min(), vs)
        rad = (Q - m) - np.outer(s, ax)
        r = max(min(math.sqrt(len(Q) * vs ** 3 / (math.pi * L)), float(np.sqrt((rad * rad).sum(1)).max())), vs)
        out.append(["rod", list(m + s.min() * ax) + list(m + s.max() * ax) + [r]])
    return out


def rdp(P, tol):
    if len(P) < 3:
        return [0, len(P) - 1]
    a, b = P[0], P[-1]; d = b - a; n = np.linalg.norm(d)
    if n < 1e-12:
        dist = np.linalg.norm(P - a, axis=1)
    else:
        dist = np.linalg.norm(np.cross(P - a, d / n), axis=1)
    i = int(np.argmax(dist))
    if dist[i] <= tol:
        return [0, len(P) - 1]
    left = rdp(P[: i + 1], tol); right = rdp(P[i:], tol)
    return left[:-1] + [i + k for k in right]


def skeleton_rods(rest, lo, vs, min_len_vox=8, tol=3.0):
    from skimage.morphology import skeletonize
    sk = skeletonize(rest).astype(bool)
    dt = ndimage.distance_transform_edt(np.pad(rest, 1))[1:-1, 1:-1, 1:-1]
    pts = np.argwhere(sk)
    if len(pts) == 0:
        return []
    idx = {tuple(p): i for i, p in enumerate(pts)}
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    nbr = [[idx[q] for o in offs if (q := (p[0] + o[0], p[1] + o[1], p[2] + o[2])) in idx] for p in map(tuple, pts)]
    deg = np.array([len(n) for n in nbr])
    nodes = set(np.where(deg != 2)[0])
    seen_edge = set(); paths = []
    for s in nodes:
        for nb in nbr[s]:
            if (s, nb) in seen_edge:
                continue
            path = [s, nb]; prev, cur = s, nb
            while cur not in nodes:
                nxt = [q for q in nbr[cur] if q != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]; path.append(cur)
                if len(path) > 100000:
                    break
            seen_edge.add((path[-1], path[-2])); seen_edge.add((s, nb))
            paths.append(path)
    rods = []
    for path in paths:
        P = pts[path].astype(float)
        if len(P) < min_len_vox:
            continue
        keep = rdp(P, tol)
        for i0, i1 in zip(keep[:-1], keep[1:]):
            if i1 - i0 + 1 < min_len_vox:
                continue
            seg = P[i0:i1 + 1]
            r = float(np.median([dt[tuple(q.astype(int))] for q in seg])) * vs
            a = lo + seg[0] * vs; b = lo + seg[-1] * vs
            rods.append(["rod", list(a) + list(b) + [max(r, 0.5 * vs)]])
    return rods


def base_part(occ, lo, vs, frame, top=False):
    """Bottom (or top) run of slices whose area stays near the widest end section: a plate, foot or seat.

    The run must be one solid piece (a single connected section that fills its disc or box) and thin
    against the object's height, so splayed legs, whose four sections keep the same area all the way up,
    are not taken for one tall disc."""
    area = occ.sum((0, 1)).astype(float)
    nz = np.nonzero(area)[0]
    if not len(nz):
        return None, 0
    h = nz[-1] - nz[0] + 1
    order = nz[::-1] if top else nz
    k0 = order[0]; amax = max(area[k] for k in order[:max(3, len(nz) // 8)])
    win = list(order[:max(3, len(nz) // 8)])
    start = next(i for i, k in enumerate(win) if area[k] >= 0.6 * amax)   # skip small pads or feet below a plate
    run = []
    for k in order[start:]:
        if area[k] < 0.6 * amax:
            break
        run.append(k)
    if not run or amax < 20 or len(run) > max(2, 0.3 * h):
        return None, k0
    ka, kb = min(run), max(run) + 1
    sec = occ[:, :, ka:kb].any(2)
    if ndimage.label(sec)[1] != 1:
        return None, k0
    ij = np.argwhere(sec)
    x0, y0 = ij.min(0); x1, y1 = ij.max(0) + 1
    fillbox = sec.sum() / ((x1 - x0) * (y1 - y0))
    c = ij.mean(0); r = math.sqrt(sec.sum() / math.pi) * vs
    dd = np.sqrt(((ij - c) ** 2).sum(1)) * vs; rmax = dd.max()
    # a thin spike of hull left over from a part seen above the plate (an arm, the shade) raises rmax:
    # still a round plate when nearly all of the section lies within the equal-area circle (practice lamp 4)
    roundish = r >= 0.8 * rmax or (dd <= 1.05 * r).mean() >= 0.97
    if fillbox <= 0.9 and not roundish:
        return None, k0          # neither a box nor a round plate
    z0 = lo[2] + (ka - 0.5) * vs; z1 = lo[2] + (kb - 0.5) * vs
    if fillbox > 0.9:
        return ["box", [lo[0] + (x0 - 0.5) * vs, lo[0] + (x1 - 0.5) * vs, lo[1] + (y0 - 0.5) * vs,
                        lo[1] + (y1 - 0.5) * vs, z0, z1]], (ka, kb)
    return ["disc", [lo[0] + c[0] * vs, lo[1] + c[1] * vs, z0, z1, r]], (ka, kb)


def steps_for(kind, p, px):
    """Per-parameter step scales (world units or radians)."""
    if kind == "rod":
        return [px] * 6 + [0.5 * px]
    if kind == "disc":
        return [px, px, px, px, px]
    if kind == "box":
        return [px] * 6
    if kind == "cone":
        L = max(p[6], 1e-3)
        return [px, px, px, px / L, px / L, px / L, px, px]
    return [px] * len(p)


def valid(kind, p, px):
    if kind == "rod":
        return p[6] > 0.25 * px and np.linalg.norm(np.subtract(p[3:6], p[0:3])) > px
    if kind == "disc":
        return p[4] > px and p[3] > p[2] + 0.25 * px
    if kind == "box":
        return all(p[2 * a] < p[2 * a + 1] - 0.25 * px for a in range(3))
    if kind == "cone":
        return 0.02 < p[5] < 1.45 and p[6] > p[7] + px and p[7] >= 0
    return True


def cyl_mesh(a, b, r, ng=40):
    from rodraster import rod_xsec
    d = b - a; X = rod_xsec(d, ng) * r
    V = np.vstack([a + X, b + X, a, b]).astype(np.float32); F = []
    for j in range(ng):
        k = (j + 1) % ng
        F += [(j, k, ng + j), (k, ng + k, ng + j), (2 * ng, k, j), (2 * ng + 1, ng + j, ng + k)]
    V = np.asarray(V); F = np.asarray(F, np.int32)
    # orient outward: flip if the signed volume is negative
    v = V[F]; vol = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum()
    if vol < 0:
        F = F[:, ::-1]
    return V, F


def box_mesh(b):
    from box_union_from_brief import union_mesh
    return union_mesh([b])


def prim_mesh(kind, p, wall):
    p = np.asarray(p, float)
    if kind == "rod":
        return cyl_mesh(p[0:3], p[3:6], p[6])
    if kind == "disc":
        return cyl_mesh(np.array([p[0], p[1], p[2]]), np.array([p[0], p[1], p[3]]), p[4], 96)
    if kind == "box":
        return box_mesh(list(p))
    if kind == "cone":
        from cone_part_from_brief import cone_mesh
        return cone_mesh(p[0:3], dir_from(p[3], p[4]), p[5], p[6], wall, False, s0=max(p[7], 1e-4))
    raise ValueError(kind)


def tidy_legs(prims, vs):
    """Seat-on-legs objects: make each floor rod one straight leg from the floor to the plate above it."""
    rods = [p for k, p in prims if k == "rod"]
    plates = [(k, p) for k, p in prims if k in ("disc", "box")]
    if not rods or not plates:
        return prims, "no legs"
    zfloor = min(min(r[2], r[5]) for r in rods)
    legs, rest = [], []
    for r in rods:
        a, b = np.array(r[0:3]), np.array(r[3:6])
        if b[2] < a[2]:
            a, b = b, a
        (legs if a[2] < zfloor + 3 * vs and b[2] - a[2] > 10 * vs else rest).append([a, b, r[6]])
    if len(legs) < 3:
        return prims, "fewer than 3 legs"
    rmed = float(np.median([l[2] for l in legs]))
    out_legs = []
    for a, b, r in legs:
        d = (b - a) / np.linalg.norm(b - a)
        # plate underside above this leg
        tops = [p[2] if k == "disc" else p[4] for k, p in plates]
        ztop = min([z for z in tops if z > b[2] - 6 * vs] or [b[2]])
        b2 = a + d * (ztop - a[2]) / max(d[2], 1e-6)
        out_legs.append([a, b2])
    keep = []
    for a, b, r in rest:
        if r < 1.5 * vs:
            continue                       # sliver fitted to outline noise
        # a fragment along a leg (both ends within 2 radii of its axis) is part of that leg
        along = False
        for la, lb in out_legs:
            d = (lb - la) / np.linalg.norm(lb - la)
            dist = lambda q: np.linalg.norm((q - la) - ((q - la) @ d) * d)
            if dist(a) < 2 * rmed + vs and dist(b) < 2 * rmed + vs:
                along = True; break
        if not along:
            keep.append(["rod", list(a) + list(b) + [r]])
    out = [[k, p] for k, p in prims if k != "rod"]
    out += [["rod", list(map(float, a)) + list(map(float, b)) + [rmed]] for a, b in out_legs] + keep
    return out, {"legs": len(out_legs), "radius": round(rmed, 5), "kept_rods": len(keep)}


def radial_legs(J, prims, n, vs, t_end):
    """Replace rods by n legs evenly spaced round the plate centre; fit (foot radius, top radius, phase,
    leg radius) by coordinate search on the judge."""
    plates = [(k, p) for k, p in prims if k in ("disc", "box")]
    rods = [p for k, p in prims if k == "rod"]
    if not plates or len(rods) < 2:
        return prims, None
    k, P = max(plates, key=lambda kp: kp[1][3] if kp[0] == "disc" else kp[1][5])
    if k == "disc":
        cx, cy, ztop = P[0], P[1], P[2]
    else:
        cx, cy, ztop = 0.5 * (P[0] + P[1]), 0.5 * (P[2] + P[3]), P[4]
    zf = min(min(r[2], r[5]) for r in rods)
    legs = [r for r in rods if min(r[2], r[5]) < zf + 3 * vs]
    # estimate from legs that reach most of the way up; short floor pieces are fragments of a leg
    long_ = [r for r in legs if max(r[2], r[5]) - zf > 0.5 * (ztop - zf)]
    est = long_ if len(long_) >= 2 else legs
    def ends(r):
        a, b = np.array(r[0:3]), np.array(r[3:6])
        return (a, b) if a[2] < b[2] else (b, a)
    rad0 = float(np.median([math.hypot(ends(r)[0][0] - cx, ends(r)[0][1] - cy) for r in est]))
    # drop posts and fragments whose foot is far from the ring of feet (a centre post, a stray piece)
    est = [r for r in est if abs(math.hypot(ends(r)[0][0] - cx, ends(r)[0][1] - cy) - rad0) < 0.3 * rad0] or est
    feet = [ends(r)[0] for r in est]; tops = [ends(r)[1] for r in est]
    rf = float(np.median([math.hypot(f[0] - cx, f[1] - cy) for f in feet]))
    lt = [ends(r) for r in est]
    # radius where each leg meets the plate (extrapolate along the leg)
    rt = float(np.median([math.hypot(*(a + (b - a) * (ztop - a[2]) / max(b[2] - a[2], 1e-6) - [cx, cy, 0])[:2]) for a, b in lt]))
    # phase: n-fold circular mean of the feet's angles, not the first foot's (a stray first rod sets it wrong)
    th = [math.atan2(f[1] - cy, f[0] - cx) for f in feet]
    ph = float(math.atan2(sum(math.sin(n * t) for t in th), sum(math.cos(n * t) for t in th)) / n)
    rr = float(np.median([r[6] for r in est]))
    # keep plates and the rods that run mostly sideways off the floor (stretchers, rings, braces);
    # steep rods off the floor are pieces of a leg, which the new legs replace
    leg_ids = {id(r) for r in legs}
    def sideways(r):
        return abs(r[5] - r[2]) < 0.5 * math.dist(r[0:3], r[3:6])
    others = [[kk, pp] for kk, pp in prims if kk != "rod" or (id(pp) not in leg_ids and sideways(pp))]
    def build(q):
        rf_, rt_, ph_, r_, dx, dy = q
        out = list(others)
        for i in range(n):
            t = ph_ + 2 * math.pi * i / n
            out.append(["rod", [cx + dx + rf_ * math.cos(t), cy + dy + rf_ * math.sin(t), zf,
                                cx + dx + rt_ * math.cos(t), cy + dy + rt_ * math.sin(t), ztop, r_]])
        return out
    # thin legs: a 0.4 px shift flips a whole pixel column along the leg, so the centre is searched too
    q = [rf, rt, ph, rr, 0.0, 0.0]; cur = J.cost(build(q)); c_free = J.cost(prims)
    steps = [2 * J.px, 2 * J.px, 0.02, 0.5 * J.px, J.px, J.px]
    for _ in range(8):
        for i in range(6):
            for sgn in (1, -1):
                while time.time() < t_end:
                    qq = list(q); qq[i] += sgn * steps[i]
                    if qq[3] <= 0.25 * J.px or qq[0] <= 0 or qq[1] < 0:
                        break
                    c = J.cost(build(qq))
                    if c < cur:
                        q, cur = qq, c
                    else:
                        break
        steps = [s_ / 2 for s_ in steps]
    note = {"n": n, "foot_r": round(q[0], 4), "top_r": round(q[1], 4), "phase": round(q[2], 4), "r": round(q[3], 5),
            "shift": [round(q[4], 5), round(q[5], 5)], "cost": cur, "cost_free_rods": c_free}
    # a leg count that doesn't match the object, or legs estimated from crooked fragments, can end far worse
    # than the free rods it replaces; keep the free rods then
    if cur >= c_free:
        note["kept"] = "free rods"; return prims, note
    return build(q), note


def radial_rungs(J, prims, vs, t_end):
    """Stools with stretchers: replace the sideways rods by rings of straight rungs joining neighbouring legs at
    one height per ring, and fit each ring's height and one shared rung radius (a free-rod fit leaves rungs
    missing, crooked or at the wrong height)."""
    rods = [p for k, p in prims if k == "rod"]
    if len(rods) < 4:
        return prims, None
    zlo = min(min(r[2], r[5]) for r in rods); zhi = max(max(r[2], r[5]) for r in rods)
    def ends(r):
        a, b = np.array(r[0:3]), np.array(r[3:6])
        return (a, b) if a[2] < b[2] else (b, a)
    legs = [r for r in rods if abs(r[5] - r[2]) > 0.5 * (zhi - zlo)]
    side = [r for r in rods if abs(r[5] - r[2]) < 0.5 * math.dist(r[0:3], r[3:6])]
    if len(legs) < 3 or not side:
        return prims, {"rungs": "no legs or no stretchers"}
    cx = float(np.mean([ends(r)[0][0] for r in legs])); cy = float(np.mean([ends(r)[0][1] for r in legs]))
    legs.sort(key=lambda r: math.atan2(ends(r)[0][1] - cy, ends(r)[0][0] - cx))
    zs = sorted(0.5 * (r[2] + r[5]) for r in side)
    gaps = np.diff(zs) if len(zs) > 1 else np.array([0.0])
    levels = [float(np.median(zs))]
    if len(zs) > 1 and gaps.max() > 6 * vs:
        k = int(np.argmax(gaps)) + 1
        levels = [float(np.median(g)) for g in (zs[:k], zs[k:]) if len(g) >= 2]   # a lone sideways rod is no ring
        if not levels:
            levels = [float(np.median(zs))]
    rr = float(np.median([r[6] for r in side]))
    keep = [[k, p] for k, p in prims if k != "rod" or not any(p is r for r in side)]
    def at(r, z):
        a, b = ends(r); t = (z - a[2]) / max(b[2] - a[2], 1e-9)
        return a + (b - a) * t
    def build(q):
        out = list(keep); n = len(legs)
        for z in q[:-1]:
            for i in range(n):
                p0, p1 = at(legs[i], z), at(legs[(i + 1) % n], z)
                out.append(["rod", [*map(float, p0), *map(float, p1), q[-1]]])
        return out
    q = levels + [rr]; cur = J.cost(build(q)); c_free = J.cost(prims)
    steps = [2 * J.px] * len(levels) + [0.5 * J.px]
    for _ in range(6):
        for i in range(len(q)):
            for sgn in (1, -1):
                while time.time() < t_end:
                    qq = list(q); qq[i] += sgn * steps[i]
                    if qq[-1] <= 0.25 * J.px:
                        break
                    c = J.cost(build(qq))
                    if c < cur:
                        q, cur = qq, c
                    else:
                        break
        steps = [s_ / 2 for s_ in steps]
    note = {"levels": [round(z, 4) for z in q[:-1]], "r": round(q[-1], 5), "cost": cur, "cost_free_rods": c_free}
    if cur >= c_free:
        note["kept"] = "free rods"; return prims, note
    return build(q), note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--drop-shade-rods", action="store_true",
                    help="drop rods lying mostly inside the shade cone (hull left in its mouth); can drop real arm "
                         "ends too, so shade_refine_from_brief --clean-rods, which checks each drop by rendering, is safer")
    ap.add_argument("--cone", default="", help="cone_part_from_brief log (JSON line) with apex/axis/half_angle_deg/length/tip_cut")
    ap.add_argument("--sub", type=int, default=None, help="voxels per pixel; default 2 at 256 px and 1 at 512 px")
    ap.add_argument("--wall", type=float, default=0.002)
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--open-r", type=int, default=2, help="opening radius (voxels) before skeletonising")
    ap.add_argument("--min-part", type=int, default=300, help="drop leftover pieces smaller than this (voxels)")
    ap.add_argument("--rdp", type=float, default=3.0, help="straight-run tolerance along a skeleton branch (voxels)")
    ap.add_argument("--steps", default="4,2,1,0.5")
    ap.add_argument("--sweeps", type=int, default=4)
    ap.add_argument("--time", type=float, default=1500)
    ap.add_argument("--init", default="", help="start from a previous --log's prims")
    ap.add_argument("--log", default="")
    ap.add_argument("--legs", action="store_true",
                    help="tidy legs before the search: rods standing on the floor run up to the plate above them, "
                         "short rods lying along a leg are merged into it, thin slivers are dropped, legs share one radius")
    ap.add_argument("--radial-rungs", action="store_true",
                    help="after the legs: replace sideways rods by rings of rungs between neighbouring legs, fitting "
                         "each ring's height and one rung radius (stools with stretchers)")
    ap.add_argument("--radial-legs", type=int, default=0,
                    help="N legs set evenly round the plate's axis (stools): replace every rod by N equal legs "
                         "and fit foot radius, top radius, phase and thickness only, then stop")
    ap.add_argument("--add", type=int, default=1, help="add rods for uncovered hull parts that fill missed outline pixels")
    a = ap.parse_args()
    t0 = time.time()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    J = PrimJudge(frame, masks, ref, ["front", "right", "top", "iso"])
    if a.sub is None:
        a.sub = min(2, max(1, 512 // masks["front_mask"].shape[0]))
    occ_h, lo, vs = carve(frame, masks, a.sub)
    occ_pts = np.argwhere(occ_h) * vs + lo
    if a.init:
        prims = [list(x) for x in json.load(open(a.init))["prims"]]
    else:
        occ = occ_h
        prims = []
        n = occ.shape
        G = np.stack(np.meshgrid(*[lo[i] + vs * np.arange(n[i]) for i in range(3)], indexing="ij"), -1)
        if a.cone:
            cl = json.loads(open(a.cone).read().strip().splitlines()[0])
            A = np.array(cl["apex"]); d = np.array(cl["axis"]); d /= np.linalg.norm(d)
            al = math.radians(cl["half_angle_deg"]); L = cl["length"]; s0 = cl.get("tip_cut", 0.0)
            th = math.acos(np.clip(d[2], -1, 1)); ph = math.atan2(d[1], d[0])
            prims.append(["cone", list(A) + [th, ph, al, L, s0]])
            Q = G - A; s = Q @ d; rr = np.sqrt(np.maximum((Q * Q).sum(-1) - s * s, 0))
            inside = (s >= -2 * vs) & (s <= L + 2 * vs) & (rr <= s * math.tan(al) + 2 * vs)
            occ = occ & ~inside
        k = 0
        if not a.no_base:
            for top in (False, True):
                bp, kk = base_part(occ, lo, vs, frame, top)
                if bp is not None:
                    prims.append(bp); occ = occ.copy(); occ[:, :, kk[0]:kk[1]] = False
        # thin hull slivers (ghost volume left around a cut-out shade) vanish under an opening; rods do not
        if a.open_r > 0:
            g = np.arange(-a.open_r, a.open_r + 1)
            X_, Y_, Z_ = np.meshgrid(g, g, g, indexing="ij")
            occ = ndimage.binary_opening(occ, structure=(X_ ** 2 + Y_ ** 2 + Z_ ** 2 <= a.open_r ** 2))
        lab, nl = ndimage.label(occ)
        if nl:
            sizes = ndimage.sum(occ, lab, range(1, nl + 1))
            occ = np.isin(lab, [i + 1 for i, s_ in enumerate(sizes) if s_ >= a.min_part])
        prims += skeleton_rods(occ, lo, vs, tol=a.rdp)
    legs_note = None
    if a.legs:
        prims, legs_note = tidy_legs(prims, vs)
    if a.radial_legs:
        prims, legs_note = radial_legs(J, prims, a.radial_legs, vs, t0 + a.time)
        a.sweeps = 0; a.add = 0
    if a.radial_rungs:
        prims, rung_note = radial_rungs(J, prims, vs, t0 + a.time)
        legs_note = {"legs": legs_note, "rungs": rung_note}
        a.sweeps = 0; a.add = 0
    c0, per0 = J.cost(prims, True); cur = c0
    log = {"init": [p[0] for p in prims], "cost_init": c0, "per_init": per0, "moves": 0, "legs": legs_note}
    print(json.dumps({"init_prims": len(prims), "cost": c0, "secs": round(time.time() - t0)}), flush=True)
    mults = [float(s) for s in a.steps.split(",")]
    for sweep in range(a.sweeps):
        improved = False
        if a.add:
            for rod in residual_rods(prims, occ_pts, J, vs):
                trial = prims + [rod]; c = J.cost(trial)
                if c < cur:
                    prims = trial; cur = c; improved = True; log.setdefault("added", []).append(sweep)
        i = 0
        while i < len(prims) and len(prims) > 1:
            trial = prims[:i] + prims[i + 1:]
            c = J.cost(trial)
            if c < cur:
                prims = trial; cur = c; improved = True; log["moves"] += 1
            else:
                i += 1
        for m in mults:
            for pi in range(len(prims)):
                kind, p = prims[pi]
                sc = steps_for(kind, p, J.px)
                for k in range(len(p)):
                    for sgn in (1, -1):
                        while time.time() - t0 < a.time:
                            q = list(prims[pi][1]); q[k] += sgn * m * sc[k]
                            if not valid(kind, q, J.px):
                                break
                            trial = prims[:pi] + [[kind, q]] + prims[pi + 1:]
                            c = J.cost(trial)
                            if c < cur:
                                prims = trial; cur = c; improved = True; log["moves"] += 1
                            else:
                                break
        log[f"cost_sweep{sweep}"] = cur
        print(json.dumps({"sweep": sweep, "cost": cur, "prims": len(prims), "secs": round(time.time() - t0)}), flush=True)
        if not improved or time.time() - t0 > a.time:
            break
    if a.drop_shade_rods:
        # hull material the shade cut-out missed (a shell hugging the cone, a plug across its mouth) turns into
        # short rods that the outline-and-edge judge keeps; seen through the mouth they are junk. Drop rods lying
        # mostly within the shade's own radius from a tenth of its length to just past the rim
        cones = [p for k, p in prims if k == "cone"]
        if cones:
            kept, nd = [], 0
            for kind, p in prims:
                if kind == "rod":
                    ar, br = np.array(p[0:3]), np.array(p[3:6])
                    Pr = np.array([ar + (br - ar) * t for t in np.linspace(0, 1, 9)])
                    hit = np.zeros(9, bool)
                    for cp in cones:
                        dd = dir_from(cp[3], cp[4]); w = Pr - np.array(cp[0:3]); s_ = w @ dd
                        rr = np.sqrt(np.maximum((w * w).sum(1) - s_ * s_, 0))
                        hit |= ((s_ >= 0.1 * cp[6]) & (s_ <= 1.15 * cp[6])
                                & (rr <= np.clip(s_, 0, cp[6]) * math.tan(cp[5]) + max(0.01, 2 * p[6])))
                    if hit.mean() >= 0.6:
                        nd += 1; continue
                kept.append([kind, p])
            prims = kept; log["shade_rods_dropped"] = nd
    cf, perf = J.cost(prims, True)
    log.update({"cost": cf, "per": perf, "secs": round(time.time() - t0),
                "prims": [[k, [round(float(x), 6) for x in p]] for k, p in prims]})
    Vs, Fs, off = [], [], 0
    for kind, p in prims:
        V, F = prim_mesh(kind, p, a.wall)
        Vs.append(V); Fs.append(F + off); off += len(V)
    V = np.concatenate(Vs).astype(np.float32); F = np.concatenate(Fs).astype(np.int32)
    data = base64.b64encode(zlib.compress(V.tobytes() + F.tobytes(), 9)).decode()
    src = PROGRAM.format(nv=len(V), nf=len(F), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes (no ground truth used).",
        "Union of exact primitives (rods, disc, open cone, boxes) fitted to the brief's outlines and depth-edge lines (prim_union_from_brief); no ground truth used.")
    open(a.out, "w").write(src)
    if a.log:
        json.dump(log, open(a.log, "w"), indent=1)
    print(json.dumps({k: log[k] for k in ("cost_init", "cost", "per", "secs", "moves")} | {"kinds": [p[0] for p in prims]}))


if __name__ == "__main__":
    sys.exit(main())
