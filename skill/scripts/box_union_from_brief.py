"""Fit a union of axis-aligned boxes to the brief: for parts built from blocks (monitors seen from
behind, cabinets, desks, stands) where the visual hull keeps phantom slabs no view can carve.

1. carve the visual hull (or load an occupancy from another tool with --occ);
2. split it into boxes: grow a box from the deepest uncovered voxel while each new slab stays
   >= --fill full, repeat until the boxes cover all but --leftover of the voxels;
3. ray-cast the boxes exactly in all four views and score them against the brief: silhouette
   pixels missed or added, plus the depth-edge lines (the rig darkens pixels where depth jumps by
   more than 2% of the diagonal), as in edge_regions_from_brief;
4. move each box face in steps of 8, 4, 2, 1 and 0.5 pixels, and try dropping each box, keeping
   any change that lowers that cost;
5. write the exact union (crisp faces, no inner faces) as a Blender program.

No ground truth is read.

    python box_union_from_brief.py --id ID --out out.py [--occ X_occ.npz] [--max-boxes 12]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import zlib

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM, VIEWS, basis, carve  # noqa: E402


def load_gray(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("L"), np.float32) / 255.0


def ref_edges(g, m):
    big = ndimage.grey_dilation(np.where(m, g, 0), size=3)
    return m & (g < 0.72 * big)


def decompose(occ, fill=0.97, leftover=0.01, max_boxes=12, min_vox=27):
    """Greedy boxes (index space, half-open) covering the occupancy."""
    covered = np.zeros_like(occ)
    boxes = []
    total = occ.sum()
    n = np.array(occ.shape)
    for _ in range(max_boxes * 4):
        rem = occ & ~covered
        if rem.sum() <= leftover * total or len(boxes) >= max_boxes:
            break
        # seed in the middle of the biggest uncovered region (not in slivers left beside earlier boxes)
        dt = ndimage.distance_transform_edt(np.pad(rem, 1))[1:-1, 1:-1, 1:-1]
        s = np.unravel_index(np.argmax(dt), occ.shape)
        b = [s[0], s[0] + 1, s[1], s[1] + 1, s[2], s[2] + 1]
        grew = True
        while grew:
            grew = False
            for ax in range(3):
                for side in (0, 1):
                    nb = list(b)
                    if side == 0:
                        if nb[2 * ax] == 0:
                            continue
                        nb[2 * ax] -= 1
                        sl = [slice(nb[0], nb[1]), slice(nb[2], nb[3]), slice(nb[4], nb[5])]
                        sl[ax] = slice(nb[2 * ax], nb[2 * ax] + 1)
                    else:
                        if nb[2 * ax + 1] >= n[ax]:
                            continue
                        nb[2 * ax + 1] += 1
                        sl = [slice(nb[0], nb[1]), slice(nb[2], nb[3]), slice(nb[4], nb[5])]
                        sl[ax] = slice(nb[2 * ax + 1] - 1, nb[2 * ax + 1])
                    if occ[tuple(sl)].mean() >= fill:
                        b = nb; grew = True
        sl = (slice(b[0], b[1]), slice(b[2], b[3]), slice(b[4], b[5]))
        new_cov = (occ[sl] & ~covered[sl]).sum()
        covered[sl] = True
        if (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]) >= min_vox and new_cov > 0.002 * total:
            boxes.append(b)
    return boxes


class Judge:
    def __init__(self, frame, masks, ref, views):
        self.frame = frame; self.masks = masks; self.views = views
        self.res = masks["front_mask"].shape[0]; res = self.res
        self.px = frame["view_width"] / res; self.jump = 0.02 * frame["diag"]
        c = np.array(frame["center"]); self.rays = {}
        k = (np.arange(res) + 0.5 - res / 2) * self.px
        for v in views:
            f, r, u = basis(*VIEWS[v])
            O = c + k[None, :, None] * r + (-k)[:, None, None] * u  # rows go down
            self.rays[v] = (O.reshape(-1, 3), f)
        inner = {v: ndimage.binary_erosion(masks[f"{v}_mask"], iterations=2) for v in views}
        self.inner = inner
        self.raw = {v: ref_edges(load_gray(os.path.join(ref, f"view_{v}.png")), masks[f"{v}_mask"]) & inner[v]
                    for v in views}
        self.rawd = {v: ndimage.binary_dilation(self.raw[v], iterations=2) for v in views}

    def line_coords(self, ax, min_px=4):
        """World coordinates along axis ax of the brief's straight depth-edge lines, from the views that show
        that axis across the image (rows or columns), as centres of pixels where a line runs."""
        if not hasattr(self, "_lc"):
            self._lc = {}
        if ax in self._lc:
            return self._lc[ax]
        c = np.array(self.frame["center"]); out = set()
        for v in self.views:
            if v == "iso":
                continue
            f, r, u = basis(*VIEWS[v])
            raw = self.raw[v]
            for vec, prof, sgn in ((r, raw.sum(0), 1.0), (u, raw.sum(1), -1.0)):
                if abs(abs(vec[ax]) - 1) > 1e-6:
                    continue
                for i in np.nonzero(prof >= min_px)[0]:
                    # a line pixel lies on the outer side of the jump: try both pixel edges
                    k0 = (i + 0.5 - self.res / 2) * self.px * sgn
                    for dk in (-0.5, 0.5):
                        out.add(round(float(c[ax] + vec[ax] * (k0 + dk * self.px)), 6))
        self._lc[ax] = sorted(out)
        return self._lc[ax]

    def depth(self, boxes, v):
        O, f = self.rays[v]
        zb = np.full(len(O), np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / f
            for b in boxes:
                lo = np.array([b[0], b[2], b[4]]); hi = np.array([b[1], b[3], b[5]])
                t1 = (lo - O) * inv; t2 = (hi - O) * inv
                tn = np.minimum(t1, t2); tf = np.maximum(t1, t2)
                for ax in range(3):
                    if f[ax] == 0:
                        inside = (O[:, ax] >= lo[ax]) & (O[:, ax] <= hi[ax])
                        tn[:, ax] = np.where(inside, -np.inf, np.inf); tf[:, ax] = np.where(inside, np.inf, -np.inf)
                near = tn.max(1); far = tf.min(1)
                hit = near <= far
                zb = np.where(hit & (near < zb), near, zb)
        return zb.reshape(self.res, self.res)

    def cost(self, boxes, detail=False):
        res = self.res; tot_s = 0; tot_e = 0; per = {}
        for v in self.views:
            zb = self.depth(boxes, v); m = self.masks[f"{v}_mask"]; mm = np.isfinite(zb)
            s = int((m ^ mm).sum())
            zf = np.where(m & mm, zb, np.nan)
            st = np.zeros((res, res), bool)
            with np.errstate(invalid="ignore"):
                for dr, dc in ((0, 1), (1, 0)):
                    ss = np.abs(zf[: res - dr, : res - dc] - zf[dr:, dc:]) > self.jump
                    st[: res - dr, : res - dc] |= ss; st[dr:, dc:] |= ss
            st &= self.inner[v]
            e = int((st & ~self.rawd[v]).sum()) + int((self.raw[v] & ~ndimage.binary_dilation(st, iterations=2)).sum())
            tot_s += s; tot_e += e; per[v] = {"sil": s, "edge": e}
        c = 2 * tot_s + tot_e
        return (c, per) if detail else c


def union_mesh(boxes):
    xs = [np.unique(np.concatenate([[b[2 * a], b[2 * a + 1]] for b in boxes])) for a in range(3)]
    n = [len(x) - 1 for x in xs]
    cell = np.zeros(n, bool)
    for b in boxes:
        i = [np.searchsorted(xs[a], b[2 * a]) for a in range(3)]
        j = [np.searchsorted(xs[a], b[2 * a + 1]) for a in range(3)]
        cell[i[0]:j[0], i[1]:j[1], i[2]:j[2]] = True
    g = np.pad(cell, 1)
    V = []; F = []; vid = {}

    def vert(ix, iy, iz):
        key = (ix, iy, iz)
        if key not in vid:
            vid[key] = len(V); V.append((xs[0][ix], xs[1][iy], xs[2][iz]))
        return vid[key]
    for ax in range(3):
        d = np.diff(g.astype(np.int8), axis=ax)  # +1: empty->full along +ax (face looks -ax); -1: full->empty
        for idx in np.argwhere(d != 0):
            sgn = d[tuple(idx)]
            p = list(idx - 1); p[ax] += 1  # grid-plane index along ax
            o1, o2 = [a for a in range(3) if a != ax]
            corners = []
            for a1, a2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
                q = list(p); q[o1] += a1; q[o2] += a2
                corners.append(vert(*q))
            # right-handed (o1, o2, ax): counter-clockwise in o1,o2 looks along +ax
            cyclic = (o1, o2, ax) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
            if (sgn < 0) == cyclic:
                F += [(corners[0], corners[1], corners[2]), (corners[0], corners[2], corners[3])]
            else:
                F += [(corners[0], corners[2], corners[1]), (corners[0], corners[3], corners[2])]
    V = np.array(V, np.float32); F = np.array(F, np.int32)
    return V, F


def seed_bands(frame, masks, min_rows=3, max_bands=8):
    """Stacked boxes read off the straight views: group the rows where the front view's x extent and the
    right view's y extent stay the same; runs shorter than min_rows (handles, lips) take the extents of the
    run before them. For case furniture whose top, carcass and plinth differ by only a few pixels, which
    the voxel decomposition merges. Returns world boxes, or None when the rows do not stack into few bands."""
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    cx, cy, cz = frame["center"]
    F, R = masks["front_mask"], masks["right_mask"]
    rows = [r for r in range(res) if F[r].any() and R[r].any()]
    if not rows:
        return None
    ext = {}
    for r in rows:
        fx = np.nonzero(F[r])[0]; ry = np.nonzero(R[r])[0]
        ext[r] = (int(fx.min()), int(fx.max()), int(ry.min()), int(ry.max()))
    def runs(e):
        out = []
        for r in rows:
            if out and e[r] == out[-1][2] and r == out[-1][1] + 1:
                out[-1][1] = r
            else:
                out.append([r, r, e[r]])
        return out
    rs = runs(ext)
    for k, (r0, r1, e) in enumerate(rs):
        if r1 - r0 + 1 < min_rows:
            nb = rs[k - 1][2] if k > 0 else (rs[k + 1][2] if k + 1 < len(rs) else e)
            for r in range(r0, r1 + 1):
                ext[r] = nb
    rs = runs(ext)
    if len(rs) > max_bands:
        return None
    boxes = []
    for r0, r1, (c0, c1, d0, d1) in rs:
        boxes.append([cx + (c0 - res / 2) * px, cx + (c1 + 1 - res / 2) * px,
                      cy + (d0 - res / 2) * px, cy + (d1 + 1 - res / 2) * px,
                      cz - (r1 + 1 - res / 2) * px, cz - (r0 - res / 2) * px])
    return boxes


def apron_prior(boxes, t, frame):
    """Replace each block that hangs under a wider top (footprint inside the top's, touching its underside,
    clear of the floor) by four boards of thickness t on its outline. The outline is made symmetric about
    the centre of the boxes that stand on the floor (the legs): each side takes the seen side's setback."""
    zmin = min(b[4] for b in boxes); zmax = max(b[5] for b in boxes); H = zmax - zmin
    legs = [b for b in boxes if b[4] < zmin + 0.02 * H and b[5] - b[4] > 0.3 * H]
    if len(legs) < 3:
        return boxes, "no legs"
    cx = np.mean([0.5 * (b[0] + b[1]) for b in legs]); cy = np.mean([0.5 * (b[2] + b[3]) for b in legs])
    out, notes = [], []
    for b in boxes:
        tops = [T for T in boxes if T is not b and T[0] <= b[0] + 1e-4 and T[1] >= b[1] - 1e-4
                and T[2] <= b[2] + 1e-4 and T[3] >= b[3] - 1e-4 and T[4] <= b[5] + 1e-4 and b[5] <= T[5] + 1e-4 and b[4] < T[4]
                and (T[1] - T[0]) * (T[3] - T[2]) > (b[1] - b[0]) * (b[3] - b[2])]
        if not tops or b[4] < zmin + 0.3 * H or b in legs:
            out.append(b); continue
        T = tops[0]
        # each axis: half-width = the smaller of the two sides (the side a hull cannot see overreaches)
        hx = min(cx - b[0], b[1] - cx); hy = min(cy - b[2], b[3] - cy)
        x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
        z0, z1 = b[4], T[4]
        if x1 - x0 < 3 * t or y1 - y0 < 3 * t or z1 - z0 <= 0:
            out.append(b); continue
        out += [[x0, x1, y0, y0 + t, z0, z1], [x0, x1, y1 - t, y1, z0, z1],
                [x0, x0 + t, y0 + t, y1 - t, z0, z1], [x1 - t, x1, y0 + t, y1 - t, z0, z1]]
        notes.append([round(v, 4) for v in (x0, x1, y0, y1, z0, z1)])
    return out, notes


def snap_bbox(boxes, frame, tol, masks):
    """The brief states the exact bounding box; outline fits land up to a pixel off it, and a
    face 1-3 mm off fails the face-on depth over the whole face. Snap each face near the box
    onto it, one at a time, and keep a snap only if the rig-exact outlines (fastrig) do not get
    worse: a top board inset from the sides must not be pulled out to the sides' extent."""
    from fastrig import render_views
    lo, hi = frame["bbox_min"], frame["bbox_max"]

    def xor(bs):
        V, F = union_mesh(bs)
        R = render_views(V, F, frame)
        return sum(int((R[v][0] ^ masks[v + "_mask"].astype(bool)).sum()) for v in R)
    out = [list(b) for b in boxes]; cur = xor(out); n = 0
    for bi in range(len(out)):
        for ax in range(3):
            for k, target in ((2 * ax, lo[ax]), (2 * ax + 1, hi[ax])):
                if abs(out[bi][k] - target) < tol and out[bi][k] != target:
                    trial = [list(b) for b in out]; trial[bi][k] = target
                    c = xor(trial)
                    if c <= cur:
                        out, cur = trial, c; n += 1
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--occ", default="", help="start from this occupancy (_occ.npz) instead of the plain hull")
    ap.add_argument("--sub", type=int, default=2)
    ap.add_argument("--fill", type=float, default=0.97)
    ap.add_argument("--leftover", type=float, default=0.002,
                    help="stop adding seed boxes when this share of the hull is left; 0.01 dropped a monitor neck (held-out .729 to .975 at 0.002)")
    ap.add_argument("--max-boxes", type=int, default=12)
    ap.add_argument("--steps", default="8,4,2,1,0.5", help="face moves, in pixels")
    ap.add_argument("--sweeps", type=int, default=4)
    ap.add_argument("--time", type=float, default=1500, help="seconds of search")
    ap.add_argument("--views", default="front,right,top,iso")
    ap.add_argument("--bbox-snap", type=float, default=1.5,
                    help="move box faces within this many pixels of the brief's exact bounding box onto it (0 = off)")
    ap.add_argument("--apron-prior", type=float, default=0.0,
                    help="board thickness: turn a solid block hung under a wider top into a ring of boards "
                         "(no view sees under a table top, so the hull fills it; real aprons are hollow), "
                         "mirrored about the legs' centre so the hidden sides match the seen ones")
    ap.add_argument("--seed-bands", action="store_true",
                    help="start from boxes stacked by the rows where the front and right outlines keep their width "
                         "(case furniture: top, carcass and plinth a few pixels apart), plus boxes for what they miss")
    ap.add_argument("--line-jumps", action="store_true",
                    help="also try moving each box face straight onto the brief's depth-edge lines (faces hidden "
                         "inside the outline, like a hub narrower than the base under it)")
    ap.add_argument("--init", default="", help="start from the box_list of an earlier log instead of a fresh decomposition")
    a = ap.parse_args()
    t0 = time.time()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    if a.occ:
        z = np.load(a.occ); occ, lo, vs = z["occ"], z["lo"], float(z["vs"])
    else:
        occ, lo, vs = carve(frame, masks, a.sub)
    if a.init:
        boxes = [list(b) for b in json.load(open(a.init))["box_list"]]
    else:
        boxes = seed_bands(frame, masks) if a.seed_bands else None
        if boxes:
            # what the bands miss (handles, knobs) gets ordinary boxes
            P = np.argwhere(occ) * vs + lo
            inb = np.zeros(len(P), bool)
            for b in boxes:
                inb |= ((P[:, 0] >= b[0]) & (P[:, 0] <= b[1]) & (P[:, 1] >= b[2]) & (P[:, 1] <= b[3])
                        & (P[:, 2] >= b[4]) & (P[:, 2] <= b[5]))
            rest = np.zeros_like(occ); rest[tuple(np.argwhere(occ)[~inb].T)] = True
            rest = ndimage.binary_opening(rest)
            if rest.sum() > 27:
                ib = decompose(rest, a.fill, 0.05, max(1, a.max_boxes - len(boxes)))
                boxes += [[lo[ax] + (b[2 * ax + s] - 0.5) * vs for ax in range(3) for s in (0, 1)] for b in ib]
        else:
            ib = decompose(occ, a.fill, a.leftover, a.max_boxes)
            boxes = [[lo[ax] + (b[2 * ax + s] - 0.5) * vs for ax in range(3) for s in (0, 1)] for b in ib]
    J = Judge(frame, masks, ref, a.views.split(","))
    c0, per0 = J.cost(boxes, True)
    cur = c0; log = {"boxes_init": len(boxes), "cost_init": c0, "per_init": per0, "moves": 0}
    steps = [float(s) * J.px for s in a.steps.split(",")]
    for sweep in range(a.sweeps):
        improved = False
        # try dropping each box
        i = 0
        while i < len(boxes) and len(boxes) > 1:
            trial = boxes[:i] + boxes[i + 1:]
            c = J.cost(trial)
            if c < cur:
                boxes = trial; cur = c; improved = True; log["moves"] += 1
            else:
                i += 1
        # try dropping pairs: two boxes that shadow each other in every view (stacked behind a third) each
        # look necessary alone, but together they can be a phantom ledge that only the depth edges reject
        dropped = True
        while dropped and len(boxes) > 2:
            dropped = False
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    trial = [b for k, b in enumerate(boxes) if k not in (i, j)]
                    c = J.cost(trial)
                    if c < cur:
                        boxes = trial; cur = c; improved = True; log["moves"] += 1; dropped = True
                        break
                if dropped:
                    break
        # jump moves: put a box face straight onto a depth-edge line of the brief. A face hidden inside the
        # silhouette (a stand's hub set back within a wide base) gets no pull from the outline and only a few
        # pixels of pull per step from the lines, so small steps stall before reaching it
        if a.line_jumps:
            for bi in range(len(boxes)):
                for k in range(6):
                    ax = k // 2
                    best = None
                    for val in J.line_coords(ax):
                        if abs(val - boxes[bi][k]) < 0.75 * J.px:
                            continue
                        trial = [list(b) for b in boxes]; trial[bi][k] = val
                        if trial[bi][2 * ax] >= trial[bi][2 * ax + 1] - 0.25 * J.px:
                            continue
                        c = J.cost(trial)
                        if c < cur and (best is None or c < best[0]):
                            best = (c, trial)
                    if best is not None:
                        cur, boxes = best; improved = True; log["moves"] += 1; log["jumps"] = log.get("jumps", 0) + 1
        for st in steps:
            for bi in range(len(boxes)):
                for k in range(6):
                    for sgn in (1, -1):
                        for grouped in (False, True):
                            while True:
                                if time.time() - t0 > a.time:
                                    break
                                # grouped: move every face on this axis lying at the same coordinate, so two
                                # boxes that share a plane (a neck top flush with a cap) can move together
                                val = boxes[bi][k]; ax = k // 2
                                trial = [list(b) for b in boxes]
                                for bj, b in enumerate(trial):
                                    for kk in (2 * ax, 2 * ax + 1):
                                        if (bj == bi and kk == k) or (grouped and abs(b[kk] - val) < 0.5 * J.px):
                                            b[kk] += sgn * st
                                if any(b[2 * x] >= b[2 * x + 1] - 0.25 * J.px for b in trial for x in range(3)):
                                    break
                                if grouped and sum(abs(b[kk] - val) < 0.5 * J.px for b in boxes
                                                   for kk in (2 * ax, 2 * ax + 1)) < 2:
                                    break
                                c = J.cost(trial)
                                if c < cur:
                                    boxes = trial; cur = c; improved = True; log["moves"] += 1
                                else:
                                    break
        if not improved or time.time() - t0 > a.time:
            break
        log[f"cost_sweep{sweep}"] = cur
    if a.bbox_snap > 0:
        boxes, log["bbox_snapped"] = snap_bbox(boxes, frame, a.bbox_snap * J.px, masks)
    if a.apron_prior > 0:
        boxes, log["apron"] = apron_prior(boxes, a.apron_prior, frame)
    cf, perf = J.cost(boxes, True)
    log.update({"boxes": len(boxes), "cost": cf, "per": perf, "secs": round(time.time() - t0),
                "box_list": [[round(x, 4) for x in b] for b in boxes]})
    V, F = union_mesh(boxes)
    data = base64.b64encode(zlib.compress(V.tobytes() + F.tobytes(), 9)).decode()
    src = PROGRAM.format(nv=len(V), nf=len(F), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes (no ground truth used).",
        "Union of axis-aligned boxes fitted to the brief's silhouettes and depth-edge lines (box_union_from_brief); no ground truth used.")
    open(a.out, "w").write(src)
    print(json.dumps(log))


if __name__ == "__main__":
    sys.exit(main())
