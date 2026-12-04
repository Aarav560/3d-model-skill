"""Recess the big flat faces of a box model into a frame: for dressers and cabinets whose doors or
drawer fronts sit a few millimetres behind the side panels and rails.

A recess shallower than the rig's edge threshold (2% of the diagonal) draws no depth-edge line, and
the silhouettes cannot see it, so box_union keeps the front flat. The iso view still shows it: the
frame's inner walls appear as 1-2 px strips in the shade of the faces they parallel. A voxel mesh
(face_inset_from_brief) blurs those strips, so this tool works on exact boxes instead:

1. load the box_list of a box_union log (--init);
2. for each box face that the iso view sees, is large and lies on the outside of the union, replace
   the box by a core set back by d plus frame boards (left and right stiles, top and bottom rails)
   at full depth;
3. score each candidate by rendering it and comparing the shaded iso image with the brief's
   (grey difference inside both masks plus mask mismatch), search d and the rim widths coarse to
   fine, and keep a recess only if it lowers that cost by --margin.

A rim whose inner wall the iso view cannot see is tied to its visible partner (the brief says
nothing about it) unless --free-hidden is given. No ground truth is read.

    python box_recess_from_brief.py --id ID --init box_union.json --out out.py --log out.json
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import tempfile
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import capture, sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM, VIEWS, basis  # noqa: E402
from box_union_from_brief import union_mesh  # noqa: E402

NOTE = "Union of boxes with recessed framed faces fitted to the brief (box_recess_from_brief); no ground truth used."


def load_gray(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("L"), np.float32) / 255.0


def write_program(boxes, path):
    V, F = union_mesh(boxes)
    data = base64.b64encode(zlib.compress(V.tobytes() + F.tobytes(), 9)).decode()
    src = PROGRAM.format(nv=len(V), nf=len(F), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes (no ground truth used).", NOTE)
    open(path, "w").write(src)


class Judge:
    def __init__(self, ref, views, mode="grey"):
        self.ref = ref; self.views = views; self.mode = mode
        self.masks = dict(np.load(os.path.join(ref, "masks.npz")))
        self.gray = {v: load_gray(os.path.join(ref, f"view_{v}.png")) for v in views}
        self.n = 0

    def __call__(self, boxes):
        self.n += 1
        tmp = tempfile.mkdtemp()
        try:
            prog = os.path.join(tmp, "c.py"); write_program(boxes, prog)
            st = capture(prog, os.path.join(tmp, "cap"), frame=os.path.join(self.ref, "frame.json"), occupancy=False)
            if not st.get("ok"):
                return 1e9
            A = np.load(os.path.join(tmp, "cap", "views.npz"))
            tot = 0.0
            for v in self.views:
                r = self.masks[f"{v}_mask"]; a = A[f"{v}_mask"]
                g = load_gray(os.path.join(tmp, "cap", f"view_{v}.png"))
                if self.mode == "grad":
                    # compare shading edges, not grey levels: a part in another colour (lighter drawer fronts)
                    # shifts every grey level on its face but leaves the recess edges where they are
                    gy0, gx0 = np.gradient(self.gray[v]); gy1, gx1 = np.gradient(g)
                    tot += 4.0 * float((np.abs(gx0 - gx1) + np.abs(gy0 - gy1))[r & a].sum()) + float((r ^ a).sum())
                else:
                    tot += float(np.abs(self.gray[v] - g)[r & a].sum()) + float((r ^ a).sum())
            return tot
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def greedy_boxes(M):
    """Cover a voxel set exactly with few boxes (grow along x, then y, then z)."""
    M = M.copy(); out = []
    for (i, j, k) in np.argwhere(M):
        if not M[i, j, k]:
            continue
        i2 = i
        while i2 + 1 < M.shape[0] and M[i2 + 1, j, k]:
            i2 += 1
        j2 = j
        while j2 + 1 < M.shape[1] and M[i:i2 + 1, j2 + 1, k].all():
            j2 += 1
        k2 = k
        while k2 + 1 < M.shape[2] and M[i:i2 + 1, j:j2 + 1, k2 + 1].all():
            k2 += 1
        M[i:i2 + 1, j:j2 + 1, k:k2 + 1] = False
        out.append((i, i2, j, j2, k, k2))
    return out


def hull_parts(boxes, frame, masks, big_share=0.05, max_share=0.02):
    """Rebuild the small parts on the sides of the carcass (pulls, knobs) as the visual hull of the brief.

    box_union fits a pull from the outlines with whole boxes, so a D-pull, whose gap between bar and face
    shows in the side view, comes out as a knob or a bar through the carcass. The hull of the brief's
    outlines, cut to the space beside the carcass, keeps that gap. Small boxes are clipped to the carcass.
    Returns the new box list, or None when there is nothing beside the carcass."""
    from scipy import ndimage
    from hull_from_brief import carve
    vol = [(b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]) for b in boxes]
    # the carcass: the largest box, pushed out on each side to the outermost plane that boxes cover over at
    # least 30% of that face (frame boards in front of a recessed door count, a pull does not)
    C = list(boxes[int(np.argmax(vol))])
    for ax in range(3):
        o = [k for k in range(3) if k != ax]
        face = (C[2 * o[0] + 1] - C[2 * o[0]]) * (C[2 * o[1] + 1] - C[2 * o[1]])
        for side, sg in ((0, -1), (1, 1)):
            planes = sorted({b[2 * ax + side] for b in boxes if sg * (b[2 * ax + side] - C[2 * ax + side]) > 0},
                            key=lambda p: sg * p)
            for p in reversed(planes):          # outermost first
                cov = 0.0
                for b in boxes:
                    if sg * (b[2 * ax + side] - p) >= -1e-6:
                        cov += np.prod([max(0.0, min(b[2 * k + 1], C[2 * k + 1]) - max(b[2 * k], C[2 * k])) for k in o])
                if cov >= 0.3 * face:
                    C[2 * ax + side] = p; break
    inC = lambda b: all(b[2 * k] >= C[2 * k] - 1e-6 and b[2 * k + 1] <= C[2 * k + 1] + 1e-6 for k in range(3))
    big = [b for b in boxes if inC(b)]
    occ, lo, vs = carve(frame, masks, sub=2)
    xs = [lo[i] + vs * np.arange(occ.shape[i]) for i in range(3)]
    X, Y, Z = np.meshgrid(*xs, indexing="ij")
    eps = 0.25 * vs
    out_xy = (X < C[0] - eps) | (X > C[1] + eps) | (Y < C[2] - eps) | (Y > C[3] + eps)
    beside = out_xy & (Z > C[4]) & (Z < C[5])          # beside the carcass only: legs and tops are left alone
    P = occ & beside
    lab, n = ndimage.label(P, np.ones((3, 3, 3)))
    cvol = (C[1] - C[0]) * (C[3] - C[2]) * (C[5] - C[4])
    keep = np.zeros_like(P)
    for k in range(1, n + 1):
        m = lab == k; nv = int(m.sum())
        if nv >= 4 and nv * vs ** 3 <= max_share * cvol:
            keep |= m
    if not keep.any():
        return None
    new = [list(b) for b in big]
    for b in boxes:
        if inC(b):
            continue
        cb = [max(b[0], C[0]), min(b[1], C[1]), max(b[2], C[2]), min(b[3], C[3]), max(b[4], C[4]), min(b[5], C[5])]
        if cb[1] > cb[0] and cb[3] > cb[2] and cb[5] > cb[4]:
            new.append(cb)
    for (i, i2, j, j2, k, k2) in greedy_boxes(keep):
        bb = [xs[0][i] - vs / 2, xs[0][i2] + vs / 2, xs[1][j] - vs / 2, xs[1][j2] + vs / 2,
              xs[2][k] - vs / 2, xs[2][k2] + vs / 2]
        for ax in range(3):            # close the gap to the face the part stands on
            if abs(bb[2 * ax + 1] - C[2 * ax]) <= vs:
                bb[2 * ax + 1] = C[2 * ax] + 0.1 * vs
            if abs(bb[2 * ax] - C[2 * ax + 1]) <= vs:
                bb[2 * ax] = C[2 * ax + 1] - 0.1 * vs
        new.append([float(x) for x in bb])
    return new


def inside_any(P, boxes, skip=-1):
    hit = np.zeros(len(P), bool)
    for i, b in enumerate(boxes):
        if i == skip:
            continue
        hit |= ((P[:, 0] > b[0]) & (P[:, 0] < b[1]) & (P[:, 1] > b[2]) & (P[:, 1] < b[3])
                & (P[:, 2] > b[4]) & (P[:, 2] < b[5]))
    return hit


def candidate_faces(boxes, to_cam, px, min_px=20):
    """(box index, axis, sign) of large faces the iso view sees and no other box covers."""
    out = []
    for i, b in enumerate(boxes):
        for ax in (0, 1):
            for sg in (1, -1):
                n = np.zeros(3); n[ax] = sg
                if float(n @ to_cam) < 0.3:
                    continue
                ta = 1 - ax
                t0, t1, z0, z1 = b[2 * ta], b[2 * ta + 1], b[4], b[5]
                if (t1 - t0) < min_px * px or (z1 - z0) < min_px * px:
                    continue
                c = b[2 * ax + (1 if sg > 0 else 0)]
                tt, zz = np.meshgrid(np.linspace(t0, t1, 12)[1:-1], np.linspace(z0, z1, 12)[1:-1])
                P = np.zeros((tt.size, 3)); P[:, ta] = tt.ravel(); P[:, 2] = zz.ravel(); P[:, ax] = c + sg * 1e-3
                if inside_any(P, boxes).mean() > 0.2:
                    continue
                out.append((i, ax, sg))
    return out


def recess(boxes, i, ax, sg, d, wl, wr, wt, wb):
    """Replace box i by a core set back by d on its (ax, sg) face plus frame boards at full depth."""
    if d <= 0:
        return boxes
    b = list(boxes[i]); ta = 1 - ax
    face = 2 * ax + (1 if sg > 0 else 0)
    c = b[face]
    core = list(b); core[face] = c - sg * d
    slab = (min(c, c - sg * d), max(c, c - sg * d))
    t0, t1, z0, z1 = b[2 * ta], b[2 * ta + 1], b[4], b[5]
    parts = []

    def board(ta_lo, ta_hi, z_lo, z_hi):
        if ta_hi - ta_lo <= 1e-5 or z_hi - z_lo <= 1e-5:
            return
        q = [0.0] * 6
        q[2 * ax], q[2 * ax + 1] = slab
        q[2 * ta], q[2 * ta + 1] = ta_lo, ta_hi
        q[4], q[5] = z_lo, z_hi
        parts.append(q)
    board(t0, min(t1, t0 + wl), z0, z1)
    board(max(t0, t1 - wr), t1, z0, z1)
    board(t0, t1, z0, min(z1, z0 + wb))
    board(t0, t1, max(z0, z1 - wt), z1)
    return boxes[:i] + [core] + boxes[i + 1:] + parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--init", required=True, help="a box_union log (its box_list)")
    ap.add_argument("--log", default="")
    ap.add_argument("--views", default="iso")
    ap.add_argument("--cost", choices=("grey", "grad"), default="grey",
                    help="grad compares shading edges, for parts in more than one colour")
    ap.add_argument("--margin", type=float, default=0.03, help="keep a recess only if it lowers the cost by this share")
    ap.add_argument("--max-rim", type=float, default=0.08)
    ap.add_argument("--no-merge", action="store_true", help="keep box_union's boxes as they are (default: merge boxes split at a 1 px step)")
    ap.add_argument("--free-hidden", action="store_true",
                    help="search rims whose inner wall the iso view cannot see (default: tie each to its visible partner)")
    ap.add_argument("--time", type=float, default=1800)
    ap.add_argument("--trim-small", type=float, default=0.0,
                    help="first shorten small boxes (volume under this share of the largest) along their long axes by "
                         "shading: a pull or knob seen only head-on by its view's outline comes out as a full-width bar")
    ap.add_argument("--hull-parts", action="store_true",
                    help="last, rebuild small parts beside the carcass (pulls, knobs) as the visual hull of the brief, "
                         "kept if the four views' cost drops: a D-pull's gap shows in the side view")
    a = ap.parse_args()
    t_start = time.time()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    px = frame["view_width"] / frame.get("res_px", 256)
    boxes = [list(map(float, b)) for b in json.load(open(a.init))["box_list"]]
    J = Judge(ref, a.views.split(","), a.cost)
    to_cam = -np.asarray(basis(*VIEWS["iso"])[0], float)
    cur = J(boxes)
    log = {"base_cost": round(cur, 1), "px": round(px, 5), "faces": [], "trims": []}
    # box_union often splits one panel at a 1 px step into overlapping boxes; a recess (a framed door) can then
    # span no single box. Drop boxes held inside another and merge boxes that share two extents, if the cost holds.
    def merged(bs, tol):
        bs = [list(b) for b in bs]; changed = True
        while changed:
            changed = False
            for i in range(len(bs)):
                for j in range(len(bs)):
                    if i == j:
                        continue
                    A, B = bs[i], bs[j]
                    if all(B[2 * k] >= A[2 * k] - tol and B[2 * k + 1] <= A[2 * k + 1] + tol for k in range(3)):
                        del bs[j]; changed = True; break
                    for ax in range(3):
                        oth = [k for k in range(3) if k != ax]
                        if all(abs(A[2 * k] - B[2 * k]) <= tol and abs(A[2 * k + 1] - B[2 * k + 1]) <= tol for k in oth) \
                                and A[2 * ax] <= B[2 * ax + 1] + tol and B[2 * ax] <= A[2 * ax + 1] + tol:
                            nb = [0.0] * 6
                            for k in oth:
                                nb[2 * k], nb[2 * k + 1] = min(A[2 * k], B[2 * k]), max(A[2 * k + 1], B[2 * k + 1])
                            nb[2 * ax], nb[2 * ax + 1] = min(A[2 * ax], B[2 * ax]), max(A[2 * ax + 1], B[2 * ax + 1])
                            bs[i] = nb; del bs[j]; changed = True; break
                    if changed:
                        break
                if changed:
                    break
        return bs
    if not a.no_merge:
        mb = merged(boxes, 1.01 * px)
        if len(mb) < len(boxes):
            mc = J(mb)
            log["merge"] = {"from": len(boxes), "to": len(mb), "cost": round(mc, 1), "kept": mc <= cur * 1.002}
            if mc <= cur * 1.002:
                boxes, cur = mb, mc
    if a.trim_small > 0:
        vol = [(b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]) for b in boxes]
        for i, b in enumerate(boxes):
            if vol[i] >= a.trim_small * max(vol):
                continue
            ext = [b[1] - b[0], b[3] - b[2], b[5] - b[4]]
            for ax in range(3):
                if ext[ax] < 3 * min(ext) or ext[ax] < 6 * px or time.time() - t_start > a.time:
                    continue
                lo0, hi0 = b[2 * ax], b[2 * ax + 1]; L = hi0 - lo0
                best = (lo0, hi0); bc = cur
                for f in (0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7):
                    w = f * L
                    for k in range(13):
                        c0 = lo0 + w / 2 + (L - w) * k / 12
                        bb = [list(x) for x in boxes]; bb[i][2 * ax], bb[i][2 * ax + 1] = c0 - w / 2, c0 + w / 2
                        cc = J(bb)
                        if cc < bc:
                            best, bc = (c0 - w / 2, c0 + w / 2), cc
                for step in (2 * px, px, px / 2):
                    moved = True
                    while moved and time.time() - t_start < a.time:
                        moved = False
                        for j, sg in ((0, -1), (0, 1), (1, -1), (1, 1)):
                            nb = list(best); nb[j] += sg * step
                            if nb[1] - nb[0] < px:
                                continue
                            bb = [list(x) for x in boxes]; bb[i][2 * ax], bb[i][2 * ax + 1] = nb
                            cc = J(bb)
                            if cc < bc:
                                best, bc, moved = tuple(nb), cc, True
                ent = {"box": i, "axis": ax, "from": [round(lo0, 4), round(hi0, 4)],
                       "to": [round(best[0], 4), round(best[1], 4)], "cost": round(bc, 1), "before": round(cur, 1)}
                if bc < cur:
                    boxes[i][2 * ax], boxes[i][2 * ax + 1] = best; cur = bc; b = boxes[i]
                log["trims"].append(ent); print(json.dumps(ent), flush=True)
    for (i, ax, sg) in candidate_faces(boxes, to_cam, px):
        if time.time() - t_start > a.time:
            log["stopped"] = "time"; break
        ta = 1 - ax
        tvec = np.zeros(3); tvec[ta] = 1.0
        # which inner walls can the iso view see: the low-t stile's wall faces +t, the bottom rail's faces +z
        see = {"wl": float(tvec @ to_cam) > 0.05, "wr": float(-tvec @ to_cam) > 0.05,
               "wb": float(to_cam[2]) > 0.05, "wt": float(-to_cam[2]) > 0.05}
        vis = [k for k in ("wl", "wr", "wb", "wt") if see[k]]
        tie = {} if a.free_hidden else {k: (vis[0] if vis else "wl") for k in ("wl", "wr", "wb", "wt") if not see[k]}
        free = [k for k in ("wl", "wr", "wb", "wt") if k not in tie]

        def full(q):
            q = dict(q)
            for k, src in tie.items():
                q[k] = q[src]
            return q

        def cost(q):
            f = full(q)
            if f["d"] <= 0 or any(f[k] < 0 or f[k] > a.max_rim for k in ("wl", "wr", "wb", "wt")):
                return 1e9
            return J(recess(boxes, i, ax, sg, f["d"], f["wl"], f["wr"], f["wt"], f["wb"]))
        ent = {"box": i, "axis": ax, "sign": sg, "tied": tie}
        best, best_c = None, 1e18
        for d in (0.004, 0.006, 0.008, 0.012, 0.016, 0.024):
            for r in (2 * px, 4 * px, 8 * px, 12 * px):   # framed doors have borders up to ~10 px
                q = {"d": d, "wl": r, "wr": r, "wt": r, "wb": r}
                c = cost(q)
                if c < best_c:
                    best, best_c = q, c
        for step in (px, px / 2, px / 4):
            improved = True
            while improved and time.time() - t_start < a.time:
                improved = False
                for k in ["d"] + free:
                    for s in (step, -step):
                        q = dict(best); q[k] = round(q[k] + s, 5)
                        c = cost(q)
                        if c < best_c:
                            best, best_c, improved = q, c, True
        ent.update({"best": {k: round(v, 4) for k, v in full(best).items()}, "cost": round(best_c, 1),
                    "before": round(cur, 1)})
        if best_c < cur * (1 - a.margin):
            f = full(best)
            boxes = recess(boxes, i, ax, sg, f["d"], f["wl"], f["wr"], f["wt"], f["wb"])
            cur = best_c; ent["kept"] = True
        else:
            ent["kept"] = False
        log["faces"].append(ent)
        print(json.dumps(ent), flush=True)
    if a.hull_parts:
        J4 = Judge(ref, ["front", "right", "top", "iso"], a.cost)
        hb = hull_parts(boxes, frame, J4.masks)
        if hb is not None:
            c0, c1 = J4(boxes), J4(hb)
            log["hull_parts"] = {"boxes": len(hb) - len(boxes), "cost4_before": round(c0, 1), "cost4": round(c1, 1),
                                 "kept": c1 < c0}
            print(json.dumps(log["hull_parts"]), flush=True)
            if c1 < c0:
                boxes = hb; cur = J(boxes)
    log.update({"final_cost": round(cur, 1), "renders": J.n, "secs": round(time.time() - t_start),
                "box_list": [[round(x, 5) for x in b] for b in boxes]})
    write_program(boxes, a.out)
    if a.log:
        json.dump(log, open(a.log, "w"))
    print(json.dumps({k: v for k, v in log.items() if k != "box_list"}))


if __name__ == "__main__":
    sys.exit(main())
