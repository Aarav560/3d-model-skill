#!/usr/bin/env python3
"""Four-legged table or desk with straight vertical legs, read straight from the brief's silhouettes.

Top slab: the rows whose front and right silhouettes span the whole bounding box. Apron: the rows just under the
top whose silhouette is one run across the legs. Legs: the runs of a low row in the front and right silhouettes
(one leg per pair). Round or square legs and the apron's set-back from the legs' outer faces cannot be read from
outlines, so they are chosen by rendered grey against the brief (front, right, top and iso): the iso view shows how
much apron peeks out under the top's overhang. Practice table: square-legged box_union fit .913, this .999.

Usage: table_from_brief.py --id ID --out a.py [--log a.json]
No ground truth is read.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import capture, sample_dirs  # noqa: E402
from shade_refine_from_brief import program, prim_mesh  # noqa: E402

VIEWS = ("front", "right", "top", "iso")


def runs(row, coord, px):
    cols = np.nonzero(row)[0]
    if not len(cols):
        return []
    parts = np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)
    return [(float(coord[p[0]] - px / 2), float(coord[p[-1]] + px / 2)) for p in parts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True); ap.add_argument("--log", default="")
    ap.add_argument("--apron-t", type=float, default=0.02, help="apron board thickness (hidden from every view)")
    ap.add_argument("--max-inset", type=float, default=0.08)
    ap.add_argument("--no-refine-legs", dest="refine_legs", action="store_false")
    ap.add_argument("--no-flush-split", dest="flush_split", action="store_false",
                    help="skip the top/apron split tried when no apron shows in the silhouettes")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    fr = json.load(open(os.path.join(ref, "frame.json"))); M = np.load(os.path.join(ref, "masks.npz"))
    res = M["front_mask"].shape[0]; px = fr["view_width"] / res; c = fr["center"]
    zs = c[2] + (res / 2 - np.arange(res) - 0.5) * px
    xs = c[0] + (np.arange(res) + 0.5 - res / 2) * px
    ys = c[1] + (np.arange(res) + 0.5 - res / 2) * px
    F, R = M["front_mask"], M["right_mask"]
    x0, y0, z0 = fr["bbox_min"]; x1, y1, z1 = fr["bbox_max"]
    rows = [i for i in range(res) if F[i].any() and R[i].any()]
    # top slab: from the top down while both silhouettes span the full box
    full = lambda i: (lambda f, r: len(f) == 1 and len(r) == 1 and f[0][1] - f[0][0] >= (x1 - x0) - 1.5 * px
                      and r[0][1] - r[0][0] >= (y1 - y0) - 1.5 * px)(runs(F[i], xs, px), runs(R[i], ys, px))
    i = rows[0]
    while i in rows and full(i):
        i += 1
    zt = float(zs[i - 1] - px / 2)
    # legs from a low row (a quarter of the way up)
    lr = int(round(res / 2 - (z0 + 0.25 * (zt - z0) - c[2]) / px - 0.5))
    fx, ry = runs(F[lr], xs, px), runs(R[lr], ys, px)
    if len(fx) != 2 or len(ry) != 2:
        print(json.dumps({"error": "not two leg runs in each low silhouette row", "front": fx, "right": ry})); return 1
    # apron: rows under the top that are one run reaching the legs' outer faces
    j = i; ax = ay = None
    while j in rows:
        f, r = runs(F[j], xs, px), runs(R[j], ys, px)
        if len(f) == 1 and len(r) == 1 and f[0][0] <= fx[0][1] and f[0][1] >= fx[1][0]:
            ax, ay = f[0], r[0]; j += 1
        else:
            break
    za = float(zs[j - 1] - px / 2) if j > i else None
    lw_x = [b - a_ for a_, b in fx]; lw_y = [b - a_ for a_, b in ry]
    legs_xy = [((fx[p][0] + fx[p][1]) / 2, (ry[q][0] + ry[q][1]) / 2) for p in (0, 1) for q in (0, 1)]
    lw = float(np.mean(lw_x + lw_y))
    G = {v: np.asarray(Image.open(os.path.join(ref, f"view_{v}.png")).convert("L"), np.float32) for v in VIEWS}

    def prims(round_legs, inset, split=None, lw=None):
        zt, za, ax, ay = split or (zt_, za_, ax_, ay_)
        lw = lw_ if lw is None else lw
        P = [["box", [x0, x1, y0, y1, zt, z1]]]
        top_of_legs = zt
        if za is not None:
            t = a.apron_t
            ax0, ax1 = ax[0] + inset, ax[1] - inset; ay0, ay1 = ay[0] + inset, ay[1] - inset
            P += [["box", [ax0, ax1, ay0, ay0 + t, za, zt]], ["box", [ax0, ax1, ay1 - t, ay1, za, zt]],
                  ["box", [ax0, ax0 + t, ay0, ay1, za, zt]], ["box", [ax1 - t, ax1, ay0, ay1, za, zt]]]
        for (lx, ly) in legs_xy:
            if round_legs:
                P.append(["rod", [lx, ly, z0, lx, ly, top_of_legs, lw / 2]])
            else:
                P.append(["box", [lx - lw / 2, lx + lw / 2, ly - lw / 2, ly + lw / 2, z0, top_of_legs]])
        return P

    def cost(P):
        tmp = tempfile.mkdtemp(prefix="tb_")
        try:
            f = os.path.join(tmp, "c.py"); open(f, "w").write(program([prim_mesh(k, p, 0.002) for k, p in P]))
            st = capture(f, os.path.join(tmp, "cap"), frame=os.path.join(ref, "frame.json"), occupancy=False)
            if not st.get("ok"):
                return 1e9
            return sum(float(np.abs(G[v] - np.asarray(Image.open(os.path.join(tmp, "cap", f"view_{v}.png")).convert("L"),
                                                       np.float32)).sum()) / 255 for v in VIEWS)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    zt_, za_, ax_, ay_, lw_ = zt, za, ax, ay, lw
    log = {"top": [round(zt, 4), round(z1, 4)], "apron_bottom": None if za is None else round(za, 4),
           "legs": [[round(u, 4) for u in p] for p in legs_xy], "leg_width": round(lw, 4)}
    shape = {rl: cost(prims(rl, 0.0)) for rl in (True, False)}
    rl = min(shape, key=shape.get); log["round_legs"] = rl; log["shape_cost"] = {str(k): round(v, 1) for k, v in shape.items()}
    best, bc = 0.0, shape[rl]
    if za is not None:
        grid = {}
        for ins in np.arange(0.0, a.max_inset + 1e-9, 0.005):
            grid[float(ins)] = cost(prims(rl, float(ins)))
        best = min(grid, key=grid.get); bc = grid[best]
        for step in (0.0025, 0.00125):
            for cand in (best - step, best + step):
                if 0 <= cand <= a.max_inset:
                    cc = cost(prims(rl, cand))
                    if cc < bc:
                        best, bc = cand, cc
        log["inset_grid"] = {str(round(k, 4)): round(v, 1) for k, v in grid.items()}
    split = None
    flush = max(fx[0][0] - x0, x1 - fx[1][1], ry[0][0] - y0, y1 - ry[1][1]) < 1.5 * px
    if za is None and a.flush_split and flush and z1 - zt > 4 * px:
        # legs flush with the top's edges: the silhouettes run full width through the apron rows too, so a thin
        # top over a set-back apron reads as one thick slab. Try top/apron splits, judged by the iso shading
        # (practice table: the iso shows the apron's set-back as a dark line under the top).
        cands = {}
        for ts in np.arange(z1 - 1.5 * px, zt + 1.5 * px, -2 * px):
            for ins in (0.005, 0.015, 0.03):
                sp = (float(ts), zt, (x0, x1), (y0, y1))
                cands[(float(ts), ins)] = cost(prims(rl, ins, sp))
        (ts, ins), cc = min(cands.items(), key=lambda kv: kv[1])
        if cc < bc:
            sp = (ts, zt, (x0, x1), (y0, y1))
            for step in (px, px / 2):
                for t2 in (ts - step, ts + step):
                    if zt + px < t2 < z1 - px:
                        c2 = cost(prims(rl, ins, (t2, zt, (x0, x1), (y0, y1))))
                        if c2 < cc:
                            ts, cc = t2, c2
            for step in (0.005, 0.0025, 0.00125):
                for i2 in (ins - step, ins + step):
                    if 0 < i2 <= a.max_inset:
                        c2 = cost(prims(rl, i2, (ts, zt, (x0, x1), (y0, y1))))
                        if c2 < cc:
                            ins, cc = i2, c2
            split, best, bc = (ts, zt, (x0, x1), (y0, y1)), ins, cc
            log["flush_split"] = {"top": [round(ts, 4), round(z1, 4)], "apron_bottom": round(zt, 4)}
    # leg width: the mean silhouette run is good to about a pixel; the iso shading settles the rest
    lw_best = lw
    if a.refine_legs:
        for step in (px / 2, px / 4):
            for cand in (lw_best - step, lw_best + step):
                cc = cost(prims(rl, best, split, cand))
                if cc < bc:
                    lw_best, bc = cand, cc
        log["leg_width_refined"] = round(lw_best, 5)
    log["apron_inset"] = round(best, 5); log["cost"] = round(bc, 1)
    P = prims(rl, best, split, lw_best)
    open(a.out, "w").write(program([prim_mesh(k, p, 0.002) for k, p in P]))
    log["prims"] = P
    if a.log:
        json.dump(log, open(a.log, "w"), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k not in ("prims", "inset_grid")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
