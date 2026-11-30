"""Carve open compartments (shelf bays, cubbies, open drawers) that a straight view looks into.

Facing a straight view, the back of an open bay has the same normal, and so the same shade, as the
front face the visual hull puts there; only the brief's dark edge lines show the bay's rim. The iso
view sees the bay's inner walls and shelf tops, which the hull's flat face cannot reproduce. This
tool:

1. carves the visual hull and finds, in each straight view (front, right by default), closed
   edge-free patches fully inside the outline (candidate bays);
2. carves all candidates of a view together to a common depth, searched as fractions of the hull's
   thickness behind them, judged by rendering against the brief (the iso view and the view itself);
3. refines each bay's depth on its own, dropping bays that don't help;
4. keeps the result only if it beats the hull by --margin.

Only ref/ files are used, never ground truth.

    python pockets_from_brief.py --id ID --out a.py [--views front,right] [--min-px 60]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402
from edge_regions_from_brief import load_gray, ref_edges, zbuffer  # noqa: E402
from face_inset_from_brief import Judge, write_program  # noqa: E402
from hull_from_brief import carve  # noqa: E402


def bays(g, m, min_px, min_fill, edge_ok=False):
    e = ref_edges(g, m)
    free = m & ~ndimage.binary_dilation(e, iterations=1)
    lab, n = ndimage.label(free)
    inner = ndimage.binary_erosion(m, iterations=4)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        c = lab == i
        k = int(c.sum())
        if k < min_px:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if k / (h * w) < min_fill:
            continue
        if edge_ok:
            if k > 0.5 * m.sum():          # the face itself, not a bay
                continue
        elif (c & ~inner).any():
            continue
        out.append(ndimage.binary_dilation(c, iterations=1) & m)   # take the rim pixels back in
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", default="front,right")
    ap.add_argument("--sub", type=int, default=2)
    ap.add_argument("--min-px", type=int, default=60)
    ap.add_argument("--min-fill", type=float, default=0.8)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--edge-ok", action="store_true", help="also try patches touching the outline (recessed plinths, set-back shelf edges)")
    ap.add_argument("--sigma", type=float, default=0.0)
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    occ, lo, vs = carve(frame, masks, a.sub)
    judge_views = ("iso",) + tuple(v for v in a.views.split(",") if v != "iso")
    J = Judge(ref, judge_views)
    base = J(occ, lo, vs, a.sigma)
    log = {"hull_cost": round(base, 1), "views": {}}
    print(json.dumps(log), flush=True)
    cur, cur_cost = occ, base
    for v in a.views.split(","):
        g = load_gray(os.path.join(ref, f"view_{v}.png")); m = masks[f"{v}_mask"]
        B = bays(g, m, a.min_px, a.min_fill, a.edge_ok)
        if not B:
            log["views"][v] = {"bays": 0}; continue
        idx = np.argwhere(cur); P = idx * vs + lo
        zb, col, row, dep, ok = zbuffer(cur, P, frame, v, res, px)
        thick = []
        sel = []
        for b in B:
            s = ok.copy(); s[ok] = b[row[ok], col[ok]]
            sel.append(s)
            thick.append(float(dep[s].max() - dep[s].min()) if s.any() else 0.0)
        front = np.full(len(P), np.inf); front[ok] = zb[row[ok], col[ok]]

        def carved(ds):
            o = cur.copy()
            for s, d, T in zip(sel, ds, thick):
                if d <= 0:
                    continue
                kill = s & (dep < front + d * T)
                o[tuple(idx[kill].T)] = False
            return o

        fr = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98]
        tried = {}
        for f in fr:
            ds = [f] * len(B); tried[tuple(ds)] = J(carved(ds), lo, vs, a.sigma)
        best = min(tried, key=tried.get)
        best_cost = tried[best]
        ds = list(best)
        for i in range(len(B)):
            for f in [0.0] + fr:
                t = list(ds); t[i] = f
                if tuple(t) in tried:
                    continue
                c = J(carved(t), lo, vs, a.sigma); tried[tuple(t)] = c
                if c < best_cost:
                    best_cost, ds = c, t
        for i in range(len(B)):                     # fine step around each bay's depth
            for dd in (-0.04, -0.02, 0.02, 0.04):
                t = list(ds); t[i] = min(max(ds[i] + dd, 0.0), 0.995)
                if tuple(t) in tried or ds[i] == 0:
                    continue
                c = J(carved(t), lo, vs, a.sigma); tried[tuple(t)] = c
                if c < best_cost:
                    best_cost, ds = c, t
        info = {"bays": len(B), "depth_frac": ds, "thick_m": [round(t, 4) for t in thick],
                "cost": round(best_cost, 1), "before": round(cur_cost, 1)}
        if best_cost < cur_cost * (1 - a.margin):
            cur, cur_cost = carved(ds), best_cost; info["kept"] = True
        else:
            info["kept"] = False
        log["views"][v] = info
        print(json.dumps({v: info}), flush=True)
    write_program(cur, lo, vs, a.sigma, a.out, "hull with open bays carved from the brief's edge lines")
    log["final_cost"] = round(cur_cost, 1)
    print(json.dumps(log))


if __name__ == "__main__":
    main()
