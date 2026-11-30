"""Cut the thin gaps between drawer fronts and doors that only the iso view shows.

A gap a few millimetres wide between drawer fronts is too shallow for a face-on view's edge lines
(the depth jump is under 2% of the diagonal) and has the face's own shade, so the straight view
looks like one flat panel. Seen at an angle, the iso view's ray drops into the gap and the brief
draws a dark line there. This tool:

1. carves the hull and finds the dominant face plane seen by a straight view (front, right);
2. takes the iso brief's dark lines, casts each line pixel onto that plane, and keeps those that
   land on the face (not its border) and form straight runs;
3. cuts grooves along them, width and depth searched by rendering against the iso and straight
   views, kept only if better by --margin.

Only ref/ files are used, never ground truth.

    python grooves_from_brief.py --id ID --out a.py [--views front,right] [--occ grid.npz]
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
from hull_from_brief import VIEWS, basis, carve  # noqa: E402


def groove_map(occ, lo, vs, frame, masks, ref, view, run, res, px):
    idx = np.argwhere(occ); P = idx * vs + lo
    zb, col, row, dep, ok = zbuffer(occ, P, frame, view, res, px)
    m = masks[f"{view}_mask"]
    vals = np.round(zb[np.isfinite(zb)] / vs).astype(int)
    if vals.size == 0:
        return None, None
    plane = np.bincount(vals - vals.min()).argmax() + vals.min()
    plane_d = plane * vs
    face = m & np.isfinite(zb) & (np.abs(zb - plane_d) < 1.5 * vs)
    face_in = ndimage.binary_erosion(face, iterations=3)
    # iso dark lines cast onto the plane
    gi = load_gray(os.path.join(ref, "view_iso.png")); mi = masks["iso_mask"]
    E = ref_edges(gi, mi)
    zi, coli, rowi, depi, oki = zbuffer(occ, P, frame, "iso", res, px)
    c = np.array(frame["center"]); fi, ri, ui = basis(*VIEWS["iso"]); fv, rv, uv = basis(*VIEWS[view])
    rr, cc = np.nonzero(E)
    X0 = c + ((cc + 0.5) - res / 2)[:, None] * px * ri + (res / 2 - (rr + 0.5))[:, None] * px * ui
    # plane in world: (X - c) . fv = plane_d
    denom = fi @ fv
    if abs(denom) < 1e-6:
        return None, None
    t = (plane_d - (X0 - c) @ fv) / denom
    X = X0 + t[:, None] * fi
    # only where iso actually sees this face (its own depth there matches)
    vis = np.isfinite(zi[rr, cc]) & (np.abs(zi[rr, cc] - ((X - c) @ fi)) < 2.5 * vs)
    Q = X[vis] - c
    cv = np.floor(Q @ rv / px + res / 2).astype(int); rv_ = np.floor(res / 2 - Q @ uv / px).astype(int)
    okv = (cv >= 0) & (cv < res) & (rv_ >= 0) & (rv_ < res)
    G = np.zeros((res, res), bool); G[rv_[okv], cv[okv]] = True
    G &= face_in
    G = ndimage.binary_closing(G, structure=np.ones((1, 5))) | ndimage.binary_closing(G, structure=np.ones((5, 1)))
    G = ndimage.binary_opening(G, structure=np.ones((1, run))) | ndimage.binary_opening(G, structure=np.ones((run, 1)))
    return G, plane_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", default="front,right")
    ap.add_argument("--sub", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.6)
    ap.add_argument("--run", type=int, default=8, help="shortest straight run (px) kept as a groove")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--occ", default=None, help="start from another tool's saved grid (*_occ.npz)")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    if a.occ:
        z = np.load(a.occ); occ, lo, vs = z["occ"], z["lo"], float(z["vs"])
    else:
        occ, lo, vs = carve(frame, masks, a.sub)
    J = Judge(ref, ("iso",) + tuple(a.views.split(",")))
    cur, cur_cost = occ, J(occ, lo, vs, a.sigma)
    log = {"hull_cost": round(cur_cost, 1), "views": {}}
    print(json.dumps(log), flush=True)
    for v in a.views.split(","):
        G, plane_d = groove_map(cur, lo, vs, frame, masks, ref, v, a.run, res, px)
        if G is None or G.sum() < a.run:
            log["views"][v] = {"groove_px": 0}; print(json.dumps({v: 0}), flush=True); continue
        idx = np.argwhere(cur); P = idx * vs + lo
        _, col, row, dep, ok = zbuffer(cur, P, frame, v, res, px)
        best = (cur_cost, None)
        for w in (0, 1):
            Gw = ndimage.binary_dilation(G, iterations=w) if w else G
            hit = ok.copy(); hit[ok] = Gw[row[ok], col[ok]]
            for g in (0.006, 0.012, 0.02, 0.03):
                o = cur.copy(); kill = hit & (dep < plane_d + g)
                o[tuple(idx[kill].T)] = False
                c = J(o, lo, vs, a.sigma)
                print(json.dumps({"view": v, "w": w, "depth": g, "cost": round(c, 1)}), flush=True)
                if c < best[0]:
                    best = (c, o, w, g)
        info = {"groove_px": int(G.sum()), "before": round(cur_cost, 1), "best": round(best[0], 1)}
        if best[1] is not None and best[0] < cur_cost * (1 - a.margin):
            cur, cur_cost = best[1], best[0]; info.update(kept=True, w=best[2], depth=best[3])
        else:
            info["kept"] = False
        log["views"][v] = info; print(json.dumps({v: info}), flush=True)
    write_program(cur, lo, vs, a.sigma, a.out, "hull with drawer and door gaps cut from the iso view's lines")
    np.savez_compressed(a.out.replace(".py", "_occ.npz"), occ=cur, lo=lo, vs=vs)
    log["final_cost"] = round(cur_cost, 1); print(json.dumps(log))


if __name__ == "__main__":
    main()
