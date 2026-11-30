#!/usr/bin/env python3
"""Put back carved pieces the brief does not support.

Tools that carve the hull (edge lines, shading, pockets) sometimes cut a piece that no view asked for:
a slot behind a monitor's stand, a hollow inside a hub. Every voxel of the hull is consistent with all
four silhouettes, so re-adding one never changes an outline; it only changes shading and edge lines.
This tool takes the hull and a carved grid (*_occ.npz), splits what was carved into connected pieces,
and re-adds each piece, largest first, when that lowers the brief's shading cost (all four views).
No ground truth is used.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
from common import sample_dirs  # noqa: E402
from hull_from_brief import carve  # noqa: E402
from face_inset_from_brief import Judge, write_program  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--occ", required=True, help="carved grid to repair (*_occ.npz from another tool)")
    ap.add_argument("--sub", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.6)
    ap.add_argument("--views", default="front,right,top,iso")
    ap.add_argument("--min-vox", type=int, default=200)
    ap.add_argument("--max-pieces", type=int, default=16)
    ap.add_argument("--block", type=int, default=0,
                    help="split each carved piece into cubes this many voxels wide and judge each cube on its own "
                         "(a piece can join a right fill to a wrong one)")
    ap.add_argument("--margin", type=float, default=0.005, help="keep a re-add only if it lowers the cost by this share")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    d = np.load(a.occ); cur = d["occ"].astype(bool); lo = d["lo"]; vs = float(d["vs"])
    hull, lo_h, vs_h = carve(frame, masks, a.sub)
    if hull.shape != cur.shape or not np.allclose(lo_h, lo) or abs(vs_h - vs) > 1e-9:
        print(json.dumps({"error": "grid of --occ does not match the hull at this --sub"})); return 1
    judge = Judge(ref, a.views.split(","))
    cost = judge(cur, lo, vs, a.sigma)
    log = {"start_cost": round(cost, 1), "pieces": []}
    gone = hull & ~cur
    lab, n = ndimage.label(gone, structure=np.ones((3, 3, 3)))
    sizes = ndimage.sum(gone, lab, range(1, n + 1)) if n else []
    if a.block > 0 and n:
        G = np.argwhere(gone)
        cell = G // a.block
        key = (lab[tuple(G.T)].astype(np.int64) * 1_000_000_007 + cell[:, 0] * 1_000_003 + cell[:, 1] * 1009 + cell[:, 2])
        _, inv = np.unique(key, return_inverse=True)
        lab = np.zeros_like(lab); lab[tuple(G.T)] = inv + 1; n = int(inv.max()) + 1
        sizes = ndimage.sum(gone, lab, range(1, n + 1))
    order = [i + 1 for i in np.argsort(-np.asarray(sizes)) if sizes[i] >= a.min_vox][: a.max_pieces]
    for k in order:
        cand = cur | (lab == k)
        c = judge(cand, lo, vs, a.sigma)
        keep = c < cost * (1 - a.margin)
        log["pieces"].append({"vox": int(sizes[k - 1]), "cost": round(c, 1), "before": round(cost, 1), "kept": bool(keep)})
        if keep:
            cur, cost = cand, c
    write_program(cur, lo, vs, a.sigma, a.out,
                  "Carved hull with unsupported cuts put back (refill_from_brief); no ground truth used.")
    np.savez_compressed(a.out.replace(".py", "_occ.npz"), occ=cur, lo=lo, vs=vs)
    log["final_cost"] = round(cost, 1)
    print(json.dumps(log))


if __name__ == "__main__":
    sys.exit(main())
