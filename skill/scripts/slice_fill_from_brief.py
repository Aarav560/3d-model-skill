"""Fill thin members of a carved grid to their convex cross-section, kept only if the brief's shading agrees.

Carving tools can leave a slot or channel down a post, leg or stand column that no view asked for.
For each slice across --axis, every connected piece no larger than --max-area voxels is replaced by
its 2D convex hull, clipped to the visual hull (so no outline changes). The fill is kept only if the
four-view shading cost (brief images only, never ground truth) drops by --margin. Run it once with a
small --max-area for posts, then again with a large one; a fill that bridges parts is rejected by the cost.

    python slice_fill_from_brief.py --id ID --occ carved_occ.npz --out a.py [--axis 2] [--max-area 3000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402
from hull_from_brief import carve  # noqa: E402
from face_inset_from_brief import Judge, write_program  # noqa: E402


def convex_fill(occ, axis, max_area, min_area=20):
    C = np.moveaxis(occ, axis, 0); add = np.zeros_like(C)
    for z in range(C.shape[0]):
        lab, n = ndimage.label(C[z])
        for i in range(1, n + 1):
            P = np.argwhere(lab == i)
            if not (min_area <= len(P) <= max_area) or np.linalg.matrix_rank(P - P[0]) < 2:
                continue
            tri = Delaunay(P.astype(float)); lo, hi = P.min(0), P.max(0) + 1
            g = np.argwhere(np.ones(hi - lo, bool)) + lo
            add[z][tuple(g[tri.find_simplex(g.astype(float)) >= 0].T)] = True
    return np.moveaxis(add, 0, axis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--occ", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--axis", type=int, default=2, help="grid axis the slices are taken across (2 = up for these grids)")
    ap.add_argument("--max-area", type=int, default=3000); ap.add_argument("--sub", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.6); ap.add_argument("--margin", type=float, default=0.002)
    ap.add_argument("--views", default="front,right,top,iso")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json"))); masks = dict(np.load(os.path.join(ref, "masks.npz")))
    d = np.load(a.occ); cur = d["occ"].astype(bool); lo = d["lo"]; vs = float(d["vs"])
    hull, lo_h, vs_h = carve(frame, masks, a.sub)
    if hull.shape != cur.shape or not np.allclose(lo_h, lo):
        print(json.dumps({"error": "grid of --occ does not match the hull at this --sub"})); return 1
    J = Judge(ref, a.views.split(","))
    c0 = J(cur, lo, vs, a.sigma); add = convex_fill(cur, a.axis, a.max_area) & hull & ~cur
    new = cur | add; c1 = J(new, lo, vs, a.sigma); keep = c1 < c0 * (1 - a.margin)
    out = new if keep else cur
    write_program(out, lo, vs, a.sigma, a.out,
                  "Carved hull with thin members filled to their convex cross-section (slice_fill_from_brief); no ground truth used.")
    np.savez_compressed(a.out.replace(".py", "_occ.npz"), occ=out, lo=lo, vs=vs)
    print(json.dumps({"added_vox": int(add.sum()), "cost_before": round(c0, 1), "cost_after": round(c1, 1), "kept": bool(keep)}))


if __name__ == "__main__":
    sys.exit(main())
