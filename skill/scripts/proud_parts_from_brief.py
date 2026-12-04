"""Trim phantom slabs that stand proud of a flat face (hull bars between handles, under overhangs).

When a top slab overhangs a front, or knobs and handles stick out, the visual hull joins them into
bars as wide as the face: one view sees the knobs at certain heights, another sees the overhang
across the whole width, and nothing carves the space between. The bars are too shallow for the
brief's depth-edge lines, but the iso view sees their tops as bright strips the brief does not
have. This tool:

1. carves the hull; for each horizontal direction finds the face plane (the most common outermost
   position per column) and the voxels standing proud of it;
2. for each proud component, removes it and puts back every voxel some view needs for its outline
   (so real knobs, seen in an outline, come back at their true width);
3. keeps a removal only if a render against the brief (iso plus the straight views) improves by
   --margin.

Only ref/ files are used, never ground truth.

    python proud_parts_from_brief.py --id ID --out a.py   (also writes a_occ.npz for face_inset --occ)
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
from face_inset_from_brief import Judge, write_program  # noqa: E402
from hull_from_brief import carve  # noqa: E402
from mvsfs_from_brief import restore_outline  # noqa: E402


def proud(occ, axis, sign, min_vox):
    """Voxels standing proud of the dominant face plane, seen along +/- axis."""
    o = np.moveaxis(occ, axis, -1)
    if sign < 0:
        o = o[..., ::-1]
    has = o.any(-1)
    last = np.where(has, o.shape[-1] - 1 - np.argmax(o[..., ::-1], -1), -1)
    vals = last[has]
    if vals.size == 0:
        return []
    c = int(np.bincount(vals).argmax())
    k = np.arange(o.shape[-1])
    pr = o & (k[None, None, :] > c + 1)
    if sign < 0:
        pr = pr[..., ::-1]
    pr = np.moveaxis(pr, -1, axis)
    lab, n = ndimage.label(pr)
    if n == 0:
        return []
    sizes = ndimage.sum(pr, lab, range(1, n + 1))
    return [lab == i + 1 for i in np.argsort(-sizes) if sizes[i] >= min_vox]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sub", type=int, default=3)
    ap.add_argument("--min-vox", type=int, default=200)
    ap.add_argument("--max-parts", type=int, default=12)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--sigma", type=float, default=0.6)
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    occ, lo, vs = carve(frame, masks, a.sub)
    J = Judge(ref, ("iso", "front", "right"))
    cur = occ; cur_cost = J(cur, lo, vs, a.sigma)
    log = {"hull_cost": round(cur_cost, 1), "tried": []}
    print(json.dumps(log), flush=True)
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        parts = proud(cur, axis, sign, a.min_vox)[: a.max_parts]
        for comp in parts:
          for mode in ("prism", "remove"):
            if mode == "prism":
                # a knob or handle is prismatic: its outermost layers give its footprint on the face;
                # proud voxels outside that footprint are hull bars no view could carve
                o = np.moveaxis(comp, axis, -1)
                o = o if sign > 0 else o[..., ::-1]
                kk = np.arange(o.shape[-1])
                top = np.where(o.any(-1), o.shape[-1] - 1 - np.argmax(o[..., ::-1], -1), -1)
                outer = o & (kk[None, None, :] >= top.max() - 1)
                foot = outer.any(-1)
                bad = o & ~foot[..., None]
                bad = bad if sign > 0 else bad[..., ::-1]
                bad = np.moveaxis(bad, -1, axis)
                if not bad.any():
                    continue
                cand = cur & ~bad
            else:
                cand = cur & ~comp
            cand = restore_outline(cur, cand, lo, vs, frame, masks, res, px)
            removed = int((cur & ~cand).sum())
            if removed < a.min_vox // 2:
                continue
            c = J(cand, lo, vs, a.sigma)
            keep = c < cur_cost * (1 - a.margin)
            rec = {"dir": [axis, sign], "mode": mode, "vox": int(comp.sum()), "removed": removed, "cost": round(c, 1),
                   "before": round(cur_cost, 1), "kept": bool(keep)}
            log["tried"].append(rec); print(json.dumps(rec), flush=True)
            if keep:
                cur, cur_cost = cand, c
                break
    write_program(cur, lo, vs, a.sigma, a.out, "hull with phantom proud slabs trimmed")
    np.savez_compressed(a.out.replace(".py", "_occ.npz"), occ=cur, lo=lo, vs=vs)
    log["final_cost"] = round(cur_cost, 1)
    print(json.dumps({"final_cost": log["final_cost"], "kept": sum(t["kept"] for t in log["tried"])}))


if __name__ == "__main__":
    main()
