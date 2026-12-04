"""Grow a voxel model by a sub-pixel rim where one view's outline is short.

The silhouettes are sampled at pixel centres, so a real edge can sit up to half a pixel beyond
the last lit pixel. The visual hull keeps only what every view lights, so a thin part (a screen
panel, a plinth edge) can come out a fraction of a pixel too small. Head-on views hide this, but
an oblique view then misses a one-pixel rim along whole edges (practice monitor 7: front, right
and top outlines 1.0, iso .976, all of it a rim on one side).

This tool adds voxels next to the surface that
1. project, in every view, onto a lit pixel or within --tol pixels of one, and
2. project, in at least one view, onto a pixel the brief lights but the current model leaves dark.
It renders the result with the scorer's own capture and keeps it only if the summed outline IoU
gets better (brief masks only, never ground truth).

    python rim_grow_from_brief.py --id ID --occ model_occ.npz --out attempt.py [--tol 0.3]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import capture, sample_dirs  # noqa: E402
from hull_from_brief import VIEWS, basis  # noqa: E402
from face_inset_from_brief import write_program  # noqa: E402

VS = ("front", "right", "top", "iso")


def render_masks(occ, lo, vs, sigma, ref):
    f = tempfile.mktemp(suffix=".py"); cap = tempfile.mkdtemp()
    try:
        write_program(occ, lo, vs, sigma, f, "rim grow candidate")
        capture(f, cap, frame=ref + "/frame.json", occupancy=False)
        A = np.load(cap + "/views.npz")
        return {v: A[v + "_mask"].astype(bool) for v in VS}
    finally:
        shutil.rmtree(cap, ignore_errors=True)
        if os.path.exists(f): os.remove(f)


def iou_loss(R, A):
    return {v: 1 - (R[v] & A[v]).sum() / max((R[v] | A[v]).sum(), 1) for v in VS}


def candidates(cur, lo, vs, frame, masks, rend, tol, steps):
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res; c = np.array(frame["center"])
    grow = np.zeros_like(cur)
    st = cur.copy()
    for _ in range(steps):
        ring = ndimage.binary_dilation(st) & ~st
        idx = np.argwhere(ring)
        if not len(idx): break
        P = lo + idx * vs - c
        ok = np.ones(len(idx), bool); hits = np.zeros(len(idx), bool)
        for v, (az, el) in VIEWS.items():
            m = masks[f"{v}_mask"]
            if not m.any():
                continue
            _, r, u = basis(az, el)
            cf = P @ r / px + res / 2; rf = res / 2 - P @ u / px

            def lit(cc, rr, img):
                ci, ri = np.floor(cc).astype(int), np.floor(rr).astype(int)
                g = (ci >= 0) & (ci < res) & (ri >= 0) & (ri < res); o = np.zeros(len(cc), bool)
                o[g] = img[ri[g], ci[g]]; return o
            near = lit(cf, rf, m)
            for dc in (-tol, 0, tol):
                for dr in (-tol, 0, tol):
                    near |= lit(cf + dc, rf + dr, m)
            ok &= near
            hits |= lit(cf, rf, m & ~rend[v])
        add = idx[ok & hits]
        if not len(add): break
        grow[tuple(add.T)] = True; st[tuple(add.T)] = True
    return grow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--occ", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.3, help="pixels a grown voxel may sit outside a lit pixel")
    ap.add_argument("--steps", type=int, default=2, help="voxel layers to try growing")
    ap.add_argument("--sigma", type=float, default=0.6)
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json"))); masks = dict(np.load(os.path.join(ref, "masks.npz")))
    R = {v: masks[v + "_mask"].astype(bool) for v in VS}
    d = np.load(a.occ); cur = d["occ"].astype(bool); lo = d["lo"]; vs = float(d["vs"])
    A0 = render_masks(cur, lo, vs, a.sigma, ref); l0 = iou_loss(R, A0)
    log = {"iou_before": {v: round(1 - x, 4) for v, x in l0.items()}}
    best, best_l = cur, l0
    for tol in sorted({a.tol, 0.2}):
        g = candidates(cur, lo, vs, frame, masks, A0, tol, a.steps)
        if not g.any():
            log[f"tol_{tol}"] = "no candidates"; continue
        new = cur | g; l1 = iou_loss(R, render_masks(new, lo, vs, a.sigma, ref))
        log[f"tol_{tol}"] = {"added_vox": int(g.sum()), "iou": {v: round(1 - x, 4) for v, x in l1.items()}}
        if sum(l1.values()) < sum(best_l.values()) and max(l1.values()) <= max(best_l.values()):
            best, best_l = new, l1
    log["kept"] = best is not cur
    write_program(best, lo, vs, a.sigma, a.out,
                  "Carved model with a sub-pixel rim grown where a view's outline fell short (rim_grow_from_brief); no ground truth used.")
    np.savez_compressed(a.out.replace(".py", "_occ.npz"), occ=best, lo=lo, vs=vs)
    print(json.dumps(log))


if __name__ == "__main__":
    sys.exit(main())
