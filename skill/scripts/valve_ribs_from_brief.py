"""Add radial ribs to a fitted valve pair, judged on the brief's own renders.

Ribs that fan from the apex show in every view as stripes, but they barely move the outline, so
an outline-only fit leaves them out. This tool renders candidates with the same capture the
scorer uses and judges them on outline IoU plus mean |gray difference| inside the shared mask
(brief images only, never ground truth):

1. grid the rib count (--counts) and phase at a fixed relative height (--amps);
2. grid the inside cavity depth ci (--cavity): real shells are often thick at the apex, so the
   cavity is shallower than the outside; the outline cannot see this, but views into the open
   clam can (on practice clams this moved side-view depth from .61 to .97);
3. keep the best and refine amp, phase, ci and the cap shape (c, k, hz, theta, s) by Nelder-Mead.

The rib count matters exactly: one rib off is worse than no ribs, so grid every integer.

    python valve_ribs_from_brief.py --id ID --init fit.json --out attempt.py [--counts 2-40]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import tempfile
import zlib

import numpy as np
from PIL import Image
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import valve_pair_from_brief as M  # noqa: E402
from common import capture, sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM  # noqa: E402

VS = ("front", "right", "top", "iso")


def gray(d, v):
    return np.asarray(Image.open(f"{d}/view_{v}.png").convert("L"), np.float32) / 255


def write(p, path):
    V, F = M.place(np.array([p[k] for k in M.NAMES]))
    data = base64.b64encode(zlib.compress(V.astype(np.float32).tobytes() + F.astype(np.int32).tobytes(), 9)).decode()
    open(path, "w").write(PROGRAM.format(nv=len(V), nf=len(F), data=data))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts", default="2-40"); ap.add_argument("--amps", default="0.03,0.06")
    ap.add_argument("--phases", type=int, default=8); ap.add_argument("--w-shade", type=float, default=1.0)
    ap.add_argument("--cavity", default="1,0.9,0.8,0.7")
    ap.add_argument("--refine", default="amp,phase,ci,c,k,hz,theta,s"); ap.add_argument("--maxfev", type=int, default=140)
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]; R = np.load(ref + "/masks.npz"); G = {v: gray(ref, v) for v in VS}
    p0 = json.load(open(a.init))["params"]
    p0 = {k: float(p0.get(k, 0.0)) for k in M.NAMES}
    if p0["ci"] <= 0: p0["ci"] = 1.0

    def cost(p):
        f = tempfile.mktemp(suffix=".py"); cap = tempfile.mkdtemp()
        try:
            write(p, f); capture(f, cap, frame=ref + "/frame.json", occupancy=False); A = np.load(cap + "/views.npz")
            c = 0.0
            for v in VS:
                r, m = R[v + "_mask"], A[v + "_mask"]
                c += 1 - (r & m).sum() / max((r | m).sum(), 1)
                c += a.w_shade * float(np.abs(G[v] - gray(cap, v))[r & m].mean())
            return c
        finally:
            shutil.rmtree(cap, ignore_errors=True)
            if os.path.exists(f): os.remove(f)

    lo, hi = (int(x) for x in a.counts.split("-"))
    base = cost({**p0, "ribs": 0, "amp": 0.0}); grid = []
    for n in range(lo, hi + 1):
        for am in (float(x) for x in a.amps.split(",")):
            for j in range(a.phases):
                ph = 2 * np.pi * j / a.phases
                grid.append((cost({**p0, "ribs": n, "amp": am, "phase": ph}), n, am, ph))
    grid.sort(); c0, n, am, ph = grid[0]
    log = {"no_ribs": round(base, 4), "grid_best": {"ribs": n, "amp": am, "phase": round(ph, 3), "cost": round(c0, 4)},
           "runner_up_counts": sorted({g[1] for g in grid[:12]})}
    start = {**p0, "ribs": n, "amp": am, "phase": ph} if c0 < base else {**p0, "ribs": 0, "amp": 0.0}
    if c0 >= base: log["kept"] = "no ribs"; c0 = base
    cav = [(cost({**start, "ci": float(x)}), float(x)) for x in a.cavity.split(",")]
    cav.sort(); log["cavity"] = {str(x): round(c, 4) for c, x in cav}
    if cav[0][0] < c0: c0 = cav[0][0]; start = {**start, "ci": cav[0][1]}
    keys = [k for k in a.refine.split(",") if start["ribs"] or k not in ("amp", "phase")]
    x0 = np.array([start[k] for k in keys])
    st = np.array([0.3 if k == "phase" else 0.02 if k in ("theta", "yaw") else 0.03 * abs(x0[i]) + 1e-3
                   for i, k in enumerate(keys)])
    best_c = [c0, start]

    def f(x):
        p = {**start, **dict(zip(keys, x))}; c = cost(p)
        if c < best_c[0]: best_c[:] = [c, p]
        return c
    minimize(f, x0, method="Nelder-Mead", options={"maxfev": a.maxfev,
             "initial_simplex": np.vstack([x0] + [x0 + np.eye(len(x0))[i] * st[i] for i in range(len(x0))])})
    best = best_c[1]; log["refined_cost"] = round(best_c[0], 4)
    write(best, a.out)
    log["params"] = {k: round(float(best[k]), 5) for k in M.NAMES}
    json.dump(log, open(a.out.replace(".py", ".json"), "w"), indent=1); print(json.dumps(log))


if __name__ == "__main__":
    main()
