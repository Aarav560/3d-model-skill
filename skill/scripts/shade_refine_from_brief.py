"""Refit a lamp shade as a curved shell of revolution instead of a straight cone.

prim_union_from_brief fits the shade as an exact open cone (fast analytic ray casts), but many shades are domes
(radius growing fast near the top, then levelling) or flares (growing slowly, then opening out). This tool keeps
every other primitive of a prim_union log as it is and refits only the shade: radius r(s) = R * (s / L) ** p along
the axis (p = 1 is the cone, p < 1 a dome, p > 1 a flare), with the axis, half-angle, length and apex nudged too.
It renders each candidate with the rig and compares the shading and outlines with the brief in all four views.
No ground truth used.

    python shade_refine_from_brief.py --id ID --init prim_union_log.json --out a.py [--log b.json]
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import sys
import tempfile
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import capture, sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM  # noqa: E402
from prim_union_from_brief import dir_from, prim_mesh  # noqa: E402

VIEWS = ("front", "right", "top", "iso")


def load_gray(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("L"), np.float32) / 255.0


def shell_mesh(A, d, R, L, p, s0, wall, seg=72, rings=32):
    """Open shell: outer r(s) = R (s/L)^p for s in [s0, L], inner surface offset by the wall along the normal."""
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(d, a); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
    t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ss = s0 + (L - s0) * np.linspace(0, 1, rings) ** 1.0
    r = R * (ss / L) ** p
    dr = np.gradient(r, ss)
    nrm = 1.0 / np.sqrt(1 + dr ** 2)                 # radial part of the unit normal
    V, F = [], []

    def grid(rad, axs, flip):
        base = len(V)
        for rr_, sx in zip(rad, axs):
            for x in t:
                V.append(A + sx * d + max(rr_, 0.0) * (math.cos(x) * e1 + math.sin(x) * e2))
        for i in range(len(rad) - 1):
            for j in range(seg):
                a_, b_ = base + i * seg + j, base + i * seg + (j + 1) % seg
                c_, d_ = a_ + seg, b_ + seg
                F.extend([(a_, c_, b_), (b_, c_, d_)] if not flip else [(a_, b_, c_), (b_, d_, c_)])
        return base
    bo = grid(r, ss, False)
    bi = grid(r - wall * nrm, ss + wall * dr * nrm, True)
    for j in range(seg):            # close the top ring (cut tip) and the rim
        a_, b_ = bo + j, bo + (j + 1) % seg
        c_, d_ = bi + j, bi + (j + 1) % seg
        F.extend([(a_, c_, b_), (b_, c_, d_)])
        la, lb = bo + (rings - 1) * seg + j, bo + (rings - 1) * seg + (j + 1) % seg
        lc, ld = bi + (rings - 1) * seg + j, bi + (rings - 1) * seg + (j + 1) % seg
        F.extend([(la, lb, lc), (lb, ld, lc)])
    return np.array(V, np.float32), np.array(F, np.int32)


def program(meshes):
    Vs, Fs, off = [], [], 0
    for V, F in meshes:
        Vs.append(V); Fs.append(F + off); off += len(V)
    V = np.concatenate(Vs).astype(np.float32); F = np.concatenate(Fs).astype(np.int32)
    data = base64.b64encode(zlib.compress(V.tobytes() + F.tobytes(), 9)).decode()
    return PROGRAM.format(nv=len(V), nf=len(F), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes (no ground truth used).",
        "Primitives from prim_union_from_brief with the shade refitted as a curved shell (shade_refine_from_brief); "
        "no ground truth used.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--init", required=True, help="prim_union log with a cone among its prims")
    ap.add_argument("--log", default="")
    ap.add_argument("--wall", type=float, default=0.002)
    ap.add_argument("--time", type=float, default=900)
    ap.add_argument("--clean-rods", action="store_true", help="first drop rods near the shade where rendering says so")
    a = ap.parse_args()
    t0 = time.time()
    ref = sample_dirs(a.id)["ref"]
    RM = dict(np.load(os.path.join(ref, "masks.npz")))
    G = {v: load_gray(os.path.join(ref, f"view_{v}.png")) for v in VIEWS}
    prims = json.load(open(a.init))["prims"]
    ci = [i for i, (k, _) in enumerate(prims) if k == "cone"]
    if not ci:
        print(json.dumps({"error": "no cone in the log"})); return 1
    ci = ci[0]; c = np.array(prims[ci][1], float)
    fixed = [prim_mesh(k, p, a.wall) for i, (k, p) in enumerate(prims) if i != ci]
    nrender = [0]

    def shade(q):
        A = c[0:3] + q["ds"] * dir_from(c[3], c[4])
        d = dir_from(c[3] + q["dth"], c[4] + q["dph"])
        L = c[6] * q["kL"]; R = L * math.tan(c[5] * q["ka"])
        return shell_mesh(A, d, R, L, q["p"], max(c[7] * q["kL"], 1e-4), a.wall)

    def cost(q):
        nrender[0] += 1
        tmp = tempfile.mkdtemp(prefix="sr_")
        try:
            f = os.path.join(tmp, "c.py"); open(f, "w").write(program(fixed + [shade(q)]))
            st = capture(f, os.path.join(tmp, "cap"), frame=os.path.join(ref, "frame.json"), occupancy=False)
            if not st.get("ok"):
                return 1e9
            AM = np.load(os.path.join(tmp, "cap", "views.npz")); tot = 0.0
            for v in VIEWS:
                g = load_gray(os.path.join(tmp, "cap", f"view_{v}.png"))
                m = RM[f"{v}_mask"] & AM[f"{v}_mask"]
                tot += float(np.abs(G[v] - g)[m].sum()) + float((RM[f"{v}_mask"] ^ AM[f"{v}_mask"]).sum())
            return tot
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    q = {"p": 1.0, "ka": 1.0, "kL": 1.0, "dth": 0.0, "dph": 0.0, "ds": 0.0}
    c_cone = cost(q); best, bc = dict(q), c_cone
    dropped = []
    if a.clean_rods:
        # rods near the shade (hull left in its mouth or hugging its shell) pass the outline judge but show as junk
        # through the mouth: drop each one that the rendered views agree is better gone
        A0 = c[0:3]; d0 = dir_from(c[3], c[4])
        others = [(k, p) for i, (k, p) in enumerate(prims) if i != ci]
        for j in range(len(others)):
            k, p = others[j]
            if k != "rod":
                continue
            ar, br = np.array(p[0:3]), np.array(p[3:6])
            Pr = np.array([ar + (br - ar) * t for t in np.linspace(0, 1, 9)])
            w = Pr - A0; s_ = w @ d0; rr = np.sqrt(np.maximum((w * w).sum(1) - s_ * s_, 0))
            near = (s_ >= -0.1 * c[6]) & (s_ <= 1.3 * c[6]) & (rr <= np.clip(s_, 0, c[6]) * math.tan(c[5]) + 0.03)
            if near.mean() < 0.5:
                continue
            trial = [prim_mesh(kk, pp, a.wall) for jj, (kk, pp) in enumerate(others) if jj != j and jj not in dropped]
            fixed_bak = fixed[:]; fixed[:] = trial
            cc = cost(q)
            if cc < bc:
                bc = cc; dropped.append(j)
            else:
                fixed[:] = fixed_bak
        c_cone = bc
    grid = {}
    for p in (0.45, 0.6, 0.75, 0.9, 1.15, 1.35):
        qq = dict(q); qq["p"] = p
        # a dome with the same rim radius covers more near the top: keep the rim (R, L) and only change p
        grid[p] = cc = cost(qq)
        if cc < bc:
            best, bc = qq, cc
    steps = {"p": 0.08, "ka": 0.05, "kL": 0.04, "dth": 0.03, "dph": 0.03, "ds": 0.004}
    for _ in range(4):
        moved = True
        while moved and time.time() - t0 < a.time:
            moved = False
            for k in steps:
                for sg in (-1, 1):
                    qq = dict(best); qq[k] += sg * steps[k]
                    if not (0.25 <= qq["p"] <= 2.0 and qq["ka"] > 0.3 and qq["kL"] > 0.3):
                        continue
                    cc = cost(qq)
                    if cc < bc:
                        best, bc, moved = qq, cc, True
                        break
        steps = {k: v / 2 for k, v in steps.items()}
    open(a.out, "w").write(program(fixed + [shade(best)]))
    log = {"rods_dropped": len(dropped), "cost_cone": round(c_cone, 1), "p_grid": {str(k): round(v, 1) for k, v in grid.items()},
           "cost": round(bc, 1), "shade": {k: round(v, 4) for k, v in best.items()}, "renders": nrender[0],
           "secs": round(time.time() - t0)}
    if a.log:
        json.dump(log, open(a.log, "w"), indent=1)
    print(json.dumps(log))


if __name__ == "__main__":
    sys.exit(main())
