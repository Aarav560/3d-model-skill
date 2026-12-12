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


def cap_mesh(A, d, r0, s0, h, seg=48, rings=8):
    """Closed dome over the shade's cut top: radius r0 at s0, bulging h back along -d (h = 0: a flat lid)."""
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(d, a); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
    t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V, F = [], []
    for ph in np.linspace(0, np.pi / 2, rings, endpoint=False):
        for x in t:
            V.append(A + (s0 - h * math.sin(ph)) * d + r0 * math.cos(ph) * (math.cos(x) * e1 + math.sin(x) * e2))
    V.append(A + (s0 - h) * d)
    for i in range(rings - 1):
        for j in range(seg):
            a_, b_ = i * seg + j, i * seg + (j + 1) % seg
            F.extend([(a_, b_, a_ + seg), (b_, b_ + seg, a_ + seg)])
    top = len(V) - 1
    for j in range(seg):
        F.append(((rings - 1) * seg + j, (rings - 1) * seg + (j + 1) % seg, top))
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
    ap.add_argument("--cap", action="store_true", help="also try closing the shade's top with a dome (bulge searched)")
    ap.add_argument("--refine-prims", action="store_true",
                    help="after the shade, nudge the base disc (radius, height, centre) and each rod's radius, and drop "
                         "any rod the renders say is junk")
    ap.add_argument("--rod-ends", action="store_true",
                    help="with --refine-prims: also try each near-vertical rod stood upright, then nudge every rod end "
                         "by a pixel along x, y and z (a post fitted with a slight lean)")
    ap.add_argument("--hinge", action="store_true",
                    help="try a short fat cylinder across each bend where two arm rods meet (an elbow hinge), "
                         "axis normal to the two arms, size searched on the rendered views")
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
        s0 = max(c[7] * q["kL"], 1e-4)
        V, F = shell_mesh(A, d, R, L, q["p"], s0, a.wall)
        if q.get("cap", -1) >= 0:
            Vc, Fc = cap_mesh(A, d, R * (s0 / L) ** q["p"], s0, q["cap"] * R * (s0 / L) ** q["p"])
            V, F = np.concatenate([V, Vc]), np.concatenate([F, Fc + len(V)])
        return V, F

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
    if a.cap:
        caps = {}
        for hb in (0.0, 0.4, 0.8, 1.2):
            qq = dict(best); qq["cap"] = hb
            caps[hb] = cc = cost(qq)
            if cc < bc:
                best, bc = qq, cc
        grid["cap"] = {str(k): round(v, 1) for k, v in caps.items()}
        if "cap" in best:
            steps["cap"] = 0.15
    for _ in range(4):
        moved = True
        while moved and time.time() - t0 < a.time:
            moved = False
            for k in steps:
                for sg in (-1, 1):
                    qq = dict(best); qq[k] += sg * steps[k]
                    if not (0.25 <= qq["p"] <= 2.0 and qq["ka"] > 0.3 and qq["kL"] > 0.3 and qq.get("cap", 0) >= 0):
                        continue
                    cc = cost(qq)
                    if cc < bc:
                        best, bc, moved = qq, cc, True
                        break
        steps = {k: v / 2 for k, v in steps.items()}
    nref = {"disc": 0, "rod_r": 0, "rod_drop": 0, "upright": 0, "rod_end": 0}
    fr_ = json.load(open(os.path.join(ref, "frame.json"))); px_ = fr_["view_width"] / fr_.get("res_px", 256)
    others = [(k, list(map(float, p))) for i, (k, p) in enumerate(prims) if i != ci]
    alive = [True] * len(others)
    for j in dropped:
        alive[j] = False
    if a.refine_prims:
        def rebuild():
            fixed[:] = [prim_mesh(k, p, a.wall) for (k, p), al in zip(others, alive) if al]
        for rnd in range(2):
            for j, (k, p) in enumerate(others):
                if not alive[j] or time.time() - t0 > a.time:
                    continue
                if k == "disc":       # [x, y, z0, z1, r]
                    for idx, stp in ((4, 0.03 * p[4]), (3, 0.004), (0, 0.004), (1, 0.004)):
                        for _ in range(4):
                            moved = False
                            for sg in (-1, 1):
                                old = p[idx]; p[idx] = old + sg * stp; rebuild(); cc = cost(best)
                                if cc < bc:
                                    bc, moved = cc, True; nref["disc"] += 1; break
                                p[idx] = old
                            if not moved:
                                break
                elif k == "rod":
                    if a.rod_ends and rnd == 0:
                        e0, e1 = np.array(p[0:3]), np.array(p[3:6]); dv = e1 - e0; ln = float(np.linalg.norm(dv))
                        if ln > 6 * px_ and abs(dv[2]) > math.cos(math.radians(10)) * ln:
                            lo_e = 0 if p[2] <= p[5] else 3
                            for xy in (p[lo_e:lo_e + 2], [(p[0] + p[3]) / 2, (p[1] + p[4]) / 2]):
                                old = list(p); p[0], p[1] = xy[0], xy[1]; p[3], p[4] = xy[0], xy[1]; rebuild(); cc = cost(best)
                                if cc < bc:
                                    bc = cc; nref["upright"] += 1; break
                                p[:] = old
                        if ln > 6 * px_:
                            for idx in range(6):
                                for sg in (-1, 1):
                                    old = p[idx]; p[idx] = old + sg * px_; rebuild(); cc = cost(best)
                                    if cc < bc:
                                        bc = cc; nref["rod_end"] += 1; break
                                    p[idx] = old
                    alive[j] = False; rebuild(); cc = cost(best)
                    if cc < bc:
                        bc = cc; nref["rod_drop"] += 1; continue
                    alive[j] = True
                    for _ in range(3):
                        moved = False
                        for f_ in (0.8, 1.25):
                            old = p[6]; p[6] = max(old * f_, 0.002); rebuild(); cc = cost(best)
                            if cc < bc:
                                bc, moved = cc, True; nref["rod_r"] += 1; break
                            p[6] = old
                        if not moved:
                            break
            rebuild()
    hinges = []
    if a.hinge:
        # practice lamps (three of them) lost .01 to .03 of depth at the elbow: the brief shows a barrel hinge
        # two to three arm widths across where the fit only has the arms' rod ends meeting
        def rebuild_h(extra):
            fixed[:] = [prim_mesh(k, p, a.wall) for (k, p), al in zip(others, alive) if al] + \
                       [prim_mesh("rod", h, a.wall) for h in extra]
        rods = [(np.array(p[0:3]), np.array(p[3:6]), p[6]) for (k, p), al in zip(others, alive) if al and k == "rod"]
        joints = []
        for i1 in range(len(rods)):
            for i2 in range(i1 + 1, len(rods)):
                a1, b1, r1 = rods[i1]; a2, b2, r2 = rods[i2]
                ends = [(e, f) for e in (a1, b1) for f in (a2, b2)]
                e, f = min(ends, key=lambda t: np.linalg.norm(t[0] - t[1]))
                if np.linalg.norm(e - f) > 8 * px_ or min(e[2], f[2]) < 0.1:  # the fit can leave a gap at the bend
                    continue
                d1, d2 = b1 - a1, b2 - a2
                d1 = d1 / (np.linalg.norm(d1) + 1e-12); d2 = d2 / (np.linalg.norm(d2) + 1e-12)
                ax = np.cross(d1, d2); n_ = np.linalg.norm(ax)
                if n_ < math.sin(math.radians(12)):
                    continue
                joints.append(((e + f) / 2, ax / n_, max(r1, r2)))
        for J_, ax, rr in joints:
            if time.time() - t0 > a.time:
                break
            cand = None
            for kr in (1.6, 2.2, 2.8, 3.5):
                for kh in (0.8, 1.2, 1.8):
                    R_, H_ = kr * rr, kh * kr * rr
                    h = list(map(float, J_ - H_ * ax)) + list(map(float, J_ + H_ * ax)) + [float(R_)]
                    rebuild_h(hinges + [h]); cc = cost(best)
                    if cc < bc:
                        bc, cand = cc, h
            if cand is not None:
                hinges.append(cand)
        rebuild_h(hinges)
    open(a.out, "w").write(program(fixed + [shade(best)]))
    log = {"refine": nref, "hinges": len(hinges), "prims": [[k, p] for (k, p), al in zip(others, alive) if al] + [["rod", h] for h in hinges], "rods_dropped": len(dropped), "cost_cone": round(c_cone, 1), "p_grid": {str(k): (round(v, 1) if not isinstance(v, dict) else v) for k, v in grid.items()},
           "cost": round(bc, 1), "shade": {k: round(v, 4) for k, v in best.items()}, "renders": nrender[0],
           "secs": round(time.time() - t0)}
    if a.log:
        json.dump(log, open(a.log, "w"), indent=1)
    print(json.dumps(log))


if __name__ == "__main__":
    sys.exit(main())
