"""Recessed flat faces on box-like objects (inset back panels, recessed door panels).

A flat face that sits a few millimetres behind a rim cannot be seen face-on: the brief's straight
views show the same flat shade, and the rig only darkens depth edges over 2% of the diagonal.
The iso view does see it: the rim's inner walls show as thin strips. This tool starts from the
visual hull, finds the large flat vertical faces the iso view can see, and for each one searches
an inset depth and rim widths (optionally two side-by-side panels) by rendering candidates and
comparing the iso view with the brief (shading plus outline). Changes are kept only when they
beat the plain hull by a clear margin, so a face with no recess stays flat.

No ground truth is read; candidates are rendered through the same rig as any attempt.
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

sys.path.insert(0, os.path.dirname(__file__))
from common import capture, sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM, VIEWS, basis, carve, mesh  # noqa: E402


def load_gray(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("L"), np.float32) / 255.0


def write_program(occ, lo, vs, sigma, path, note):
    V, F = mesh(occ, lo, vs, sigma)
    data = base64.b64encode(zlib.compress(V.astype(np.float32).tobytes() + F.astype(np.int32).tobytes(), 9)).decode()
    src = PROGRAM.format(nv=len(V), nf=len(F), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes (no ground truth used).", note)
    open(path, "w").write(src)


class Judge:
    def __init__(self, ref, views):
        self.ref = ref; self.views = views
        self.masks = dict(np.load(os.path.join(ref, "masks.npz")))
        self.gray = {v: load_gray(os.path.join(ref, f"view_{v}.png")) for v in views}

    def __call__(self, occ, lo, vs, sigma):
        tmp = tempfile.mkdtemp()
        try:
            prog = os.path.join(tmp, "c.py")
            write_program(occ, lo, vs, sigma, prog, "candidate")
            st = capture(prog, os.path.join(tmp, "cap"), frame=os.path.join(self.ref, "frame.json"), occupancy=False)
            if not st.get("ok"):
                return 1e9
            A = np.load(os.path.join(tmp, "cap", "views.npz"))
            tot = 0.0
            for v in self.views:
                r = self.masks[f"{v}_mask"]; a = A[f"{v}_mask"]
                g = load_gray(os.path.join(tmp, "cap", f"view_{v}.png"))
                tot += float(np.abs(self.gray[v] - g)[r & a].sum()) + float((r ^ a).sum())
            return tot
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def faces(occ, lo, vs, frame, min_fill=0.5):
    """Large flat vertical faces of the hull: (normal, plane coordinate, tangent, t-range, z-range)."""
    P = np.argwhere(occ) * vs + lo
    out = []
    for n in (np.array([1., 0, 0]), np.array([-1., 0, 0]), np.array([0, 1., 0]), np.array([0, -1., 0])):
        t = np.array([-n[1], n[0], 0.0])
        s = P @ n; c = s.max()
        lay = P[s >= c - 1.5 * vs]
        if len(lay) < 50:
            continue
        tt = lay @ t; zz = lay[:, 2]
        t0, t1, z0, z1 = tt.min(), tt.max(), zz.min(), zz.max()
        area = (t1 - t0) * (z1 - z0)
        fill = len(lay) * vs * vs / max(area, 1e-9)
        if fill >= min_fill and (t1 - t0) > 20 * vs and (z1 - z0) > 20 * vs:
            out.append(dict(n=n, t=t, c=float(c), t0=float(t0), t1=float(t1), z0=float(z0), z1=float(z1), fill=float(fill)))
    return out


def iso_sees(n, frame):
    fwd = basis(*VIEWS["iso"])[0]      # direction from the camera into the scene
    to_cam = -np.asarray(fwd, float)
    return float(n @ to_cam)


def apply_inset(occ, lo, vs, fc, d, wl, wr, wt, wb, k=1):
    if d <= 0:
        return occ
    G = np.argwhere(occ); P = G * vs + lo
    s = P @ fc["n"]; tt = P @ fc["t"]; zz = P[:, 2]
    sel = s > fc["c"] - d
    za, zb_ = fc["z0"] + wb, fc["z1"] - wt
    inner = np.zeros(len(G), bool)
    if k == 1:
        inner = (tt > fc["t0"] + wl) & (tt < fc["t1"] - wr)
    else:   # k side-by-side panels, each framed by wl / wr; the mid stile is wl + wr wide
        span = (fc["t1"] - fc["t0"]) / k
        for i in range(k):
            a = fc["t0"] + i * span
            inner |= (tt > a + wl) & (tt < a + span - wr)
    inner &= (zz > za) & (zz < zb_)
    out = occ.copy(); out[tuple(G[sel & inner].T)] = False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sub", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.6)
    ap.add_argument("--margin", type=float, default=0.03, help="keep an inset only if it lowers the iso cost by this share")
    ap.add_argument("--views", default="iso")
    ap.add_argument("--unseen-inset", type=float, default=0.0,
                    help="inset (m) for large flat faces no view sees, e.g. 0.012 for a cabinet back; 0 leaves them flat")
    ap.add_argument("--unseen-rim", type=float, default=0.02)
    ap.add_argument("--max-rim", type=float, default=0.08, help="rims wider than this are not real frames; a search that wants one is overfitting")
    ap.add_argument("--occ", default=None, help="start from another tool's saved voxel grid (*_occ.npz) instead of the hull")
    ap.add_argument("--start", default=None, help="a previous run's JSON log: start each face from its best and refine finely")
    ap.add_argument("--free-hidden", action="store_true",
                    help="search rims whose inner wall the iso view cannot see (default: tie each to its visible partner, "
                         "since nothing in the brief constrains it)")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    if a.occ:
        z = np.load(a.occ); occ, lo, vs = z["occ"], z["lo"], float(z["vs"])
    else:
        occ, lo, vs = carve(frame, masks, a.sub)
    judge = Judge(ref, a.views.split(","))
    base = judge(occ, lo, vs, a.sigma)
    log = {"base_cost": round(base, 1), "faces": []}
    cur = occ; cur_cost = base
    prev = {}
    if a.start:
        for e in json.load(open(a.start)).get("faces", []):
            if e.get("kept"):
                prev[tuple(round(t) for t in e["normal"])] = e["best"]
    flist = faces(occ, lo, vs, frame)
    # the prior goes on one face only: the back. Prefer the unseen face whose opposite face is not flat
    # (doors with handles stick out), else the unseen face across the shorter horizontal extent.
    def unseen(fc):
        return max(float(fc["n"] @ -np.asarray(basis(*VIEWS[w])[0], float)) for w in VIEWS) < 0.15
    ns = [tuple(int(round(t)) for t in f["n"]) for f in flist]
    back = None
    us = [f for f in flist if unseen(f)]
    allax = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    missing = [m for m in allax if m not in ns]          # not flat: usually the side with door handles
    seen_back = None
    if len(missing) == 1:
        ob = tuple(-t for t in missing[0])
        seen_back = next((f for f in flist if tuple(int(round(t)) for t in f["n"]) == ob and not unseen(f)), None)
    if seen_back is not None:
        us = []   # the back (opposite the handles) is seen, so it is searched like any face; no prior on a side
    if us:
        opp_missing = [f for f in us if tuple(-int(round(t)) for t in f["n"]) not in ns]
        if len(opp_missing) == 1:
            back = opp_missing[0]
        else:
            ext = {0: float(occ.shape[0]), 1: float(occ.shape[1])}
            back = min(us, key=lambda f: ext[int(np.argmax(np.abs(f["n"])))])
    for fc in flist:
        vis = iso_sees(fc["n"], frame)
        ent = {"normal": fc["n"].tolist(), "iso_facing": round(vis, 3), "fill": round(fc["fill"], 3)}
        if vis < 0.15:
            seen = max(float(fc["n"] @ -np.asarray(basis(*VIEWS[w])[0], float)) for w in VIEWS)
            if a.unseen_inset > 0 and seen < 0.15 and fc is back:
                # no view sees this face: apply the prior inset (cabinet backs sit ~1 cm behind the sides)
                cur = apply_inset(cur, lo, vs, fc, a.unseen_inset, a.unseen_rim, a.unseen_rim, a.unseen_rim, a.unseen_rim, 1)
                ent["prior_inset"] = [a.unseen_inset, a.unseen_rim]
            else:
                ent["skipped"] = "iso does not see this face"
            log["faces"].append(ent); continue
        p = dict(d=0.0, wl=0.02, wr=0.02, wt=0.02, wb=0.02, k=1)
        # a rim's inner wall faces into the recess: left rim +t, right rim -t, top -z, bottom +z.
        # The iso view sees a wall only if it faces the camera, so the other rims are unconstrained
        # by the brief; tie each to its visible partner (case furniture frames are symmetric).
        to_cam = -np.asarray(basis(*VIEWS["iso"])[0], float)
        wall = {"wl": fc["t"], "wr": -fc["t"], "wt": np.array([0, 0, -1.0]), "wb": np.array([0, 0, 1.0])}
        hidden = [] if a.free_hidden else [k_ for k_, w in wall.items() if float(w @ to_cam) < 0.05]
        side = [k_ for k_ in ("wl", "wr") if k_ not in hidden]
        partner = {"wl": "wr", "wr": "wl", "wt": side[0] if side else "wl", "wb": "wt"}
        partner = {h: partner[h] for h in hidden if partner[h] not in hidden}
        ent["tied_rims"] = partner

        def tie(q):
            q = dict(q)
            for h, src in partner.items():
                q[h] = q[src]
            return q

        def cost(q):
            q = tie(q)
            return judge(apply_inset(cur, lo, vs, fc, q["d"], q["wl"], q["wr"], q["wt"], q["wb"], q["k"]), lo, vs, a.sigma)
        best = dict(p); best_c = cur_cost
        key_n = tuple(int(round(t)) for t in fc["n"])
        if a.start:
            if key_n not in prev:
                ent["skipped"] = "no inset in the start log"; log["faces"].append(ent); continue
            best = dict(prev[key_n]); best_c = cost(best)
        for d in (() if a.start else (0.004, 0.008, 0.012, 0.016, 0.02, 0.025)):
            q = dict(p, d=d); c = cost(q)
            if c < best_c:
                best, best_c = q, c
        if best["d"] > 0 and not a.start:
            for key, grid in (("wl", (0.008, 0.012, 0.016, 0.02, 0.03, 0.05, 0.07, 0.1)), ("wr", (0.008, 0.012, 0.016, 0.02, 0.03, 0.05, 0.07, 0.1)),
                              ("wt", (0.008, 0.012, 0.016, 0.02, 0.03, 0.05, 0.07, 0.1)), ("wb", (0.0, 0.008, 0.016, 0.02, 0.03, 0.05, 0.07, 0.1)),
                              ("k", (1, 2)), ("d", (best["d"] - 0.002, best["d"] + 0.002, best["d"] + 0.004))):
                if key in partner:
                    continue
                for val in grid:
                    if val == best[key] or (key == "d" and val <= 0):
                        continue
                    q = dict(best); q[key] = val; c = cost(q)
                    if c < best_c:
                        best, best_c = q, c
        if best["d"] > 0:   # local refinement of the rims and depth
            rim = (-0.004, -0.002, -0.001, 0.001, 0.002, 0.004) if a.start else (-0.01, -0.005, 0.005, 0.01, 0.02)
            dd = (-0.002, -0.001, 0.001, 0.002) if a.start else (-0.003, -0.0015, 0.0015, 0.003)
            for _ in range(3):
                improved = False
                for key, steps in (("wl", rim), ("wr", rim), ("wt", rim), ("wb", rim), ("d", dd)):
                    if key in partner:
                        continue
                    for st_ in steps:
                        q = dict(best); q[key] = round(best[key] + st_, 4)
                        if q[key] < (0.0005 if key == "d" else 0.0) or (key != "d" and q[key] > a.max_rim):
                            continue
                        c = cost(q)
                        if c < best_c:
                            best, best_c, improved = q, c, True
                if not improved:
                    break
        best = tie(best)
        ent.update(best=best, cost=round(best_c, 1), before=round(cur_cost, 1))
        if best["d"] > 0 and best_c < cur_cost * (1 - a.margin):
            cur = apply_inset(cur, lo, vs, fc, best["d"], best["wl"], best["wr"], best["wt"], best["wb"], best["k"])
            cur_cost = best_c; ent["kept"] = True
        else:
            ent["kept"] = False
        log["faces"].append(ent)
    write_program(cur, lo, vs, a.sigma, a.out,
                  "Visual hull with recessed flat faces fitted to the iso view (face_inset_from_brief); no ground truth used.")
    log["final_cost"] = round(cur_cost, 1)
    print(json.dumps(log, default=float))


if __name__ == "__main__":
    sys.exit(main())
