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
from mvsfs_from_brief import restore_outline  # noqa: E402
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
    ap.add_argument("--judge", default="shade", choices=["shade", "edge", "both"],
                    help="shade: rendered shading against the brief; edge: depth-edge lines against the brief's dark lines "
                         "(fast, sees where a bay's back meets its sides in the iso view); both: sum, edge scaled to shade")
    ap.add_argument("--back-prior", type=float, default=0.015,
                    help="metres from the rear to a shared bay back (panel plus set-in) when the judge can't tell depths apart; 0 turns it off")
    ap.add_argument("--free-depths", action="store_true",
                    help="let every bay take its own depth (default: bays clear of the outline share one back panel)")
    ap.add_argument("--rails", action="store_true",
                    help="also search a set-back for the strips between stacked bays (shelf front edges set behind the sides)")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    occ, lo, vs = carve(frame, masks, a.sub)
    judge_views = ("iso",) + tuple(v for v in a.views.split(",") if v != "iso")
    Js = Judge(ref, judge_views)
    diag = frame["diag"]; jump = 0.02 * diag
    e_inner = {w: ndimage.binary_erosion(masks[f"{w}_mask"], iterations=2) for w in judge_views}
    e_raw = {w: ref_edges(load_gray(os.path.join(ref, f"view_{w}.png")), masks[f"{w}_mask"]) & e_inner[w] for w in judge_views}
    e_rawd = {w: ndimage.binary_dilation(e_raw[w], iterations=1) for w in judge_views}

    def ecost(o):
        """depth-edge lines the model draws that the brief lacks, plus brief lines the model misses"""
        P_ = np.argwhere(o) * vs + lo; tot = 0
        for w in judge_views:
            zb_ = zbuffer(None, P_, frame, w, res, px)[0]
            zf_ = np.where(masks[f"{w}_mask"] & np.isfinite(zb_), zb_, np.nan)
            st_ = np.zeros((res, res), bool)
            for dr, dc in ((0, 1), (1, 0)):
                ss = np.abs(zf_[: res - dr, : res - dc] - zf_[dr:, dc:]) > jump
                st_[: res - dr, : res - dc] |= ss; st_[dr:, dc:] |= ss
            st_ &= e_inner[w]
            tot += int((st_ & ~e_rawd[w]).sum()) + int((e_raw[w] & ~ndimage.binary_dilation(st_, iterations=1)).sum())
        return float(tot)
    e_scale = [None]

    def J(o, lo_, vs_, sigma):
        if a.judge == "shade":
            return Js(o, lo_, vs_, sigma)
        e = ecost(o)
        if a.judge == "edge":
            return e
        sh = Js(o, lo_, vs_, sigma)
        if e_scale[0] is None:
            e_scale[0] = sh / max(e, 1.0)
        return sh + e_scale[0] * e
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
            return restore_outline(cur, o, lo, vs, frame, masks, res, px)

        fr = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98]
        tried = {}
        for f in fr:
            ds = [f] * len(B); o_ = carved(ds); tried[tuple(ds)] = J(o_, lo, vs, a.sigma)
            if os.environ.get("POCKETS_DEBUG"):
                print(json.dumps({"f": f, "vox": int(o_.sum()), "raw_cut": int((cur & ~o_).sum())}), flush=True)
        if os.environ.get("POCKETS_DEBUG"):
            print(json.dumps({"grid": {str(k[0]): round(c, 1) for k, c in tried.items()}}), flush=True)
        best = min(tried, key=tried.get)
        best_cost = tried[best]
        ds = list(best)
        inner_b = ndimage.binary_erosion(m, iterations=4)
        shared = [] if a.free_depths else [i for i, b in enumerate(B) if not (b & ~inner_b).any()]
        free_i = [i for i in range(len(B)) if i not in shared]
        for i in free_i:
            for f in [0.0] + fr:
                t = list(ds); t[i] = f
                if tuple(t) in tried:
                    continue
                c = J(carved(t), lo, vs, a.sigma); tried[tuple(t)] = c
                if c < best_cost:
                    best_cost, ds = c, t
        if shared:                                  # one back panel: step the shared depth together
            for dd in (-0.04, -0.02, -0.01, 0.01, 0.02, 0.04):
                t = list(ds)
                for i in shared:
                    t[i] = min(max(ds[i] + dd, 0.0), 0.995)
                if tuple(t) in tried:
                    continue
                c = J(carved(t), lo, vs, a.sigma); tried[tuple(t)] = c
                if c < best_cost:
                    best_cost, ds = c, t
        if shared and a.back_prior > 0:
            # past some depth no view sees a bay's back (the iso ray is blocked by the shelf and sides), so the
            # judge is flat there and the search returns noise. If the prior depth costs about the same, take it.
            T_ = max(thick[i] for i in shared)
            fp = min(max(1.0 - a.back_prior / max(T_, 1e-6), 0.0), 0.995)
            t = list(ds)
            for i in shared:
                t[i] = fp
            cp = tried.get(tuple(t))
            if cp is None:
                cp = J(carved(t), lo, vs, a.sigma); tried[tuple(t)] = cp
            log.setdefault("back_prior", {})[v] = {"depth_frac": round(fp, 3), "cost": round(cp, 1), "search_best": round(best_cost, 1)}
            if cp <= best_cost * 1.01:
                ds, best_cost = t, min(cp, best_cost) if cp <= best_cost else cp
        for i in free_i:                            # fine step around each free bay's depth
            for dd in (-0.04, -0.02, 0.02, 0.04):
                t = list(ds); t[i] = min(max(ds[i] + dd, 0.0), 0.995)
                if tuple(t) in tried or ds[i] == 0:
                    continue
                c = J(carved(t), lo, vs, a.sigma); tried[tuple(t)] = c
                if c < best_cost:
                    best_cost, ds = c, t
        # the bay mask stops short of the brief's edge line, and its corners come out rounded; the true opening
        # runs to the line's middle and is usually a rectangle. Try growing each bay by one pixel and squaring it.
        e_v = ref_edges(g, m)
        inner_v = ndimage.binary_erosion(m, iterations=4)
        shape_best = "as found"
        for gname, grow, rect in (("grow 1", 1, False), ("rect", 0, True), ("rect + grow 1", 1, True)):
            B2 = []
            for b in B:
                b2 = b.copy()
                if rect and not (b & ~inner_v).any():   # square only bays clear of the outline (not a plinth between legs)
                    rr, cc = np.nonzero(b); box = np.zeros_like(b); box[rr.min():rr.max() + 1, cc.min():cc.max() + 1] = True
                    if b.sum() / box.sum() > 0.85:
                        b2 = box & m
                if grow:
                    b2 = b2 | (ndimage.binary_dilation(b2, iterations=grow) & m & e_v)
                B2.append(b2)
            sel2 = []
            for b in B2:
                s2 = ok.copy(); s2[ok] = b[row[ok], col[ok]]; sel2.append(s2)
            o = cur.copy()
            for s2, d, T in zip(sel2, ds, thick):
                if d > 0:
                    o[tuple(idx[s2 & (dep < front + d * T)].T)] = False
            o = restore_outline(cur, o, lo, vs, frame, masks, res, px)
            c = J(o, lo, vs, a.sigma)
            if c < best_cost:
                best_cost, shape_best, sel = c, gname, sel2
        info = {"bays": len(B), "depth_frac": ds, "thick_m": [round(t, 4) for t in thick], "bay_shape": shape_best,
                "cost": round(best_cost, 1), "before": round(cur_cost, 1)}
        if best_cost < cur_cost * (1 - a.margin):
            cur, cur_cost = carved(ds), best_cost; info["kept"] = True
        else:
            info["kept"] = False
        if a.rails and len(B) >= 2:
            # strips between vertically stacked bays, limited to the columns both bays span (not the side panels)
            rail = np.zeros_like(m)
            boxes = []
            for b in B:
                rr, cc = np.nonzero(b); boxes.append((rr.min(), rr.max(), cc.min(), cc.max()))
            boxes.sort()
            for (r0, r1, c0, c1), (q0, q1, d0, d1) in zip(boxes, boxes[1:]):
                lo_c, hi_c = max(c0, d0), min(c1, d1)
                if q0 > r1 + 1 and hi_c > lo_c:
                    rail[r1 + 1:q0, lo_c:hi_c + 1] = True
            rail &= m
            if rail.any():
                idx = np.argwhere(cur); P = idx * vs + lo
                zb, col, row, dep, ok = zbuffer(cur, P, frame, v, res, px)
                s_ = ok.copy(); s_[ok] = rail[row[ok], col[ok]]
                front = np.full(len(P), np.inf); front[ok] = zb[row[ok], col[ok]]
                rtried = {}
                for sb in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06):
                    o = cur.copy(); o[tuple(idx[s_ & (dep < front + sb)].T)] = False
                    rtried[sb] = (J(o, lo, vs, a.sigma), o)
                sb = min(rtried, key=lambda k: rtried[k][0])
                info["rails"] = {"px": int(rail.sum()), "setback_m": sb, "cost": round(rtried[sb][0], 1), "before": round(cur_cost, 1)}
                if rtried[sb][0] < cur_cost * (1 - a.margin / 3):
                    cur, cur_cost = rtried[sb][1], rtried[sb][0]; info["rails"]["kept"] = True
        log["views"][v] = info
        print(json.dumps({v: info}), flush=True)
    write_program(cur, lo, vs, a.sigma, a.out, "hull with open bays carved from the brief's edge lines")
    np.savez_compressed(a.out.replace(".py", "_occ.npz"), occ=cur, lo=lo, vs=vs)
    log["final_cost"] = round(cur_cost, 1)
    print(json.dumps(log))


if __name__ == "__main__":
    main()
