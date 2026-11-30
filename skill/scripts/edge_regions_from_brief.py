"""Remove phantom steps from the visual hull using the brief's depth-edge lines.

The rig darkens pixels where the depth jumps by more than 2% of the diagonal. So inside any patch of
the brief that has no dark line, the true surface is continuous. When the visual hull shows a jump
inside such a patch, the near side of the jump is a phantom: hull material that only exists because
no view could carve it (a hub hidden behind a screen and above a wide base, a part tucked behind a
panel). This tool:

1. carves the visual hull and z-buffers it in each view;
2. finds the brief's edge lines (pixels about 0.55x darker than their neighbours);
3. in each edge-free patch, finds the hull's own jumps; the near pieces are carved back to the
   depth of the far piece around them;
4. restores any carved voxel some view needs to keep its outline;
5. repeats, since carving can uncover further phantom steps.

No ground truth is read.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import zlib

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
from common import sample_dirs  # noqa: E402
from hull_from_brief import PROGRAM, VIEWS, basis, carve, mesh  # noqa: E402


def load_gray(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("L"), np.float32) / 255.0


def ref_edges(g, m):
    big = ndimage.grey_dilation(np.where(m, g, 0), size=3)
    return m & (g < 0.72 * big)


def proj(P, frame, view, res, px):
    c = np.array(frame["center"]); f, r, u = basis(*VIEWS[view])
    Q = P - c
    return (np.floor(Q @ r / px + res / 2).astype(int), np.floor(res / 2 - Q @ u / px).astype(int), Q @ f)


def zbuffer(G, P, frame, view, res, px):
    col, row, dep = proj(P, frame, view, res, px)
    ok = (col >= 0) & (col < res) & (row >= 0) & (row < res)
    zb = np.full((res, res), np.inf)
    np.minimum.at(zb, (row[ok], col[ok]), dep[ok])
    return zb, col, row, dep, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sub", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.6)
    ap.add_argument("--views", default="front,right,top,iso")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--band", type=int, default=0, help="pixels of the edge band carved along with a phantom piece; 0 tries 1 and 2 and keeps the better")
    ap.add_argument("--max-cands", type=int, default=12)
    ap.add_argument("--min-gain", type=int, default=3, help="keep a carve only if it removes this many mismatched edge pixels")
    ap.add_argument("--min-px", type=int, default=12, help="ignore phantom pieces smaller than this (pixels)")
    a = ap.parse_args()
    ref = sample_dirs(a.id)["ref"]
    frame = json.load(open(os.path.join(ref, "frame.json")))
    masks = dict(np.load(os.path.join(ref, "masks.npz")))
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res; diag = frame["diag"]
    jump = 0.02 * diag
    occ, lo, vs = carve(frame, masks, a.sub)
    occ0 = occ.copy()
    views = a.views.split(",")
    edges = {v: ndimage.binary_dilation(ref_edges(load_gray(os.path.join(ref, f"view_{v}.png")), masks[f"{v}_mask"]))
             for v in views}
    log = []
    inner = {v: ndimage.binary_erosion(masks[f"{v}_mask"], iterations=2) for v in VIEWS}
    raw = {v: ref_edges(load_gray(os.path.join(ref, f"view_{v}.png")), masks[f"{v}_mask"]) & inner[v] for v in VIEWS}
    rawd = {v: ndimage.binary_dilation(raw[v], iterations=2) for v in VIEWS}

    def mismatch(o):
        """edge lines the model draws that the brief lacks, plus brief lines the model misses (interior only)"""
        G_ = np.argwhere(o); P_ = G_ * vs + lo; tot = 0
        for w in VIEWS:
            zb_, *_ = zbuffer(G_, P_, frame, w, res, px)
            zf_ = np.where(masks[f"{w}_mask"] & np.isfinite(zb_), zb_, np.nan)
            st_ = np.zeros((res, res), bool)
            for dr, dc in ((0, 1), (1, 0)):
                ss = np.abs(zf_[: res - dr, : res - dc] - zf_[dr:, dc:]) > jump
                st_[: res - dr, : res - dc] |= ss; st_[dr:, dc:] |= ss
            st_ &= inner[w]
            tot += int((st_ & ~rawd[w]).sum()) + int((raw[w] & ~ndimage.binary_dilation(st_, iterations=2)).sum())
        return tot
    def run(occ, band):
        log = []
        e_cur = mismatch(occ); log.append({"edge_mismatch_hull": e_cur})
        for it in range(a.iters):
            removed_total = 0
            for v in views:
                G = np.argwhere(occ); P = G * vs + lo
                zb, col, row, dep, ok = zbuffer(G, P, frame, v, res, px)
                m = masks[f"{v}_mask"] & np.isfinite(zb)
                # hull's own steps: neighbouring pixels whose depths differ by more than the rig's edge rule
                zf = np.where(m, zb, np.nan)
                step = np.zeros_like(m)
                for dr, dc in ((0, 1), (1, 0)):
                    a1 = zf[: res - dr, : res - dc]; a2 = zf[dr:, dc:]
                    s = np.abs(a1 - a2) > jump
                    step[: res - dr, : res - dc] |= s; step[dr:, dc:] |= s
                patches, npch = ndimage.label(m & ~edges[v])
                cands = []
                for pi in range(1, npch + 1):
                    pm = patches == pi
                    if not (pm & step).any():
                        continue
                    pieces, nk = ndimage.label(pm & ~step)
                    if nk < 2:
                        continue
                    med = ndimage.median(np.where(pm, zb, 0), pieces, range(1, nk + 1))
                    size = ndimage.sum(pm, pieces, range(1, nk + 1))
                    far = int(np.argmax(np.where(size >= a.min_px, med, -np.inf))) + 1
                    far_d = float(med[far - 1])
                    for k in range(1, nk + 1):
                        if k == far or size[k - 1] < a.min_px or med[k - 1] > far_d - jump:
                            continue
                        pk = pieces == k
                        ring = ndimage.binary_dilation(pk, iterations=3) & (pieces == far)
                        tgt = float(np.median(zb[ring])) if ring.any() else far_d
                        # also take the far half of the (dilated) edge band next to this piece, so the
                        # surviving part ends at the middle of the brief's edge line, not a band's width out
                        pk2 = ((ndimage.binary_dilation(pk, iterations=1) & pm) |
                               (ndimage.binary_dilation(pk, iterations=band) & edges[v] & m)) & (zb < tgt - jump * 0.5)
                        if pk2.any():
                            cands.append((int(size[k - 1]), pk2, tgt - 0.005 * diag))
                cands.sort(key=lambda c: -c[0])
                for sz, pk2, tgt in cands[: a.max_cands]:
                    G = np.argwhere(occ); P = G * vs + lo
                    col, row, dep = proj(P, frame, v, res, px)
                    ok = (col >= 0) & (col < res) & (row >= 0) & (row < res)
                    cut = np.zeros(len(G), bool)
                    cut[ok] = pk2[row[ok], col[ok]] & (dep[ok] < tgt)
                    if not cut.any():
                        continue
                    new = occ.copy(); new[tuple(G[cut].T)] = False
                    Gc = G[cut]; Pc = Gc * vs + lo; need = np.zeros(len(Gc), bool)
                    Gn = np.argwhere(new); Pn = Gn * vs + lo
                    for w in VIEWS:
                        cn, rn, _ = proj(Pn, frame, w, res, px)
                        okn = (cn >= 0) & (cn < res) & (rn >= 0) & (rn < res)
                        cov = np.zeros((res, res), bool); cov[rn[okn], cn[okn]] = True
                        cc, rc, _ = proj(Pc, frame, w, res, px)
                        okc = (cc >= 0) & (cc < res) & (rc >= 0) & (rc < res)
                        lost = masks[f"{w}_mask"] & ~cov
                        need[okc] |= lost[rc[okc], cc[okc]]
                    new[tuple(Gc[need].T)] = True
                    e_new = mismatch(new)
                    kept = e_new < e_cur - a.min_gain
                    log.append({"iter": it, "view": v, "piece_px": sz, "carved_vox": int(cut.sum() - need.sum()),
                                "restored": int(need.sum()), "edge_mismatch": [e_cur, e_new], "kept": bool(kept)})
                    if kept:
                        occ = new; e_cur = e_new; removed_total += int(cut.sum() - need.sum())
            if removed_total == 0:
                break
        return occ, log, e_cur

    best = None
    for band in ([1, 2] if a.band == 0 else [a.band]):
        o_, l_, e_ = run(occ, band)
        if best is None or e_ < best[2]:
            best = (o_, l_ + [{"band": band, "final_edge_mismatch": e_}], e_)
        else:
            best[1].append({"band_tried": band, "final_edge_mismatch": e_})
    occ, log, _ = best
    V, F = mesh(occ, lo, vs, a.sigma)
    data = base64.b64encode(zlib.compress(V.astype(np.float32).tobytes() + F.astype(np.int32).tobytes(), 9)).decode()
    src = PROGRAM.format(nv=len(V), nf=len(F), data=data).replace(
        "Visual-hull baseline carved from the brief's four silhouettes (no ground truth used).",
        "Visual hull with phantom steps removed using the brief's depth-edge lines (edge_regions_from_brief); no ground truth used.")
    open(a.out, "w").write(src)
    np.savez_compressed(a.out.replace(".py", "_occ.npz"), occ=occ, lo=lo, vs=vs)
    print(json.dumps({"vox_before": int(occ0.sum()), "vox_after": int(occ.sum()), "steps": log}))


if __name__ == "__main__":
    sys.exit(main())
