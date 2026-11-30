"""Replace the straight thin parts of a voxel hull with fitted round rods (used by cone_part_from_brief).

A hull of a thin rod seen from four orthographic views is a ribbed, diamond-sectioned strip: its shading
and iso depth are off even when the outline is right. replace_rods() takes the voxels an opening removed,
splits them into connected pieces, keeps the straight ones (PCA elongation), fits each as a cylinder
(endpoints and radius) to the four silhouettes with rodraster's exact analytic raster, cuts the piece out
and returns cylinder meshes in rod_xsec's frame (the same polygon the raster assumes).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, optimize

from rodraster import rast, rod_xsec


def _project(P, frame, view, res, px):
    from hull_from_brief import VIEWS, basis
    c = np.array(frame["center"]); _, r, u = basis(*VIEWS[view])
    Q = P - c
    return np.floor(Q @ r / px + res / 2).astype(int), np.floor(res / 2 - Q @ u / px).astype(int)


def cylinder_mesh(a, b, r, ng=32):
    d = b - a
    X = rod_xsec(d, ng) * r
    V = np.vstack([a + X, b + X, a, b]).astype(np.float32)
    F = []
    for j in range(ng):
        k = (j + 1) % ng
        F += [(j, k, ng + j), (k, ng + k, ng + j)]
        F += [(2 * ng, k, j), (2 * ng + 1, ng + j, ng + k)]
    return V, np.array(F, np.int32)


def split_branches(thin, vs, min_len=12):
    """Split a thin network at skeleton junctions; each voxel goes to its nearest skeleton branch."""
    from skimage.morphology import skeletonize
    sk = skeletonize(thin).astype(bool)
    nb = ndimage.convolve(sk.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant") - 1
    junc = sk & (nb > 2)
    br = sk & ~ndimage.binary_dilation(junc, iterations=2)
    blab, bn = ndimage.label(br, structure=np.ones((3, 3, 3)))
    if bn == 0:
        return np.zeros(thin.shape, int), 0
    sizes = ndimage.sum(br, blab, range(1, bn + 1))
    keep = np.isin(blab, 1 + np.flatnonzero(sizes >= min_len))
    blab = np.where(keep, blab, 0)
    _, ind = ndimage.distance_transform_edt(blab == 0, return_indices=True)
    near = blab[tuple(ind)]
    dist = ndimage.distance_transform_edt(blab == 0)
    out = np.where(thin & (dist <= 6), near, 0)
    return out, int(blab.max())


def replace_rods(occ, thin, lo, vs, frame, masks, min_vox=150, elong=6.0, max_loss=None):
    import os
    if max_loss is None:
        max_loss = float(os.environ.get("ROD_MAX_LOSS", "0.1"))
    res = masks["front_mask"].shape[0]; px = frame["view_width"] / res
    fr = dict(frame, res_px=res)
    lab, n = split_branches(thin, vs)
    cut = np.zeros_like(occ); meshes = []; info = []
    for i in range(1, n + 1):
        idx = np.argwhere(lab == i)
        if len(idx) < min_vox:
            continue
        info.append({"piece": int(i), "vox": int(len(idx))})
        P = idx * vs + lo
        m = P.mean(0); _, sv, vt = np.linalg.svd(P - m, full_matrices=False)
        info[-1]["elong"] = round(float(sv[0] / max(sv[1], 1e-12)), 2)
        if sv[1] < 1e-9 or sv[0] / sv[1] < elong:
            continue
        info.pop()
        d = vt[0]; s = (P - m) @ d
        a0 = m + np.percentile(s, 0.5) * d; b0 = m + np.percentile(s, 99.5) * d
        L0 = np.linalg.norm(b0 - a0)
        r0 = 0.8 * np.sqrt(len(P) * vs ** 3 / (np.pi * max(L0, vs)))
        regs = {}
        for v in ("front", "right", "top", "iso"):
            col, row = _project(P, frame, v, res, px)
            ok = (col >= 0) & (col < res) & (row >= 0) & (row < res)
            g = np.zeros((res, res), bool); g[row[ok], col[ok]] = True
            regs[v] = ndimage.binary_dilation(g, iterations=2)

        def loss(x):
            a, b, r = x[:3], x[3:6], abs(x[6])
            if np.linalg.norm(b - a) < vs:
                return 4.0
            t = 0.0
            for v, R in regs.items():
                cm = rast(a, b, r, v, fr) & R; rm = masks[f"{v}_mask"] & R
                t += 1 - (cm & rm).sum() / max((cm | rm).sum(), 1)
            return t / 4
        x0 = np.r_[a0, b0, r0]
        best = optimize.minimize(loss, x0, method="Nelder-Mead",
                                 options={"maxiter": 1200, "xatol": 1e-6, "fatol": 1e-6,
                                          "initial_simplex": np.vstack([x0] + [x0 + np.eye(7)[k] * (0.3 * r0 + 2 * vs) for k in range(7)])})
        if best.fun > max_loss:
            info.append({"piece": int(i), "vox": int(len(P)), "loss": round(float(best.fun), 3), "kept_hull": True})
            continue
        a, b, r = best.x[:3], best.x[3:6], abs(best.x[6])
        r = r * float(os.environ.get("ROD_R_SCALE", "1.0"))
        ext = float(os.environ.get("ROD_EXT", "0.0")) * r
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        a, b = a - ext * u, b + ext * u
        cut[tuple(idx.T)] = True
        meshes.append(cylinder_mesh(a, b, r))
        info.append({"piece": int(i), "vox": int(len(P)), "loss": round(float(best.fun), 3), "r": round(float(r), 5),
                     "a": [round(float(t), 4) for t in a], "b": [round(float(t), 4) for t in b]})
    return occ & ~cut, meshes, info
