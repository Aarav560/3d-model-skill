"""In-process view renderer for fitting loops: same views, same shading as render_rig, no Blender.

render_rig.py stays the scorer. It starts a Blender process, runs the program, ray-casts every
pixel of every view one ray at a time and also samples 14 extra directions for the chamfer
points. A fitting loop that only needs the four views of a mesh it built itself pays all of
that on every trial (about 1.3 s for a 1,000-triangle cabinet at 256 px).

Here the mesh is rasterised directly: the views are orthographic, so a ray through a pixel
centre hits a triangle exactly when the pixel centre lies inside the triangle's projection.
Depth is the plane through the triangle, the normal is the face normal turned to the camera,
and the grey image comes from render_rig.shade, so a trial sees the same pixels the scorer
would (check_against_rig() measures that on a mesh).

Only use it on meshes the script made itself; a brief's own program still goes through
common.capture, which runs it in a separate process.
"""
from __future__ import annotations

import numpy as np

from render_rig import VIEWS, shade, view_basis


def raster_view(V, F, frame, az, el, res):
    """mask, depth, normal for one view, matching render_rig.cast_view."""
    fwd, right, up = view_basis(az, el)
    c = np.asarray(frame["center"], float)
    px = frame["view_width"] / res
    P = np.asarray(V, float) - c
    U = P @ right / px + res / 2          # column coordinate; pixel centre of column j is j + .5
    R = res / 2 - P @ up / px             # row coordinate; pixel centre of row i is i + .5
    Z = P @ fwd                           # depth = distance along the view direction
    F = np.asarray(F, np.int64)
    a, b, d = F[:, 0], F[:, 1], F[:, 2]
    N = np.cross(V[b] - V[a], V[d] - V[a]).astype(float)
    ln = np.linalg.norm(N, axis=1)
    keep = ln > 0
    N[keep] /= ln[keep, None]
    N[(N @ fwd) > 0] *= -1                # normals face the camera, as the rig does
    area = (U[b] - U[a]) * (R[d] - R[a]) - (U[d] - U[a]) * (R[b] - R[a])
    keep &= np.abs(area) > 1e-9           # edge-on triangles are missed by a ray too

    zbuf = np.full((res, res), np.inf)
    nbuf = np.zeros((res, res, 3), np.float32)
    u0 = np.clip(np.floor(np.minimum(np.minimum(U[a], U[b]), U[d]) - 0.5).astype(int), 0, res - 1)
    u1 = np.clip(np.ceil(np.maximum(np.maximum(U[a], U[b]), U[d]) - 0.5).astype(int), 0, res - 1)
    r0 = np.clip(np.floor(np.minimum(np.minimum(R[a], R[b]), R[d]) - 0.5).astype(int), 0, res - 1)
    r1 = np.clip(np.ceil(np.maximum(np.maximum(R[a], R[b]), R[d]) - 0.5).astype(int), 0, res - 1)
    eps = 1e-7

    def bary(tri, x, y):
        ia, ib, id_ = a[tri], b[tri], d[tri]
        ar = area[tri]
        w0 = ((U[ib] - x) * (R[id_] - y) - (U[id_] - x) * (R[ib] - y)) / ar
        w1 = ((U[id_] - x) * (R[ia] - y) - (U[ia] - x) * (R[id_] - y)) / ar
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
        return inside, w0 * Z[ia] + w1 * Z[ib] + w2 * Z[id_]

    # small triangles (most of a curved mesh) in batches: every triangle tests a K x K block of pixels
    span = np.maximum(u1 - u0, r1 - r0) + 1
    big = keep.copy()
    pix_l, z_l, t_l = [], [], []
    for K in (1, 2, 4, 8, 16):
        sel = keep & big & (span <= K)
        big &= ~sel
        idx = np.nonzero(sel)[0]
        for s in range(0, len(idx), max(1, 2_000_000 // (K * K))):
            tri = idx[s:s + 2_000_000 // (K * K)][:, None, None]
            ok_ = np.arange(K)
            rr_ = r0[tri] + ok_[None, :, None]
            cc_ = u0[tri] + ok_[None, None, :]
            valid = (rr_ <= r1[tri]) & (cc_ <= u1[tri])
            inside, z = bary(tri, cc_ + 0.5, rr_ + 0.5)
            inside &= valid
            pix_l.append((rr_ * res + cc_)[inside]); z_l.append(z[inside])
            t_l.append(np.broadcast_to(tri, inside.shape)[inside])
    if pix_l:
        pix = np.concatenate(pix_l); z = np.concatenate(z_l); tri = np.concatenate(t_l)
        o = np.lexsort((z, pix))
        pix, z, tri = pix[o], z[o], tri[o]
        first = np.ones(len(pix), bool); first[1:] = pix[1:] != pix[:-1]
        pix, z, tri = pix[first], z[first], tri[first]
        zf = zbuf.reshape(-1); nf = nbuf.reshape(-1, 3)
        zf[pix] = z; nf[pix] = N[tri]
    # the rest one by one
    for t in np.nonzero(big)[0]:
        x, y = np.meshgrid(np.arange(u0[t], u1[t] + 1) + 0.5, np.arange(r0[t], r1[t] + 1) + 0.5)
        inside, z = bary(t, x, y)
        if not inside.any():
            continue
        sub = zbuf[r0[t]:r1[t] + 1, u0[t]:u1[t] + 1]
        nsub = nbuf[r0[t]:r1[t] + 1, u0[t]:u1[t] + 1]
        win = inside & (z < sub)
        sub[win] = z[win]
        nsub[win] = N[t]
    mask = np.isfinite(zbuf)
    depth = np.where(mask, zbuf, np.nan).astype(np.float32)
    return mask, depth, nbuf, (fwd, right, up)


def render_views(V, F, frame, views=tuple(VIEWS), res=None):
    """{view: (mask, depth, normal, grey)} with grey in 0..1 as load_gray would read the rig's PNG."""
    res = res or int(frame.get("res_px", 256))
    out = {}
    for v in views:
        az, el = VIEWS[v]
        m, dpt, nrm, basis = raster_view(np.asarray(V, float), F, frame, az, el, res)
        img = shade(m, dpt, nrm, basis[0], frame)
        out[v] = (m, dpt, nrm, img.astype(np.float32) / 255.0)
    return out


def check_against_rig(cap_dir, V, F, frame, res):
    """Per view: pixels where the mask differs from a rig capture of the same mesh, and the mean
    grey difference where both masks are set."""
    A = np.load(f"{cap_dir}/views.npz")
    from PIL import Image
    rep = {}
    fast = render_views(V, F, frame, res=res)
    for v, (m, _d, _n, g) in fast.items():
        gr = np.asarray(Image.open(f"{cap_dir}/view_{v}.png").convert("L"), np.float32) / 255.0
        both = m & A[f"{v}_mask"]
        rep[v] = {"mask_diff_px": int((m ^ A[f"{v}_mask"]).sum()),
                  "grey_mean_abs": float(np.abs(g - gr)[both].mean()) if both.any() else 0.0}
    return rep
