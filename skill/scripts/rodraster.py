"""Exact analytic rasterizer for thin N-gon rods in the rig's orthographic views.

A pixel centre is covered iff |(p - a) . w| <= max_k (v_k . w) and its projection falls inside the segment,
where w = unit(rod_dir x view_fwd) and v_k are the rod's cross-section vertices. Matches render_rig.py to a
few pixels, so hundreds of candidate rods can be scored per second without Blender.
Build attempt rods with the same cross-section frame (see rod_xsec) for an exact match.
Usage: import rodraster; m = rodraster.rast(a, b, r, view, frame) -> bool (res, res) mask.
"""
import math, numpy as np
ANG = {"front": (0, 0), "right": (90, 0), "top": (0, 90), "iso": (45, 35.264)}
def basis(az, el):
    az, el = math.radians(az), math.radians(el)
    cam = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)]); f = -cam
    wu = np.array([0, 0, 1.0])
    if abs(f @ wu) > 0.999:
        wu = np.array([0, 1.0, 0])
    r = np.cross(f, wu); r /= np.linalg.norm(r); u = np.cross(r, f); return f, r, u
def rod_xsec(d, ng=32):
    """Cross-section vertex offsets (unit radius) used both here and in attempt code."""
    d = d / np.linalg.norm(d); t = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(d, t); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
    a = 2 * np.pi * np.arange(ng) / ng
    return np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
def rast(a, b, r, view, frame, res=None, ng=32):
    res = res or int(frame.get("res_px", 256))
    f, rt, up = basis(*ANG[view]); c = np.array(frame["center"]); px = frame["view_width"] / res
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a
    X = rod_xsec(d, ng) * r
    a2 = np.array([(a - c) @ rt, (a - c) @ up]); b2 = np.array([(b - c) @ rt, (b - c) @ up])
    g = (np.arange(res) + 0.5 - res / 2) * px
    pu = g[None, :]; pv = (-g)[:, None]
    if abs(d @ f) > 0.999 * np.linalg.norm(d):
        # rod seen end-on: its silhouette is the cross-section polygon (convex), not a strip
        P = np.stack([X @ rt + a2[0], X @ up + a2[1]], 1)
        P = P[np.argsort(np.arctan2(P[:, 1] - a2[1], P[:, 0] - a2[0]))]
        m = np.ones((res, res), bool)
        for i in range(len(P)):
            p, q = P[i], P[(i + 1) % len(P)]
            m &= (q[0] - p[0]) * (pv - p[1]) - (q[1] - p[1]) * (pu - p[0]) >= 0
        return m
    w = np.cross(d, f); w /= np.linalg.norm(w); h = np.max(X @ w); w2 = np.array([w @ rt, w @ up])
    dist = np.abs((pu - a2[0]) * w2[0] + (pv - a2[1]) * w2[1])
    d2 = b2 - a2; t = ((pu - a2[0]) * d2[0] + (pv - a2[1]) * d2[1]) / max(d2 @ d2, 1e-12)
    return (dist <= h) & (t >= 0) & (t <= 1)
