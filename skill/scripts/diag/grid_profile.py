"""Where are the wires? Pitch and phase of a wire grid, read from a reference silhouette.

Thin wires (a cart basket, a cage, a rack, a grille) are one or two pixels wide at 256 px, so a wire half a
pitch off costs twice its pixels in silhouette IoU. Dividing an edge evenly into N wires is almost never how
the object was built; wires usually sit at a fixed pitch from a datum. This tool projects the reference mask
of one axis-aligned view (front, right or top) into your part's frame, keeps a band of the part, and
histograms the pixels along one axis. Peaks are wire positions. It then fits position = phase + k * pitch to
the peaks and prints both, so you can write the grid with an explicit pitch and phase.

usage: python grid_profile.py ID VIEW ANGLE AXIS LO HI [--range=A,B] [code.py]
  VIEW   front | right | top
  ANGLE  in-plane rotation of the part frame, degrees (for top: the part's yaw; 0 for an unrotated part)
  AXIS   u | v : histogram along the part's first (u) or second (v) in-plane axis
  LO HI  keep only pixels whose OTHER axis lies in [LO, HI] (pick a band inside the grid, away from rims)
  --range  optional: only histogram the AXIS coordinate inside [A, B] (leave out side walls and rims)
  code.py  optional: also histogram your own render, to see which of your wires are off
In-plane axes per view: top (x, y), front (x, z), right (y, z); (u, v) is that pair rotated by ANGLE.
Reads only the reference silhouette (an input) and, if given, renders your own program."""
import os, sys, json, math, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import capture  # noqa: E402

AXES = {'top': (0, 1), 'front': (0, 2), 'right': (1, 2)}


def project(mask, fr, view, ang):
    """Pixel centres of a view mask in the rotated (u, v) frame of that view."""
    n = mask.shape[0]; w = fr['view_width']; i, j = AXES[view]; ci, cj = fr['center'][i], fr['center'][j]
    rr, cc = np.mgrid[0:n, 0:n]
    a = ci + (cc + .5 - n / 2) * w / n; b = cj + (n / 2 - rr - .5) * w / n
    th = math.radians(ang)
    return a * math.cos(th) + b * math.sin(th), -a * math.sin(th) + b * math.cos(th), w / n


def peaks(h, centres, rel=1.4):
    m = h.mean() * rel
    return [(centres[k], int(h[k])) for k in range(1, len(h) - 1) if h[k] >= h[k - 1] and h[k] > h[k + 1] and h[k] > m]


def fit(pos, px):
    """Comb fit: the pitch and phase whose teeth land on the most peaks (within 0.75 px), counting a tooth
    with no peak between the first and last hit as half a miss. Robust to stray peaks from rims and posts."""
    pos = np.sort(np.array(pos))
    if len(pos) < 3: return None
    tol = 0.75 * px; best = None
    for p in np.arange(3 * px, (pos[-1] - pos[0]) / 2, px / 8):
        for ph in np.arange(0, p, px / 4):
            k = np.round((pos - pos[0] - ph) / p); hit = np.abs(pos - pos[0] - ph - k * p) <= tol
            if hit.sum() < 3: continue
            teeth = int(k[hit].max() - k[hit].min() + 1); sc = hit.sum() - 0.5 * (teeth - hit.sum())
            if best is None or sc > best[0] + 1e-9: best = (sc, p, pos[0] + ph, pos[hit])
    if best is None: return None
    sc, p, ph, h = best; base = ph + np.floor((h.min() - ph) / p + 0.5) * p
    return p, base, h


def main():
    sid, view, ang, axis, lo, hi = sys.argv[1:7]; ang = float(ang); lo = float(lo); hi = float(hi)
    rest = sys.argv[7:]; rng = [r for r in rest if r.startswith('--range=')]; code = [r for r in rest if not r.startswith('--')]
    rng = tuple(map(float, rng[0][8:].split(','))) if rng else (-1e9, 1e9); code = code[0] if code else None
    d = os.environ['SKILL3D_HOME'] + '/runs/%s/ref/' % sid; fr = json.load(open(d + 'frame.json'))
    masks = {'ref': np.load(d + 'masks.npz')[view + '_mask']}
    if code:
        out = tempfile.mkdtemp(); capture(code, out, frame=d + 'frame.json', occupancy=False)
        masks['ours'] = np.load(os.path.join(out, 'views.npz'))[view + '_mask']
    res = {}
    for name, M in masks.items():
        u, v, px = project(M, fr, view, ang)
        a, b = (u, v) if axis == 'u' else (v, u)
        sel = M & (b >= lo) & (b <= hi) & (a >= rng[0]) & (a <= rng[1])
        if not sel.any(): print(name, 'no pixels in band'); continue
        edges = np.arange(a[sel].min() - px, a[sel].max() + px, px / 2)
        h, _ = np.histogram(a[sel], edges); c = (edges[:-1] + edges[1:]) / 2
        res[name] = pk = peaks(h, c)
        print('%s peaks along %s: %s' % (name, axis, ' '.join('%+.4f:%d' % p for p in pk)))
        f = fit([p for p, _ in pk], px)
        if f: print('%s comb: pitch %.4f from %+.4f, on %d peaks: %s' % (name, f[0], f[1], len(f[2]), ' '.join('%+.4f' % q for q in f[2])))
    if len(res) == 2:
        rp = np.array([p for p, _ in res['ref']])
        off = [min(rp, key=lambda q: abs(q - p)) - p for p, _ in res['ours']] if len(rp) else []
        print('ours -> nearest ref peak offsets:', ' '.join('%+.4f' % o for o in off))


if __name__ == '__main__':
    main()
