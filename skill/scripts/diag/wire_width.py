"""How thick are the wires? Measure a wire radius from the reference silhouette, at 512 px.

    python wire_width.py ID VIEW [--band=U0,U1,V0,V1] [--max=4] [code.py]

Ray-cast silhouettes hit a pixel when its centre falls on the wire, so the average length of the
runs a thin wire leaves along a row (or column) equals its projected diameter in pixels, whatever
the sub-pixel position. Averaging the short runs (<= --max px) in a band gives the diameter; with
code.py the same is done on your render, so you can scale your radius by ref/ours and cancel the
bias of your polygonal tubes. Only thin, roughly vertical wires should be in the band (rows are
scanned; pass --cols to scan columns for horizontal wires). Use it once, fix the radius, and never
let an XOR fit change it: XOR alone drives a wire's radius to zero when its position is off.

--band is in world units on the view's screen axes (front: x,z; right: y,z; top: x,y).
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import capture  # noqa: E402

AXES = {'front': (0, 2), 'right': (1, 2), 'top': (0, 1), 'iso': (None, None)}


def short_runs(m, maxw):
    out = []
    for row in m:
        d = np.diff(np.r_[0, row.astype(np.int8), 0])
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        w = e - s
        out.extend(w[w <= maxw].tolist())
    return out


def measure(mask, fr, view, band, maxw, cols):
    n = mask.shape[0]; px = fr['view_width'] / n
    m = mask.copy()
    if band and AXES[view][0] is not None:
        i, j = AXES[view]; ci, cj = fr['center'][i], fr['center'][j]
        u = ci + (np.arange(n) + 0.5 - n / 2) * px; v = cj + (n / 2 - (np.arange(n) + 0.5)) * px
        keep = ((u >= band[0]) & (u <= band[1]))[None, :] & ((v >= band[2]) & (v <= band[3]))[:, None]
        m &= keep
    runs = short_runs(m.T if cols else m, maxw)
    if not runs:
        return None
    d = float(np.mean(runs))
    return len(runs), d, d * px / 2, px


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    opt = dict(x[2:].split('=', 1) if '=' in x else (x[2:], '1') for x in sys.argv[1:] if x.startswith('--'))
    sid, view = a[0], a[1]; code = a[2] if len(a) > 2 else None
    band = [float(x) for x in opt['band'].split(',')] if 'band' in opt else None
    maxw = int(opt.get('max', 4)); cols = 'cols' in opt
    d = os.environ['SKILL3D_HOME'] + '/runs/%s/ref/' % sid
    fr = json.load(open(d + 'frame.json'))
    ref = measure(np.load(d + 'masks.npz')[view + '_mask'], fr, view, band, maxw, cols)
    if ref is None:
        sys.exit('no thin runs in that band')
    print('ref  runs %d  mean %.3f px  -> radius %.5f  (px %.5f)' % ref)
    if code:
        out = tempfile.mkdtemp(); capture(code, out, frame=d + 'frame.json', occupancy=False)
        ours = measure(np.load(out + '/views.npz')[view + '_mask'], fr, view, band, maxw, cols)
        if ours:
            print('ours runs %d  mean %.3f px  -> radius %.5f' % ours[:3])
            print('scale your radius by %.3f' % (ref[1] / ours[1]))


if __name__ == '__main__':
    main()
