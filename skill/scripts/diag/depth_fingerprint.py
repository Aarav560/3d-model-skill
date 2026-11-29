"""Which hidden dimension explains a view's depth error?  Silhouettes can be right while a face sits at the
wrong depth (a recessed panel, a cone, a key height). The scored round tells you per-view depth agreement;
this tool tells you, for each candidate change, what fraction of each view's pixels would move by more than
the depth tolerance. A candidate whose fractions match the shape of your per-view depth errors (for example
front 0.05, right 0.035, top 0.02, iso 0.05) is the one to test. Renders only your own program; reads no
ground truth.

usage: python depth_fingerprint.py ID code.py "K=V,..." ["K=V,..." ...]
The tolerance is 1% of the frame diagonal (runs/ID/ref/frame.json), the scorer's depth tolerance."""
import os, sys, json, re, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import capture  # noqa: E402

VIEWS = ['front', 'right', 'top', 'iso']


def render(sid, code_text, kv):
    s = code_text
    for p in [x for x in kv.split(',') if x]:
        k, v = p.split('='); s = re.sub(r'(?m)^%s = .*$' % k, '%s = %s' % (k, v), s)
    f = tempfile.mktemp(suffix='.py'); open(f, 'w').write(s)
    d = os.environ['SKILL3D_HOME'] + '/runs/%s/ref/' % sid
    out = tempfile.mkdtemp(); capture(f, out, frame=d + 'frame.json', occupancy=False)
    return np.load(os.path.join(out, 'views.npz'))


def main():
    sid, code = sys.argv[1:3]; variants = sys.argv[3:]
    fr = json.load(open(os.environ['SKILL3D_HOME'] + '/runs/%s/ref/frame.json' % sid))
    tol = 0.01 * fr['diag']; text = open(code).read()
    base = render(sid, text, '')
    print('tolerance %.4f' % tol)
    for kv in variants:
        b = render(sid, text, kv); out = []
        for v in VIEWS:
            m = base[v + '_mask'] & b[v + '_mask']
            d = np.abs(base[v + '_depth'] - b[v + '_depth'])[m]
            out.append('%s %.3f' % (v, (d > tol).mean() if m.any() else 0))
        print(kv, ' | '.join(out))


if __name__ == '__main__':
    main()
