"""Which hidden dimension explains a view's depth error?  Silhouettes can be right while a face sits at the
wrong depth (a recessed panel, a cone, a key height). The scored round tells you per-view depth agreement;
this tool tells you, for each candidate change, what fraction of each view's pixels would move by more than
the depth tolerance. A candidate whose fractions match the shape of your per-view depth errors (for example
front 0.05, right 0.035, top 0.02, iso 0.05) is the one to test. Renders only your own program; reads no
ground truth.

usage: python depth_fingerprint.py ID code.py [--errors=F,R,T,I] "K=V,..." ["K=V,..." ...]
--errors takes your round's per-view depth errors (1 - depth_agree, in front,right,top,iso order). Each
candidate then also prints its pattern match (cosine of the two four-view vectors; 1.0 is the same shape)
and the scale (how many times the candidate's fractions you would need to cover the error). A match near
1 with a scale near 1 is a strong lead; a good match with a scale far from 1 means a part of that face or
something of similar shape. Several sources can add up, so treat it as ranking, not proof.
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
    sid, code = sys.argv[1:3]; variants = sys.argv[3:]; err = None
    if variants and variants[0].startswith('--errors='):
        err = np.array([float(x) for x in variants[0].split('=', 1)[1].split(',')]); variants = variants[1:]
    fr = json.load(open(os.environ['SKILL3D_HOME'] + '/runs/%s/ref/frame.json' % sid))
    tol = 0.01 * fr['diag']; text = open(code).read()
    base = render(sid, text, '')
    print('tolerance %.4f' % tol)
    for kv in variants:
        b = render(sid, text, kv); out = []; vec = []
        for v in VIEWS:
            m = base[v + '_mask'] & b[v + '_mask']
            d = np.abs(base[v + '_depth'] - b[v + '_depth'])[m]
            fv = (d > tol).mean() if m.any() else 0.0; vec.append(fv)
            out.append('%s %.3f' % (v, fv))
        line = kv + ' ' + ' | '.join(out)
        if err is not None:
            vec = np.array(vec); nv = np.linalg.norm(vec) * np.linalg.norm(err)
            cos = float(vec @ err / nv) if nv > 0 else 0.0
            scale = float(err @ vec / (vec @ vec)) if vec @ vec > 0 else float('inf')
            line += '  || match %.2f scale %.2f' % (cos, scale)
        print(line)


if __name__ == '__main__':
    main()
