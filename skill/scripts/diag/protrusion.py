"""Protrusion envelope of a part standing proud of a vertical face, read from the top silhouette.
For a turned part (a driver, a knob, a vent) on a face, the top view shows, at each position t along the face,
the most forward point of the part over all radii >= |t|. Comparing that envelope for the reference and for your
render tells you whether the rim, the surround or the centre stands out too far or too little.

usage: python protrusion.py ID render_dir Cx Cy Ax Ay Ux Uy tmax
  C = a point on the face (world x, y), A = outward face normal, U = along-face unit vector (all horizontal);
  render_dir = output of render_views.py (needs views.npz). Prints t, ref and yours in mm."""
import sys, json, os
import numpy as np


def main():
    sid, rd = sys.argv[1:3]
    C = np.array([float(v) for v in sys.argv[3:5]]); A = np.array([float(v) for v in sys.argv[5:7]])
    U = np.array([float(v) for v in sys.argv[7:9]]); tm = float(sys.argv[9])
    H = os.environ['SKILL3D_HOME']
    f = json.load(open(f'{H}/runs/{sid}/ref/frame.json')); cx, cy = f['center'][:2]; vw = f['view_width']
    rm = np.load(f'{H}/runs/{sid}/ref/masks.npz')['top_mask']; om = np.load(f'{rd}/views.npz')['top_mask']
    n = rm.shape[0]; yy, xx = np.mgrid[0:n, 0:n]
    X = (xx + 0.5 - n / 2) / n * vw + cx; Y = cy - (yy + 0.5 - n / 2) / n * vw
    t = (X - C[0]) * U[0] + (Y - C[1]) * U[1]; d = (X - C[0]) * A[0] + (Y - C[1]) * A[1]
    step = vw / n
    for t0 in np.arange(-tm, tm + 1e-9, 2 * step):
        sel = np.abs(t - t0) < step
        mx = lambda m: d[sel & m].max() * 1000 if (sel & m).any() else float('nan')
        print(f'{t0*1000:7.1f}  ref {mx(rm):6.1f}  yours {mx(om):6.1f}')


if __name__ == '__main__':
    main()
