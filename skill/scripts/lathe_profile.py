"""Read the outer profile r(z) of a lathed (turned) object from a reference silhouette.

    python lathe_profile.py --id ID [--view front] [--axis-x 0] [--min-step 1]

For an object symmetric about a vertical axis, each row of the front silhouette spans
[-r(z), +r(z)]. This prints (r, z) points in world units, one per run of rows with the same
width, placed at the run's middle so the staircase of pixels becomes a smooth curve, plus the
bottom and top rows. Paste the list into a lathe() profile and close it (inner wall, axis).
Uses only the visible reference mask (runs/ID/ref/masks.npz).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import sample_dirs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--view", default="front", choices=["front", "right"])
    a = ap.parse_args()
    d = sample_dirs(a.id)
    fr = json.load(open(os.path.join(d["ref"], "frame.json")))
    m = np.load(os.path.join(d["ref"], "masks.npz"))[f"{a.view}_mask"]
    n = m.shape[0]; px = fr["view_width"] / n; c = fr["center"]
    rows = []
    for i in range(n - 1, -1, -1):
        cols = np.where(m[i])[0]
        if len(cols):
            rows.append(((cols.max() - cols.min() + 1) * px / 2, c[2] + (n / 2 - i - 0.5) * px))
    pts = [(rows[0][0], rows[0][1] - px / 2)]
    k = 0
    while k < len(rows):
        j = k
        while j + 1 < len(rows) and abs(rows[j + 1][0] - rows[k][0]) < 1e-9:
            j += 1
        pts.append((rows[k][0], (rows[k][1] + rows[j][1]) / 2))
        k = j + 1
    pts.append((rows[-1][0], rows[-1][1] + px / 2))
    print(json.dumps({"pixel": px, "points_r_z": [(round(r, 5), round(z, 5)) for r, z in pts]}))


if __name__ == "__main__":
    main()
