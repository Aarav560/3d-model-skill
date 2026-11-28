"""Render attempt code locally and compare its shaded views with the reference shaded views (view_<v>.png).
Silhouettes can match while the visible surface is wrong (a face at another depth, a part hidden behind another);
shading differences inside the silhouette point at those. No scored round is used, and no ground truth is read.

usage: python shade_diff.py --id ID --code attempt.py [--tol 8] [--out /tmp/sd]
Prints per-view count of pixels inside both silhouettes whose grey level differs by more than --tol, with their
bounding rows/cols, and writes <out>_<view>.png (ref | attempt | difference in red) enlarged."""
import argparse, json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import capture, sample_dirs  # noqa: E402
import cv2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--code", required=True)
    ap.add_argument("--tol", type=int, default=8); ap.add_argument("--out", default="/tmp/sd")
    ap.add_argument("--views", default="front,right,top,iso")
    a = ap.parse_args()
    d = sample_dirs(a.id); cap = tempfile.mkdtemp(prefix="sd_")
    st = capture(a.code, cap, frame=os.path.join(d["ref"], "frame.json"), occupancy=False)
    if not st.get("ok"):
        print(json.dumps(st)); sys.exit(1)
    ref = np.load(os.path.join(d["ref"], "masks.npz")); av = np.load(os.path.join(cap, "views.npz"))
    out = {}
    for v in a.views.split(","):
        R = cv2.imread(os.path.join(d["ref"], f"view_{v}.png"), 0).astype(int)
        A = cv2.imread(os.path.join(cap, f"view_{v}.png"), 0).astype(int)
        both = ref[f"{v}_mask"].astype(bool) & av[f"{v}_mask"].astype(bool)
        bad = both & (np.abs(R - A) > a.tol)
        out[v] = {"inside_px": int(both.sum()), "shade_diff_px": int(bad.sum()),
                  "share": round(float(bad.sum() / max(both.sum(), 1)), 4)}
        if bad.any():
            ys, xs = np.where(bad); out[v]["rows_cols"] = [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())]
        D = cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_GRAY2BGR); D[bad] = (0, 0, 255)
        img = np.hstack([cv2.cvtColor(R.astype(np.uint8), cv2.COLOR_GRAY2BGR), D])
        cv2.imwrite(f"{a.out}_{v}.png", cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_NEAREST))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
