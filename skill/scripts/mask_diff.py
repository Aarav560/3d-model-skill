"""Render attempt code locally (no scored round) and diff its silhouettes against the reference masks.

usage: python mask_diff.py --id ID --code attempt.py [--out /tmp/md] [--views iso,top]
Writes <out>_<view>.png (grey = both, red = in reference only, blue = in attempt only), cropped and enlarged,
and prints per-view IoU, missing and extra pixel counts plus the bounding box of each error colour in world units.
Uses only the visible reference masks, never ground truth."""
import argparse, json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import capture, sample_dirs  # noqa: E402
import cv2  # noqa: E402

VIEWS = ["front", "right", "top", "iso"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", default="/tmp/md")
    ap.add_argument("--views", default=",".join(VIEWS))
    a = ap.parse_args()
    d = sample_dirs(a.id)
    frame = os.path.join(d["ref"], "frame.json")
    ref = np.load(os.path.join(d["ref"], "masks.npz"))
    cap = tempfile.mkdtemp(prefix="md_")
    st = capture(a.code, cap, frame=frame, occupancy=False)
    if not st.get("ok"):
        print(json.dumps(st)); sys.exit(1)
    av = np.load(os.path.join(cap, "views.npz"))
    out = {}
    for v in a.views.split(","):
        r = ref[f"{v}_mask"].astype(bool); t = av[f"{v}_mask"].astype(bool)
        miss, extra = r & ~t, t & ~r
        inter, uni = (r & t).sum(), (r | t).sum()
        out[v] = {"iou": round(float(inter / max(uni, 1)), 5), "missing": int(miss.sum()), "extra": int(extra.sum())}
        for nm, m in (("missing_rows_cols", miss), ("extra_rows_cols", extra)):
            ys, xs = np.where(m)
            if len(ys):
                out[v][nm] = [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())]
        img = np.full(r.shape + (3,), 255, np.uint8)
        img[r & t] = (160, 160, 160); img[miss] = (0, 0, 255); img[extra] = (255, 0, 0)
        ys, xs = np.where(r | t)
        crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        s = max(1, int(640 / max(crop.shape[:2])))
        cv2.imwrite(f"{a.out}_{v}.png", cv2.resize(crop, (crop.shape[1] * s, crop.shape[0] * s), interpolation=cv2.INTER_NEAREST))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
