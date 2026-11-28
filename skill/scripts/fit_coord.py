"""Coordinate-search fit of named top-level numbers against the visible reference silhouettes.

    python fit_coord.py --id ID --code attempt.py --params NAME:STEP,NAME2:STEP2 [--rounds 6] [--out fitted.py]

Minimises the total pixel XOR between your silhouettes and the reference masks over all four
views. For each parameter it tries +-step, +-2 step and +-4 step and keeps the best; when a
whole round finds nothing, steps halve. Unlike fit_params.py (Powell on IoU) it does not stall
on the flat, stepwise loss that pixel masks give, and it reports the per-view pixel errors so
you can see which view still fails. Uses only the visible masks (runs/ID/ref/masks.npz).
Each evaluation is one capture (about 1 to 3 s), so keep the parameter list to what you
suspect, with steps of about half a pixel (world_per_px / 2) for positions and sizes."""
import argparse, os, re, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import capture, sample_dirs  # noqa: E402

VIEWS = ["front", "right", "top", "iso"]


def set_params(src, vals):
    for k, v in vals.items():
        src, n = re.subn(r"^%s = .*$" % re.escape(k), "%s = %.6g" % (k, v), src, flags=re.M)
        if n != 1:
            raise SystemExit("parameter %s must appear once as a top-level 'NAME = number' line" % k)
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--params", required=True, help="NAME:STEP,...")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--out")
    a = ap.parse_args()
    d = sample_dirs(a.id)
    frame = os.path.join(d["ref"], "frame.json")
    ref = np.load(os.path.join(d["ref"], "masks.npz"))
    R = {v: ref[f"{v}_mask"].astype(bool) for v in VIEWS}
    src = open(a.code).read()
    steps = {}
    for item in a.params.split(","):
        k, s = item.split(":"); steps[k] = float(s)
    Q = {}
    for k in steps:
        m = re.search(r"^%s = (.*)$" % re.escape(k), src, re.M)
        if not m:
            raise SystemExit("no top-level line '%s = ...'" % k)
        Q[k] = float(m.group(1))
    tmp = tempfile.mkdtemp(prefix="fc_")

    def loss(vals):
        p = os.path.join(tmp, "a.py"); open(p, "w").write(set_params(src, vals))
        cap = tempfile.mkdtemp(dir=tmp)
        st = capture(p, cap, frame=frame, occupancy=False)
        if not st.get("ok"):
            return 10 ** 9, {}
        av = np.load(os.path.join(cap, "views.npz"))
        per = {v: int((av[f"{v}_mask"].astype(bool) != R[v]).sum()) for v in VIEWS}
        return sum(per.values()), per

    best, per = loss(Q)
    print("start", best, per, flush=True)
    for rnd in range(a.rounds):
        improved = False
        for k in steps:
            cand = None
            for m in (1, 2, 4):
                for sg in (-1, 1):
                    T = dict(Q); T[k] += sg * m * steps[k]
                    l, p = loss(T)
                    if l < best and (cand is None or l < cand[0]):
                        cand = (l, T, p)
            if cand:
                best, Q, per = cand; improved = True
        print("round", rnd, best, per, {k: round(v, 5) for k, v in Q.items()}, flush=True)
        open(a.out or a.code.replace(".py", "_fc.py"), "w").write(set_params(src, Q))  # keep the best so far
        if not improved:
            steps = {k: s / 2 for k, s in steps.items()}
    out = a.out or a.code.replace(".py", "_fc.py")
    open(out, "w").write(set_params(src, Q))
    print("written", out, best, per)


if __name__ == "__main__":
    main()
