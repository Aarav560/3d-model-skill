"""Aggregate scoreboard from the manifest: best round per sample with worst-view numbers.

    python scoreboard.py [--out evals/scoreboard_hv1.csv]
Writes ids, split, status, rounds and best scores only (no dataset content).
"""
import argparse, csv, os, sqlite3, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EVALS, db  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(EVALS, "scoreboard_hv1.csv"))
a = ap.parse_args()
con = db()
rows = []
for s in con.execute("SELECT id, split, status, failure_tags FROM samples ORDER BY id"):
    best = con.execute("SELECT * FROM attempts WHERE sample=? ORDER BY pass DESC, combined DESC LIMIT 1", (s["id"],)).fetchone()
    n = con.execute("SELECT COUNT(*) FROM attempts WHERE sample=?", (s["id"],)).fetchone()[0]
    r = {"id": s["id"].split("__", 1)[-1], "split": s["split"], "status": s["status"], "rounds": n,
         "tags": s["failure_tags"] or ""}
    if best:
        for k in ("pass", "sil_iou_min", "depth_agree_min", "far_error_max", "chamfer", "fscore", "combined"):
            r[k] = best[k]
        r["best_round"] = best["round"]
    rows.append(r)
keys = ["id", "split", "status", "rounds", "best_round", "pass", "sil_iou_min", "depth_agree_min", "far_error_max",
        "chamfer", "fscore", "combined", "tags"]
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
tried = [r for r in rows if r["rounds"] and r["status"] != "skipped"]
p = sum(bool(r.get("pass")) for r in tried)
print(f"attempted {len(tried)}  passed {p}  fail rate {100 * (1 - p / max(1, len(tried))):.1f}%")
for r in rows:
    print(f"{r['id'][:30]:30s} {r['split']:7s} {r['status']:10s} r={r['rounds']} pass={r.get('pass')} "
          f"iou={r.get('sil_iou_min')} depth={r.get('depth_agree_min')} comb={r.get('combined')}")
