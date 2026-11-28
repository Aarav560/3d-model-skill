"""Write an aggregate score table (no geometry, no images, no dataset code) from a manifest.

    python evals/scripts/scoreboard.py --manifest PATH/manifest.sqlite --out evals/scoreboard.csv

One row per sample: id, category, split, status, rounds used, best combined score, best
worst-view silhouette IoU and depth agreement, pass flag and failure tags. Safe to commit:
it holds only numbers and the sample ids the practice loop gave its own objects."""
import argparse, csv, sqlite3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = sqlite3.connect(a.manifest)
    rows = []
    for s in c.execute("select id, category, split, status, attempts, best_score, passed, failure_tags from samples order by id"):
        sid = s[0]
        best = c.execute("select max(sil_iou_min), max(depth_agree_min) from attempts where sample=?", (sid,)).fetchone()
        rows.append({"id": sid, "category": s[1], "split": s[2], "status": s[3], "rounds": s[4] or 0,
                     "best_combined": s[5], "best_sil_iou_min": best[0], "best_depth_agree_min": best[1],
                     "passed": int(bool(s[6])), "failure_tags": s[7] or ""})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        w.writeheader(); w.writerows(rows)
    done = [r for r in rows if r["status"] in ("passed", "failed")]
    p = sum(r["passed"] for r in done)
    print("samples %d, finished %d, passed %d, failed %d, failure rate %.4f" % (len(rows), len(done), p, len(done) - p, (len(done) - p) / max(1, len(done))))


if __name__ == "__main__":
    main()
