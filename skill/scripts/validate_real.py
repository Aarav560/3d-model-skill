"""Scorer validation on REAL dataset samples (Milestone 1 exit test on real data).

For every prepared sample (or the first N):
  rerun : the ground-truth program captured again through the rig and scored against its sealed capture
          -> must PASS (determinism of program + rig on this machine);
  glb   : the dataset's own exported mesh (renders/object.glb) captured through the rig and scored against
          the sealed capture of the program -> shows whether the program reproduces the dataset's model with
          this Blender (bpy pinned in requirements.txt).
Samples whose program fails here are reference errors, not attempt failures, and are reported separately.

    python validate_real.py [--n 20] [--work runs/val_real]
Writes evals/val_real.csv (aggregate per sample: ids, pass flags and scores only; no dataset content).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, EVALS, capture, db, sample_dirs  # noqa: E402
from score import score  # noqa: E402

GLB_WRAPPER = '''import bpy
bpy.ops.import_scene.gltf(filepath={path!r})
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    con = db()
    rows = con.execute("SELECT id, gt_path, status FROM samples ORDER BY id").fetchall()[: a.n]
    work = a.work or os.path.join(os.path.dirname(EVALS), "runs", "val_real")
    out_rows = []
    for r in rows:
        sid = r["id"]
        if r["status"] == "ref_error":
            out_rows.append({"id": sid, "status": "ref_error"})
            print(f"{sid[:44]:44s} REF_ERROR (ground-truth program failed in the rig)", flush=True)
            continue
        sealed = sample_dirs(sid)["sealed"]
        frame = os.path.join(sealed, "frame.json")
        res = {"id": sid, "status": r["status"]}
        d = os.path.join(work, sid, "rerun")
        capture(r["gt_path"], d, frame=frame)
        s = score(sealed, d)
        res.update(rerun_pass=s.get("pass"), rerun_iou=s.get("sil_iou_min"), rerun_depth=s.get("depth_agree_min"),
                   rerun_chamfer=s.get("chamfer"))
        glb = os.path.join(os.path.dirname(r["gt_path"]), "renders", "object.glb")
        if os.path.exists(glb):
            wd = os.path.join(work, sid, "glb")
            os.makedirs(wd, exist_ok=True)
            wrapper = os.path.join(wd, "load_glb.py")
            open(wrapper, "w").write(GLB_WRAPPER.format(path=os.path.abspath(glb)))
            capture(wrapper, os.path.join(wd, "capture"), frame=frame)
            g = score(sealed, os.path.join(wd, "capture"))
            res.update(glb_pass=g.get("pass"), glb_iou=g.get("sil_iou_min"), glb_depth=g.get("depth_agree_min"),
                       glb_chamfer=g.get("chamfer"), glb_fscore=g.get("fscore"))
        out_rows.append(res)
        print(f"{sid[:44]:44s} rerun pass={res.get('rerun_pass')} iou={res.get('rerun_iou')} | glb pass={res.get('glb_pass')} "
              f"iou={res.get('glb_iou')} depth={res.get('glb_depth')} chamfer={res.get('glb_chamfer')}", flush=True)
    keys = sorted({k for r in out_rows for k in r}, key=lambda k: (k != "id", k))
    with open(os.path.join(EVALS, "val_real.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(out_rows)
    ok = [r for r in out_rows if r["status"] != "ref_error"]
    print(json.dumps({"samples": len(out_rows), "ref_errors": len(out_rows) - len(ok),
                      "rerun_pass": sum(bool(r.get("rerun_pass")) for r in ok),
                      "glb_pass": sum(bool(r.get("glb_pass")) for r in ok),
                      "glb_iou_ge_0.98": sum((r.get("glb_iou") or 0) >= 0.98 for r in ok)}))


if __name__ == "__main__":
    main()
