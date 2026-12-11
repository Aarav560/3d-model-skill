"""Long-lived Blender worker for fitting loops (see common.capture(fast=...)).

Reads one JSON request per line: {"code", "out", "frame", "res"}. For each, it resets the scene,
runs the program, collects the evaluated geometry exactly as render_rig does, and writes the
files a fitting loop reads: views.npz (mask, depth, normal per view), view_<v>.png, sil_<v>.png
and status.json. It skips what only the scorer needs (visible points, occupancy, geometry.npz),
and rasterises the views with fastrig instead of casting one ray per pixel.

It answers one JSON line per request on its own copy of stdout; anything a program prints goes
to stderr. It is only for candidate programs that a script wrote itself: scored captures and a
brief's own program still go through render_rig in a fresh process.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import bpy  # noqa: E402,F401
import fastrig  # noqa: E402
import render_rig as rr  # noqa: E402

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    out = req["out"]
    os.makedirs(out, exist_ok=True)
    status = {"rig_version": rr.RIG_VERSION + "+fast", "code": req["code"]}
    t0 = time.time()
    try:
        os.chdir(out)
        rr.run_program(req["code"])
        t1 = time.time()
        verts, faces, parts = rr.collect_geometry()
        status["parts"] = parts
        status["n_verts"], status["n_tris"] = int(len(verts)), int(len(faces))
        if len(faces) == 0:
            raise RuntimeError("program produced no renderable geometry")
        frame = json.load(open(req["frame"]))
        status["own_dims"] = (verts.max(0) - verts.min(0)).tolist()
        views = fastrig.render_views(verts, faces, frame, res=req["res"])
        arrs = {}
        for name, (m, dpt, nrm, grey) in views.items():
            arrs[f"{name}_mask"], arrs[f"{name}_depth"], arrs[f"{name}_normal"] = m, dpt, nrm
            rr.save_png(os.path.join(out, f"view_{name}.png"), np.round(grey * 255).astype(np.uint8))
            rr.save_png(os.path.join(out, f"sil_{name}.png"), np.where(m, 0, 255).astype(np.uint8))
        np.savez(os.path.join(out, "views.npz"), **arrs)
        status["ok"] = True
        status["t_program"] = round(t1 - t0, 3)
        status["t_total"] = round(time.time() - t0, 3)
    except BaseException as e:  # noqa: BLE001 - a crash in the program is a result, not a worker failure
        if isinstance(e, KeyboardInterrupt):
            raise
        status["ok"] = False
        status["error"] = f"{type(e).__name__}: {e}"
        status["traceback"] = traceback.format_exc()[-4000:]
        status["t_total"] = round(time.time() - t0, 3)
    json.dump(status, open(os.path.join(out, "status.json"), "w"), indent=2)
    proto.write(json.dumps({"ok": status.get("ok")}) + "\n")
