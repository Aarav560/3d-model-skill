"""Run basin_from_brief.py with the radial and the superellipse profile and keep the lower fit cost.

Neither profile wins on every basin. The lower final fit cost picked the better run in 4 of 5 practice
checks (tub .881 superellipse vs .983 radial; tub .953 superellipse vs .901 radial; sink .930 superellipse
vs .963 radial; sink .963 radial vs .991 radial with --free-depth) and missed once (tub: superellipse cost
416 vs radial 458, but radial scored .983 and superellipse .833). Brief-only. Extra arguments go to every
run unchanged; --both-depths also runs each profile with --free-depth (four runs).

    python basin_pick.py --id ID --out attempt.py [--both-depths] [basin_from_brief args, e.g. --iso-region --refine]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    args = sys.argv[1:]
    if "--out" not in args or "--profile" in args:
        print(json.dumps({"error": "needs --out, and sets --profile itself"})); return 2
    both = "--both-depths" in args
    args = [x for x in args if x != "--both-depths"]
    i = args.index("--out"); out = args[i + 1]; rest = args[:i] + args[i + 2:]
    runs = [(p, []) for p in ("radial", "superellipse")]
    if both and "--free-depth" not in rest:
        runs += [(p, ["--free-depth"]) for p in ("radial", "superellipse")]
    tmp = tempfile.mkdtemp(prefix="bp_")
    res = {}
    try:
        for prof0, extra in runs:
            prof = prof0 + ("+free-depth" if extra else "")
            f = os.path.join(tmp, prof + ".py")
            p = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "basin_from_brief.py"), *rest, *extra,
                                "--out", f, "--profile", prof0], capture_output=True, text=True)
            try:
                info = json.loads(p.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                info = {"error": "no output"}
            if os.path.exists(f) and "cost" in info:
                # the run keeps the refined shape only when it beats the parametric one
                c = min(float(info["cost"]), float(info.get("cost_refined", info["cost"])))
                res[prof] = (c, f, info)
        if not res:
            print(json.dumps({"error": "both profiles failed"})); return 1
        prof = min(res, key=lambda k: res[k][0])
        shutil.copy(res[prof][1], out)
        info = dict(res[prof][2]); info["profile"] = prof
        info["profile_costs"] = {k: v[0] for k, v in res.items()}
        print(json.dumps(info))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
