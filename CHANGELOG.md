# Changelog

## 0.2.0 (in progress, branch skill/harness-v1)

- `skill/SKILL.md`: the full practice loop (brief, local checks, scored rounds, stop rules,
  reveal, failure log) and the metric definition of "accurate".
- New scripts: `mask_diff.py` (local per-view IoU and error overlay without spending a scored
  round), `fit_coord.py` (coordinate search on total pixel XOR, the default fitter),
  `lathe_profile.py`, `rodraster.py` (analytic thin-rod silhouettes, handles end-on rods),
  `shade_diff.py` / `shade_grid.py` (shading mismatch inside both silhouettes).
- `skill/references/patterns.md`: general modelling techniques learned on the blind set
  (thin repeated parts, counts by enumeration, faceted lathes, boxes and furniture,
  booleans, stopping and honesty). No dataset code or derived data.
- Scorer: attempt output no longer exposes ground-truth error locations (diff image, worst
  regions and far-error map are dropped during an attempt).
- `evals/scripts/scoreboard.py` and `evals/scoreboard.csv`: aggregate scores only.

## 0.1.0

- Deterministic render rig and scorer, validated on 20 original objects.
- Practice loop, measuring tool, silhouette parameter fitter, shard manager.
