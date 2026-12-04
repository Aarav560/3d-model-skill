# claude-3d-skill

Plan and build spec for a Claude skill that gets measurably better at 3D modeling by practicing on a Blender-code dataset (3DCodeVerse-2M) one shard at a time: write Blender code from a reference image, render, score, fix, bank the lesson.

Goals, in order: replicate dataset samples, replicate any real photo as a 3D model, advanced environment renders, custom models steered by a reference image.

Start here: `3D-SKILL-BUILD.md`. Claude Code reads `CLAUDE.md` automatically.

Status (Nov 28, 2026): render rig, scorer and practice loop work; the skill is in `skill/`
(start with `skill/SKILL.md`). It has been practised on a blind set of 30 original objects
with sealed ground truth, because the Hugging Face dataset could not be reached from the
build machine. Pass rates and per-sample scores are in `evals/scoreboard.csv`; see
`CHANGELOG.md` for what changed.

"Accurate" is defined in `skill/SKILL.md` section 1: worst-view silhouette IoU >= 0.98,
worst-view depth agreement >= 0.98, far error <= 0.5%, chamfer <= 1% of the diagonal and
F-score >= 0.95, all at once.
