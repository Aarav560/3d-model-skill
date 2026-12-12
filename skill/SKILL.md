---
name: blender-replica
description: Build accurate 3D replicas in Blender from reference images (dataset renders or real photos) by writing parametric Blender Python, rendering it on a fixed rig, scoring it against the reference and patching the worst region until it passes. Use when asked to model an object from a picture, recreate a 3D asset as Blender code, or practise on the 3D-code dataset.
---

# Blender replica skill

You turn a picture of an object into Blender Python that rebuilds it, and you prove the
result with numbers instead of judging it by eye. The loop is: **measure, plan, build,
capture, score, patch the worst region, repeat**. Everything below exists to make each
round cheaper and each patch more targeted.

Read `references/patterns.md` before the first attempt of a session; it holds the
lessons that measurably helped. `snippets/` holds verified building blocks.

## 0. Setup (once per machine)

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # bpy==5.1.2 is the Blender the dataset targets
export SKILL3D_HOME=$PWD                 # where data/, runs/, evals/ live
python skill/scripts/validate_scorer.py --objects tests/objects --work /tmp/val   # must say identical 20/20
```

No GPU or display is needed: the rig ray-casts, so the same program gives the same pixels
everywhere (about 1 s per capture on a laptop CPU).

Fitting loops do not pay that per trial. Every `capture(..., occupancy=False)` (all the
`*_from_brief.py` fitters, `mask_diff`, `shade_*`, `fit_*`) goes to one long-lived Blender
worker (`fastworker.py`) that rasterises the four views with `fastrig.py` instead of casting
one ray per pixel and skips the scorer-only chamfer points. The views are the rig's own pixels
(on 95 past attempt meshes: 94 identical masks, the last 1 pixel off; 92 identical shading), at 5 to 15x the
speed for meshes under ~100k triangles and about 2x for dense ones. Scored captures keep
occupancy and always use the full rig. `SKILL3D_FAST=0` turns the worker off.

## 1. What "accurate" means here

An attempt PASSES only if all of these hold against the reference, in the reference's
own frame (so wrong size or position counts against you):

| metric | bar | catches |
| --- | --- | --- |
| silhouette IoU, worst of 4 views | >= 0.98 | proportions, outline |
| depth agreement, worst view | >= 0.98 | parts at the wrong distance, missing inner parts |
| far error, worst view | <= 0.5% of silhouette | a missing or extra part (outline jitter is ignored) |
| chamfer (mean point-to-surface) | <= 1% of bbox diagonal | overall 3D shape |
| F-score at 1% of diagonal | >= 0.95 | partial surfaces, hidden faces |
| program runs | must | a crash scores 0 |

`combined` (0..1) blends these for stop rules and best-of tracking. A pass is the only
thing that counts as "accurate"; never describe a non-passing attempt as accurate.

Honest limits: four views cannot see fully enclosed cavities, and thin features under
about 1 px (`world_per_px` in the brief) cannot be measured, only inferred.

## 2. The views you get

`run_sample.py brief --id ID` prints the bounding-box dimensions and min/max corners
(exact), the pixel size, and eight images: shaded and silhouette for each view.

| view | camera | screen right | screen up |
| --- | --- | --- | --- |
| front | at -Y looking +Y | +X | +Z |
| right | at +X looking -X | +Y | +Z |
| top | above, looking down | +X | +Y |
| iso | azimuth 45, elevation 35.3 | oblique | oblique |

All four are **orthographic** and share one scale: every pixel is `world_per_px`. Front,
right and top are an engineering drawing; read sizes from them, read shape from iso.
Shading: one fixed light from front-left-above, plus darkened lines where depth jumps
(those lines are part boundaries: count them).

## 2b. Triage: spend round 1 on the hull (real-data lesson, shard 000)

Round 1 is always `hull_from_brief.py --id ID --out hull.py` (the four silhouettes carved into a voxel
hull, embedded as a mesh). It costs no thought and tells you which route to take:

| round-1 result | what it means | route |
| --- | --- | --- |
| passes | box-like solid (cabinets, doors, fridges, tanks) | done; reveal |
| IoU ~1.0, depth 0.9-0.97 everywhere | smooth convex-ish solid | `hull_from_brief.py --sigma 1.5` (smoothed hull) |
| IoU ~1.0, depth low in the views that look into it | open container, recesses, stacks | parametric build (section 4) |
| front/right fine, top low | lathe or vessel | `lathe_from_brief.py`, then smooth the profile |
| depth 0.15-0.75 in every view, organic outline | rocks, lumpy organic solids | `mvsfs_from_brief.py --id ID --out a.py --keep-outline --iters 2`: solves a height field per view from the brief's shading (the rig's lighting is known) and carves the hull to it, putting back any voxel an outline needs. About 4 minutes. Blind practice rocks: 0.703 to 0.785, 0.698 to 0.864, 0.725 to 0.784 in one round; a third pass did not help. Plants, animals and cloth: smoothed hull once, then log the fail honestly. |
| two thin curved shells, one lying open over the other | clams, mussels, open shells, open compacts | `valve_pair_from_brief.py --id ID --out a.py --log fit.json --starts 4 --fix-t 0.002` fits a bowl and a hinged lid (elliptical caps) to the outlines, from starts measured off the top view (centre, yaw, semi-axes) with a grid over hinge side and opening angle; hold the shell at 2 mm (a free thickness drifts thick and trades off against cap depth). About 10 to 18 minutes per start. Carving the hull does nothing here: the gap between the shells is the error. Blind practice clam: 0.684 hull, 0.741 free fit, 0.934 with 2 mm shells (outlines and F-score pass). If the brief shows stripes fanning from the apex, run `valve_ribs_from_brief.py --id ID --init fit.json --out a.py`: it grids every rib count and phase on the brief's shading, then refines. The count must be exact (one off is worse than none). Blind practice clam 12: 0.943 smooth, 0.957 with 23 ribs; outlines and F-score pass, iso depth 0.95 still short. The same run also grids the inside cavity depth (`--cavity`, default 1,0.9,0.8,0.7): real shells are often thick at the apex, so the cavity is shallower than the outside. Outlines cannot see this, but any view into the open clam can. Blind practice set 4: clam 2 side depth 0.61 to 0.97 (0.823 to 0.955), clam 1 iso depth 0.76 to 0.98 (0.854 to 0.922); both still just under the 0.98 depth bar. Counts start at 2: a practice clam had 2 ribs. |
| one view sees background through every cell | open-through shelves, grilles | `extrude_from_brief.py` along that view (passed a 4x3 cell shelf first try) |
| iso IoU < 0.98 on a thin panel (thin_share near 1) | doors, boards | box from the bbox + small parts measured at 512 px (the hull drops sub-pixel thickness) |
| top depth low on a round open object | cups, bowls, vases | `vessel_from_brief.py --wall W`: floor at bbox_min.z + W exactly (bowl passed; a cup failed only because the floor was placed 3.6 mm too high) |
| round object with a handle or spout, or any cup/mug/bowl/vase | cups, mugs, jugs | `lathe2_from_brief.py --id ID --out a.py` first: axis from the top circle (a handle does not move it), straight tapers fitted as one segment, wall from the rim's flat shading, floor from the floor disc's pixel area, handle as a tube read from the silhouettes. Blind practice: 3 of 5 cups passed in round 1; floor within 0.35 mm wherever it is seen. Set 7 fix: the iso floor check used to probe only near the first guess, and a guess at the bottom sits below what the iso view can see, so every probe looked alike and the floor stayed at the bottom (cups logged with top depth .24 to .47 were likely this). It now probes the lower half of the height; the iso cost dips by only 1 to 2 units where the floor just shows over the near rim, so take the lowest probe and refine. If every probe is flat, `--floor-prior 0.1` puts the floor 10% of the height up (never thinner than the wall). Held-out cup: 0.766 (top depth .338) to 0.977 PASS, floor 0.14 mm off. Inner wall (`--inner auto`): when the ring between the rim's inner edge and the floor disc is 2 px or wider, the inner wall is one straight cone between those two measured radii instead of an offset of the outer wall, so the floor height sets the ring's slope and shading and the floor is searched on top+iso renders (an offset leaves the top view blind to the floor). Practice cup .614 to .812 (floor 2.7 mm off: still short of the top-depth bar; the ring's shading changes little with slope when walls are steep); the passed cup re-found its floor within 0.35 mm. A cup whose floor stays unplaced is the hidden_geometry class: log it. Set 9: when the whole side fits one straight taper within 1 px the profile is that one segment (extra knots made terraces), and the handle refit is kept off a reach below 0.8 and a height below 0.6 of the traced handle and may also stretch and shift the handle vertically (cup .870 to .994 pass; before the bounds the handle was pulled into the body). |
| round object open underneath | ceiling lights, lamp shades, bells | `lathe2_from_brief.py --open bottom --wall 0.004`: depth 0.994+ in all views on practice; only the unseen inside costs F-score |
| tables, stools, benches: a top or seat plate on legs | tables, stools, side tables, benches | Four straight vertical legs under a rectangular top (most tables and desks): `table_from_brief.py --id ID --out a.py --log a.json` first. It reads the top slab, the apron band and the legs straight from the silhouettes, picks round or square legs by rendered grey, and searches the apron's set-back from the legs' outer faces on the iso view (silhouettes cannot place it). Practice: .913 (box_union, square legs where the brief shows round) to .999; set 10 tables .991 and held-out .983, both in round 1. When the legs stand flush with the top's edges, the silhouettes run full width through the apron rows, so a thin top over a set-back apron reads as one thick slab; the tool then tries top/apron splits judged by the iso shading (practice table .546 to .977). It also refines the leg width by a quarter or half pixel on the iso shading (fit cost down on 5 of 6 practice tables; two set 13 tables passed in rounds 2 and 3; true widths came closer on 3 of 5 revealed tables and moved under 2 mm on the others). Use the tools below for splayed legs, round tops or stools. Square legs: `box_union_from_brief.py --id ID --out a.py --apron-prior 0.02` (the hull fills an apron solid because no view sees under the top; the prior keeps a 2 cm board ring, mirrored about the legs' centre so hidden sides match the seen ones; brief cost unchanged; table .867 to .975 pass). Round legs (smooth gradient in iso shading) or splayed legs: `prim_union_from_brief.py --id ID --out a.py --log a.json --add 1` (top or seat plate as a box or disc, legs as rods; table .934 to pass; stool .50 to .80). Then refine with `--init a.json --legs`: legs standing on the floor are run up to the plate above, fragments along a leg merged, slivers dropped, one shared radius (stool .80 to .959). Stools with legs set evenly round the seat: finish with `--init a.json --radial-legs N` (N legs, fitting only foot radius, top radius, phase, thickness and a centre shift; a thin leg moved 0.4 px flips a whole pixel column, so free per-leg fits stall while the symmetric fit nails all legs at once): both practice stools passed (.959 to .987, .965 to .987). Try N = 3 and 4 and keep the lower cost. Stools with rungs (stretchers) between the legs: add `--radial-rungs` with `--radial-legs N`: rungs become one ring per height level joining neighbouring legs, fitted together with the legs (set 9 stool .959 to .976 to .982 pass; a level needs two or more side rods, so one stray rod does not make a ring). Lamps: `--cone` from `cone_part_from_brief.py` plus a base plate (practice lamp .609 to .909 once a thin base above small feet was detected). Then always `shade_refine_from_brief.py --id ID --init a.json --out b.py --log b.json --clean-rods --cap --refine-prims`: drops hull rods left in the shade's mouth and junk rods at joints, refits the shade's profile (dome or flare, p) and closes a rounded back (practice lamps: .977 to pass, .850 to .960, .733 to .841). Add `--hinge` when the arm bends at an elbow: it tries a short fat cylinder across each bend, axis normal to the two arms, sized on the rendered views (practice lamp .787 to .958 from the same part fit; another .975 to .976). |
| block or slab with a dish sunk into its top | sinks, basins, bathtubs, trays | `basin_pick.py --id ID --out a.py --iso-region --refine --both-depths` first: it runs basin_from_brief with the radial and superellipse profiles, each with and without `--free-depth`, and keeps the lowest final fit cost (practice sets 11 to 13: the lower cost picked the better run 4 of 5 times, tied once, and missed once, on a tub whose radial run scored .983 against .833). Single runs: `basin_from_brief.py --id ID --out a.py --profile radial --iso-region` (replaces `sfs_top.py` for basins): hull with a parametric dish (depth and wall-shape exponents searched on top+iso shading, iso scored only where the inside shows); straight-sided blocks get exact flat walls. If the floor shows in no view it takes the prior floor = bottom + rim width and says so (on practice tub 3 that prior was 0.012 off; do not deepen it to hide the floor). Blind practice: sinks 0.70 to 0.971 and 0.978 (both pass), tub 0.836 to 0.883; try `--profile inset` too for box-shaped dishes and keep the lower cost Set 5 fixes: the wall-shape search could stop at its old upper limit (tub 7 top depth .978 to .999, .982 to .986 pass); a tap or knob on top no longer stops the base being built as a flat-sided block (sink 8 front outline .988 to 1.0, .974 to .988 pass). Set 6: for rounded-rectangle dishes add `--profile superellipse` (fits the outline, so ragged shading does not streak the wall), and for curved bowls whose floor no view shows add `--free-depth`: the wall slopes in top and iso shading carry the depth (sink .846 to .982 pass; tub .871 to .973). Keep the bottom+rim prior only for flat floors. Set 9: a tap or knob that the top view shows round comes out of the hull as a square post: add `--round-parts` (sink .984 to .986 pass). `--profile ease --exact-inset` (steep walls easing into a flat floor, inset measured to the fitted outline curve so walls do not streak) with `--free-depth` lifted a tub with an unseen floor .887 to .927; on a straight-walled tub the radial default stayed best (.944 vs .857 to .923), so score the radial fit first and try ease only when the top view shows a rounded, streaked wall. |
| hull good except one big conical part (lamp shade, funnel, horn) | desk lamps, pendant shades | `cone_part_from_brief.py --id ID --out a.py`: finds the shade as the largest raised blob that survives an opening (rods vanish), fits apex/axis/angle/length to the four outlines by pixel-centre coverage, trims the tip by outline match, cuts the hull lump (keeping voxels other views need outside the cone) and adds an open cone shell (`--solid` closes it). Re-run with `--fit` to skip the search (about 30 s now). Blind practice lamp 7: 0.942 to 0.976 (fscore 0.955 to 1.0). If the shell round loses outline (any view under 0.99), use `--voxel-shade --wall 0.006` instead: the shade stays inside the hull and is only hollowed, so the outline matches the hull; lamp 8: shell 0.894, voxel shade 0.950, hull 0.928. Never choose a round by shading error alone: lower shading error came with a lower score twice (round rods via `--rods`, extra smoothing). |
| hull outline right but one view's depth far off; parts hidden behind a panel, screen or above a wide base (hubs, stands, necks) | monitors, appliances with a back hub, anything on a wide plinth | `edge_regions_from_brief.py --id ID --out a.py` first. The brief darkens pixels where depth jumps by over 2% of the diagonal, so any patch without a dark line is one continuous surface; where the hull steps inside such a patch, the near side is hull material no view could carve. The tool carves it back to the surrounding depth, restores anything an outline needs, and keeps each carve only if the model's own edge lines then match the brief's better. Tries edge-band widths 1 and 2 and keeps the better. About 1 to 2 minutes. Blind practice monitors: 0.768 to 0.970 (pass), 0.873 to 0.943 (pass), 0.926 to 0.951. If head-on outlines are 1.0 but the iso outline misses a one-pixel rim along whole edges, run `rim_grow_from_brief.py --id ID --occ a_occ.npz --out b.py` next. Blind practice set 4: monitor 6 pass in round 1 (0.944); monitor 7 0.955 to 0.968 (pass) with rim grow. When the parts are blocks (panel, hub, neck, base), try `box_union_from_brief.py --id ID --out c.py` too and score whichever draws the brief's edge lines better: it splits the plain hull into boxes, ray-casts them exactly and moves each face (alone, and together with faces flush on the same plane) to cut missed or extra outline pixels plus mismatched edge lines, dropping phantom boxes. Crisp faces fix the depth that voxel carving leaves bumpy. 2 to 3 minutes. Blind practice set 5 (monitors seen from behind, where edge regions left holes in the neck): monitor 12 0.949 to 0.972 (pass, depth 1.0 in three views); monitor 11 0.942 to 0.966. Set 6: box_union now tries pair drops (two boxes stacked behind a hub, each shadowed by the other, made a false top-view ledge; monitor .955 to .973 pass, a second monitor passed round 1). Set 8: add `--line-jumps`, which tries moving each box face straight onto the brief's straight depth-edge lines; a stand hub narrower than the base under it has the base's top outline, so only the lines place its sides and small face steps stall before reaching them (monitor .843 to pass). |
| case furniture with handles or knobs where face-on depth is short over full-width bands at handle height (the hull fills a bar from side to side because the side view sees the handle) | dressers, cabinets with bar pulls, desks | `proud_parts_from_brief.py --id ID --out p.py` (prism mode trims each bar to the handle's own width), then `face_inset_from_brief.py --id ID --out a.py --occ p_occ.npz --start empty.json --unseen-inset 0.012`. Blind practice dresser: 0.964 (front depth 0.944) to 0.973 (0.974); still short of the bar, with the rest of the front-depth gap not found from the brief. |
| case furniture whose face-on depth is just short (0.95 to 0.98) and the iso brief shows drawer or door outlines the straight view doesn't | dressers, chests of drawers, kitchen units | `grooves_from_brief.py --id ID --out g.py` then `face_inset_from_brief.py --id ID --out a.py --occ g_occ.npz --start empty.json --unseen-inset 0.012`. Gaps a few mm wide are under the edge-line threshold face-on but the iso ray drops into them; the tool casts the iso lines onto the face, cuts 1-pixel grooves, depth searched on renders. Blind practice dresser: 0.964 (front depth 0.979) to 0.965 PASS (0.982). |
| a straight view's depth far off inside closed rectangles drawn by edge lines; iso shows inner walls and shelf tops | open bookcases, cubbies, open-front shelving, open drawers | `pockets_from_brief.py --id ID --out a.py`: the back of an open bay faces the camera like the hull's front face, so only the brief's edge lines mark it. The tool takes each closed edge-free patch inside the outline as a bay, searches a common depth (as a share of the hull's thickness behind it) and then each bay's own, judged by rendering against the iso and straight views. About 5 to 10 minutes. Use `--edge-ok --rails`: `--edge-ok` also tries patches touching the outline (a recessed plinth), `--rails` searches how far the shelf fronts sit behind the sides (about 1 cm on practice shelves). Bays clear of the outline share one depth (one back panel). Each bay is grown to the middle of the brief's edge line and squared (only bays clear of the outline), and outline voxels are restored. Past about 90% of the depth no view sees a bay's back, so the judge goes flat; the tool then sets the back 1.5 cm in from the rear (`--back-prior`). Blind practice bookcases: 33 PASS round 1 (0.958); 32 0.792 to 0.957 with the back prior, then 0.963 PASS with `--rails`; 29 stopped at 0.940 before these fixes. A bookcase whose open side faces away from every view looks exactly like a box: log it as unobservable rather than guess. |
| box-like object whose silhouettes are all right (IoU near 1.0) but one straight view's depth is far off (0.2 to 0.85) over most of a face, and the iso brief shows 1 px strips along the face's edges in another face's shade | dressers or cabinets whose drawer fronts sit a few mm behind the side panels and rails, monitors whose screen sits behind the bezel | Fit exact boxes first: `box_union_from_brief.py --id ID --out b.py --time 300 --seed-bands` (when the top, carcass and plinth differ by only 1 to 3 px the voxel split merges them; `--seed-bands` stacks one box per run of rows where the front and right outlines keep their width, and handles get ordinary boxes; dresser 14: auto 2 boxes cost 1882, bands 595, hand-seeded 421 via `--init seed.json`). Save the log's last line as b.json, then `box_recess_from_brief.py --id ID --init b.json --out a.py --log a.json`. It recesses each large outside box face the iso view sees into a core set back by d plus frame boards, judged on the shaded iso image, and keeps one only if the cost drops 3%. A voxel mesh (face_inset) blurs the 1 px strips and fails here. Blind practice dresser 14: 0.724 (front depth 0.217) to 0.978 PASS in one round; found d 10.7 mm, rims 22 mm (about 5 min, 90 renders). |
| box-like object, outline and most depth right, but one straight view's depth off by a centimetre over a whole face | cabinets, wardrobes, dressers (back panel set in behind the sides), recessed door panels | `face_inset_from_brief.py --id ID --out a.py`: a recess a few mm deep is invisible face-on (same shade, under the edge-line threshold), but the iso view sees the rim's inner walls. The tool searches inset depth, rim widths and 1 or 2 panels per iso-visible flat face by rendering candidates against the iso view, keeping an inset only when it clearly helps. Slow (10 to 40 min); then `--start <log> --sub 4` refines rims to the millimetre. Faces the iso view cannot see stay flat unless you pass `--unseen-inset 0.012`, which sets the back (the unseen face opposite the handle side, else the one across the shorter depth) 12 mm behind its 2 cm rim: use it for cabinets, wardrobes, dressers and other case furniture whose back no view sees (`--start` with an empty log, `{"faces":[]}`, applies only the prior in about 30 s). Rims whose inner wall the iso view cannot see (the top rim, and the near side rim) are tied to the visible side rim, since nothing in the brief fixes them (`--free-hidden` searches them anyway); and when the face opposite the handles is itself seen, the back prior is not put on a side panel. Blind practice cabinets: 0.691 to 0.944 then 0.961 PASS with tied rims (side depth 0.926 to 0.987), 0.719 to 0.958 (searched); 0.928 to 0.964 and 0.933 to 0.963 pass with the prior alone. Dressers: 0.931 to 0.964 and 0.946 to 0.964 with the prior alone (F-score 0.79 to 0.995). `--occ` starts from another tool's saved grid. The prior is from my generator plus the real scoreboard's 'back panels off by about a centimetre'; check it on real cabinets before trusting it widely. |

On the first 20 real samples the hull alone passed 3 (all box-like), parametric builds passed 2 more
(a basket and a book), and nothing organic passed. Don't spend 8 rounds on organics: one shading
carve or one shell fit, check the proxy, and stop when it stops gaining.

## 3. The loop, step by step

1. **Pick**: `run_sample.py next` (or an id you were given). Ground truth is sealed in
   `runs/ID/.sealed` and the manifest's gt_path. Never open either before `reveal`.
2. **Look** at all eight images (Read them; the shaded front/right/top/iso matter most).
3. **Measure, do not guess.** `measure.py --id ID --view front --rows 15 --cols 15`, and
   the same for `right` and `top`. The interval lists give exact positions and widths of
   legs, gaps, rims, steps and holes. A row that shows two intervals is two parts or a
   gap; a width that changes smoothly over rows is a taper or a curve (record radius vs
   height for a lathe profile).
4. **Plan in writing** (5 to 15 lines, as a comment at the top of the code): the parts,
   how each is built (primitive / boolean / lathe / curve / array), each dimension with
   the measurement it came from, symmetry, and what you could not see.
5. **Build** parametric code (section 4).
6. **Score**: `run_sample.py attempt --id ID --code attempt.py`. Read `compare.png`
   (reference row, attempt row, diff row: green = missing in yours, red = extra in yours)
   and the JSON: per-view IoU, depth agreement, far error, `dims_ratio`, `worst_regions`.
7. **Patch the worst region only.** Fix what the worst view and the largest region point
   at; keep everything that already matches. Decision table:
   - `dims_ratio` not 1.0 on an axis -> an overall size or an outermost part is off on
     that axis. Fix that first; it pollutes every other number.
   - far error > 0 with a green blob -> a part is missing; red blob -> a part is extra or
     misplaced. The region's view and position tell you which part.
   - IoU high but depth agreement low in one view -> right outline, wrong distance from
     that camera: something is at the wrong depth (e.g. a recessed panel, a shelf set
     back, a hole not cut through).
   - thin green/red rims all around -> sizes slightly off: re-measure, or use
     `fit_params.py` (step 8).
   - chamfer high while views look fine -> hidden geometry (a closed bottom vs open,
     internal walls). Reason about what the views cannot show.
8. **Fine-tune sizes** once the parts are right: `fit_params.py --id ID --code attempt.py
   --params A,B,C` adjusts named top-level numbers against the visible silhouettes only.
   Then score the fitted file as the next round.
   Before any scored round, check locally for free: `mask_diff.py --id ID --code
   attempt.py` renders your program and prints per-view IoU with red (missing) and blue
   (extra) overlays. Scored rounds are capped at 8; local checks are not.
   - **Thin parts (rods, spokes, hooks, balusters, 1 to 3 px wide)** decide the silhouette
     score and Powell fits stall on them. Render the bulky parts once, then add the thin
     parts with `rodraster.py` (an exact analytic raster of N-gon rods that matches the
     rig to within 2 px) and coordinate-search the pixel XOR over all four views. Fit one
     regular generator (count, start angle, pitch, radii, tilt) rather than each part.
   - **Silhouettes near 1.0 but depth failing**: a hidden or recessed part. Grid the
     suspect parameters against shading mismatch with `shade_grid.py`; the mismatch
     count tracks depth error closely.
   - **After any fit, snap** values that sit near round numbers and re-check locally;
     it often gains more than another fitting pass.
   - **When silhouette and shading want different values**, a part is missing or ends in
     the wrong place. Crop reference and attempt side by side at the junctions
     (`diag/render_views.py`) before fitting again.
9. **Stop** when the attempt passes, after 8 rounds, or when two rounds in a row gain
   less than 0.5% (`stop` in the JSON says which).
10. **Reveal and learn**: `run_sample.py reveal --id ID`, then read the ground-truth
    program and write down what differed (a technique you did not think of, a
    measurement you misread). If it did not pass, tag it:
    `run_sample.py fail --id ID --tags missing_part,proportion --note "..."`.
    Tags: proportion, missing_part, extra_part, boolean, orientation, position, curvature,
    thin_feature, hidden_geometry, code_error, material, camera, other.
11. **Bank a lesson** in `references/patterns.md` only when it fixed a failure seen at
    least 3 times, or raised held-out scores when tested alone. One line of rule + one
    line of why + (optionally) a snippet name. Never paste dataset code there.

## 3b. Scripts

| script | what it does |
| --- | --- |
| `run_sample.py` | next / brief / attempt / reveal / fail / status for one sample |
| `measure.py` | row and column interval lists in world units for any view |
| `mask_diff.py` | local render + per-view IoU and error overlay, no scored round |
| `fit_coord.py` | coordinate search on total pixel XOR over 4 views; the default fitter for models with many parameters |
| `fit_params.py` | Powell fit of named top-level numbers against visible silhouettes (stalls past ~8 parameters) |
| `lathe_profile.py` | outer (r, z) profile of a round part straight from the front mask |
| `rodraster.py` | exact analytic silhouette of N-gon rods for fast thin-part fits |
| `fastrig.py` / `fastworker.py` | in-process view raster matching the rig, and the reusable Blender worker behind fast fitting captures |
| `shade_diff.py` / `shade_grid.py` | shading mismatch inside both silhouettes, and a grid search on it |
| `shade_fit.py` | coordinate search on shading mismatch plus weighted XOR; the second fitter once silhouettes are close |
| `diag/` | between-round helpers: per-variant shading and XOR scores, XOR and shading maps, row scans, side-by-side renders (see `diag/README.md`) |
| `score.py` | the scorer (rig 1.1); `validate_scorer.py` checks it is deterministic |
| `shard_manager.py` | one dataset shard at a time: inspect, extract and seal, `extend` (more samples of the extracted shard), delete |
| `hull_from_brief.py` | round-1 triage: visual hull from the 4 silhouettes; `--sigma` smooths it (noise-displaced shapes) |
| `lathe_from_brief.py` | lathe with one profile vertex per silhouette row (smooth it afterwards: raw rows terrace) |
| `sfs_top.py` | experimental: height field from top-view shading (known rig shading); outlines and rims are right, basin depth is not reliable |
| `carve_shading.py` | experimental: shading-consistent carving of the hull; helps chamfer, not depth; erodes silhouettes |
| `extrude_from_brief.py` | one view's silhouette extruded across the bbox (open-through or prismatic objects) |
| `vessel_from_brief.py` | open vessel: outer lathe from rows (smoothed), inner = normal offset by the wall, floor = bottom + wall; `--cx/--z-top/--no-bbox-scale` for handled pans and pots |
| `cone_part_from_brief.py` | hull plus a fitted open cone shell for a shade-like part; `--fit` reuses a fit; `--voxel-shade` keeps the hull outline; `--rods` (experimental) refits thin parts as round rods |
| `edge_regions_from_brief.py` | hull with phantom steps removed using the brief's depth-edge lines (hidden hubs, parts behind panels) |
| `mvsfs_from_brief.py` | hull carved to per-view height fields solved from the brief's shading; `--keep-outline` keeps every silhouette |
| `valve_pair_from_brief.py` | two thin elliptical caps, a bowl and a hinged lid, fitted to the outlines; `--init` refines, `--fix-t` holds the thickness |
| `valve_ribs_from_brief.py` | radial ribs (relative dome height, zero at apex and rim) added to a valve fit, judged on outline IoU plus brief shading |
| `prim_union_from_brief.py` | union of primitives (rods, discs, boxes, cones) fitted to outlines and depth-edge lines with exact ray casts: plates top and bottom, skeleton rods for legs and arms, residual rods for missed parts (`--add 1`), a lamp shade from `cone_part_from_brief.py` (`--cone log`); `--init log.json` to refine |
| `table_from_brief.py` | four vertical legs, top slab and apron read from silhouettes; leg shape and apron set-back chosen by rendered grey (front, right, top, iso) |
| `box_union_from_brief.py` | union of axis-aligned boxes fitted to outlines and depth-edge lines; exact union mesh with crisp faces (block-built objects: monitors, stands, cabinets). Practice monitor 12: 0.949 to 0.972 (pass); `--line-jumps` snaps faces onto the brief's edge lines (faces hidden inside the outline) Seeding stops once only `--leftover` of the hull is uncovered (default 0.002; the old 0.01 dropped a monitor's thin neck before the search began, held-out monitor .729 to .975; two solved models unchanged or better). Last, `--bbox-snap` (on by default, 1.5 px) moves each face lying near the brief's exact bounding box onto it, kept only when the rig-exact outlines don't get worse: a carcass 1 to 3 mm off the box is invisible in outlines but fails face-on depth over the whole face (practice cabinet .668 to .968). |
| `rim_grow_from_brief.py` | grows a voxel model by a sub-pixel rim where an oblique view's outline falls one pixel short along whole edges (thin panels); keeps it only if every outline IoU holds or improves. Practice monitor 7: iso outline 0.976 to 0.995, 0.955 to 0.968 (pass) |
| `slice_fill_from_brief.py` | fills thin members (posts, legs, stand columns) to their convex cross-section per slice, inside the hull, kept only if brief shading improves; fixes slots that carving cut into a solid column. Practice monitor 22: shading cost -9%, right and iso depth .95 to .98 (front depth unchanged, logged at .953) |
| `pockets_from_brief.py` | hull with open bays carved behind closed edge-line patches, depth searched on renders; `--edge-ok` for recessed plinths |
| `refill_from_brief.py` | puts back carved pieces (or `--block N` cubes of them) when that lowers the brief's shading cost; every hull voxel fits all four outlines, so a re-add only changes shading. Use after a carving tool (`--occ X_occ.npz`) that cut something no view asked for |
| `proud_parts_from_brief.py` | trims hull bars that stand proud of a face down to each part's own footprint ("prism" mode: handles, knobs), else removes the part; restores outline voxels and saves `_occ.npz`. Practice dresser: front depth .944 to .974, combined .964 to .973. Follow with `face_inset_from_brief.py --occ` for the back prior |
| `grooves_from_brief.py` | cuts drawer and door gaps that only the iso view's lines show, cast onto the straight view's face plane; saves `_occ.npz` for `face_inset --occ` |
| `box_recess_from_brief.py` | recesses large iso-visible faces of a box_union model into core plus frame boards (fronts set a few mm behind a frame, screens behind a bezel); exact boxes, judged on the shaded iso view. Practice dresser 14: 0.724 to 0.978; `--cost grad` compares shading edges instead of grey levels when parts differ in colour; `--trim-small 0.01` first shortens small boxes (drawer pulls box_union made full width, since only the side outline shows them) by iso shading (dresser 5: .943 to pass); boxes split at a 1 px step are merged first (so one recess can span them); `--hull-parts` last rebuilds pulls and knobs beside the carcass as the visual hull of the outlines, kept if the four views' cost drops (a D-pull's gap shows in the side view; practice cabinet 2: right sil .9976 to 1.0, .906 to pass) |
| `shade_refine_from_brief.py` | keeps a prim_union lamp's other parts and refits the shade as a shell r = R (s/L)^p; `--clean-rods` drops rods near the shade when the renders agree, `--cap` closes a rounded back, `--refine-prims` nudges the base disc and rod radii and drops junk rods; with `--rod-ends` it also stands near-vertical rods upright and nudges rod end points by a pixel (practice lamp 3: .955 to .958) |
| `face_inset_from_brief.py` | hull with recessed flat faces (inset back panels, door panels) fitted to the iso view; `--start` refines a previous run |
| `basin_pick.py` | runs basin_from_brief over profiles (radial, superellipse; `--both-depths` adds `--free-depth`) and keeps the lowest fit cost |
| `basin_from_brief.py` | dish sunk into a block or counter: radial or inset depth profile, searched on shading; `--iso-region`, flat-walled blocks, unseen-floor prior; `--refine` reshapes the dish per pixel by top-view shape from shading and keeps it only if the shading cost drops (practice tubs: .944 to .984 and .940 to .967); rotated rectangular blocks get exact 4-corner outlines (check `prism_sides` in the log) |
| `lathe2_from_brief.py` | body of revolution with appendages: trimmed circle axis, piecewise-linear profile, measured wall and floor (`--open top`), shells (`--open bottom`), solids (`--open none`), handle/spout tubes from the silhouettes; the handle is then refitted (section, reach, azimuth, side offset) scored only around it, against a round C-arc alternative (`--handle auto|trace|arc`); when the floor-height grid is flat over a wide band the floor is out of sight and the prior is kept (`--flat-tol`): log such cups hidden_geometry rather than spending rounds |
| `polygon_loft_from_brief.py` | rounded n-gon loft (jars, posts with flats): apothem from one view, corner extent from the other, corner radius per row |
| `scoreboard.py` | best round per sample with worst-view numbers, written to `evals/scoreboard_hv1.csv` |

## 4. How to write the program

```python
"""Plan: <parts, methods, measurements, assumptions>"""
import bpy, bmesh, math
# --- named dimensions (metres), each from a measurement ---
BASE_W = 0.42   # front view, row z=0.01: [-0.21..0.21]
...
def base(): ...
def legs(): ...
base(); legs()
```

Rules that keep rounds cheap and scores honest:

- Start from an empty scene (the rig resets it). Build only the object: no cameras,
  lights, floors or helper objects left visible. Boolean cutters must be hidden
  (`cutter.hide_render = True; cutter.hide_set(True)`) or deleted after applying.
- One function per part, all sizes as named top-level constants (`NAME = number` on one
  line each so `fit_params.py` can tune them).
- Place parts in the reference frame: use the brief's bbox_min / bbox_max to anchor
  (e.g. the floor is z = bbox_min.z, not 0, unless they coincide).
- After setting `obj.location/scale/rotation`, call `bpy.context.view_layer.update()`
  before reading `matrix_world` or bound boxes: they are stale until the depsgraph runs.
- Prefer modifiers and bmesh over `bpy.ops` edit-mode toggles; they are faster and do not
  depend on context. Primitive `bpy.ops.mesh.primitive_*_add` calls are fine.
- Match visible resolution: a 6-sided cylinder in the reference is a hexagon, not a
  smooth cylinder (count facets on the top view); smooth round parts need >= 48 segments
  or the silhouette loses IoU.
- Curves (bevel_depth) and text count as geometry; the rig evaluates modifiers.
- Keep runtime under a few seconds. No file I/O, network or randomness without a seed.

## 5. Reading the pictures well

### 5a. Measuring from the views

- Count before you build: legs, spokes, slats, steps, holes, facets. Off-by-one counts are the most common miss.
- A part's centre = middle of its interval; its size = interval width. Inner gaps give spacing; spacing / count gives the pitch of an array.
- For round objects use the top view: an outer ring + inner ring = wall thickness.
- A lathe object (glass, vase, pot, bottle): take `measure.py --view front --rows 40`, halve each width, and use (radius, z) pairs directly as the profile.
- Depth lines (dark edges in the shaded views) inside a silhouette are where one part stands in front of another: they reveal parts the silhouette hides.
- Symmetric objects: model one side and mirror (or loop over ±1). Check the top view for whether symmetry is 2-fold, 4-fold or n-fold.
- If a feature is smaller than about 2 px, set it from typical real-world proportions and say so in the plan.
- Read one pixel row of a shaded view as a run of face shades (front, side, edge, crease, background). The width of a side-face run tells you how far one part stands in front of the next; background pixels inside the silhouette are a real gap, such as a lid that floats on two rests.
- A thin XOR strip along one edge almost always means a small missing part (a column, a moulding, a rest), not a face in the wrong place. Add the part. Never move a face that covers a large share of a view just to close a strip: the silhouette rises and the depth score falls, and shading can't warn you.
- When moving an existing part to cover a reference-only strip makes other views worse, the reference has both parts: keep the first and add a second.

### 5b. When a view's depth is low

Silhouettes can be right while a face sits at the wrong depth. Work down this list in order.

- When silhouette and shading are good but the scored depth of one view stays low, look for hidden geometry behind that view's largest face (an open cabinet, a recess that runs to a back panel) before tuning anything.
- When silhouettes are near 0.99 and one view's depth is low, the wrong part is one no silhouette can see (a recessed panel behind a toe rail, a cone behind a raised surround, key tops under cheek blocks). Do not guess: list candidate hidden dimensions and run `diag/depth_fingerprint.py` on each. The candidate whose per-view fractions have the same shape as your per-view depth errors is the one to change. A candidate that would move a view the scorer says is already fine is ruled out.
- If a scored change to a hidden face leaves that view's depth exactly unchanged, the face was wrong before and is still wrong: the truth lies outside the tolerance window around both positions. Pick the next test outside both windows (further on, or between them if they are more than two tolerances apart), and use the 3D scores (chamfer, F-score) to tell which way: they improve when the face moves toward the truth even while depth agreement stays flat.
- When one view's depth is far off and stays exactly the same across rounds, fingerprint each large face in that view with a move bigger than the tolerance. The face whose fraction pattern matches the per-view errors is the culprit; let the 3D scores and any weak shading minimum pick the direction.
- When no single candidate explains a view's depth error, list every full-width strip in that view (a plinth, a rail, a see-through gap between two panels, a shelf or keybed edge) and fingerprint them together. Each can be 2 to 4 percent of the view and look negligible alone.
- When a round changed several things, do not credit its depth gain to any one of them. Fingerprint each change on its own before reasoning from score history; two positions of a face can both sit inside the tolerance, and then moving it further only breaks it.
- Fingerprint a silhouette fix before submitting it. If it improves XOR a lot but moves a fifth of a view's depth, split it and submit first the part that moves no depth.
- When every view sits just under the depth bar and the big parts are confirmed, fix each small part whose shading still disagrees (a vent, a cap, a knob), its shape and tilt as well as its position. A position fingerprint can call such a part negligible while its wrong shape still costs half a point of depth in every view.

### 5c. Thin parts and wire grids

- For a wire grid (a basket, cage, rack, grille or shelf), never divide an edge evenly into N wires: real grids sit at a fixed pitch from a datum, and a wire half a pitch off costs twice its pixels. Run `diag/grid_profile.py` on the reference in the view that sees the grid face-on (the top view for a floor, front or right for a wall) with a band inside the grid and `--range` excluding the rims. Its comb fit gives pitch and start; write the grid as `start + k * pitch` and fit only the phase afterwards. Racks and slats under a floor show through it in the top view at their own pitch: profile them separately.
- Never let an XOR-only fit choose a wire's thickness: when wires are misplaced, deleting them lowers XOR, and the fit drives the radius to zero. Measure the radius once with `diag/wire_width.py` (mean length of the short runs in a band of thin wires equals their diameter in pixels), pass your model to it to cancel your tubes' polygon bias, hold the radius fixed, and fit only positions, pitch and phase. A model with its wires removed is not a better model, whatever the XOR says.
- Wire, chain and string objects are prepared at 512 px automatically (when half of some view's silhouette lies within 1.5 px of its edge), so wires are 2 to 4 px wide and their positions can be fitted. With the true, thinner radius the XOR first goes UP: a fat wire was hiding position errors. Fit positions straight after setting it, and compare totals only after the fit.
- A chain seen side-on leaves a gap every second link in the reference mask. Read the gap rows down each chain: their spacing is twice the link pitch and their position fixes the link phase; then fit link length and phase with the pitch held.
- Before testing a thickness or offset change, compare it with `world_per_px` from the brief. A change under half a pixel moves no pixel and scores exactly the same, which says nothing about the hypothesis (a 3 mm change on a 1 cm/px swing set is invisible).
- Straight parallel wires that run through a dome or another curved shell, and end short of the floor, belong to a separate hanging part (a swing, a feeder, a pendant), not to the shell or a door. Find them by listing run centres row by row in two views: a wire whose screen position stays fixed while the shell's wires converge is not part of the shell.
- Legs and posts that meet the ground are usually cut flat at z = 0. A tilted tube ending at the foot point dips below the ground by its radius and leaves extra pixels under every foot: extend it and bisect it at z = 0.

### 5d. Turned parts

- For turned parts, `diag/protrusion.py` reads how far each radius stands proud of the face from the top view, and `diag/lathe_slope.py` reads the surface slope per radius from shading. Run `lathe_slope.py` on your own render too (`SELF=1`): steep walls and steps are invisible to it, so compare the two runs bin by bin rather than trusting absolute heights.

## 6. Photos and custom models (beyond the dataset)

The same loop works for a real photo once you have masks and a camera:
1. Ask for any known dimension and, if the back matters, a second photo.
2. Segment the object to a mask; estimate an orthographic-ish view if the photo is a
   straight-on product shot, otherwise estimate the camera from known sizes.
3. Build parametrically, render the silhouette from the matched camera, overlay it on
   the photo and tune named dimensions (fit_params works on any mask set).
4. Hidden sides default to symmetry; list every assumption. Never claim hidden geometry
   is accurate.
Environment renders and custom models (spec sections 9 and 10) reuse the parametric
style here; their scoring is visual, not geometric.

## 7. Batch practice on the dataset

```bash
export HF_TOKEN=...                       # never print or commit it
python skill/scripts/shard_manager.py inspect --shard 3dcodebench/factories_geo/samples-000.tar
python skill/scripts/shard_manager.py next --limit 200   # download, extract, seal samples
# work through: run_sample.py next / brief / attempt ... / reveal / fail
python skill/scripts/shard_manager.py finish --shard <shard>   # delete the shard when done
python skill/scripts/run_sample.py status                 # pass rate, failure rate, top tags
```

Held-out samples (10%, chosen by id hash) are for measuring only: never bank a lesson
from one. Commit only aggregate tables (`evals/scoreboard.csv`); shards, sample code,
renders and the manifest stay local (dataset licence CC BY-NC-SA 4.0, non-commercial).
