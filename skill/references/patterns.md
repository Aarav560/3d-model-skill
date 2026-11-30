# Patterns that measurably helped

These are general techniques, written in our own words from blind practice rounds. They hold
no dataset code, renders or per-sample answers (those stay local; dataset licence is
CC BY-NC-SA 4.0). Each rule says why it earned its place.

## Pixels and frames

- Pixel centre to world: `u = ((col + 0.5) - 128) * px`, `v = (128 - (row + 0.5)) * px`,
  about the brief's frame centre, with `px = view_width / 256`. Dropping the `0.5` puts every
  thin part half a pixel off, which on 1 to 3 px parts costs several points of IoU.
- View basis (all orthographic): `cam = (sin az cos el, -cos az cos el, sin el)`,
  `fwd = -cam`, `right = fwd x world_up`, `up = right x fwd`; for the top view use world_up
  = +Y. Views: front (0, 0), right (90, 0), top (0, 90), iso (45, 35.264).
- Take extremes from the brief's bbox, never from pixel runs: runs read about half a pixel
  narrow on each side. Pad radii so the outermost part touches the bbox exactly.
- After `obj.location/rotation/scale`, call `bpy.context.view_layer.update()` before reading
  `matrix_world` or bounds.

## Order of work

1. Count parts (legs, spokes, slats, treads, teeth) and the symmetry (2, 4 or n-fold) first.
2. Build every part with named constants. Check locally (`common.capture` + `mask_diff.py`)
   before spending a scored round; local checks are free, scored rounds are capped at 8.
3. Fit the silhouette (`fit_params.py`, or an analytic fit for thin parts, below).
4. Only when silhouettes are close to 1.0 and depth still fails: grid the hidden
   parameters against shading mismatch (`shade_grid.py`). Shading inside both silhouettes
   tracks depth error closely; it found hidden rails, groove profiles, inset backs and
   floor heights that no silhouette could.
5. Change one thing per scored round so the round tests it cleanly.

## Thin repeated parts (rods, spokes, rails, balusters, hooks)

- Parts 1 to 3 px wide decide the silhouette score. A per-part free fit plateaus; a single
  regular generator (count, start angle, pitch, radii, lean) fitted to all views together
  does far better, and the truth is usually the textbook pattern (for example, wheel lacing
  with alternating sides and a fixed lead angle).
- `rodraster.py` rasterises an N-gon rod exactly: a pixel is lit iff
  `|(p - a) . w| <= max_k(v_k . w)` and the projection lies within the rod, with
  `w = unit(d x fwd)`. It matched the Blender rig to within 0 to 2 px. Render the bulky
  parts once in Blender, add the thin parts analytically, then coordinate-search the total
  pixel XOR over all four views (steps x4, x2, x1, halve when stuck). Hundreds of
  evaluations a minute instead of one Blender render each.
- The cross-section must match Blender's tube orientation (e1 = d x t, t = z unless the rod
  is near vertical, then x; e2 = d x e1), or the 16-gon silhouette width drifts by a pixel.
- Use 32-gon rods when you want a silhouette half-width of r in every direction; match the
  reference's ring count when it is visibly coarse.
- Read rods off the reference by listing the columns each rod lights at a few heights; the
  rule "centre covered iff |centre - x| < r" then pins placement radius and rod radius.
- A straight rod projects straight in every view. If any copy of a repeated part shows a bend in
  any view, the part is curved: model it as a Bezier with a free end segment from the start
  instead of fitting a straight rod to 1 px residuals.
- Counts are integers: never let a coordinate search pick them (it drifts to "too few",
  because a wrong count costs more pixels than a missing one). Find one image row where only
  the repeated part (and its posts) is lit, rasterise candidate layouts in 1-D (a square of
  side s rotated by angle a projects to width s(|cos a| + |sin a|)) and enumerate count x
  margin x size x spacing rule ("i/(N+1) inside the span" against "i/(N-1) with end parts
  at the margin"). On a gazebo railing this cut one row from 816 to 3 px wrong and lifted all
  views from 0.95 to 0.98.
- Convert error pixels to the part's local frame (radius, axial, angle). Clusters there name
  the missing part (a hub barrel, a locknut, a collar) far faster than staring at the diff.

- Wire guards and cages (fans, birdcages) with wires under a pixel make raw mask XOR noise:
  a fit on it flipped a fan head's tilt and widened its blades. Fit the pose on a filled
  outline (close, then fill the outer contour) first, parametrise the head as one frame
  (yaw, tilt) so it can't flip, then count spokes in the face-on view. Expect such objects to
  miss the 0.98 bar and cap them at about four rounds.
- Hinges and knuckles on lamps and brackets are short cylinders along the hinge axis, not
  boxes; the face-on view shows a light end cap. Swapping boxes for cylinders gained 0.02.

## Lathed and round objects

- `lathe_profile.py` takes the outer profile straight from the front silhouette; it moved a
  glass from 0.78 to 0.94 combined in one round.
- Count facets on the top-view outline before choosing segment counts. A coarse torus minor
  section can need an elliptical profile to match all views at once.
- Hollow vessels: floor height is invisible. Prior: floor thickness = wall thickness; for
  stemmed glasses start the inner floor about 10% of the height above the bowl bottom.
  Iso shading-band heights (band px * px / cos 35) give the hidden inner profile.
- Flat-shaded (faceted) lathes show each profile vertex as a horizontal shade step in the
  side views. Scan the axis column with a 1-grey-level threshold, keep heights that repeat in
  3 to 4 nearby columns, and use exactly those as vertex heights (radius from the silhouette
  there). A dense silhouette-sampled profile matches the masks but fails depth agreement.
- A yawed lathe part: rotate the top mask into the local frame and bin by axial position;
  per-bin extents and gaps give rim thickness and groove shape.

- A teapot-like object is often several lathes (body, lid, knob) with different segment
  counts, the lid sitting inside the body rim. Split the profile where the shade bands show
  a change in facet count; the top silhouette only tells you the outermost part's count.
- Curved tubes (spouts, handles, hooks): fit a cubic Bezier centreline (4 control points)
  with a radius per control point from the side view. A quadratic or polyline centreline
  leaves a few-px error along the length that fails depth even when IoU is 0.98.
- Tapered towers and posts: regress each silhouette edge against height over many rows
  (a least-squares line gives sub-pixel slope). Top-view depth on a sloped wall is
  error-in-radius / slope, so a 0.2 px radius error can fail the top view.

## Boxes, panels and furniture

- Depth fails while the silhouette matches means a part ends at a different depth along
  that view's axis: an inset back board, a recessed drawer front, a kick plate, a panel
  hidden in three views. Bracket it with views that see it at different tolerances.
- Drawer fronts usually sit in recesses with small reveal gaps; thin dark lines on a flat
  face are reveals, and they count for depth.
- Rounded corners shrink bbox extents; solve widths from a minimum-area rectangle of the
  top mask. Bevel width in Blender is about 0.9 x the visible corner chord.
- Solving a yawed box's a and b from front and right widths amplifies a 1 px error several
  times in a - b; cross-check with top-view corners.
- Roof or slab slopes: read pitch from the 1 px per row silhouette slope.
- A square-section helper built for vertical legs gives a zero-height sheet when reused for
  a horizontal rail. Toggle each member on and off once and confirm the side-view mask
  changes; if it doesn't, the member is degenerate or hidden.
- Thin sheets that stand nearly vertical (sails, fins, louvres) are a top-view depth trap:
  depth changes by 1/tan(tilt) per unit of sideways error. Fit their plane offset and tilt
  from the views that see them face-on before spending a round.

- Side frames of benches and chairs are often one flat profile polygon extruded across
  (legs, rail web and bent back post as one plate). Trace it from the side view; legs taper,
  and the back leg usually bends at seat height into a steeper post. Per-leg edge
  regression (left and right edge, ref against attempt) finds lean, width and bend.
- Slats on a leaning post can be vertical boards; the side view shows their corners sticking
  out of the post line as a staircase. Making them vertical lifted a bench from 0.938 to 0.957.
- When silhouettes pass but depth sits around 0.975 on furniture, look at small parts and
  cross-sections: round (not square) arm tubes, thin mounting plates under the seat,
  bevel segment count (3 is a good default).
- Windmill or rotor sails: a board offset to one side of the spar, crossbars sticking out
  past both edges, and a small twist per sail. Caps on towers are lathes with a steep
  shoulder, often stretched along the rotor axis.

## Booleans and modifiers

- Parent boolean cutters to the object they cut, or they stay unrotated. Hide or delete
  them after applying.
- Blender's 6-vertex cylinder puts flats at a fixed orientation; rotate the mesh 30 degrees
  and apply to put corners where the reference has them. Cone radius1 is at local -z.
- A helper that builds a box or cylinder from (y0, y1) must use min/max: a negative depth
  silently draws nothing.

## Stopping and honesty

- A pass is the only thing called accurate. Report the worst view's numbers, not the best.
- vol_iou is not in the bar, but report it when a hidden cavity is guessed.

## From blind set 2 (30 new objects, scored the same way)

- **Snap, then re-score.** Fitted values that sit within a few tenths of a millimetre of a
  round number (5 mm sizes, whole degrees, 0.5 mm radii) are usually the truth. Snapping cut
  XOR by a fifth to a tenth on three objects and turned two stalled 0.976 rounds into passes.
  Snap one group at a time and keep a snap only if XOR and shading both hold.
- **Silhouette and shading pulling apart means the structure is wrong, not the numbers.**
  When the outline wants one value and the shaded top view wants another (a chamfer against
  a flat face, a smaller radius against a larger one, a longer handle against a shorter
  one), stop fitting. It was a small step ring on a flat pan, a lip on a bowl rim, and a
  handle that ends at the head face rather than running into it. Add the part, then fit.
- **Crop the junctions.** A nearest-neighbour upscaled crop of reference and attempt side by
  side at a part junction shows end conditions (where a handle stops, whether a collar
  exists) that the silhouette hides. Cheaper than another fit.
- **Segment counts can differ per part.** One object had 48-, 32- and 24-segment lathes.
  When one view's depth sits just under the bar, sweep each lathe's count on its own.
- **Evenly spaced radial bars have a mirror ambiguity.** With N bars at 360/N degrees, a
  start angle of a and -a give the same front and right silhouettes. Only the top and iso
  views tell them apart; check both before fitting anything else.
- **Shading cannot see an offset along the view axis.** A cone raised off a face and the same
  cone recessed into it have identical slopes, so identical shading. Decide which from the
  silhouette of the views that see the face edge-on (a bump outside the face outline means
  it stands proud). A lower shading score can come with lower depth agreement here; do not
  spend a scored round on shading alone when parts sit on a face.
- **Grids of strings or wires: decouple the grid origin from the frame.** Fitting a frame's
  centre also moved the strings tied to it; give the grid its own origin and pitch, read
  both from histogram peaks of the mask in the part frame (`diag/string_grid.py`).
- **Chains: model pitch and phase explicitly.** Links spaced to fill a span exactly drift
  in phase; place links at a fixed pitch from the top with a phase offset and a parity bit
  for which orientation comes first, and fit those.
- **Thin-wire objects: expect 0.95 to 0.98 at 512 px, not a pass.** Birdcage, racket and swing
  set went from 0.72-0.90 to 0.95-0.98 after the 512 px rescoring, by fixing structure first
  (a misread part), then the measured wire radius (`diag/wire_width.py` over straight wires
  only), then positions. A wire mesh at 1 px per wire (shopping cart) stays near 0.4: one pixel
  either side is a coin toss. Plan the bulky parts to near 1.0 and log the fail honestly.
- **A racket's open throat is a teardrop, not a circle.** The hole points at the head. The
  generator drew it as two curved (Bezier) arms from the shaft out to the head plus a curved
  bridge; a circle of radius R plus two tangents to a tip at distance D is a close stand-in
  (racket 0.943 -> 0.974). A circular loop plus a straight bridge leaves a solid wedge in the hole.
- **Tripods and mounts: clamps, hinges, dovetails.** Red blobs at the same fraction along each
  leg are leg-lock clamps (telescope: r 22 mm, 40 mm long at 0.6 of the leg, found exactly).
  A tube on a mount sits on a long flat dovetail bar with ring feet; spreaders run from the
  centre column to the legs below the tray. Look for these before fitting ring positions.
- **Parts built from prisms keep their kind at the ends.** An octagonal grip ended in a flat
  octagonal butt cylinder, not a rounded cap. Try the flat prism end first.
- **Match faceting, not smoothness.** Dome arcs drawn as 10 straight segments scored better than
  24; generated wire objects are often polylines. Try the coarser version before assuming smooth.
- **A ring of evenly spread extra or missing dots round a round part's top-view outline is a
  half-pixel radius error** (about 1% top IoU). Fix it before shading fits.

## From the real dataset (harness-v1, shard 000)

- **Hull first.** Round 1 = the visual hull of the four silhouettes. It passed every box-like object
  outright (3 of 3: tank, door, fridge) and ranks the rest by how much depth is missing.
- **Zero-thickness sheets are common.** A label sleeve around a bottle, a book cover bent round a
  hollow spine and a bed skirt were all single sheets. Signs: one view is wider than another view can
  explain (the sleeve is invisible edge-on), or a depth-edge line sits between a rail and a flat face
  set back behind it. Model the sheet as a sheet, not as a solid filling the gap.
- **Pixel-row profiles terrace.** A lathe built from one radius per silhouette row matches the masks
  but fails top-view depth; fit a local quadratic per segment (split at real steps) before scoring.
- **Unseen floors: use the prior exactly.** In open vessels the inner floor sat at the bottom plus one
  wall thickness (cup reveal within 1 mm; bowl passed with it). Any extra offset fails top depth.
- **Parts thinner than a pixel row lying flat** (foot discs, mats) vanish edge-on in front and right but
  show in iso; size them by iso XOR (coffee table feet).
- **All four views perfect but F-score low** means surfaces no view sees (a hollow underside on a
  ceiling fixture). Nothing to measure; use the category prior and say so.
- **Views perfect, F-score low, chamfer high: an open underside.** A pot lid passed (F 0.62 -> 1.0) once
  built as an open lathe surface with a thin solidify; ceiling fixtures and cabinets showed the same sign.
- **A closed loop of darkened lines inside a flat face is a recess or a step** of at least 2% of the
  diagonal (the rig's edge threshold). Shading of the recess floor is identical to the face, so only those
  lines show it: measure the loop, then fit the depth on iso. Missing one cost a microwave 7.5% front depth.
- **Duplicates exist in the shards** (identical masks under two factory names). Once one is revealed, the
  other must be skipped, not attempted.
- **Vessels: wall = |bbox_min.z| when the bottom sits just below zero** (the shell was grown outward from a
  profile with its floor at z = 0). Plate, plant pot and bowl passed first time with it; pans need a thinner
  wall (3.5 mm). Handles: body on its own axis, rim cut below the handle, handle = hull outside the rim radius.
- **Plinths sit ~2 cm behind the face between the side panels** (two cabinets); too shallow for an edge line.
- **Unseen boards: assume ~2 cm, not the thinnest value**; a 1.4 cm miss on a back panel failed a whole view.
- **Objects thinner than the pixel pitch edge-on** (rugs, flat stars) have empty front/right masks; extrude the
  top view over the bbox height (both passed).
