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
