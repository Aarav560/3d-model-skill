# Diagnostic helpers

Small command-line tools used between scored rounds. None of them read ground truth: they
compare your program's render with the reference images in `runs/ID/ref/` only.
All take `SKILL3D_HOME` from the environment.

| script | usage | what it prints or writes |
| --- | --- | --- |
| `shade_score.py` | `ID code.py "" "K=V,..." ...` | one line per variant ("" is the file as written): per-view shading mismatch (sh) and silhouette XOR pixels (x), with optional constant overrides |
| `xor_map.py` | `ID code.py view` | `/tmp/xor.png` at 3x: grey both, red missing in yours, blue extra in yours |
| `shade_map.py` | `ID code.py view [K=V,...]` | shading error per 16x16 block, `/tmp/shmap.png` signed residual |
| `render_views.py` | `ID code.py "K=V,..." outdir/` | your shaded `view_*.png`, for side-by-side crops against the reference |
| `row_scan.py` | `ID view z0 z1` | reference mask runs per row, in world coordinates |
| `local_profile.py` | `ID top AZ [step]` | extents across a yawed part's axis, per axial bin (top view only) |
| `string_grid.py` | `ID AZ TC IA IB` | histogram peaks of a string or wire grid inside an ellipse, in the part frame |
| `orient.py` | `ID` | frame centre, pixel size, dims and principal axes of the top mask |
