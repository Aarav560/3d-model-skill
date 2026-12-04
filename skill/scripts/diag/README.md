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
| `grid_profile.py` | `ID view ANGLE u\|v LO HI [--range=A,B] [code.py]` | wire positions along one axis of a rotated part frame, from the reference mask (and yours), with a comb fit of pitch and start |
| `wire_width.py` | `ID view [--band=U0,U1,V0,V1] [--max=4] [--cols] [code.py]` | wire radius from the mean width of short silhouette runs; with code.py, the factor to scale your radius by |
| `orient.py` | `ID` | frame centre, pixel size, dims and principal axes of the top mask |
| `depth_fingerprint.py` | `ID code.py "K=V,..." ...` | per candidate change, the fraction of each view's pixels whose depth would move past the scorer's tolerance; match it to your per-view depth errors |
| `protrusion.py` | `ID render_dir Cx Cy Ax Ay Ux Uy tmax` | how far a part stands proud of a face along the face, reference vs yours, from the top silhouette |
| `lathe_slope.py` | `ID render_dir view C A U rmax z_rim` | slope and integrated height of a turned surface (cone, dome, lid) per radius, inverted from reference shading |
