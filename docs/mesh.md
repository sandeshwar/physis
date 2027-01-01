# Meshes: types, import, quality, repair, SDF meshing, refinement, cut cells, remeshing, Delaunay generation (2D/3D), prism boundary layers and STEP planar meshing

The `physis-mesh` crate is the shared mesh vocabulary for Physis: plain
node/element index buffers, quality diagnostics, a small repair pass,
file readers for OBJ/STL/Gmsh (2.2 and 4.1 ASCII)/STEP (points plus a
brep-entity walker), signed-distance-field (SDF) constructive geometry
with marching-tetrahedra surface extraction, uniform
tetrahedral/hexahedral refinement with before/after reports, cut-cell
volume fractions on structured grids, and Rivara longest-edge adaptive
remeshing of tetrahedral meshes, and 2D Delaunay triangulation by Bowyer-Watson.
It is dependency-free (standard library only) and works on in-memory
text or bytes; callers own reading files from disk. The decision record
is [ADR 0016](adr/0016-mesh-materials-crates.md).

This page documents what the crate does and, just as importantly, what
it does not do. Unsupported inputs are rejected explicitly (see
[Errors](#errors-mesherror-and-sdferror)); nothing is silently
approximated into a different format.

## Geometry types

A point is `Point = [f64; 3]`, written `[x, y, z]`. A mesh is a node
buffer plus an element buffer of node indices:

| Type | Elements | Meaning |
| --- | --- | --- |
| `TetMesh` | `[usize; 4]` per tetrahedron | Volumetric tetrahedral mesh |
| `TriMesh` | `[usize; 3]` per triangle | Triangular surface mesh |
| `HexMesh` | `[usize; 8]` per hexahedron | Volumetric hexahedral mesh; corners 0-3 around the bottom face, 4-7 in the same order on the top face (4+k above k) |

Signed volumes use the right-hand rule: swapping two vertices negates
the sign, so a positively oriented tetrahedron has positive volume.
`tet_volume(a, b, c, d)` is `dot(b - a, cross(c - a, d - a)) / 6`.
Tests pin the right tetrahedron `(0,0,0), (1,0,0), (0,1,0), (0,0,1)` at
volume `1/6` (to `< 1e-12`) and the regular unit tetrahedron at
`1 / (6 * sqrt(2))`.

`TriMesh::signed_volume()` sums `dot(a, cross(b, c)) / 6` over triangles
(divergence theorem); it is meaningful only for a closed, consistently
oriented surface, and is positive when triangles are oriented with
outward normals. Elements referring to missing nodes are skipped by the
volume sums, so call `validate()` first on untrusted input — it rejects
an empty node or element buffer (`EmptyMesh`) and any out-of-range
index (`IndexOutOfBounds`). `bounding_box()` returns the axis-aligned
box of the nodes, or `None` for an empty buffer.

## Import formats and their honest limits

| Format | Reader | Result | Limits |
| --- | --- | --- | --- |
| Wavefront OBJ | `io::read_obj` | `TriMesh` (surface) | `v` vertices and `f` faces only; face tokens may be plain or slash forms (`v`, `v/vt`, `v/vt/vn`, `v//vn`) and only the vertex part is used; polygons are fan-triangulated; indices are 1-based with negative relative indices understood; every other line (comments, `vt`, `vn`, groups, materials) is ignored. Extra vertex components (e.g. a homogeneous `w`) are ignored. |
| STL | `io::read_stl` | `TriMesh` (surface) | ASCII and binary forms are auto-detected (binary: 80-byte header, little-endian `u32` triangle count at offset 80, 50 bytes per triangle; a size-matching binary file wins even if the header starts with `solid`). Vertices are welded by exact coordinate bits in both forms, so shared corners become shared nodes. Surface only — no volume is inferred. |
| Gmsh 2.2 and 4.1 ASCII | `io::read_gmsh`, `io::read_gmsh41`, routed by `io::read_gmsh_any` | `TetMesh` (volume) | **Type-4 tetrahedra only.** 2.2 keeps type-4 elements and ignores type 15 (point); the 4.1 reader takes the entity-blocked Nodes/Elements sections, ASCII only (file type 0) — binary 4.1 (file type 1) is `UnsupportedFormat`. Any other version, a missing `$MeshFormat` section, or any non-4/15 element type is `UnsupportedFormat`. Arbitrary node ids are remapped to 0-based positions in listed order and every element reference is validated. |
| STEP (ISO 10303-21 text) | `io::read_step_points` (all points); `io::read_step_brep_points` (brep walker) | `Vec<Point>`; `StepBrepPoints` | **Point collection only, not a STEP geometry kernel.** `read_step_points` reads every `CARTESIAN_POINT` in space in file order (points of one or two coordinates lie in the parameters of a curve or surface and are left out). `read_step_brep_points` walks MANIFOLD_SOLID_BREP entities and collects the `CARTESIAN_POINT`s reachable from them, listing entity types outside its known walker set. Neither evaluates surfaces, curves, placements or units; planar-face meshing of `PLANE` `ADVANCED_FACE` entities is a separate library API (`read_step_brep_mesh*`, below), while curved faces/holes are skipped-and-counted. A file with no `CARTESIAN_POINT` at all is `UnsupportedFormat` with a message stating that full STEP brep evaluation is unsupported. |

Crucially, OBJ and STL readers produce *surfaces*. Turning a surface
into a volume mesh (closing it, tetrahedralising its interior) is not
something these readers do; see [solid](solid.md) for the separate
`physis solid` path, which has its own loaders and does not use this
crate (see [Relationship to `physis solid`](#relationship-to-physis-solid)).

## Quality metrics

### Tetrahedra — `quality::tet_quality`

Returns a `TetQualityReport` per `TetMesh`:

- `elements` — tetrahedra examined;
- `min_volume` / `max_volume` / `total_volume` — smallest, largest and
  summed signed volumes (negative counts as inverted);
- `degenerate` — tetrahedra with `|volume| < 1e-12 * max_edge^3` (a zero
  longest edge is also degenerate), the same rule `repair` uses;
- `inverted` — tetrahedra with negative signed volume;
- `min_edge_ratio` and `worst_element` — the smallest per-tetrahedron
  `min_edge / max_edge` over its six edges (1.0 would be perfectly
  edge-balanced; 0.0 when all four nodes coincide) and the index of the
  first tetrahedron attaining it.

For the unit right tetrahedron the report is one element, volumes
`1/6` to `< 1e-12`, no degenerate or inverted elements; a flat
(coplanar) tetrahedron is counted degenerate and an inverted one
counted inverted at volume `-1/6`.

### Surfaces — `quality::surface_quality`

Returns a `SurfaceQualityReport` per `TriMesh`: `triangles` examined,
`boundary_edges` (undirected edges in exactly one triangle),
`nonmanifold_faces` (undirected edges in more than two triangles,
counted once per such edge) and `degenerate_tris` (triangles with
`area < 1e-14 * max_edge^2`, zero longest edge included). A closed
four-triangle tetrahedron surface reports 0 boundary, 0 non-manifold
and 0 degenerate; a single open triangle reports 3 boundary edges;
three triangles sharing one edge report 1 non-manifold face.

Both functions validate first: an empty mesh is `EmptyMesh` and an
out-of-range element index is `IndexOutOfBounds`.

## Repair — `repair::repair_tets`

`repair_tets(&mut mesh, weld_tol)` repairs a `TetMesh` in place and
returns a `RepairReport` (`welded_nodes`, `flipped_tets`,
`removed_degenerate`, `dropped_orphans`). The steps run in this order:

1. **Weld** duplicate nodes within `weld_tol` (skipped when
   `weld_tol <= 0`). Nodes merge into the first earlier representative
   within tolerance, found through a spatial-hash grid (cell size
   `weld_tol`, 27 neighbouring cells searched). Tetrahedra are remapped
   onto representatives; any tetrahedron left with a repeated node
   index is dropped (counted in `removed_degenerate`).
2. **Flip** every tetrahedron with negative signed volume by swapping
   indices 1 and 2.
3. **Remove** degenerate tetrahedra under the shared rule
   `|volume| < 1e-12 * max_edge^3`. Tetrahedra referring to missing
   nodes cannot be evaluated and are dropped here, also counted in
   `removed_degenerate`.
4. **Drop orphan nodes** no remaining tetrahedron references and
   compact the node buffer, remapping element indices. Nodes merged
   away by welding are counted in `welded_nodes`, not `dropped_orphans`.

Repair is deliberately limited: it welds, flips, removes and compacts.
It does not smooth nodes, flip edges, insert points, close surfaces or
fix self-intersections — those remain the mesher's responsibility (see
below). A test fixture with duplicated, inverted and degenerate
tetrahedra repairs to the correct positively oriented volume
(`1/6`, and `1/3` for the two-tet fixture) within `1e-12`.

## SDF constructive geometry and marching tetrahedra

An `Sdf` is negative inside the solid, zero on the surface and positive
outside. That sign convention is load-bearing: extracted triangles are
oriented so their geometric normal agrees with the SDF gradient, which
points outward.

Primitives use exact Euclidean distance formulas:

- **Sphere** — distance to centre minus radius.
- **Box** — the standard axis-aligned box formula: length of the
  positive part of `|p - centre| - half_extents` outside, plus the
  dominant (largest, hence closest to zero) component clamped above by
  zero inside.
- **Finite cylinder** — `Sdf::cylinder(base, axis, height, radius)`
  (normalising the axis; evaluation also normalises defensively). The
  two-dimensional (radial, axial) formula is exact because the closest
  point shares the query point's radial direction, off-axis.

Exact-value tests pin these to `1e-12`, e.g. a sphere of radius 2 at
`(1,2,3)`: centre `-2`, surface point `0`, point `(1,2,-1)` at `+2`.

Combinations follow the usual field rules — union `min(a, b)`,
intersection `max(a, b)`, subtraction `a - b` as `max(a, -b)`. These are
exact for the sign and give lower bounds on the true distance of the
combined solid (they can underestimate distance near union seams, as is
standard for CSG fields). `SmoothUnion(a, b, k)` uses the polynomial
smooth minimum with `h = clamp(0.5 + 0.5 * (b - a) / k, 0, 1)`, result
`mix(b, a, h) - k * h * (1 - h)`. That is an approximation, not an exact
distance: the value lies between `min(a, b) - k/4` and `min(a, b)`, so
the zero level set bulges outward near the junction by up to `k/4` in
field value (tests assert both bounds).

`mesh_sdf(sdf, min, max, resolution)` extracts the zero level set:

- the field is sampled on a structured grid over the domain box;
  `resolution` is the number of cells along the longest axis (other axes
  proportionally many, minimum one), so cells stay roughly cubic;
- every cube is split into six tetrahedra by the Kuhn (Freudenthal)
  decomposition around the body diagonal — translation invariant, so a
  shared cube face gets the same diagonal from both neighbours and the
  tet mesh is conforming;
- marching tetrahedra emits triangles with vertices placed on edges by
  linear interpolation of the field, welded into single mesh vertices
  keyed by the sorted pair of global grid-node indices, and oriented
  outward (face normal aligned with the gradient at the centroid).

Callers must choose a domain that strictly contains the solid for a
closed surface and a meaningful signed volume; a surface cutting the
domain boundary is truncated there. If the field has no sign change
inside the domain, the result is an empty `TriMesh` returned as `Ok` —
an empty surface is a legitimate outcome of sampling a distant solid.
Enclosed volume comes from `TriMesh::signed_volume()`; this module
deliberately defines no duplicate volume function.

### Measured sphere-volume convergence

Sphere of radius 0.5 at the origin, domain `[-0.75, 0.75]^3`. Analytic
volume `4/3 * pi * 0.5^3 = 0.5235987756`. Measured extracted volumes
(printed by `sdf::tests::marching_sphere_volume_converges_and_is_positive`):

| Resolution (cells on longest axis) | Signed volume | Absolute error | Relative error |
| --- | --- | --- | --- |
| 12 | 0.5071924682 | 0.0164063074 | 3.13% (test asserts `<= 8%`) |
| 24 | 0.5194762165 | 0.0041225591 | 0.79% (test asserts `<= 4%`) |

Doubling resolution more than quarters the relative error (3.13% ->
0.79%), and the fine error is asserted smaller than the coarse — the
expected behaviour of linear-interpolation surface extraction, whose
error is resolution error, not exact geometry. A hollow subtraction
(radius-0.6 sphere minus a radius-0.3 sphere offset by 0.2,
resolution 20) measures volume 0.7875451480 against the analytic
difference 0.7916813487 — 0.52% relative error (test asserts `<= 10%`).
Those asserted bounds are deliberately looser than the measured values;
quote the measured values, not the bounds, and expect error to grow
for features near the grid scale.

## Refinement

Uniform refinement with `RefinementReport` summaries
(`elements_before/after`, `volume_before/after`, `max_edge_before/after`).
Volumes in reports are sums of absolute element volumes; invalid
elements are ignored by the measures. Elements with out-of-bounds or
repeated node indices are skipped, as are degenerate subtets; an empty
mesh refines to an empty mesh.

- **Tetrahedra (red refinement):** every edge is split at its midpoint
  and each parent becomes four corner tets plus four tets filling the
  central octahedron, split around the fixed diagonal between the
  midpoints of opposite parent edges `ab` and `cd`. Shared faces
  subdivide identically from both sides, so the result stays
  conforming; the internal diagonal choice affects only the interior.
  Every subtet is orientation-checked: a negative signed volume swaps
  two indices, and a subtet at or below `1e-15 * max_edge^3` relative
  volume is dropped.
- **Hexahedra (trilinear subdivision):** each hex gains twelve edge
  midpoints, six face centres and one body centre (corner averages),
  shared through maps keyed by sorted node ids so neighbours stay
  conforming; eight sub-hexes in the same corner convention fill the
  parent. `hex_volume` decomposes a hex into six tets about an internal
  point.

Measured behaviour (tests in `refine.rs`): a single unit right
tetrahedron (volume `1/6`) refines 1 -> 8 tets (10 nodes), volume
preserved to relative error `< 1e-12`, and maximum edge shrinks
`1.4142135624 -> 0.8660254038` (asserted `<= 0.8 *` before; note the
central octahedron diagonal is `sqrt(3)/2 ~ 0.866` for this tet, not a
halved edge). Refining twice gives 64 tets at the same volume. A single
unit-cube hex (volume 1) refines to 8 hexes (27 nodes) at volume 1 to
`< 1e-12` relative; two face-sharing hexes (volume 2) stay conforming
with shared midpoints/face centre deduplicated (45 nodes, volume
2 preserved). In short: refinement preserves volume to machine
precision on these fixtures and shrinks the longest edge by about
40% per level on the single tet — it does not improve element *shape*
beyond that, and repeated refinement of a poor tet keeps poor angles.

## Cut-cell volume fractions

`cutcell::cell_volume_fractions(sdf, min, cell_size, nx, ny, nz, subdiv)`
estimates, for every cell of a regular axis-aligned grid, the fraction
of the cell volume inside an SDF solid (negative field = inside). The
estimate is midpoint quadrature: each cell is divided into
`subdiv^3` equal subcells, the field is sampled once at every subcell
centre, and the fraction is the share of centres inside. Subcells cut
by the surface are misclassified by at most one subcell volume, so with
the grid held fixed the absolute volume error decays as
`O(area * cell_size / subdiv)` — `O(1 / subdiv)` — and a cell whose
subcell centres all lie strictly on one side has an exact fraction of
0 or 1. Measured check (test `sphere_volume_converges_with_subdiv`):
a radius-0.5 sphere on a 6x6x6 grid of cell size 0.25 has total inside
volume converging as `subdiv` goes 4 -> 8, with subdiv 8 within 0.6%
of the analytic volume (test asserts `<= 3%` and strict improvement).
Fractions are estimates for the structured grid they were sampled on;
they are not a general immersed-boundary solver feature (boundary
conditions, flux treatment and time integration on cut cells remain
solver work).

## Adaptive remeshing: Rivara longest-edge bisection

`remesh::adapt_tets` adaptively refines a `TetMesh` by longest-edge
bisection: each marked tetrahedron is bisected by its longest edge,
the midpoint connected to the two opposite vertices. A midpoint on a
shared edge would leave a hanging node in neighbours that keep the
unsplit edge, so bisection propagates Rivara-style — every tetrahedron
incident to the chosen edge is bisected by that same edge through a
shared edge-keyed midpoint map, restoring conformity in one
propagation step. Each step clears the pending flag of its target and
of every tet it forces, so the loop terminates within `marked.len()`
steps; a hard cap (`MAX_BISECTIONS`) guards pathological inputs and
yields `RemeshError::NonConvergence`. Subtets are re-oriented to
positive signed volume and degenerate subtets dropped. Scope: static
adaptation of an existing tet mesh by marking — no error estimator, no
coarsening, no moving-boundary remesh, and no smoothing; `repair`
still handles weld/flip/remove (above).

## Delaunay mesh generation (2D Bowyer-Watson; depth round 3)

Module: [`delaunay.rs`](../crates/physis-mesh/src/delaunay.rs)  
API: `delaunay_2d(points) -> Result<TriMesh, DelaunayError>`, `delaunay_2d_with_boundary(points, boundary)`, helpers `circumcircle_contains`, `circumradius`, `convex_hull_area`; errors `DelaunayError::{InvalidInput, DegenerateInput}`.

Formulation: planar Delaunay triangulation by **Bowyer-Watson** — a supertriangle (20x bbox margin) is inserted first, each input point in turn replaces every triangle whose circumcircle contains it (the cavity, plain O(n^2) scan) by triangles joining the point to the cavity boundary edges, and supertriangle-touching triangles are discarded, leaving a triangulation of the **convex hull** of the input points. Output nodes are the input points at `z=0` in input order, every triangle counter-clockwise. The incircle test is the 3x3 determinant in `f64` (query translated to origin) with relative tolerance `1e-12` (nearly cocircular points count as *on* the circle; either diagonal is valid Delaunay, chosen deterministically); triangles at most `1e-12` relative area are never emitted. Validation rejects fewer than three points, non-finite coordinates, duplicates (`<= 1e-14` relative to bbox diagonal) and collinear sets.

Evidence: **empty-circle property verified on 200 random points** (exhaustive check asserted); **hull area exact**; **jittered-grid minimum interior angle 35.7 degrees** — documented as an *interior-jittered* bound for the tested jitter regime, not a general angle guarantee (near-degenerate inputs can still give small hull angles).

Honest limits: **unconstrained boundary** — `delaunay_2d` triangulates the convex hull; no prescribed-boundary recovery/Steiner insertion/sizing/quality optimisation (the `with_boundary` variant takes an explicit loop only). 2D only, O(n^2) scan. Bounded E2 (PM-27).

## Delaunay tetrahedralization (3D Bowyer-Watson)

Module: [`delaunay3d.rs`](../crates/physis-mesh/src/delaunay3d.rs)  
API: `delaunay_3d(points) -> Result<TetMesh, Delaunay3dError>`; nodes   
are exactly the input points in input order, every tetrahedron is       
oriented to positive signed volume, and the tetrahedra tile the         
convex hull of the input points.

Formulation: **Bowyer-Watson** with a regular supertetrahedron           
(circumradius 20x the bounding-box diagonal, centred on the bounding     
box) inserted first. Each point replaces every tetrahedron whose         
circumsphere strictly contains it (plain O(n^2) cavity scan) by joining  
the point to each cavity boundary face; supertetrahedron-touching        
tetrahedra are discarded at the end. Circumcentres come from the 3x3     
linear system equating squared distances to the four vertices; points   
within a relative `1e-12` of the squared radius count as *on* the        
sphere (either triangulation of a cospherical set is valid Delaunay; the 
convention only fixes a deterministic choice). Tetrahedra at most         
`1e-12` relative volume (shared crate rule) are never emitted — this      
matters for points exactly on an edge or face. Validation rejects fewer  
than four points, non-finite coordinates, duplicates (distance           
`<= 1e-14` relative to the bbox diagonal), collinear sets and coplanar   
sets (relative `1e-12` thresholds).

Evidence: single-tet volume exact; cube corners fill the unit-cube       
volume; cube corners plus face/body centres fill it likewise; random     
point sets use every input point and satisfy the empty-sphere property   
(asserted); circumcentre of a right tet matches the known value;         
coplanar/collinear/duplicate/non-finite rejections asserted. Bounded E2   
(PM-29, shared with prism layers below). Limits: unconstrained convex-    
hull tetrahedralization only — no boundary recovery, Steiner insertion,  
sizing fields or quality optimisation; O(n^2) scan targets modest point  
sets, not very large inputs.

## Boundary-layer prism extrusion

Module: [`prism.rs`](../crates/physis-mesh/src/prism.rs)  
API: `extrude_prism_layers(mesh, layers, first_height, growth) ->        
Result<PrismMesh, PrismError>` returning nodes plus one sextuple per      
prism (bottom triangle offsets 0,1,2 then matching top triangle          
3,4,5). Every surface vertex is offset along its **area-weighted vertex  
normal** once per level (the output holds one copy of every surface node 
per level, `layers + 1` copies); layer thicknesses grow geometrically     
(`first_height * growth^(i-1)`; level `k` sits at cumulative offset      
`first_height * (growth^k - 1) / (growth - 1)`, or `k * first_height`     
for growth 1). Extrusion follows the winding direction: the intended     
input is a closed, consistently outward-oriented surface; an inward-     
oriented surface extrudes inward (orientation is the caller's            
responsibility).

**Vertex-normal volume deviation (documented).** Because normals are     
averaged at each vertex, the prisms do not reproduce `surface area x     
thickness` exactly on strongly faceted surfaces. Measured on the test    
cube surface: layer volume **0.190144** vs the naive ideal               
`area * thickness = 0.300` (relative deviation 0.366) and vs the          
**corrected ideal 0.173205** (relative deviation 0.098) — the test        
asserts closeness to the corrected value, and the deviation is the       
documented consequence of vertex-normal averaging at corners, not a     
meshing error to hide. A single triangle extrudes to its exact prism      
volume; uniform growth gives equal layer thicknesses; reversed winding   
reverses the extrusion (measured volume 0.15 on the fixture). Bounded    
E2 (PM-29). Limits: triangular surface input only; no target-surface     
projection, smoothing or quality optimisation; nodes in no triangle      
have zero normals and coincide at every level.

## Adaptive loop: Rivara marking rounds with a manufactured FEM solve

Test: [`fem_adaptation.rs`](../crates/physis-equations/tests/fem_adaptation.rs)  
composes the crate's `remesh::adapt_tets` / `edge_length_error_indicator` 
primitives into a marking loop: 7 rounds of marking the top quartile of   
tetrahedra by edge-length indicator and bisecting by Rivara longest-edge 
(conforming propagation inside `adapt_tets`), with a manufactured-       
solution P1 Poisson solve on the adapted mesh after the rounds.           
Measured: coarse mesh 162 elements with L2 error `3.416e-2`; adapted      
mesh **912 elements with L2 `2.844e-2`** — strictly below the coarse      
error while using fewer elements than the uniform refinement (**1296**   
elements). The loop is a test-level composition over the library         
primitives (plus `adapt_by_indicator` threshold marking in `remesh`);    
it is not a general error-estimator-driven adaptivity package — there is  
no coarsening, moving-boundary remesh or grading — and it carries no     
separate registry level beyond the remeshing evidence in PM-13.

## STEP planar-face meshing (honest subset, no CAD kernel)

Module: [`io.rs`](../crates/physis-mesh/src/io.rs)  
API: `read_step_brep_mesh_detailed(text) -> Result<StepMeshResult,        
MeshError>` with `StepMeshResult { mesh, skipped_faces,                  
unsupported_surfaces }`, and `read_step_brep_mesh` returning the          
`TriMesh` (erroring `EmptyMesh` when every face was skipped).

Scope: only `ADVANCED_FACE` entities on `PLANE` surfaces with a single    
usable outer bound are triangulated (ear-clipping handles concave planar  
loops; shared `CARTESIAN_POINT` coordinates deduplicate to one node;      
face sense flips normals as recorded). **Skip accounting:** every other    
face is skipped and counted in `skipped_faces` — faces with holes         
(more than one bound) or with an edge that is not a `LINE` are skipped,
never meshed wrong; curved and other
non-planar surface faces are skipped and their surface entity type names  
are recorded sorted-unique in `unsupported_surfaces` (hole/edge/misalignment/
resolution skips are counted in `skipped_faces` only). This is brep      
**subset** meshing over the existing entity walker, not STEP geometry      
evaluation: no trimming curves, holes, curved-surface triangulation or    
units beyond the planar subset, and no CAD kernel is implied. The        
`physis mesh` CLI still reports STEP point sets (points + bounding box);  
planar meshing is a library API.

Evidence: a cube built from six planar `ADVANCED_FACE`/`PLANE` faces      
meshes to 8 nodes / 12 triangles with **signed volume 1.0 to `< 1e-9`**    
and zero skipped faces; single planar square, concave ear-clipped face,   
flipped-sense normals, hole-face skip (counted, empty mesh) and          
circle-surface skip (counted and named) are asserted. Bounded E2         
(PM-30).

## CLI: `physis mesh <file>`

The CLI dispatches on the file extension (`.obj`, `.stl`, `.msh`,
`.step`/`.stp`, case-insensitive) and prints `key: value` diagnostics;
exit status is 2 on any parse or quality failure, with the error on
stderr. Unknown or missing extensions are rejected with the list of
expected extensions.

```sh
cargo run --locked -p physis-cli -- mesh examples/simulation/bar.obj
cargo run --locked -p physis-cli -- mesh path/to/volume.msh
cargo run --locked -p physis-cli -- mesh path/to/model.step
```

Output keys by kind:

- **Surface (OBJ/STL):** `nodes`, `triangles`, `degenerate_tris`,
  `boundary_edges`, `nonmanifold_faces`, `signed_volume`.
- **Volume (Gmsh):** `nodes`, `tets`, `total_volume`, `min_volume`,
  `max_volume`, `degenerate`, `inverted`.
- **STEP points:** `points`, `bbox_min`, `bbox_max` — a point count and
  bounding box only, because that is all the extractor recovers.

End-to-end coverage is in `crates/physis-cli/tests/mesh_materials_cli.rs`
(OBJ reporting, garbage-OBJ rejection at exit code 2, help/completion
presence).

## Relationship to `physis solid`

The `physis solid` command now parses Gmsh volumes through this crate:
`crates/physis-cli/src/solid.rs` calls `io::read_gmsh_any` (2.2 and
4.1 ASCII). One documented strictness change came with that migration:
the former in-file 2.2 parser tolerated line/triangle elements
(types 1/2) as ignored boundaries; `read_gmsh_any` now rejects them as
`UnsupportedFormat` naming the type.

OBJ/STL surfaces in `solid` have now migrated to the same readers
(`crates/physis-cli/src/solid.rs` calls `io::read_obj` / `io::read_stl`),
with a validation layer that preserves the legacy
`physis_sim::geometry::Mesh` reader semantics and the geometry the solid
tests pin: `Mesh::new` supplies the topology validation the legacy load
path applied after reading (finite vertices, no degenerate triangles;
duplicate, non-manifold or inconsistently wound triangles and shell
count run in `shell_count`); format-level strictness lives in the shared
readers (`read_obj` divides weighted vertices by `w`; `read_stl` welds
signed zero and rejects non-finite facet normals, ASCII and binary); and
`validate_obj_faces` re-applies the one legacy OBJ rule needing the
pre-triangulation polygon grouping — faces with more than three vertices
must be planar and strictly convex, with legacy error strings. The
equivalence is pinned end-to-end (identical volumes and node/tet counts
on the bar/cross/prism/cube fixtures, weighted-OBJ and signed-zero-STL
cases, and the legacy rejection decisions) in
`crates/physis-cli/tests/solid_mesh_equivalence.rs` alongside the
existing `solid` suites. `physis mesh` remains an inspection command over
`physis-mesh`; `solid`'s own refinement routine (shortest-diagonal
octahedron split) is likewise unchanged.

## Errors: `MeshError` and `SdfError`

`MeshError` has exactly four cases. Every unsupported or malformed
input lands in one of them — there is no best-effort fallback:

| Case | When |
| --- | --- |
| `EmptyMesh` | No nodes or no elements (`validate`); no faces in an OBJ; no triangles in an STL; no surviving tetrahedra in a Gmsh file; empty point set for `bbox` |
| `IndexOutOfBounds(i)` | An element or face index does not refer to a defined node (payload is the resolved 0-based index, or the magnitude for negative OBJ underflow); a Gmsh reference to an unlisted node id; zero in OBJ |
| `UnsupportedFormat(s)` | Gmsh format version other than 2.2 / 4.1 ASCII (or no `$MeshFormat` section); binary Gmsh 4.1; a Gmsh element type other than 4 (kept) and 15 (ignored); STEP text with no `CARTESIAN_POINT` entities (message states full brep evaluation is unsupported) |
| `InvalidInput(s)` | Structurally malformed input: bad numbers, truncated sections/files, duplicate Gmsh node ids, wrong coordinate counts, malformed `CARTESIAN_POINT` lists, truncated binary STL |

`SdfError::InvalidParameter(s)` covers SDF validation and meshing:
non-finite or non-positive radii/half-extents/height/`k`, non-finite
centres, a zero-length cylinder axis, a domain whose `max` is not above
`min` on every axis, zero resolution, or grid-size overflow. Note
`eval` itself does not validate: a non-positive smooth-union `k` falls
back to the plain minimum and a zero/non-finite cylinder axis evaluates
to `+infinity` (outside everywhere) instead of panicking — call
`validate()` (or `mesh_sdf`, which validates) before trusting a field.

## What remains the mesher's / user's responsibility

Per the Phase 4 acceptance criterion — geometry checks identify
unsupported inputs and document what remains the mesher's
responsibility — the crate explicitly does **not** provide:

- **General unstructured or hybrid mesh generation beyond the landed generators.** The 2D Bowyer-Watson generator triangulates the convex hull of a planar point set and the 3D Bowyer-Watson generator tetrahedralizes the convex hull of a 3D point set (both unconstrained boundary), and prism extrusion grows boundary layers from a triangular surface. There is still no Frontal mesher, no boundary recovery, no sizing fields, no constrained Delaunay and no general volume meshing of imported surfaces. You otherwise supply conforming tets/tris/hexes, or an SDF to extract a surface from; refinement only subdivides what already exists.
- **Full STEP/CAD interchange.** STEP handling covers point
  collection (every `CARTESIAN_POINT`, plus the subset reachable from
  `MANIFOLD_SOLID_BREP` entities via the brep walker), brep-point
  collection, and the planar-face meshing subset above (see ADR 0016
  on the deferred CAD-kernel decision). No general brep evaluation:
  curved faces, holes and trimming curves are skipped-and-counted,
  and no CAD kernel exists.
- **Volume meshing of imported surfaces.** OBJ/STL import yields a
  surface; closing and tetrahedralising it is the caller's job (or the
  separate single-shell star-shaped fan in `physis solid`, with its own
  restrictions documented in [solid](solid.md)).
- **Shape-quality improvement beyond the repair list.** No smoothing,
  edge flips, point insertion, sliver removal by retriangulation, or
  intersection resolution. `repair_tets` welds/flips/removes/compacts
  only; `tet_quality`/`surface_quality` report, they do not fix.
- **Orientation and closure guarantees for imported surfaces.**
  `signed_volume` is meaningful only on a closed, consistently oriented
  surface — check `boundary_edges`/`nonmanifold_faces` yourself.
- **SDF domain/resolution choice.** A solid must lie strictly inside
  the sampling domain, and features at/below grid scale will be lost or
  aliased; convergence is resolution error (measured above), not exact
  geometry recovery.
- **Cut cells and immersed boundaries as general features.** Cut-cell
  volume *fractions* on structured grids are provided (above), and SDF
  extraction gives a surface mesh; using either as an immersed boundary
  in a solver (boundary conditions, fluxes, time integration) is
  downstream work, not provided here.
- **Dynamic remeshing beyond Rivara-on-tets.** Uniform refinement is
  static, and `adapt_tets` adds marking-driven longest-edge bisection
  of tetrahedral meshes (above), with a test-level 7-round marking
  loop against a manufactured FEM solve; `adapt_by_indicator` marks by
  an edge-length indicator threshold. There is no moving/deforming
  boundary remesh, coarsening, grading or general estimator-driven
  adaptivity package, and hex/surface meshes are not adaptively
  remeshed.

## Reproduce

```sh
cargo test --locked -p physis-mesh
cargo test --locked -p physis-mesh --lib delaunay
cargo test --locked -p physis-mesh --lib
cargo test --locked -p physis-equations --test fem_adaptation -- --nocapture
cargo test --locked -p physis-cli --test mesh_materials_cli
cargo run --locked -p physis-cli -- mesh examples/simulation/bar.obj
```

Unit tests live in the crate modules (`mesh.rs`, `io.rs`,
`quality.rs`, `repair.rs`, `sdf.rs`, `refine.rs`, `cutcell.rs`,
`remesh.rs`) and cover analytic volumes, format rejection (including
Gmsh 4.1 routing and binary rejection), quality counts, repair
fixtures, exact SDF values/CSG signs, the sphere convergence above,
volume-preserving refinement, cut-cell fraction convergence, and
conforming Rivara adaptation.

