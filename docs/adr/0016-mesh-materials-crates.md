# 0016: Mesh and materials crates (dependency-free)

**Status:** Accepted.

## Context

Phase 4 of the [scientific roadmap](../scientific-roadmap.md#phase-4--geometry-materials-and-physical-representation)
calls for geometry, materials and physical representation: extended
OBJ/STL/Gmsh support with STEP adapters, mesh repair and quality
diagnostics, and a versioned materials library recording source, units,
uncertainty, temperature/pressure dependence, constitutive assumptions
and applicable ranges. Its acceptance criteria require traceable
material assignment, quantified discretisation error where claimed, and
geometry checks that identify unsupported inputs and document what
remains the mesher's responsibility.

No shared mesh vocabulary existed. The `physis solid` command carried
its own Gmsh 2.2 parser, surface fan construction and refinement in
`crates/physis-cli/src/solid.rs`; `physis-sim` had a separate geometry
type; and material data in `.phys` sources was flat bindings with no
provenance, uncertainty or applicable ranges. Meanwhile the workspace
deliberately carries no serde/JSON dependency (ADR 0004, ADR 0015):
reports and checkpoints use small hand-written codecs for fixed schemas.

## Decision

Two new crates, `physis-mesh` (std-only) and `physis-materials` (std plus
the workspace's `physis-core` for unit parsing/conversion), with the CLI
consuming them through two inspection commands. Solver paths and the
existing `solid` path are otherwise unchanged.

- **`physis-mesh`** owns:`TetMesh`/`TriMesh`/`HexMesh` index buffers and
  signed-volume helpers; `quality` diagnostics (`tet_quality`,
  `surface_quality`, with the degenerate rules documented in
  [mesh](../mesh.md)); `repair::repair_tets` (weld by spatial hash, flip
  inverted tets, remove degenerate tets, drop orphan nodes); `io`
  readers for OBJ and STL surfaces, Gmsh 2.2 tetrahedral volumes, and a
  STEP `CARTESIAN_POINT` extractor; `sdf` primitives (sphere, box, finite
  cylinder), CSG combinations (union/intersection/subtraction and
  polynomial smooth union), and marching-tetrahedra extraction over a
  Kuhn-decomposed grid; and `refine` red/trilinear subdivision with
  volume-preserving `RefinementReport`s.
- **`physis-materials`** owns: `MaterialRecord`/`Property` with nominal
  values at 293.15 K, a quadratic temperature-coefficient model (most
  properties constant; water and dry-air density fitted), inclusive
  applicable temperature/pressure ranges, and per-record source,
  constitutive label and notes; a 14-record builtin library spanning
  all 13 material classes at revision 1 (handbook nominal values with
  typical-spread uncertainties — not certified design data); a
  format-v1 JSON registry (`MaterialLibrary`, hand-rolled codec in the
  checkpoint style of ADR 0015) with record-revision bumping; and
  `MaterialAssignment` provenance validation, where an assignment is
  valid only against the exact library revision it was pinned to.
- **CLI consumption.** `physis mesh <file>` dispatches on extension to
  the `physis-mesh` readers and prints the corresponding quality
  report (`key: value` lines, exit 2 on parse/quality failure);
  `physis materials list|show` reads the builtin registry, and `show
  --temperature` evaluates properties through `property_at`. Both are
  inspection surfaces over the libraries.
- **STEP is limited to point extraction, pending a CAD-kernel decision.**
  `read_step_points` returns the coordinate triple of every
  `CARTESIAN_POINT` entity and nothing else; a file with none is
  `UnsupportedFormat` stating that brep evaluation is unsupported.
  Adopting a STEP/brep kernel (or writing a bounded subset evaluator)
  is a separate, later decision with its own spike — it is not smuggled
  in here.
- **Hand-rolled versioned JSON, consistent with checkpoint/registry.**
  The materials registry writes `format_version: 1` with fixed key order
  and rejects any other version explicitly, mirroring
  `physis-runtime`'s checkpoint format (ADR 0015). No serde dependency
  is added; if a future format outgrows the hand-written codec, the
  version field is where that decision is revisited.
- **`physis solid` is unchanged and does not use `physis-mesh`.** It
  keeps its own Gmsh parser, `physis_sim::geometry::Mesh` surface
  loading, star-shaped fan and shortest-diagonal refinement. The mesh
  crate is a shared vocabulary and inspection path first; rerouting
  `solid` onto it would need its stricter/different acceptance to be
  reconciled deliberately, not by accident.

## Alternatives rejected

- **A CAD kernel (or full STEP brep evaluator) now.** Rejected for this
  slice: it is the largest dependency and correctness surface in Phase 4
  (trimmed faces, sewing, units, AP214 entity coverage), and the
  roadmap requires a spike and acceptance test before such a commitment.
  The point extractor covers the currently needed inspection use (count
  and bounding box) honestly, and names its limit in every error.
- **Adding serde for mesh/material serialisation.** The materials schema
  is small and fixed, exactly like the checkpoint schema ADR 0015 already
  hand-encodes; a general JSON library is more machinery than either
  needs, and ADR 0004 keeps dependencies minimal per stage.
- **Putting mesh/material types in `physis-core`.** Core holds exact
  dimensional/value primitives shared by every stage; mesh buffers and
  material records are stage-specific vocabulary with their own
  validation rules, and `physis-core` must not grow stage logic
  (ADR 0004).
- **A general unstructured mesher in this slice.** Generating conforming
  graded/hybrid meshes from CAD or sizing fields is a programme, not a
  crate-local utility. This slice provides import, diagnostics, a
  bounded repair pass, SDF surface extraction and uniform refinement —
  and documents meshing proper as remaining user/mesher responsibility
  (see [mesh](../mesh.md#what-remains-the-meshers--users-responsibility)).
- **Certified-grade material data.** No measurement-with-uncertainty
  campaign backs the builtin values, so no E4/E5-style claim is made;
  the records state handbook-typical provenance and typical-spread
  uncertainties in-band, and the temperature model is quadratic per
  property (nonzero only for the two fitted builtin density properties).

## Consequences

- `physis mesh` and `physis materials` exist with honest, tested bounds:
  Gmsh 2.2 type-4 tets only, STEP points only, marching-tetrahedra
  resolution error measured against analytic sphere volume (3.13% at
  resolution 12 falling to 0.79% at 24 for r = 0.5), refinement that
  preserves volume to `< 1e-12` relative on fixtures while shrinking
  the single-tet maximum edge 1.414 -> 0.866, and material assignments
  that go stale loudly when a record revision is bumped.
- Unsupported inputs fail explicitly through four `MeshError` cases and
  `MaterialError` cases rather than being approximated — the Phase 4
  acceptance requirement that geometry checks identify unsupported
  inputs.
- Two Gmsh parsers now coexist (`solid.rs` and `physis-mesh::io`) with
  different strictness. That duplication is accepted for this slice and
  recorded here; consolidating them is future work requiring a
  deliberate acceptance decision for the `solid` path.
- The capability matrix gains three bounded rows (mesh import/quality/
  repair and SDF meshing at E2; materials registry at E1) backed by
  PM-13..PM-15 in the evidence registry. No other solver consumes these
  crates yet, so no existing numerical path changes behaviour.
