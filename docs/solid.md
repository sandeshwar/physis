# Heat flow through a tetrahedral solid

The `solid` command uses the surface of an imported solid directly. It
evaluates the initial temperature at mesh vertices, so fine features can
survive even when a Cartesian cell centre would miss them.

```sh
cargo build --release --locked -p physis-cli
target/release/physis solid examples/equations/mesh_heat.phys examples/simulation/wedge.msh --refine 2 --csv nodes.csv
target/release/physis solid examples/equations/mesh_heat.phys examples/simulation/cross.obj --refine 3
```

Each invocation prints one JSON summary. The optional CSV must be a new file.
It gives each final nodal value in SI and its volume weight in m³. The
[example law](../examples/equations/mesh_heat.phys) starts at 300 K plus a
linear gradient and adds 2 K/s for 0.1 s. The [wedge](../examples/simulation/wedge.msh)
occupies 0.036 m³ and reaches a mean of 304.2 K. The cross occupies 0.448 m³
and reaches 300.2 K. The boundary is insulated.

## Mesh contract

* Use metres and keep every node in the module's 3D box. Coordinates
  outside the box are rejected. The module contains one scalar field with
  constant self-diffusion and optional constant forcing. Select explicit or
  automatic stepping. The general Cartesian solver retains its own options,
  including `run --region-mesh` for coupled equations.
* Export linear tetrahedra in Gmsh 2.2 ASCII format for arbitrary shapes,
  cavities and multiple parts. Supply a conforming, non-overlapping volume
  mesh with unique, shared nodes. Boundary points, edges and triangles may
  accompany the volume elements. Physical tags are ignored. Check mesh
  quality and intersections in your mesher. The solver rejects degenerate
  elements, unused nodes, unknown indices and incompatible face sharing.
  It cannot identify every intersection between unrelated elements.
* For one closed OBJ or STL surface, a fast path connects each triangle
  to the mean of the vertices. Every facet must be visible from that point
  and the surface must have consistent winding and no self-intersections.
  Use a tetrahedral volume mesh for other shapes.
* Each refinement splits every edge once, sharing midpoints across cells,
  then divides the interior octahedron along its shortest diagonal. Each
  level multiplies element count by eight. The CLI caps it at two million.

## Method and verification

`physis_equations::run_tetrahedral` assembles first-order tetrahedral
elements with a lumped mass matrix. Fluxes between two vertices are added
with opposite signs. The time integrator is two-stage SSP-RK2. The largest
absolute off-diagonal row sum of the mass-scaled stiffness bounds the
explicit step. An oversized fixed step fails before advancing. Thin
elements can force very small steps. Obtuse elements can cause local
overshoot even for a stable time step.

The insulated unit-cube test uses an initial cosine varying along x,
diffusivity 0.02 m²/s and a constant source. At 0.5 s the cosine amplitude
is multiplied by exp(−0.01π²). The volume-weighted RMS errors for 4, 8
and 16 intervals per axis were 0.1701, 0.0505 and 0.0125 K respectively.
Run `cargo test --release -p physis-equations --test tetra -- --nocapture`
to reproduce the test. These numbers describe this smooth example only.
