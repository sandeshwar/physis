# Review of the finite elements, file readers and 3D surrogates, 2027-01-01

**Commit reviewed:** `cfd0665` (`main`), with the fixes below in the same change.
**Scope:** code that no earlier review had read: `physis-equations/src/{fem,fem_p2,fem_elastic,fem_elastic_p2}.rs`, `physis-mesh/src/io.rs`, the readers and writers in `physis-io/src/{formats,vti,pvd,png,hdf5_link}.rs`, and the 3D surrogates in `physis-surrogate/src/{fourier3d,advection3d,nonuniform3d,data3d,regime3d,runtime3d,field3d,train3d}.rs`.
**Method:** every non-test line read; formulas derived again by hand; suspected faults turned into tests. The Gmsh 4.1 layout was checked against the [Gmsh manual](https://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format).

The review was made by the same hand as the fixes, so it does not count as independent: the entries stay `provisional` in the evidence registry.

## Faults found and fixed

| # | Severity | Fault | Fix |
| --- | --- | --- | --- |
| R1 | High | Gmsh 4.1: the parameters of nodes on curves and surfaces were read before all positions, but the format puts them behind each node's own x, y, z. Such a file gave wrong node positions without an error. | Read per node. Test with the layout from the manual. |
| R2 | High | STEP: an entity of several types, `#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(...));`, was an error. Every CAD program writes its units so, and no such file could be read as a brep. | Such entities are read, with their type names joined by `+`. |
| R3 | High | STEP: a face with an arc on its boundary was meshed with a straight chord in its place, although the description said such faces are skipped. | Faces with an edge that is not a `LINE` are skipped and counted. |
| R4 | Medium | STEP: comments were read as text. An apostrophe or a semicolon in one could hide the entities after it, and an entity behind a comment was lost. | Comments are left out. |
| R5 | Medium | STEP: a bracket in the name of a point, or a point in the two parameters of a surface, was an error. | Names are read as strings; points that are not in space are left out. |
| R6 | Medium | STEP: a corner in the middle of a straight side was dropped, so the face beside it did not share the edge and the surface had a gap there. | The corner is put back by splitting the triangle on that side. |
| R7 | Medium | Linear elasticity accepted `lambda` down to `-mu`. The bulk modulus `lambda + 2/3 mu` is negative from `-2/3 mu` on: such a material gives off energy when squeezed. | The limit is `lambda > -2/3 mu`. |
| R8 | Low | OBJ, STL, Gmsh and STEP nodes could be `nan` or `inf`. | They are an error. |
| R9 | Low | A Gmsh 4.1 file with a huge node count, and a NumPy file with a huge shape (in debug builds), stopped the program. | Both are an error. |
| R10 | Low | VTI: an extent that does not start at 0 moved the lattice, because `Origin` is the place of index 0. | The origin is moved to the first point. |
| R11 | Low | STEP: without a plane normal, the orientation flag of the bound was ignored. | The flag turns the face round. |

## Checked and found right

- Gradients, volumes, stiffness, quadrature, loads, elimination of fixed values and the conjugate-gradient solver of all four finite-element modules. New tests show that the quadratic elements, for heat flow and for elasticity, give a quadratic field exactly (to 1e-10) on a mesh of crooked elements.
- Binary layouts of `.npy`, NetCDF classic, VTI and PNG, the calls to HDF5, and the collection files.
- The 3D Fourier basis, the numbering of its modes, both 3D operators, the gradient and the least-squares training, the accepted range and the conservation pass.

## Limits that remain

- Gmsh files with triangles or lines, which Gmsh writes unless only the volume is a physical group, are refused with a message that names the type.
- STEP lengths are returned in the file's own unit; the unit is not applied.
- Linear elements still sample the load at the nodes, which is right to second order only.
