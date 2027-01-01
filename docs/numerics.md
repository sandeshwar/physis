# Numerics library modules (Wave 3)

This page documents the library-level numerical modules added in Wave 3
(roadmap Phases 2-3): DAE integration, tensor elasticity, weak-form finite
elements, eigenproblems and optimisation, stochastic integrators, advanced
time integrators, lattice Boltzmann, smoothed-particle kernel diffusion,
and CSR sparse linear algebra, plus the later bucket-3 slices: `.phys`
DAE/tensor **classification** in the equation compiler, 1D discontinuous
Galerkin, Fourier spectral, PIC/FLIP particle-grid, and smoothed-
aggregation algebraic multigrid. Each section gives the formulation, the
Rust API surface, applicability limits, and the measured evidence in the
module tests (inline tests in the linked source files, run with
`cargo test --locked -p physis-equations` / `-p physis-discir`).

**Honest scope.** Most of these are ordinary Rust library APIs in
`physis-equations` and `physis-discir` (a caller writes closures or
constructs the types below directly). The DAE/tensor **classification**
section below is the exception: explicit algebraic laws are eliminated
by substitution, **nonlinear pointwise** algebraic laws are now solved
in-loop by per-cell Newton during execution, and the isotropic-2D
elasticity pattern plus its thermoelastic variant are classified —
and executed — from a `.phys` file by the equation compiler. Spatially coupled **Helmholtz** algebraic laws are now classified and solved in-loop (depth round 3); other spatial algebraic laws still go to the library DAE solver,
general tensor laws classify but do not execute, and no parser,
checker, or lowering classification accepts a weak form, an LBM/SPH/DG/
spectral/PIC-FLIP discretisation, or a stochastic law from a `.phys`
file today. The CPU equation run loop for eligible programs is now
driven by the runtime `Session` (see [runtime](runtime.md#session-driven-equation-execution));
that changes the driver, not the eligibility bounds. Evidence levels per module are in
the [capability matrix](capability-matrix.md) and the
[evidence registry](evidence/README.md) (EQ-06 onwards); a level applies
only to the named check, regime and quantity, never to a whole domain.

## DAE integration (semi-explicit index-1)

Module: [`crates/physis-equations/src/dae.rs`](../crates/physis-equations/src/dae.rs)
API: `solve_semi_explicit(f, g, y0, z0, t0, dt, steps) -> DaeSolution`.

Formulation: `y' = f(t, y, z)`, `0 = g(t, y, z)` with differential `y` and
algebraic `z`. Index-1 means `dg/dz` is nonsingular along the solution.
Stepping is explicit RK4 in `y` on a uniform grid; at every RK stage `z`
solves `g = 0` by Newton iteration (forward finite-difference Jacobian in
`z`, dense Gaussian elimination with partial pivoting, scaled tolerance
`1e-12 * (1 + |z_i|)`, at most 50 iterations) from the previous stage
value. The supplied `z0` is projected onto the constraint at `t0`, and
stored outputs are re-solved so each `(y[i], z[i])` satisfies `g = 0` to
the Newton tolerance.

Limits: semi-explicit index-1 only; dense finite-difference Jacobians;
explicit RK4 in `y` (stiff differential modes bound `dt`); fixed uniform
step with no error control. Failures are reported as
`DimensionMismatch`, `SingularJacobian`, or `NonConverged`.

Evidence: exponential decay (`z = e^-t`, `y = e^-t`) tracks the analytic
endpoint (`y` within `1e-6`, `z` within `1e-10`); the nonlinear reciprocal
system `y' = -y^2`, `z = y^2` gives `y(t) = 1/(1+t)` with constraint
residual `< 1e-10`; inconsistent `z0` is projected; a constraint
independent of `z` is a singular Jacobian. Bounded E2 (EQ-06).

## Tensor elasticity (2D periodic linear)

Module: [`crates/physis-equations/src/tensor.rs`](../crates/physis-equations/src/tensor.rs)
API: `Elasticity2d` with `strain`, `stress`, `acceleration`, `step`,
`stable_dt`, `total_momentum`.

Formulation: displacement `u` (two components per node) on a periodic
Cartesian grid. Strain `eps = sym(grad u)` by central differences; stress
`sigma = lambda * tr(eps) * I + 2 * mu * eps`; acceleration is the central
difference divergence of stress over `rho`. Stepping is velocity Verlet;
`stable_dt` is the CFL estimate from `min(dx, dy)` and the dilatational
wave speed. Central gradient composed with central divergence gives a
wide (`2*dx`) second-derivative stencil; the tests measure its dispersion.

Limits: 2D periodic uniform Cartesian grid, small-strain isotropic linear
elasticity only. No traction/displacement boundaries, anisotropy, finite
deformation, plasticity or fracture here (MPM covers material points).

Evidence: rigid translation gives zero strain/stress/acceleration
(`< 1e-14`); `stable_dt` matches the CFL formula to `1e-15`; momentum
drift after 200 steps measured `2.1e-17`. The transverse shear standing
mode (analytic period `L/c_s = 1`, `c_s = sqrt(mu/rho) = 1`) measures
period errors 2.61% at `nx=16`, 0.64% at `nx=32`, 0.16% at `nx=64` -
strictly decreasing under refinement. Bounded E2 (EQ-07).
## DAE and tensor classification in the .phys equation compiler

Modules: [`compile.rs`](../crates/physis-equations/src/compile.rs),
[`lib.rs`](../crates/physis-equations/src/lib.rs)
(`TensorClassification`), [`runtime.rs`](../crates/physis-equations/src/runtime.rs)
API: `Program::algebraic_eliminated()`, `Program::dae_pointwise()`,
`Program::derived()`, `Program::tensor_classification()`;
tests: [`classification.rs`](../crates/physis-equations/tests/classification.rs)
(41 tests).

**DAE classification and elimination.** A law (after expansion of lets)
with no time derivative anywhere is algebraic; a scalar field with no
time derivative in any law is an algebraic candidate, while a field with
no equation at all stays prescribed exactly as before. Only **explicit**
algebraic forms for a single candidate field `z` are eliminated:
`z == <expr>`, `<expr> == z`, `0 == z - <expr>`, `z - <expr> == 0`,
and the additive analogues (`0 == z + <expr>` gives `z = -<expr>`).
The defining expression must not mention `z` itself, and an evolving
field, `t` or a coordinate is never solved for. Where a law such as
`z == q` could define either of two candidates, a field another law
already defines drops out; then the field the rest of the program reads
is the unknown and the other its input (`z` when `u' = z`, so `q` stays
prescribed). If neither is read the first written is taken, and if both
are read the law is a **compile error**; write `z == 1.0 * q` to say
which is defined. A law is also a compile error if it would be solved
for a field nothing reads while another field it mentions, read
elsewhere, is left without a value (`0 == 2 * z - q` with `u' = z`);
`w == <expr>`, written that way round, always defines `w`. Elimination runs
in dependency order: a law is taken when its expression mentions only
already-eliminated fields (never a still-pending candidate), the
substitution `z := <expr>` (expanded AST) is applied to every remaining
algebraic law and every differential law, and the eliminated field is
dropped from `Program` fields and from `Solution` values, recorded in
elimination order in `Program::algebraic_eliminated()`. It is still an
output: `Program::derived_values` computes it from the solution, and the
run report, `--field` and the export offer it by name. A definition that no
law reads and that contains a spatial derivative cannot be reported that
way and is a compile error.

**Nonlinear pointwise algebraic laws (in-loop Newton).** An algebraic
law that is not explicitly eliminable but whose expanded tree is
pointwise — it mentions no spatial operator, integral, or other
non-local term — is kept instead: the field stays in `Program` and in
every `Solution`, is recorded in `Program::dae_pointwise()`, and its
residual `lhs - rhs` is solved **in-loop** by the compiler runtime.
`solve_pointwise_algebraic` runs coupled Newton iteration independently
in every active cell over all pointwise fields together (exact Jacobian
in the algebraic fields, dense Gaussian elimination, tolerance `1e-12`
relative to the size of the fields, at most 100 iterations), starting from the values already present (previous stage
or accepted state), at initialisation, at every stage, and after every
accepted step — so inconsistent declared initial values are projected
onto the constraint (consistent initialisation) and stage values always
satisfy the constraints. Any remaining algebraic law that mentions a
candidate but is neither explicitly eliminable nor pointwise (its
tree contains a spatial operator) is a **compile error at the law
statement's span**, naming the law and directing the caller to
`physis_equations::dae::solve_semi_explicit` for general semi-explicit
DAE systems. Evidence: `z = 1 - t` with `y' = -z` integrates
analytically to `y(1) = -0.5` within `1e-9` through both the direct
and the `0 == z - <expr>` spellings; a two-field chain eliminates in
dependency order (`z1`, then `z2`; `y(1) = -1.5` within `1e-9`); the
nonlinear pointwise law `z * z == y` with `y' = -z`, `y(0) = 1` solves
in-loop to `y(1) = 0.25` within `1e-6` (`z(1) = 0.5`), including from
an inconsistent declared `z(0) = 3`, and a coupled two-field system
(`a^2 = y`, `b^2 = a^2`) solves the same way (`dae_pointwise() == ["a", "b"]`);
the spatial law `z * z == div(grad(y)) * 1<m^2>` stays the compile
error above; an ordinary ODE program keeps empty eliminated and
pointwise lists and `TensorClassification::None`. Bounded E2 (EQ-18).

**Tensor classification and dispatch.** Detection (`TensorInfo`) fires
on a tensor-typed (`SymTensor`) declared field, a tensor-typed `let`,
or a symmetric-gradient pattern. `TensorClassification` is then `None`,
`TensorLaw { fields }`, `IsotropicElasticity2d { lambda, mu }`, or
`ThermoElastic2d { lambda, mu, alpha }`.
The isotropic pattern requires all of: a 2D domain; a vector displacement
field (`u` when present, else the first vector field); a declared
symmetric tensor stress field mentioned in the laws; a momentum law
differentiating a vector field; and a flat material binding with numeric
`lambda` and shear modulus in Pa (finite, `lambda + 2*mu > 0`; `rho`/
`rho0` in kg/m³, default 1). The shear-modulus names accepted are
`lame_mu` and `shear_modulus`: `mu` is reserved by the checker for
viscosity (Pa·s), so naming the Lamé shear modulus `lame_mu` keeps the
two symbols from colliding (a Pa-valued `mu` is also read, but the
checker rejects that spelling earlier). Dispatch mapping: an
`IsotropicElasticity2d` program is executed by `run` through
`tensor::Elasticity2d` (EQ-07), with displacement flattened `[ux, uy]`,
any second vector field as velocity `[vx, vy]`, and stress flattened
`[sxx, syy, sxy]` per node, x-fastest; initial-value overrides are not
supported on that path. Any other tensor law compiles and classifies as
`TensorLaw` but `run` returns an error directing the caller to the
tensor library API — no silent finite-volume approximation. The
dispatch path additionally supports only a **constant** displacement
initial value and **zero** velocity initial values; other forms are
compile errors at the field span directing to `Elasticity2d` directly.

**Only the equations that are integrated are accepted.** The path steps
`du/dt = v` and `rho * dv/dt = div(sigma)` (or `rho * d2u/dt2 =
div(sigma)` without a velocity field) with the material's own stress
law and never reads the equations again. Every equation in every law
must therefore be one of those two, with the density equal to the
material's; a body force, damping, extra factor, explicit stress law or
evolving temperature is a compile error at that statement. The same
goes for a `let` no equation uses, except the thermal stress below, which
must be exactly one of the two forms described there. A `fixed`
step above the wave-speed limit is a compile error too, and `max_dt`
only lowers the `max_courant` step.

**Thermoelastic variant (`ThermoElastic2d`).** The isotropic criteria
plus two more classify as `ThermoElastic2d { lambda, mu, alpha }`: the
same flat material binding provides a numeric linear thermal expansion
coefficient `alpha` or `thermal_expansion` (1/K; optional `t_ref` /
`reference_temperature` in K, default 0 K), and a temperature scalar
field is mentioned in a stress statement (a single statement, expanded
through `let` bindings, mentioning both the stress field / a
`SymTensor` `let` and a scalar recognised as temperature — declared in
kelvin, or named `temperature` / `temp` / `T`). Missing either half
classifies as plain `IsotropicElasticity2d` (a thermal stress written
without `alpha` is an error, since nothing would apply it). Dispatch is a
**frozen-temperature slice**: the temperature field's declared initial
values seed `Elasticity2d` (`set_thermal_expansion(alpha, t_ref)`,
stress from elastic strain) and are held
fixed for the whole mechanical run — the temperature entry in the
solution stays at its initial values; coupled thermal evolution is
composing the library API between steps (future work).

The law states which two-dimensional idealisation applies, and `lambda` must
be the constant that goes with it:

| Idealisation | `lambda` | Thermal stress |
|---|---|---|
| Plane strain (thick, no movement out of the plane) | The material's Lamé constant | `-(3 * lambda + 2 * lame_mu) * alpha * (T - t_ref) * I` |
| Plane stress (thin sheet, free faces) | `2 * lambda * lame_mu / (lambda + 2 * lame_mu)` of the material | `-2 * (lambda + lame_mu) * alpha * (T - t_ref) * I` |

A material with Lamé constants 100 and 50 GPa and `alpha` = 12e-6 1/K, held in
place and warmed by 20 K, carries −96 MPa in plane strain and −48 MPa in plane
stress.
Evidence: a uniform 20 K constrained rise at zero displacement gives the exact
stress of either form with `sigma_xy = 0`,
nothing moves, and the dispatched stress is bit-identical to a direct
`Elasticity2d` reference; `alpha = 0` reproduces the plain isotropic
run bitwise. Evidence (both patterns): the isotropic fixture matches a
direct `Elasticity2d` reference step-for-step on the same
grid/step/initial state (displacement bit-exact in the test, stress
within `1e-6`), and the non-isotropic fixture classifies as `TensorLaw`
with the honest run error. Bounded E2 (EQ-19).

**Spatially coupled Helmholtz laws (depth round 3).** One canonical spatially coupled form is now accepted in-loop: a single remaining algebraic statement of the form `z == <expr> + a * div(grad(z))` (equivalently `(I - a*L_h) z = <expr>` with `L_h` the discrete Laplacian and constant `a`), detected at compile time and recorded on the program (`Program::spatial_algebraic()`). Accepted spellings are the additive rearrangements of that identity with a single algebraic field `z` and a constant coefficient `a`; any other spatially coupled algebraic law remains the compile error at the law span directing to `dae::solve_semi_explicit`. The runtime lowers the remainder `<expr>` and solves the Helmholtz system per stage/accepted step. **Discrete-eigenvalue honest note:** the manufactured test asserts against the *discrete* decay rate `1/(1+a*lambda_h)` of the discrete Laplacian eigenvalue `lambda_h`, not the continuous rate — the discrete operator, not the continuum symbol, is what the in-loop solve inverts, so no continuous-eigenvalue accuracy is claimed. Bounded E2 (EQ-18, updated).

**Anisotropic tensor dispatch (`AnisotropicElasticity2d`, depth round 3).** The isotropic structural pattern (2D, vector displacement, `SymTensor` stress mentioned in a law, momentum law) with a flat material binding of Voigt stiffness coefficients `c11`, `c22`, `c12`, `c66` (Pa, required) and optional `c16`, `c26` (Pa, default 0) — and *no* `lambda`/`lame_mu` binding — classifies as `AnisotropicElasticity2d { c }` with the packed order **`[C11, C22, C12, C66, C16, C26]`** for the strain vector `[eps_xx, eps_yy, gamma_xy]`, `sigma = C * eps_vec`. Validation is Sylvester positive-definiteness of the packed matrix (all leading principal minors `> 0`); a non-PD matrix is a compile error. Error cases (all compile errors, never silent fallbacks): supplying **both** Lame (`lambda`/`lame_mu`) and Voigt (`c11`..) specifications is ambiguous and rejected; supplying an `alpha` thermal-expansion binding alongside `c11`..`c66` is rejected (anisotropic thermoelasticity is not dispatched); non-finite or missing required coefficients are rejected. Dispatch sets `Elasticity2d`'s stiffness matrix from the packed `c` (downstream session/lower arms landed: the runtime stepper branch and lowering routing both handle `AnisotropicElasticity2d`), and the **isotropic-C case is a bitwise regression**: with `C` built from `(lambda, mu)` (`C11=C22=lambda+2mu`, `C12=lambda`, `C66=mu`, `C16=C26=0`) the anisotropic path reproduces the plain isotropic run bit-for-bit. Bounded E2 (EQ-29).

**Remaining, honestly.** Spatially coupled algebraic laws beyond the canonical Helmholtz form above are not handled by the compiler — they are the library DAE solver's job (EQ-06), and the compiler says so at the law span. Tensor
execution exists only for the isotropic 2D pattern and its
frozen-temperature thermoelastic variant above; both now reach execution
through the CLI (`physis run` on an isotropic/thermoelastic `.phys` file
exits 0, while a `TensorLaw` program exits 2 with the runtime's explicit
not-executed error — lowering no longer panics on tensor input;
`crates/physis-cli/tests/classification_cli.rs`). `TensorLaw` programs,
coordinate-dependent displacement or nonzero-velocity initialisations,
coupled thermal evolution, boundaries beyond the patterns above, and 3D are not
executed from `.phys` today. Anisotropic dispatch (depth round 3) is documented next.

## Weak-form finite elements (P1 Poisson)

Module: [`crates/physis-equations/src/fem.rs`](../crates/physis-equations/src/fem.rs)
API: `TetMesh`, `unit_cube_tet_mesh(n)`, `solve_poisson`, `l2_error`.

Formulation: weak form of `-div(k grad u) = f`, P1 tetrahedra. Gradients
from the inverse Jacobian of the affine reference map; stiffness
`k_e * V_e * (grad N_i . grad N_j)` with `k_e` at the centroid; source load
by four-point nodal (lumped) quadrature `V_e/4 * f(x_i)`. Dirichlet values
by elimination; the SPD free system solves by Jacobi-PCG (relative
tolerance `1e-12`, at most `10*n_free` iterations). `unit_cube_tet_mesh`
uses six conforming Kuhn-Freudenthal tetrahedra per cube.

Limits: scalar Poisson only - not a general weak-form compiler layer.
Dirichlet only, P1 only, centroid `k`, lumped load. The provided
generator is the structured unit cube (any conforming `TetMesh` may be
supplied; degenerate elements are rejected). No time-dependent,
nonlinear, vector, or higher-order problems.

Evidence: manufactured L2 errors `n=4`: `1.87e-2`, `n=6`: `8.19e-3`,
`n=8`: `4.58e-3` (ratio 4.09 over one `h` halving, measured order ~2.0);
variable-conductivity case `1.87e-2 -> 4.56e-3` (`n=4 -> 8`). Conformity,
constant-boundary preservation, zero solution, and mesh rejection are
asserted. Bounded E2 (EQ-08).
## Vector elasticity FEM (P1, library)

Module: [`crates/physis-equations/src/fem_elastic.rs`](../crates/physis-equations/src/fem_elastic.rs)
API: `ElasticityParams { lambda, mu }` (validated), `solve_elasticity`,
`strain_energy`, `l2_error`; tests are the in-module tests in that file.

Formulation: static isotropic linear elasticity `-div(sigma(u)) = f`,
`sigma = lambda*div(u)*I + mu*(grad u + grad u^T)`, weak form
`int eps(v) : C : eps(u) = int v.f` with P1 tetrahedra, Voigt
`K_e = V_e * B^T * C * B` stiffness, nodal (lumped) body-force load,
Dirichlet conditions by elimination at the DOF level, and the SPD free
system solved by Jacobi-PCG (relative tolerance `1e-12`, at most
`10*n_free` iterations; CSR assembly is local to the module — this
crate does not depend on `physis-discir`). At least one Dirichlet node
is required: a problem with none is pure Neumann with a singular
stiffness matrix (rigid-body null modes) and is rejected, as are
invalid Lamé parameters (`mu <= 0` or `lambda <= -2/3 mu`) and
degenerate elements.

Limits: vector P1 elasticity only — no weak-form compiler layer, no
Neumann/traction conditions, plasticity, finite deformation, or
higher order. Library API, not `.phys` syntax.

Evidence: manufactured-solution L2 errors `n=3`: `0.118`, `n=4`: `0.0644`,
`n=6`: `0.0275` (strictly decreasing under refinement); rigid
translation preserved, strain energy positive for deformation and zero
for rigid translation, and the rejection cases above asserted.
Bounded E2 (EQ-24).

Eligible CPU equation runs are driven by the runtime `Session`
(one internal equations step per committed session step, bitwise-equal
to the direct run); see [runtime](runtime.md#session-driven-equation-execution)
for the eligibility bounds and restrictions.

## Quadratic finite elements (P2 Poisson, library)

Module: [`fem_p2.rs`](../crates/physis-equations/src/fem_p2.rs)
API: `P2Mesh`, `lift_to_p2(mesh)`, `solve_poisson_p2(mesh, k, f, dirichlet)`,
`l2_error_p2(mesh, nodal, exact)`; tests are the in-module tests in that file.

Formulation: weak form of `-div(k grad u) = f` with 10-node quadratic
(P2) tetrahedra: each P1 tetrahedron is lifted by adding edge-midpoint
nodes (local ordering fixed everywhere: vertices `0..4`, then edge
midpoints for edges `(0,1)`, `(1,2)`, `(2,0)`, `(0,3)`, `(1,3)`, `(2,3)`,
shared midpoints deduplicated). Vertex shape functions are
`Ni = Li(2Li - 1)` and edge shape functions `Nij = 4LiLj` in barycentric
coordinates, with physical gradients by the chain rule from the constant
barycentric gradients of the affine tet map. Element integrals use the
four-point degree-2 tetrahedral rule (barycentric permutations of
`(alpha, beta, beta, beta)`, `alpha = 0.5854101966249685`,
`beta = 0.1381966011250105`, weight `1/4` of the element volume), which
integrates the constant-coefficient P2 stiffness integrand exactly.
Dirichlet conditions are applied by elimination on all P2 nodes including
edge midpoints; the free system solves by Jacobi-PCG (relative tolerance
`1e-12`, at most `10*n_free` iterations; CSR assembly is local to the
module, following `fem.rs`).

Limits: scalar Poisson only, Dirichlet only, on an existing P1 `TetMesh`
lifted to P2 — no general weak-form compiler layer, Neumann/mixed
conditions, vector problems, or higher order. Library API, not `.phys`
syntax.

Evidence: manufactured-solution L2 errors strictly decrease under
refinement with `err2/err4 = 7.38` over one `h` halving (measured order
~3, the P2 rate; the test asserts the ratio exceeds 5); at `n = 4` the P2
error measured with the same quadrature integral as P1 is over 7x
smaller (P1/P2 ratio 7.06; the test asserts it exceeds 3); quadrature
exactness to degree 2, partition of unity, edge-midpoint deduplication,
constant-boundary preservation, and mesh/element rejection are asserted.
Bounded E2 (EQ-25).

## Vector elasticity FEM (P2, library; depth round 3)

Module: [`crates/physis-equations/src/fem_elastic_p2.rs`](../crates/physis-equations/src/fem_elastic_p2.rs)
API: `solve_elasticity_p2`, `strain_energy_p2`, `l2_error_p2` (on the `fem_p2::P2Mesh` lift of a P1 `TetMesh`).

Formulation: static isotropic linear elasticity `-div(sigma(u)) = f` with piecewise-quadratic (10-node) tetrahedra — the quadratic counterpart of P1 `fem_elastic` (EQ-24), built on the scalar P2 machinery: vertex shapes `Ni = Li(2Li-1)`, edge shapes `Nij = 4LiLj`, four-point degree-2 quadrature (exact for the constant-coefficient stiffness integrand), `Ke = sum_q V w_q B_q^T C B_q` (30x30 per element, Voigt `C` matching `fem_elastic`), Dirichlet by elimination per component on all P2 nodes (vertices + edge midpoints), Jacobi-PCG to `1e-12`. At least one Dirichlet node is required (pure-Neumann is singular, rigid-body null modes) and Lame parameters are validated as in P1.

Evidence: manufactured-solution L2 errors **0.0954 / 0.0275 / 0.0120 at n=2/3/4** (ratio **7.95** over the tested refinement, third-order rate) versus the P1-lifted comparison **6.63** (P2 error smaller by that factor at the same quadrature); rigid translation/rotation preserved (zero strain energy for rigid modes). Bounded E2 (EQ-28). Limits as P1: Dirichlet only, no traction/Neumann, plasticity or finite deformation, library API not `.phys` syntax.

## Eigenproblems and optimisation

Modules: [`eigen.rs`](../crates/physis-equations/src/eigen.rs), [`optimize.rs`](../crates/physis-equations/src/optimize.rs)
API: `symmetric_eigen`, `laplacian1d_modes`, `residual`, `reconstruct`;
`numerical_gradient`, `bfgs`, `OptResult`.

Formulation: cyclic Jacobi rotations for real symmetric dense matrices
(off-diagonal Frobenius norm below `1e-13 * (1 + diagonal norm)`, at most
100 sweeps; ascending eigenvalues, orthonormal eigenvector columns;
symmetry checked to `1e-10` relative). `bfgs` uses central-difference
gradients (`h_i = 1e-6 * max(1, |x_i|)`), inverse-Hessian BFGS updates
skipped when `s^T y <= 0`, backtracking Armijo search (constant `1e-4`,
halving), and identity resets on non-descent directions.

Limits: dense symmetric spectra only (no generalised/non-symmetric/
sparse/partial eigensolvers; `Vec<Vec<f64>>` suits small matrices).
BFGS is unconstrained and smooth-only with finite-difference gradients -
no analytic-gradient/AD path, constraints, or Wolfe line search.

Evidence: known 2x2 eigenvalues and sorted diagonal values; SPD
reconstruction/orthonormality residuals `< 1e-11`; 1D Laplacian modes vs
analytic `2 - 2*cos(pi/6)`. Gradient matches the analytic quadratic
within `1e-7`; BFGS reaches the quadratic minimiser (`|x-x*| < 1e-6`,
`f < 1e-12`) and Rosenbrock (`f < 1e-8`). Bounded E2 (EQ-09).

## Stochastic integrators (Euler-Maruyama / Milstein)

Module: [`crates/physis-equations/src/stochastic.rs`](../crates/physis-equations/src/stochastic.rs)
API: `euler_maruyama_step`, `milstein_step`, `simulate_euler_maruyama`,
`simulate_milstein`, `simulate_stochastic`.

Formulation: Ito SDEs `dx = f(t,x) dt + g(t,x) dW`, `g` an `n x n`
diffusion matrix. Euler-Maruyama allows full `g`; Milstein requires
diagonal `g` and adds `0.5 * g_ii * (dg_ii/dx_i) * ((dW_i)^2 - dt)`
(caller supplies `dg`). Gaussians come from Box-Muller over the shared
deterministic `physis_core::SimpleRng` (also re-exported as
`physis_runtime::SimpleRng`), so a fixed seed reproduces a path exactly.
On error the input state is left unchanged.

Limits: Milstein diagonal-only; no strong/weak order study is claimed;
`dg` is caller-supplied; statistical checks use Monte-Carlo tolerances
(see evidence). No `.phys` stochastic-law classification.

Evidence: same-seed paths are bit-identical and different seeds differ;
pure diffusion summed variance measured 2.917 vs exact 3 at `t=1`;
Ornstein-Uhlenbeck long-path variance 0.195 vs stationary 0.2133, and
200-path final mean/variance (-0.011 / 0.166 vs 0 / 0.2133) within the
test bands; GBM means for both methods within the asserted 15% band of
`exp(0.5)` (measured ~9% low on 400 seeded paths). These are seeded
functional/statistical checks, not an order study: E1 (EQ-10).

## Advanced time integration (BDF2 / velocity Verlet / RK45)

Module: [`crates/physis-discir/src/integrators.rs`](../crates/physis-discir/src/integrators.rs)
API: `bdf2_integrate`, `velocity_verlet_integrate`, `rk45_integrate`.

Formulation: fixed-step BDF2 (one implicit-Euler starter; Newton with
finite-difference Jacobian and Gaussian elimination, tolerance `1e-12`,
at most 50 iterations; L-stable for stiff decay). Velocity Verlet for
separable `x'' = a(x)` (symplectic). Adaptive Dormand-Prince RK45 with
RMS error control `atol + rtol*max(|y|, |y_new|)`, returning the final
state only (no dense output).

Limits: dense finite-difference Jacobians suit small systems. BDF2 is
fixed-step (no adaptivity or order switching); Verlet needs separable
conservative forces; RK45 has no dense output and caps total attempts.

Evidence: BDF2 decay error ratios per `dt` halving lie in (3, 5)
(measured order ~2.0); stiff manufactured solution error `< 1e-3` at
`t=2`; Verlet position error `< 0.02` at `t=10` with final energy error
below explicit Euler; RK45 decay error `< 1e-7` and oscillator error
`< 1e-4` at `t=20`. Bounded E2 (EQ-11).

## Implicit Newton-Krylov time integration (matrix-free BDF1/BDF2)

Module: [`implicit.rs`](../crates/physis-discir/src/implicit.rs)
API: `bdf1_integrate` / `bdf2_integrate` (Jacobian-free Newton-Krylov
over plain `Vec<f64>` states), `ImplicitConfig` tolerances/budgets,
`gmres_matvec` restarted GMRES over a matvec closure; errors
`ImplicitError::{NonConverged, DimensionMismatch, InvalidInput}`.

Formulation: each implicit step solves the BDF residual equation
(BDF1: `(y - y_curr)/dt - rhs(t_new, y) = 0`; BDF2:
`(3y - 4y_curr + y_prev)/(2 dt) - rhs(t_new, y) = 0`) by Newton
iteration. The correction equation `(alpha I - J_rhs) delta = -R(y)`
(`alpha = 1/dt` for BDF1, `3/(2 dt)` for BDF2) is solved inexactly by
restarted GMRES (modified Gram-Schmidt Arnoldi with one
reorthogonalisation pass, Givens rotations, Eisenstat-Walker forcing)
using only matrix-free forward-difference Jacobian-vector products
`J_R v = alpha v - (rhs(t_new, y + s v) - rhs(t_new, y))/s` with
`s = fd_step * size / ||v||`, where `size` is the largest norm among
`y`, `history/alpha` and `rhs/alpha` (`fd_step = 1e-7` default); no
Jacobian matrix is ever formed. A backtracking line search (up to 40
halvings) rejects corrections that fail to reduce the residual or
produce non-finite values. Convergence is declared on the largest
residual relative to the largest term of the equation, so a state that is
small in its units is solved as well as any other; every failure reports Newton,
Krylov and right-hand-side counts via `ImplicitError::NonConverged`.

Evidence (measured): on a linear BDF2 step the Newton-Krylov result
matches a direct dense solve to `6.128e-14` (3 Newton iterations, 4
Krylov iterations, 14 rhs evaluations); on a 50-step reaction-diffusion
problem the final state matches the dense-Jacobian `integrators` BDF2
reference to `1.064e-11` (max 5 Newton iterations per step, 482 total
Krylov iterations, 985 rhs evaluations); the stiff manufactured
solution `cos(2)` case gives error `6.292e-5` at `dt = 0.1` (asserted
`< 1e-3`); a blow-up ODE fails honestly with `NonConverged` naming the
counts. Bounded E2 (EQ-32).

Limits: fixed-step BDF1/BDF2 over caller-supplied right-hand sides on
`Vec<f64>` states; finite-difference Jacobian-vector products only (no
analytic Jacobians, no preconditioner beyond the Krylov solve itself),
no adaptive stepping. The dense finite-difference counterpart remains
`integrators::bdf2_integrate`; the two agree to Newton tolerance on the
same discrete equations.

## Reacting flow (pointer)

`physis-sim` carries a 1D planar premixed reacting-flow slice
(Strang splitting: diffusion / Arrhenius reaction / diffusion, flame
speed measured at ratio 0.829 of the thermal-theory estimate, asserted
in 0.75–0.90, heat-proxy drift 1.455e-11 over 100 steps, asserted
<= 1e-10); see [domains](domains.md#reacting-flow-reacting_flowrs-in-physis-sim)
and [`reacting_flow.rs`](../crates/physis-sim/src/reacting_flow.rs). It
is a `physis-sim` model using `physis-reaction` Arrhenius rates, not a
`physis-discir` flow-solver coupling. Bounded E2 (PM-28).

## Lattice Boltzmann (D2Q9 BGK)

Module: [`crates/physis-discir/src/lbm.rs`](../crates/physis-discir/src/lbm.rs)
API: `Lbm2d::new` (channel), `Lbm2d::new_periodic`, `equilibrium`,
`set_uniform`, `density`, `velocity`, `total_mass`, `step(force)`.

Formulation: D2Q9 BGK in lattice units (`dx = dt = 1`, `cs2 = 1/3`,
`nu = (tau - 1/2)/3`; weights 4/9, 1/9 x4, 1/36 x4). Streaming is periodic
in `x`; `new` adds solid rows top/bottom with halfway bounce-back (walls
at `j=0.5` and `j=ny-1.5`, separation `H = ny-2`). Body force uses the
forcing term of Guo, Zheng and Shi (2002), which adds exactly the force to
the momentum each step at any `tau`; reported velocity is the raw momentum
over density, without the half-force shift.

Limits: 2D rectangular channel/periodic lattices in lattice units at
low Mach number. No free surface, multiphase, thermal or non-rectangular
geometry. The bounce-back wall slips by `(16 (tau - 1/2)^2 - 3)/12` in units
of `F/(2 rho nu)`.

Evidence: equilibrium moments match density/momentum to `1e-13`;
uniform periodic flow is preserved; mass drift `< 1e-10` over 500 forced
steps; Poiseuille centreline measured 0.045250 vs analytic 0.045375
(-0.3%, `H=11`, `tau = 1`, `u_max = F*H^2/(8*rho*nu)`), and within `1e-3` of the
parabola with the slip above at `tau` 0.6, 1 and 2. Bounded E2 (EQ-12).

## Smoothed particle hydrodynamics (kernel density + heat diffusion)

Module: [`crates/physis-discir/src/sph.rs`](../crates/physis-discir/src/sph.rs)
API: `cubic_spline_kernel`, `cubic_spline_grad_factor`, `Sph2d` with
`density_summation`, `step`, `total_heat`, `mean_temperature`, `variance`.

Formulation: fixed particles (no advection in this module). 2D cubic-
spline (M4) kernel `W(r,h) = (10/(7*pi*h^2)) * f(r/h)`, support `r < 2h`,
integrating to one over the plane. Density by O(n^2) summation. Heat
diffusion is pairwise explicit exchange with symmetric weight
`w_ij = m * (-dW/dr_ij)`: each pair adds and subtracts the identical
`dt*kappa*w_ij*(T_j - T_i)`, so total heat is conserved exactly in exact
arithmetic; the caller owns the explicit-Euler stability limit (no
internal substepping). The usual SPH diffusion factorisation is folded
into the effective `kappa`, as the module doc states.

Limits: this is kernel/density/heat diffusion on fixed particles - no
momentum equation, pressure force, neighbour search, moving particles,
or free surface. Calling the row SPH hydrodynamics beyond that scope
would overclaim; the module is a kernel-layer slice.

Evidence: Simpson-integrated kernel normalisation 1.000000000000;
interior uniform-lattice density ratio 1.000862 vs `m/h^2` (+0.09%);
heat drift relative `1.2e-16` over many steps; temperatures relax to
the uniform mean (variance below `1e-8`). Functional/kernel-level
checks without a hydrodynamic PDE solution: E1 (EQ-13).

## RANS turbulence closures (Spalart-Allmaras and k-omega SST, library source terms)

Module: [`turbulence.rs`](../crates/physis-discir/src/turbulence.rs)
API: `SpalartAllmaras` and `KOomegaSst` closures over cell-centred
`Scalar2D` fields on `Grid2D`; `source_terms`, `production_terms`,
`diffusion_coeffs`, `eddy_viscosity` / `eddy_viscosity_at`, and
`eddy_viscosity_field` (SA and SST) returning the eddy-viscosity field
a caller feeds into its own viscosity/diffusivity field; explicit-Euler
steppers with upwind advection and face-averaged diffusion; errors
`TurbulenceError`. Standard published constants throughout (SA:
`cb1 = 0.1355`, `cb2 = 0.622`, `sigma = 2/3`, `cv1 = 7.1`, `cw2 = 0.3`,
`cw3 = 2`, `kappa = 0.41`; SST Wilcox-2006 inner/outer sets with Menter
F1/F2 blending and the Bradshaw limiter `nu_t <= k/omega`).

**Honest coupling boundary.** These are library source-term and
stepping components, **not a coupled RANS solve**: the momentum solver
in `flow` takes a single scalar kinematic viscosity and does not
consume a spatially varying eddy viscosity. Callers couple the models
by feeding `eddy_viscosity_field` into their own viscosity/diffusivity
field (for example the per-cell diffusivity of
`flux::AdvectionDiffusion`) and supplying strain/vorticity magnitude,
velocity and wall distance each step; computing the wall-distance field
and near-wall asymptotics beyond the stated wall conditions (zero
`nu_tilde` on a wall mask for SA; floors for `k`/`omega` on masked cells
for SST) are the caller's responsibility. Documented approximations: SA
diffusion neglects the `cb2 |grad nu_tilde|^2` term; the SST
cross-diffusion term `2 (1 - F1) sigma_w2 (1/omega) grad(k).grad(omega)`
is omitted (including its cap inside `arg1`). Stepping is explicit
Euler; the caller chooses a stable `dt` (the steppers reject
non-positive/non-finite or grid-mismatched input but do not substep).

Evidence: 13 in-module tests check SA `fv1` at `chi = 1` against the
analytic value, large-`chi` asymptote and positive production, the SA
modified strain through the buffer and log layers, an SST log layer that stays
steady on the inner constants, SST
`k/omega` eddy viscosity when unlimited, inner/outer blending limits,
the omega-source sign flip at the predicted equilibrium, uniform-field
step growth, wall pinning/floors, finite/bounded stepped fields,
input rejection and `eddy_viscosity_field` pointwise agreement. **E1
(EQ-31): source-term tests only — there is no coupled momentum solve and
no turbulence validation in this slice.** Next: a coupled flat-plate /
channel solve compared against the published-correlation datasets in
[validation](validation.md) (that solver-vs-dataset wiring is what would
raise the level; see the datasets section there).

## Sparse linear algebra and conditioning (CSR-PCG)

Module: [`crates/physis-discir/src/sparse.rs`](../crates/physis-discir/src/sparse.rs)
API: `CsrMatrix` (`new`, `from_dense`, `to_dense`, `identity`, `matvec`,
`try_matvec`, `diagonal`, `nnz`), `JacobiPreconditioner`/`apply_jacobi`,
`ssor_apply`, `pcg`, `poisson2d`, diagnostics `gershgorin_bounds`,
`is_diagonally_dominant`, `is_symmetric`, `frobenius_norm`.

Formulation: validated CSR storage (`row_ptr` length `nrows+1`, starting
at 0, non-decreasing, ending at `data.len()`; columns `< ncols`). PCG
solves SPD systems with a caller preconditioner closure; Jacobi and SSOR
preconditioners are provided (SSOR with `omega=1` reduces to the Jacobi
sweep structure used in the tests). Diagnostics are Gershgorin disc
enclosures, weak diagonal dominance as documented, symmetry, and the
Frobenius norm - a Gershgorin enclosure is a spectral bound, not a
condition-number estimate, and is labelled as such.

Limits: PCG requires an SPD matrix (the caller owns that obligation);
no direct solver, GMRES, or algebraic multigrid in this module
(algebraic multigrid is the separate `amg` module below; the discir
geometric-multigrid pressure path is separate again). Dense conversion
helpers suit modest sizes.

Evidence: matvec matches the dense definition to `1e-12` on a
fixed-seed rectangular matrix; dense round-trip, identity, and storage
rejection are asserted; Gershgorin enclosure for [[2,1],[1,2]] is
exactly [1, 3]; PCG with Jacobi recovers the Poisson solution (max
error `< 1e-9`); at tolerance `1e-10` on `poisson2d(16)`, SSOR takes 21
iterations vs 58 for Jacobi (= identity there, as the test explains).
Bounded E2 (EQ-14).
## Discontinuous Galerkin (1D nodal LGL periodic advection-diffusion)

Module: [`dg.rs`](../crates/physis-discir/src/dg.rs)
API: `Dg1d::new(n_elements, degree, length, speed)` (degree 1-4,
positive length; speed `a >= 0`), `with_diffusivity(nu)`, `set_initial`,
`step`/`run`/`run_until`, `stable_dt(cfl)`, `dt`, `nu`/`diffusivity`,
`solution`, `total_integral`, `l2_error`, `lgl_nodes`/`lgl_weights`.

Formulation: linear advection-diffusion `u_t + a*u_x = nu*u_xx` on a
periodic domain `[0, L]`, split into uniform elements of width
`h = L/n_elements`. The solution is nodal on Legendre-Gauss-Lobatto
points per element (computed numerically by Newton iteration on Legendre
polynomials, not tabulated); the semi-discrete scheme is the nodal weak
form with a diagonal (lumped) mass matrix from LGL quadrature and an
upwind numerical flux `a*u_upwind` at every interface, wrapping
periodically. Diffusion (`nu > 0`, via `with_diffusivity`) uses the
symmetric interior penalty Galerkin (**SIPG**) form: a volume term
`nu * integral(grad phi_i . grad u)` plus, at every interface, the
symmetrised average-flux terms and a penalty `-tau * jump` with
`tau = nu * sigma * degree^2 / h` (`DIFFUSION_PENALTY_SIGMA = 10`);
because LGL nodes include endpoints, interface traces are nodal
endpoint values. Speed `0` with `nu > 0` is the pure-diffusion path.
Time integration is classical RK4 with the combined step
`dt = min(CFL*h/(a*p^2), CFL*h^2/(nu*(p+1)^4))` (`CFL = 0.1`; each term
present only when its coefficient is positive) exposed by `stable_dt`.
For degree `p` and a smooth solution the advection L2 error is
`O(h^(p+1))` (RK4 adds `O(dt^4)`); the SIPG diffusion discretisation is
likewise consistent of high order for smooth solutions.

Limits: 1D periodic linear advection-diffusion, degrees 1-4, explicit
RK4 under the combined CFL above. No multi-dimensional, unstructured or
non-periodic elements in this library solver; compiler selection for
classified periodic pure-advection laws landed separately (see DG
advection routing in the equation compiler above). With `nu = 0` (the default)
the diffusion terms are skipped entirely, so the advection-only path
is **bitwise identical** to the pre-diffusion solver (asserted).

Evidence: degree-2 sine advection over one period gives L2 errors
`7.15e-3` / `8.37e-4` / `1.03e-4` at `N = 8/16/32` elements
(refinement ratios 8.5 and 8.2, measured order ~3 = `p+1`; the tests
assert the ratios exceed 3); degree 3 beats degree 1 by more than a
factor 5 at 16 elements; a constant state is preserved (also with
diffusion); the integral drift over one period is `2.2e-16` relative.
Pure diffusion (degree 2, `nu = 0.1`, sine mode to `t = 1`): relative
amplitude error `8.2e-5` at 16 elements (L2 `1.3e-6`), refinement ratio
`15.2` from 8 to 16 elements; an advection-diffusion travelling wave
at 32 elements matches to L2 `1.2e-6` at `t = 0.5`, and diffusive
energy is nonincreasing. Element/degree/time-step/diffusivity
validation, the combined `stable_dt`, and LGL node/weight checks
(weights sum to 2, analytic p2/p3 nodes) are asserted. Bounded E2 (EQ-20).

## Discontinuous Galerkin (2D tensor-product nodal LGL periodic advection-diffusion)

Module: [`dg2d.rs`](../crates/physis-discir/src/dg2d.rs)
API: `Dg2d::new(n_elements_x, n_elements_y, degree, length_x, length_y,
velocity, nu)` (degrees 1-3, positive lengths, finite velocity of either
sign, `nu >= 0`), `with_diffusivity(nu)`, `set_initial`,
`step`/`run`/`run_until`, `stable_dt(cfl)`, `solution`, `total_integral`,
`l2_error`, `lgl_nodes`/`lgl_weights`.

Formulation: linear advection-diffusion `u_t + a*u_x + b*u_y = nu*(u_xx +
u_yy)` on the periodic rectangle `[0, Lx] x [0, Ly]`, split into uniform
rectangular elements. The solution is nodal on the tensor product of
one-dimensional Legendre-Gauss-Lobatto node sets (`(p+1) x (p+1)` nodes per
element); the semi-discrete scheme is the nodal weak form with a diagonal
(lumped) mass matrix from tensor-product LGL quadrature and an upwind
numerical flux on every face, split by the sign of the normal velocity
component, wrapping periodically. Diffusion (`nu > 0`) uses the symmetric
interior penalty Galerkin (**SIPG**) form: a volume term
`nu * integral(grad phi . grad u)` per element plus symmetrised
average-flux face terms and penalties `tau_x = nu*sigma*p^2/hx`,
`tau_y = nu*sigma*p^2/hy` with `DIFFUSION_PENALTY_SIGMA = 10` (as in the 1D
solver); with `nu = 0` every diffusion term is skipped. Time integration
is classical RK4 with `dt = min(CFL*h/((|a|+|b|)*(p+1)^2),
CFL*h^2/(nu*(p+1)^4))` (`CFL = 0.1`, each term present only when its
coefficient is positive). For degree `p` and a smooth solution the
advection L2 error is `O(h^(p+1))`; the scheme conserves the total
integral on the periodic domain and preserves constant states.

**Duplicated LGL helpers.** The LGL helpers in `dg.rs`
(`legendre_and_derivative`, `lgl_nodes_weights`, `differentiation_matrix`)
are private to that module, so the minimal LGL computation (Legendre
recurrence, Newton iteration for interior nodes, barycentric
differentiation matrix, following the same formulas) is duplicated
locally in `dg2d.rs`. The duplication is documented at the top of the
module; sharing them would require widening the 1D module's private API.

Limits: 2D periodic linear advection-diffusion on uniform rectangles,
degrees 1-3, explicit RK4 under the combined CFL above. No unstructured
or non-periodic elements in this library solver (3D landed separately,
see the next section); compiler routing for classified laws is
documented above.

Evidence: degree-2 diagonal advection over one period gives L2 errors at
`ne = 6/12/24` elements per direction with refinement ratios 8.98 and
8.30 (measured order ~3 = `p+1`); pure diffusion matches the analytic
decay to relative error `1.3e-4`; an advection-diffusion travelling
decaying wave, integral conservation, constant-state preservation, and
`nu = 0` bitwise matching the advection-only path are asserted.
Bounded E2 (EQ-26).

## Discontinuous Galerkin (3D tensor-product nodal LGL periodic advection-diffusion; depth round 3)

Module: [`dg3d.rs`](../crates/physis-discir/src/dg3d.rs)
API: `Dg3d::new(nx, ny, nz, degree, lengths, velocity, nu)` (degrees 1-3), `with_diffusivity(nu)`, `set_initial`, `step`/`run`, `stable_dt(cfl)`, `solution`, `total_integral`, `l2_error`.

Formulation: linear advection-diffusion `u_t + a*u_x + b*u_y + c*u_z = nu*(u_xx+u_yy+u_zz)` on the periodic box `[0,Lx]x[0,Ly]x[0,Lz]`, uniform rectangular elements, tensor-product LGL nodes `(p+1)^3` per element, lumped tensor-product mass, upwind face fluxes split by the normal-velocity sign per face orientation, SIPG diffusion (`sigma=10`, combined advective/diffusive `stable_dt`, RK4; `nu=0` bitwise advection-only). LGL helpers are duplicated locally (the `dg.rs`/`dg2d.rs` ones are private), as in 2D.

Evidence: degree-2 **p2 errors 6.15e-2 / 1.61e-2 / 6.32e-3 at ne=4/6/8** elements per direction (ratios **3.8 / 2.55**, explained by `(8/6)^3` element-count scaling at fixed degree — not a claimed order breakpoint); **diffusion relative error 1.9e-3**; integral conserved, constant state preserved. Bounded E2 (EQ-27). Limits: 3D periodic linear advection-diffusion on uniform boxes only, degrees 1-3, explicit RK4; **still periodic-only, no limiters for shocks, no unstructured/non-periodic support** in this library solver; compiler routing covers only the classified periodic pure-advection laws (see above) and never selects the 3D solver.

## DG advection routing in the equation compiler

Classification: `AdvectionClassification` in
[`lib.rs`](../crates/physis-equations/src/lib.rs) (computed in
[`compile.rs`](../crates/physis-equations/src/compile.rs), executed in
[`runtime.rs`](../crates/physis-equations/src/runtime.rs)). Linear
advection laws with constant effective velocity on periodic grids are
classified and routed to the `physis-discir` DG solvers instead of the
finite-volume path, at degree 2, bitwise against a direct library
reference (asserted):

- `DgAdvection1d { velocity, axis }`: velocity parallel to one
  coordinate axis. Fibers along that axis decouple exactly for
  constant-coefficient periodic pure advection, and each fiber is
  advanced with one `Dg1d` solver (**fiber caveat: the language has no
  1D domain type — `Volume2D`/`Volume3D` only — so in practice this
  arises from single-axis velocity on 2D/3D periodic grids, one fiber
  per transverse cell line; a true 1D grid would have one fiber**).
  A negative velocity integrates the reflected fiber (element order
  reversed, results reversed back) because `Dg1d` requires a
  nonnegative speed.
- `DgAdvection2d { velocity }`: a 2D grid whose velocity has both
  components nonzero, advanced with one `Dg2d` solver. A 3D grid with
  two or three nonzero components is **not** classified (`None`, finite-
  volume path).

Cell values are LGL-weighted nodal averages over each element (the
same per-cell base state the finite-volume path starts from); the
nominal step is the solve block's fixed/maximum `dt` when set, else the
DG stable step, subdivided internally into DG stable substeps.
Diffusion-containing, source-bearing, non-periodic, masked,
multi-field, nonconstant-velocity and zero-velocity laws are not DG-
classified. **Initial-state overrides are rejected for DG-classified
programs** (as for elasticity dispatch), so chunked Session drivers
keep the direct `run` path authoritative for DG programs; use the
`physis-discir` DG library APIs directly for custom states. Bounded E2
(EQ-33; `classification` tests `dg1d_*`, `dg2d_*`,
`dg_dispatch_rejects_initial_overrides`).

## Fourier spectral methods (1D periodic)

Module: [`spectral.rs`](../crates/physis-discir/src/spectral.rs)
API: `SpectralSolver1d::new(n, length)` (`n` a nonzero power of two),
`derivative`, `laplacian`, `heat_step`, `advect`; `C64`, `fft`/`ifft`.

Formulation: `n` equally spaced points on a periodic domain of length
`L` (`dx = L/n`, endpoint not stored), a self-contained stdlib-only
radix-2 FFT, and pseudospectral multipliers in wavenumber
`k = 2*pi*q/L`. The Nyquist mode is treated per operator so real
results stay real: derivative zeroes it, laplacian applies `-k^2`,
heat applies the real integrating factor `exp(-nu*k^2*dt)`, and
advection applies `cos(k*a*dt)`. For smooth well-resolved fields its
coefficient is round-off, so these choices do not affect accuracy.

Limits (linear operators): 1D periodic smooth problems on power-of-two grids only; the provided operators are derivative/laplacian/linear heat/advection. Depth round 3 adds one nonlinear solver (next paragraph); there is still no general nonlinear spectral system, no multi-dimensional or non-periodic variant beyond Burgers, and no `.phys` spectral selection.

Evidence: derivative and laplacian of a sine mode are spectrally
accurate (max error `< 1e-10`, the derivative more than 100x below a
same-grid central finite difference); the heat integrating factor is
exact (relative error `< 1e-10` after 10 steps against the analytic
decay); advection by whole cells recovers the exact permutation
(`< 1e-12`) and a half-cell shift matches the analytic shift
(L2 `< 1e-8`). Bounded E2 (EQ-21).

**Nonlinear Burgers (depth round 3, EQ-28).** `SpectralSolver1d::burgers_integrate` integrates the periodic viscous Burgers equation `u_t + u*u_x = nu*u_xx` pseudo-spectrally with **2/3-rule dealiasing** (modes above two-thirds Nyquist zeroed in the nonlinear product), RK4 in time; `nonlinear_term` exposes the dealiased product. Evidence: **inviscid (`nu=0`) energy drift 3.46e-15** over the tested run (dealiased conservation at round-off), **linear-limit decay 4.95e-9** against the analytic viscous decay at small amplitude, and **viscous steepening measured** (asserted in the `burgers_tests` in `spectral.rs`). Bounded E2. Limits: 1D periodic Burgers only (general nonlinear systems remain), power-of-two grids, smooth solutions (no shock-capturing claim; the viscous term is the regularisation).

## PIC/FLIP particle-grid methods (2D MAC, incompressible projection on by default)

Module: [`picflip.rs`](../crates/physis-discir/src/picflip.rs)
API: `PicFlip2d::new(nx, ny, dx, particles, flip_alpha)` (projection
on), `PicFlip2d::with_projection(..., projection)`,
`set_projection_enabled`, `project_incompressible`, `divergence_l2`,
`Particle` (`position`, `velocity`), `step(dt)`,
`scatter_particles_to_grid`, `sample_velocity`,
`set_uniform_grid_velocity`, `set_face_velocities`,
`kinetic_energy_particles`/`positions`/`velocities`; public `gravity`
and `viscosity` fields, `flip_alpha` in `[0, 1]`, and
`projection_enabled`.

Formulation: a staggered MAC grid on `[0, nx*dx] x [0, ny*dx]` — `u`
on the `(nx+1)*ny` vertical faces, `v` on the `nx*(ny+1)` horizontal
faces. Each step scatters particle velocities to the grid by bilinear
PIC weights, applies the grid forces, **projects the face velocities
to discrete divergence-free form (on by default)**, blends the particle
update by `flip_alpha` (0 = pure PIC, particles take the interpolated
grid velocity; 1 = pure FLIP, particles keep their velocity plus the
interpolated grid-velocity change), then advects particles by RK2
midpoint through the new grid velocity, with a rectangular wall clamp.
Grid forces are gravity plus explicit viscosity diffusion only. The
projection solves a scaled cell-centred pressure Poisson equation
(5-point Laplacian, homogeneous Neumann conditions on all walls,
CG on the cell pressures after removing the right-hand-side mean —
the constant-pressure nullspace gauge) and corrects `u -= grad(phi)`;
it drives the cell divergence to its spatial mean (zero for
zero-net-boundary-flux fields such as uniform flow and the test
vortices), with density `1` and `dt/rho` absorbed into `phi`.

**Defaults and the old pipeline.** `PicFlip2d::new` enables the
projection; `with_projection(..., false)` (or
`set_projection_enabled(false)`) reproduces the previous unprojected
pipeline exactly. There is still no density/pressure equation of
state and no solid geometry beyond the rectangular
domain walls (opt-in multiphase/CSF physics landed in depth round 3; no sharp interface); particles are equal-weight unit-mass tracers and density
is not tracked. Each step the velocity through the domain walls is set to
zero before the projection, so the box is closed.

**Free-surface pressure (opt-in, off by default).**
`with_free_surface(..., true)` / `set_free_surface(true)` restricts the
pressure solve to liquid cells (cells containing at least one particle):
liquid-liquid faces keep the standard 5-point stencil, domain walls keep
homogeneous Neumann conditions, and a liquid cell next to an air cell (a
free-surface cell, `is_free_surface_cell`) gets a homogeneous Dirichlet
condition `phi = 0` on the shared face half a cell from the cell centre
(air-side ghost pressure `-phi_liquid`, so that face contributes
coefficient `2` to the diagonal and a face gradient of `-2*phi/dx`; air
cells carry no pressure unknown and air-air faces are not corrected).
Unknowns are packed over liquid cells only and solved by CG with the
default solve tolerance; with any Dirichlet face present the packed
system is non-singular, so no mean subtraction is applied (mean
subtraction is kept only for the fully-liquid Neumann case, which then
is identical to the default operator). With free-surface mode disabled
the pressure path is unchanged. There is no tracked sharp interface: "air" is simply the absence of particles and the Dirichlet face is a modelling choice for the free surface. (Depth round 3 adds the opt-in multiphase/CSF physics below; sharp-interface/VOF/level-set tracking remains absent.)

**Vorticity confinement (opt-in, off by default).**
`set_vorticity_confinement(epsilon)` with `epsilon > 0` (default `0`,
off) adds the Fedkiw et al. force `f = epsilon*h*(N x omega)` with
`h = dx`, `N = grad|omega|/|grad|omega||`, `omega = (0, 0, omega_z)`, i.e.
`f = epsilon*h*omega*(N_y, -N_x)`: along `N` rotated by the sign of
`omega`, perpendicular to `grad|omega|`, feeding energy back into vortices
instead of letting numerical dissipation remove it. It is applied after
the other grid forces and before the pressure projection (which then
removes any divergence it introduces). Evidence: in the gentle-vortex
fixture (blend 0.5, 300 steps) confinement at `epsilon = 2` retains
measured ~25x the unconfined retained kinetic energy (~46% of
initial, so no net energy gain at that strength; the test asserts
confined > 1.2x unconfined and confined < initial) — a flipped sign would
dissipate faster than baseline, so the measurement also verifies the
Fedkiw sign. Free-surface evidence: a static pool stays bounded and a
sloshing tank rises and stays bounded under the packed Dirichlet-half-cell
solve (in-module tests).

**Multiphase + CSF surface tension (opt-in, depth round 3).** Off by default (`multiphase=false`, `surface_tension=0`); the default pipeline is unchanged when disabled. `set_multiphase(true)` makes the variable-density projection use **harmonic face densities** `rho_face = 2*rho_L*rho_R/(rho_L+rho_R)` from the per-particle phase/density field (`set_particle_phases`, `set_phase_densities`, `density_field`), i.e. the pressure Poisson face coefficient is `dt/rho_face` with the harmonic mean — the correct averaging for a discontinuous density across a face. `set_surface_tension(sigma)` with finite positive `sigma` auto-enables multiphase and adds the **continuum-surface-force (CSF, Brackbill) force** `F = sigma * kappa * grad(alpha)` from the phase-indicator gradient, with the **sign convention documented in the module**: curvature `kappa = -div(n_hat)`, `n_hat = grad(alpha)/|grad(alpha)|` pointing into the `alpha=1` phase, force `sigma*kappa*grad(alpha)` added before projection — so a droplet pulls inward (pressure jump `p_in - p_out = sigma*kappa > 0`, verified below). Evidence: a static droplet's **measured Young-Laplace pressure jump 0.948 vs `sigma/R = 1.0`** (ratio asserted within 25%); variable-density projection keeps divergence behaviour on the tested fields. Bounded E1 (EQ-22, updated; qualitative multiphase checks, not interface-accuracy order).

**Hydrostatic balance.** Water at rest stays at rest under gravity for 3 s, both in a free-surface pool and in a completely filled tank (particles move less than `1e-3` m).

Evidence (qualitative/functional): a steady Taylor-Green cell in a closed
box keeps its particle velocities to 6% after one time unit at 32 cells and
3.5% at 64 for FLIP, and to 21% and 11% for the more dissipative PIC; uniform
translation, run without the projection because a closed box admits no uniform
flow, is exact for both pure PIC and pure FLIP; a strongly divergent sinusoidal face
field drops in divergence L2 from ~44 to ~`4e-13` in one projected step
(asserted as a >100x reduction); free fall in free-surface mode reaches a mean
`vy` within 15% of `-9.81` after 1 s; in the gentle vortex over 300
steps FLIP retains far more kinetic energy than PIC (asserted as
FLIP > 1.5x PIC, with FLIP within 5% of its initial energy), and at five
times that amplitude FLIP keeps its energy to 5% with and without the
projection. E1 (EQ-22): the energy ordering, the
fall/translation checks, and divergence reduction on the tested fields
only, never a general incompressible-flow accuracy claim.

## Algebraic multigrid (smoothed aggregation, SPD)

Module: [`amg.rs`](../crates/physis-discir/src/amg.rs) (on the CSR
storage of EQ-14)
API: `build_hierarchy(a, max_levels, min_coarse_size)`, `AmgHierarchy`
(`levels`, `sizes()`), `vcycle`, `solve_amg(a, b, tol, max_cycles)`,
`jacobi_sweep` (standalone smoother), `AmgResult`; robustness builders
and Krylov solvers: `poisson2d_aniso(n, epsilon)`,
`convection_diffusion_2d(n, eps_diffusion, velocity)`, `gmres_solve`,
`solve_amg_preconditioned_gmres`.

Formulation: smoothed-aggregation AMG for SPD systems. Strong
connections use threshold `theta = 0.25` (off-diagonal at least a
quarter of the row's largest off-diagonal); greedy deterministic
aggregation (seed = first unaggregated row, absorbs strong neighbours,
maximum aggregate size 9). The tentative piecewise-constant prolongator
is smoothed by one damped-Jacobi step `P = (I - omega*D^-1*A) P_tent`
with `omega = 4/(3*rho)` (`rho` from 10 power iterations on `D^-1*A`
with a row-sum safeguard); coarse operators are Galerkin
`A_c = P^T*A*P` with restriction `R = P^T`. V-cycles pre-smooth with
forward sweeps and post-smooth with backward sweeps; the coarsest level
is solved exactly by dense Gaussian elimination.

**Smoother deviation (measured, not assumed).** The V-cycle smoother is
Gauss-Seidel (3 forward + 3 backward sweeps in `solve_amg`), not
weighted Jacobi: in testing, weighted Jacobi at weight 0.8 on a pure
smooth-mode right-hand side **amplified** the residual on the first
V-cycle, where Gauss-Seidel's sawtooth damping works. `jacobi_sweep`
remains the public standalone damped-Jacobi smoother and is exercised
directly (it reduces the residual as a smoother); it is just not what
the V-cycle uses.

Limits: the V-cycle `solve_amg` path remains for SPD square CSR systems
(the caller owns the SPD obligation, as for PCG); the dense coarsest
solve suits the small coarsest levels the stopping rules produce.
Anisotropic and nonsymmetric robustness is now exercised at library
level through the builders/solvers above (see Evidence): anisotropic
Poisson semicoarsens along the strong direction, restarted GMRES
(modified Gram-Schmidt Arnoldi, Givens rotations) handles the
nonsymmetric convection-diffusion operator, and one fixed V-cycle as a
right preconditioner (fixed smoothing counts make it a fixed linear
operator, so no flexible outer iteration is needed) accelerates it.
No indefinite-system claim is made, stationary AMG iteration can diverge on high-Peclet nonsymmetric operators (AMG/ILU are claimed there only as GMRES preconditioners — see Robustness round 2), no claim beyond the tested nonsymmetric classes, and there is no `.phys` multigrid selection — these are library solvers.

**Robustness round 2 (depth round 3).** (a) *Rotated anisotropy:* `poisson2d_aniso_rotated(n, epsilon, theta)` builds `-div(K grad u)` with a rotated tensor `K`; its **9-point stencil is exactly symmetric** (asserted) — exercising AMG off the axis-aligned semicoarsening path. (b) *Anonymised strength symmetrisation fix:* strength connections are symmetrised before aggregation, fixing a case where the row-wise test admitted one-directional strong connections and stalled coarsening on anonymised (permuted/rotated) inputs; strict hierarchy decrease is asserted on the rotated operator. (c) *ILU(0):* `ilu0_preconditioner` / `solve_ilu0_preconditioned_gmres` — **exact on tridiagonal systems (residual 1.9e-15)**, since ILU(0) of a tridiagonal matrix is the exact LU factorisation in the same pattern. (d) *Stationary-AMG divergence honesty:* on a high-Peclet convection-diffusion operator the **stationary AMG V-cycle iteration diverges** (documented and asserted as a divergence witness) — AMG is claimed there only as a *preconditioner*: **AMG-GMRES 6 iterations vs plain GMRES 99**, and **ILU-GMRES 7**, at the tested tolerance. No robustness beyond the tested operator classes is claimed.

Evidence: the 1D Poisson hierarchy decreases strictly and a V-cycle
contracts the residual geometrically (measured mean factor ~0.237 per
cycle on `poisson1d(64)`; the test asserts < 0.35 over 8 cycles with
every cycle < 0.5) and recovers the sine mode to `1e-8`; on 2D
`poisson2d(16)` AMG reaches relative tolerance `1e-9` in 8 cycles
where unpreconditioned CG needs 53 iterations (the test asserts at
most a third as many AMG cycles as CG iterations). Robustness:
anisotropic `poisson2d_aniso(16, eps=0.01)` is **faster** than the
isotropic case — measured 7 cycles at mean V-cycle factor 0.032 to
`1e-10` (vs 10 cycles / 0.085 at `eps=1`), because the relative strength
test rejects the weak y-couplings and aggregation semicoarsens along
x; on the nonsymmetric upwind convection-diffusion operator
(`convection_diffusion_2d(16, 0.05, [1.0, 0.3])`, tol `1e-9`) plain
restarted GMRES(30) takes 75 iterations where AMG-preconditioned
GMRES(30) takes 6 (asserted at most a third, bounds with ~2x margin),
and likewise on anisotropic Poisson at tol `1e-10` (105 plain vs 6
preconditioned). Bounded E2 (EQ-23).

## Homogenisation, POD and model selection (pointers)

Three library-level multiscale pieces live outside `physis-equations`
and `physis-discir`; they are recorded here as pointers (the
detail lives in their module docs) because they consume the
numerics above:

- **Laminate homogenisation bounds** (`physis_scale::homogenization`):
  a layered composite's effective conductivity is the
  thickness-weighted arithmetic mean parallel to the layers and the
  harmonic mean across them — exact closed forms, checked to `1e-12`
  against hand values (e.g. equal layers `k = 1, 3` give parallel
  2.0, series 1.5). `effective_conductivity_2d` solves the same
  physics numerically on a cell-centred grid (harmonic face
  conductivities, Dirichlet left/right, insulated top/bottom) and
  reproduces the laminate identities to rounding at any contrast, because
  the cells are eliminated exactly instead of iterated. Evidence:
  bounded E2 (EQ-17) for the laminate identities; the 2D cell problem
  is a solver check, not a general homogenisation theory.
- **Proper orthogonal decomposition** (`physis_scale::pod`, method of
  snapshots): covariance `C = (1/m) S^T S` over a snapshot ensemble,
  eigendecomposed with the dense Jacobi solver
  (`physis_equations::eigen::symmetric_eigen`, EQ-09) — no new
  eigensolver. Modes are renormalised and sign-fixed; projection /
  reconstruction and the `energy_captured` truncation fraction are
  the evaluated quantities, with an exactly rank-1 ensemble reporting
  rank 1 even at requested energy fraction 1 (relative eigenvalue
  floor `1e-12`).
- **Surrogate fidelity selection** (`physis_surrogate::selection`):
  the pure policy that picks the next step's fidelity
  (`Fidelity::Surrogate` vs `Fidelity::Fvm`) from three observations
  — in-regime (always FVM outside), last-step relative error vs the
  caller's bound (inclusive), and a three-consecutive-over-bound
  hysteresis before falling back inside the regime. The full truth
  table, including the non-finite-observation reading, is in the
  module doc; the runtime that feeds it observations is the
  `physis run` surrogate path, not this policy module.

## Reproduce

```sh
cargo test --locked -p physis-equations --lib dae -- --nocapture
cargo test --locked -p physis-equations --test classification -- --nocapture
cargo test --locked -p physis-equations --lib tensor -- --nocapture
cargo test --locked -p physis-equations --lib fem -- --nocapture
cargo test --locked -p physis-runtime --test session_loop -- --nocapture
cargo test --locked -p physis-discir --lib integrators -- --nocapture
cargo test --locked -p physis-discir --lib sparse -- --nocapture
cargo test --locked -p physis-discir --lib dg -- --nocapture
cargo test --locked -p physis-discir --lib dg2d -- --nocapture
cargo test --locked -p physis-discir --lib dg3d -- --nocapture
cargo test --locked -p physis-equations --lib fem_elastic_p2 -- --nocapture
cargo test --locked -p physis-equations --lib fem_p2 -- --nocapture
cargo test --locked -p physis-cli --test classification_cli -- --nocapture
cargo test --locked -p physis-discir --lib spectral -- --nocapture
cargo test --locked -p physis-discir --lib picflip -- --nocapture
cargo test --locked -p physis-discir --lib amg -- --nocapture
```

Measured values quoted above (`eprintln!`/`println!` output in the
tensor, fem, lbm, sph, sparse, dg and amg tests) appear with
`--nocapture`.

See also: [capability matrix](capability-matrix.md),
[evidence registry](evidence/README.md),
[equations](equations.md) (the `.phys` equation compiler, a separate
path from these library modules), and the
[scientific roadmap](scientific-roadmap.md) Phases 2-3.
