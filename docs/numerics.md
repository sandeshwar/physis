# Numerics library modules (Wave 3)

This page documents the library-level numerical modules added in Wave 3
(roadmap Phases 2-3): DAE integration, tensor elasticity, weak-form finite
elements, eigenproblems and optimisation, stochastic integrators, advanced
time integrators, lattice Boltzmann, smoothed-particle kernel diffusion,
and CSR sparse linear algebra. Each section gives the formulation, the
Rust API surface, applicability limits, and the measured evidence in the
module tests (inline tests in the linked source files, run with
`cargo test --locked -p physis-equations` / `-p physis-discir`).

**Honest scope.** These are ordinary Rust library APIs in
`physis-equations` and `physis-discir`. They are **not** new `.phys`
language syntax: no parser, checker, or lowering classification accepts a
DAE constraint, a tensor law, a weak form, an LBM/SPH discretisation, or
a stochastic law from a `.phys` file today. A caller writes closures or
constructs the types below directly. Evidence levels per module are in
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

## Lattice Boltzmann (D2Q9 BGK)

Module: [`crates/physis-discir/src/lbm.rs`](../crates/physis-discir/src/lbm.rs)  
API: `Lbm2d::new` (channel), `Lbm2d::new_periodic`, `equilibrium`,
`set_uniform`, `density`, `velocity`, `total_mass`, `step(force)`.

Formulation: D2Q9 BGK in lattice units (`dx = dt = 1`, `cs2 = 1/3`,
`nu = (tau - 1/2)/3`; weights 4/9, 1/9 x4, 1/36 x4). Streaming is periodic
in `x`; `new` adds solid rows top/bottom with halfway bounce-back (walls
at `j=0.5` and `j=ny-1.5`, separation `H = ny-2`). Body force uses a
Guo-lite velocity shift (`u + force*dt/rho` in the equilibrium, `dt=1`);
reported velocity is the raw momentum over density. The module doc is
explicit that Guo-lite forcing is not a second-order forcing scheme at
large force.

Limits: 2D rectangular channel/periodic lattices in lattice units at
low Mach number. No free surface, multiphase, thermal or non-rectangular
geometry; forcing accuracy is limited as stated above.

Evidence: equilibrium moments match density/momentum to `1e-13`;
uniform periodic flow is preserved; mass drift `< 1e-10` over 500 forced
steps; Poiseuille centreline measured 0.045250 vs analytic 0.045375
(-0.3%, `H=11`, `u_max = F*H^2/(8*rho*nu)`). Bounded E2 (EQ-12).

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
no direct solver, GMRES, or algebraic multigrid in this module (the
discir multigrid pressure path is separate). Dense conversion helpers
suit modest sizes.

Evidence: matvec matches the dense definition to `1e-12` on a
fixed-seed rectangular matrix; dense round-trip, identity, and storage
rejection are asserted; Gershgorin enclosure for [[2,1],[1,2]] is
exactly [1, 3]; PCG with Jacobi recovers the Poisson solution (max
error `< 1e-9`); at tolerance `1e-10` on `poisson2d(16)`, SSOR takes 21
iterations vs 58 for Jacobi (= identity there, as the test explains).
Bounded E2 (EQ-14).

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
  reproduces the laminate identities to solver tolerance. Evidence:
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
cargo test --locked -p physis-equations --lib tensor -- --nocapture
cargo test --locked -p physis-equations --lib fem -- --nocapture
cargo test --locked -p physis-discir --lib integrators -- --nocapture
cargo test --locked -p physis-discir --lib sparse -- --nocapture
```

Measured values quoted above (`eprintln!` output in the tensor, fem,
lbm, sph, and sparse tests) appear with `--nocapture`.

See also: [capability matrix](capability-matrix.md),
[evidence registry](evidence/README.md),
[equations](equations.md) (the `.phys` equation compiler, a separate
path from these library modules), and the
[scientific roadmap](scientific-roadmap.md) Phases 2-3.
