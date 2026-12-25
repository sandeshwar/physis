# 0010: Renormalisation — coarse laws from fine structure, on demand

## Context

Blueprint §7.2 makes renormalisation the load-bearing idea of a universe-scale
runtime: macroscopic laws run globally at negligible cost, and wherever an
event or an observer demands finer truth the runtime *zooms down*, feeds the
aggregate flux of the fine region back to the macro scale, and *collapses the
patch back into an effective law* once equilibrium returns. §6.3 supplies the
hierarchy that makes this affordable: sparse, Morton-keyed bricks that can be
allocated one level at a time.

`physis-space` already provides that hierarchy (ADR 0007) but has no notion of
an effective coefficient, and `physis-discir` solves a single-scale problem.
Nothing in the workspace answers the question renormalisation actually asks:
*given `k(x)` on a block, what single tensor reproduces the flux the block
carries, and how far can that tensor be trusted?*

This slice must be correct and measurable on the CPU before any GPU binding,
and it must be honest about a failure mode that the literature loves to hide:
a method that returns a coefficient outside the arithmetic/harmonic bounds is
wrong, and a test should say so rather than quietly averaging it away.

Per ADR 0004 the stage gets its own crate with no third-party dependencies.
Only the standard library is used, `unsafe` stays forbidden by the workspace
lints, and `physis-space` is the one workspace dependency — the patch storage
is the existing tile hierarchy, not a new one.

## Decision

`crates/physis-scale` has six modules:

| Module | Responsibility |
| --- | --- |
| `field` | `FineField`: cell-centred `k(x)` on a uniform lattice, laminates, periodic lognormal generator, bilinear refinement |
| `linalg` | Jacobi-preconditioned matrix-free conjugate gradients |
| `tensor` | symmetric 2x2 tensor helpers and the arithmetic/harmonic `Bounds` |
| `cell` | the two periodic cell problems, `EffectiveMedium`, and the flux residual |
| `grid` | steady diffusion with per-cell tensors, `Sides`/`Edge` boundary conditions |
| `zoom` | `Model`, `Patch`, the two-way exchange, retirement and its report |

### Effective coefficients from local structure

For a unit periodic cell `Y` the homogenised tensor comes from two cell
problems: find `chi_i`, periodic and zero-mean, with `div(k (e_i + grad chi_i))
= 0`. The tensor and the mean fine flux are

```text
K_ij = <k (e_i + grad chi_i) . e_j>,    F_i = <k (e_i + grad chi_i)>
```

`EffectiveMedium` returns both. The tensor is symmetrised and the raw
asymmetry is reported; `flux_residual` measures how far `K e_i` is from the
measured `F_i`, so the tensor cannot silently drift away from the flux it
claims to reproduce.

The discretisation is the two-point finite-volume operator on the periodic
lattice with **harmonic face conductivities**. That choice is not incidental:
it is what makes laminates exact rather than merely accurate. For layers
normal to `x` the discrete flux is constant through every face, so `K_xx` is
the harmonic (series) mean of the cell values; for layers parallel to `x` the
fluctuation vanishes and `K_xx` is the arithmetic (parallel) mean. The cell
problem is solved to a relative residual of `1e-14`; a stagnation is returned
as an error instead of a wrong number.

### Bounds for honesty

`Bounds::of(field)` carries the Voigt (arithmetic) and Reuss (harmonic) means.
`Bounds::check` tests the **eigenvalues** of a tensor, not its diagonal, and
its error message says that an out-of-range value is an upscaling bug rather
than an unusual medium. The test suite exercises the failure path on purpose
(an over-large isotropic tensor and a sheared one whose second eigenvalue
leaves the range).

### Coarse solve

`grid::Steady` solves `-div(K grad u) = 0` on a cell-centred lattice with
one tensor per cell. The functional is the flux energy
`1/2 sum_faces T (u_R - u_L)^2` with `T = harmonic(K_1, K_2)` on interior
faces and a half-cell tie `2 K` on Dirichlet faces. Three things follow:

- The same scheme is used for the fine reference, the coarse model and the
  zoom patches, so reported differences are differences of the *coefficient
  model* and not of the discretisation.
- A uniform medium gives `u = x` exactly (`< 1e-9` pointwise).
- Only the normal components of a tensor enter the flux. A cell-centred
  *diamond* gradient was implemented first and rejected: a reflected ghost
  makes the boundary cells blind to odd modes, the energy is not coercive and
  CG diverges. Full-tensor (MPFA) fluxes are deferred.

Two bugs found while building this are worth recording because they are the
kind that produce plausible-looking but wrong numbers:

1. The affine split of a quadratic functional must be the **difference of two
   gradient evaluations**, not a single linearised pass; the latter silently
   drops the cross terms.
2. The east and north Dirichlet ties reused the west/south cell's
   conductivity. That biases every wall cell and, in a laminate, destroys the
   exactness of the series mean. Both are pinned by tests now.

### On-demand zoom

`zoom::Model` holds a fine field, its coarse partition (`ratio x ratio` fine
cells per coarse cell) and the periodic tensor of every block.

- `Patch` lives on **one `physis_space` tile**: ratio 8 is level 0, ratio 16
  is level 1, and the tile is allocated lazily (`Space::alloc`), so a zoom
  costs exactly the cells it touches and no more.
- A zoomed cell's patch solves the **true `k(x)`** with Dirichlet walls taken
  from the cell's local affine macro model `u_c + grad . (x - x_c)`. Driving
  the patch with the affine model, instead of a bilinear interpolation of the
  coarse cells, keeps the macro curvature out of the cell problem: the patch
  then answers the question upscaling asks (what does this block do under a
  uniform gradient?) and the fitted tensor is a material property rather than
  an artefact of where the cell sits.
- The patch's **volume-averaged flux and gradient** are accumulated with the
  same conservative face fluxes the patch solves with, and the updated tensor
  is `flux / gradient` per axis. That is the transmissibility-weighted mean
  conductivity of the block, the same definition the periodic cell problem
  uses, and it is why the estimator stays inside the bounds instead of
  chattering against them.
- The fitted tensor is clamped to the cell's own arithmetic/harmonic bounds,
  fed back into the coarse solve, and the loop repeats at relaxation 0.5
  until the largest relative tensor change is below `1e-12` or the round cap
  is hit (`ZoomReport::converged` says which).
- **Retirement**: a patch whose *sub-grid structure* -- the deviation of the
  true patch solution from a patch solved with the current effective tensor
  under identical walls, in units of one macro cell width -- falls below
  `gradient_tol` retires. The cell reverts to its periodic tensor and leaves
  the zoom set. A uniform block measures exactly zero and retires on its
  first round.

`ZoomReport` reports `zoom_steps` (patch solves), `rounds`, per-cell records,
and two different continuity numbers, because one number would hide the
interesting part:

- `flux_continuity` -- the largest **change** of the aggregated boundary flux
  over the last coupling round, relative to the flux scale. This is the flux
  jump across the patch boundary once the exchange has settled; it is a
  measurement, and it is `O(1)` if the loop has not converged.
- `flux_mismatch` (per cell) -- the part of the patch's **boundary** flux that
  the diagonal coarse tensor cannot reproduce. This is not a convergence
  error; it is the physical fact that a heterogeneous block concentrates flux
  at its edges, so its face flux is not the volume-averaged flux. It is
  reported (mean `0.31`, worst `0.62` at ratio 8, sigma 1) and is the hook for
  the deferred flux-conservative coupling.

## What is exact and what is approximate

**Exact (to roundoff, and asserted as identities).**

- Laminates: parallel layers give the arithmetic mean, series layers the
  harmonic mean. Measured relative error `0` to `1.3e-15`, not `1e-2`.
- The upscaled tensor reproduces the mean fine flux: `|K e_i - F_i| / |K| <
  4e-16` on every case tested.
- A uniform medium solved on the coarse mesh is the exact linear profile.
- Total mass/flux balance of the steady solve: the TPFA functional is
  conservative by construction, and the zoom exchange converges to a fixed
  point whose residual flux change is `4e-14`.

**Approximate (and measured).**

- The effective tensor is a *first-order* homogenisation: it assumes the
  block is periodic and that the macro gradient is locally constant. A random
  lognormal field is neither, so the coarse solution is close to, not equal
  to, the fine one.
- The coarse lattice is diagonal: cross-diffusion (`K_xy`) is measured and
  reported but not used in the flux.
- The zoom's tensor is a **Dirichlet** upscaling. It differs from the periodic
  tensor (the Dirichlet problem ties the boundary, the periodic one lets the
  corrector move), so a zoomed run is a genuinely different model, not a
  refinement of the same one. It improves the coarse solution on the
  heterogeneous fixture (`1.22e-1 -> 1.16e-1`) but is not guaranteed to.
- Steady state only. The runtime loop is an alternating fixed point, not a
  transient integrator.

## Measured results

`cargo test -p physis-scale` (12 integration tests plus a doctest), Apple M4
Max, `rustc` 1.95.0. Unoptimised debug build; the numbers are asserted by the
test whose name states the bound.

| Acceptance test | Measured |
| --- | --- |
| Parallel laminate, `K_xx` vs arithmetic mean (bound `1e-10`) | relative error **0** |
| Parallel laminate, `K_yy` vs harmonic mean | **1.11e-15** |
| Series laminate, `K_xx` vs harmonic mean | **1.25e-15** |
| Series laminate, `K_yy` vs arithmetic mean | **0** |
| Lognormal, 5 fields (`sigma` up to 2), eigenvalues inside the bounds | closest margin **8.0e-2** of the harmonic mean; asymmetry **<= 7.3e-16**; flux residual **<= 3.7e-16** |
| Coarse solve on a uniform medium | pointwise `< 1e-9`, L2 `< 1e-10` |
| L2 vs fine solution, scale ratio `H/l = 4` | **3.015e-2** |
| L2 vs fine solution, scale ratio `H/l = 16` | **1.236e-2** |
| Same medium, coarse mesh ratio 4 -> 16 | **6.79e-3 -> 4.86e-2** (reported; see consequences) |
| Zoom, 64 cells, ratio 8, `sigma = 1`, 44 rounds | **2816** patch solves, flux continuity **3.84e-14**, converged |
| Zoom, ratio 16, `sigma = 1.5`, 752 steps | coarse-vs-zoom difference **3.58%**, L2 **1.223e-1 -> 1.157e-1**, continuity **3.638e-14** |
| Retirement | uniform block: 1 step, sub-grid gradient **0**, reverts to the periodic tensor; channel block: 36 steps, stays zoomed |

The L2 row deserves a sentence. The two "scale ratio" numbers hold the macro
grid fixed (16x16) and the fine sampling fixed (256x256), and grow the ratio
of coarse cell to correlation length from 4 to 16. That is the renormalisation
statement: more separation, better coarse law. The inverse direction is
measured too and reported rather than hidden: with one fixed medium and a
coarser macro mesh (`4x4` cells instead of `64x64`), the pointwise error
*grows* (`6.8e-3 -> 4.9e-2`). A coarse cell larger than the microstructure
cannot represent the detail the fine reference carries; what improves with
separation is the coefficient, not the ability to resolve a field that varies
faster than the mesh. Any claim that the L2 error shrinks as the *grid* gets
coarser would be false, and the test suite says so.

## Consequences

- A runtime that wants this in its solver needs four things and nothing more:
  a `FineField` per active region, `cell::upscale` for the baseline law,
  `Model::zoom` invoked on the cells an event or observer flags, and
  `Model::solve` on the resulting tensors. The exchange is a pure function of
  the fine sample; there is no hidden state.
- The zoom's contract is *local*: it never touches cells that are not in its
  demand list, so an event-driven scheduler can run several disjoint zoom
  sessions independently and only pay for the patches.
- `Patch` uses `physis_space` tiles exactly as a GPU backend would: one tile
  per patch, no overlapping bricks, keys from `Space::key_of`/`Space::local`.
  A device kernel can reproduce the patch solve and hand back the same four
  face fluxes.
- The bound check is a **runtime invariant** as well as a test: a surrogate,
  a coarse solve or an upscaled table that returns outside the bounds can be
  rejected at the seam instead of poisoning the macro state.
- Two continuity numbers are reported because they answer different questions
  ("has the exchange settled?" and "how well does a diagonal law represent the
  block?"). Collapsing them into one number is how a coupling silently
  becomes a no-op.

## Alternatives rejected

- **Diamond (cell-centred full-tensor) gradient energy.** Symmetric and
  attractive on paper, but the reflected ghost at a Dirichlet face makes the
  energy non-coercive: a checkerboard null mode exists, CG diverges, and a
  3-cell test returns `[0, 2/3, 2/3]` instead of the linear profile. The
  two-point energy is conservative, coercive and exact for laminates.
- **Neumann patch calibration.** The Neumann response is biased low, the
  Dirichlet response high; neither is the periodic tensor. The Dirichlet
  variant was kept because it shares the macro boundary data that the runtime
  actually has, and its bias is now part of the reported error rather than an
  assumption.
- **Per-cell tensors only (no zoom).** Cheap and surprisingly accurate when
  `H ~ ell`, but it is the macro law extrapolated, not verified against the
  true medium. The zoom exists so that the *truth* can override the law where
  it matters.
- **Global homogenised tensor only.** Loses the local response entirely: on
  the same `128x128` field it is 25x worse than per-cell upscaling
  (`1.70e-1` vs `6.8e-3` at ratio 4), because a single tensor cannot follow a
  heterogeneous medium.
- **Building a second sparse store for patches.** The task's premise is to
  reuse `physis_space`; a private grid would duplicate the key algebra and the
  halo rules and drift from the hierarchy the runtime uses.
- **`ndarray`/`nalgebra` for the 2x2 tensors and the solves.** A 2x2 tensor,
  a 5-point stencil and 60 lines of CG do not justify a dependency tree in a
  crate whose point is to make the *contract* checkable.

## Deferred

- **Non-periodic cell problems.** The block is treated as one periodic cell.
  Oversampled (larger-than-cell) blocks and genuine Dirichlet/Neumann
  cell problems with their own bounds are the next accuracy step; the zoom's
  Dirichlet estimator is the first instance and is already implemented.
- **Upscaling to 3D.** The tensor, the cell problem and the lattice are 2D
  only. The 3x3 generalisation changes the arithmetic, not the contract.
- **GPU patches.** The patch solve is a matrix-free CG on one tile; it is
  already shaped like a device kernel but has no wgpu binding.
- **Operator learning.** The blueprint's PINO/FNO surrogate would replace
  `cell::upscale` with a learned map. The bounds check is the acceptance gate
  it would have to satisfy, so this crate provides the gate before the model.
- **Flux-conservative coupling.** Feeding the patch's per-face flux into the
  coarse solve (a transmissibility override, or a Neumann hand-down) instead
  of fitting a diagonal tensor. That is what would turn `flux_mismatch` into
  zero and make the zoom a monotone accuracy win.
- **Full-tensor (MPFA) coarse fluxes.** The off-diagonal part of the
  effective tensor is measured and currently unused.
- **Transient zoom.** The runtime here is a steady fixed point. A time
  integrator that zooms during an event and retires on equilibration is the
  natural next slice.
