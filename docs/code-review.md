# Physis code review

## Follow-up review

A second pass tested individual cell values, transitions between solver
states, and inputs that could reach a panic before validation. The changes
below build on the [first round of repairs](#implementation-status).

| Area | Reproduction and result | Regression tests |
| --- | --- | --- |
| Adaptive transport | A uniform 300 K region moving across a refinement boundary developed 0 K and 600 K cells even though the energy balance closed. Fine cells now read the same starting coarse state during both substeps. The region stays at 300 K in both directions tested. | [2D and 3D heat transfer](../crates/physis-discir/tests/amr_thermal.rs) |
| 3D sparse advection | A two-cell displacement in one step drove a unit pulse down to −1. Subdividing the interval moves the pulse exactly two cells with no negative values. The test also covers a three-level hierarchy. | [Octree transport](../crates/physis-space/tests/refine3d.rs) |
| Body contact and pressure | When the grid mask touched a closed wall before the body centre stopped, relative momentum error reached 1.93% in 2D and 1.11% in 3D. Balancing exposed-face volume flux before computing the reaction impulse brought both below 10⁻¹². Both pressure solvers also discard stale guesses when zero gives a smaller residual. | [Moving bodies](../crates/physis-cli/tests/moving_body.rs) |
| Buoyancy and rotation | A 250 K body in 293.15 K fluid took the full five seconds in one step. Both temperature extremes now constrain the first step to 0.375 s at 40² and 0.593 s at 16³. Heat transport follows the current spin even if torque set a stationary body rotating. | [Buoyancy and torque](../crates/physis-cli/tests/moving_body.rs) |
| Reaction and wall transfers | With seed 68 two competing `2A → A` channels spent both starting molecules. One now remains. Expanding a sparse grid retains fractional reaction, wall and diffusion transfers. Replacing a wall resets only that side. | [Sparse reactions](../crates/physis-reaction/tests/sparse_channels.rs) |
| Language and units | Recursive properties now produce a diagnostic instead of aborting. Duplicate declarations and arguments are rejected. Signed quantities retain their units, invalid material signs and dimensional relative bounds are rejected, and nested magnitudes and integral equations survive formatting. | [Semantic checks](../crates/physis-physir/tests/semantic_regressions.rs) and [lowering](../crates/physis-cli/tests/thermal_bindings.rs) |
| Surrogate validation | An incompatible transform could panic on a different grid or accept a field with frequencies beyond the trained band. The checks validate the basis before transforming. Dataset generation rejects unsupported lattices. Training setup rejects non-finite velocities and empty 3D training requests. | [Regime checks](../crates/physis-surrogate/tests/regime.rs) |

The [3D front comparison](../crates/physis-space/tests/refine3d.rs) measured
a mean absolute error of 0.002856 against a uniformly fine reference, down
from 0.017287 on a flat grid. The ratio improved from 1.37 to 6.05 with
the revised update order. The maximum absolute error remains higher on
the adaptive grid (0.1131 versus 0.0973).

The three-step closed-tank probe reconstructed a change of 0.95 µJ on the
CPU and 1.91 µJ on GL, both below 4 × 10⁻¹⁶ of the starting energy. The
slight change from the first pass reflects pressure initialisation and
floating-point rounding.

### Follow-up verification

**1,013 tests passed, 0 failed, 1 ignored** with default features using the
same split workspace run described [below](#verification-after-the-first-pass).
Six additional checks passed with default features disabled. The ignored
test is the opt-in refined cylinder benchmark. Formatting and Clippy with
warnings denied passed, as did the CLI, Python and library probes.

All 15 numerical checks in `xtask bench --check` passed. The debug build
skips the two throughput checks. A separate release run of the 3D tissue
test measured a tau-leap speedup of 5.7× over exact simulation and a mean
oxygen count 0.40% below the continuum reference. Timings depend on host load.
The available GL adapter supported 2D CPU/GPU comparisons and 3D heat
transport. Metal and the full 3D device pressure solve remain unverified.

## Implementation status

The working tree addresses F01–F26, the four optimization opportunities and
the adaptive heat and documentation gaps. The [original review](#original-review)
below preserves the reproductions and source locations from `69d08e918a6b`.

| Findings | What changed | Verification |
| --- | --- | --- |
| F01–F03, F15 | Moving masks redistribute displaced heat by phase. CPU and GPU use the same projected thermal velocities. Gravity and measured displacement bound body travel. Contact impulses include added mass. | [Motion tests](../crates/physis-cli/tests/moving_body.rs) integrate exported temperatures. The first run of the three-step 40² probe changed by 0 J on CPU and about 2 × 10⁻⁶ J on GL. First-step travel from rest was 0.3035 cells. The floor momentum residual was 1.68 × 10⁻¹⁶. |
| F04 | APIC uses offsets about the weighted stencil centre in both transfer directions, computed locally to preserve precision far from the origin. | [Transfer tests](../crates/physis-mpm/src/transfer.rs) cover clamping, translated grids, free translation, affine momentum and exact mass. The three-step near-wall probe retained 1 m/s. |
| F05–F08, F16–F18 | Explicit inventories limit every reaction extent. Omitted co-reactants are buffered at 1 mol/m³ and the ledger records reservoir exchange. The solver isolates wall species, groups stoichiometry, reserves outgoing molecules, uses falling factorials and accounts for residence time before events. | [CLI tests](../crates/physis-cli/tests/reaction_inventory.rs) and [library tests](../crates/physis-reaction/tests/finite_inventory.rs) verify zero uptake with zero glucose, no tracer supply, one molecule after every hop, identical split-term lengths, equal seeded and unseeded wall flux, and a mean of 0.121376 molecules for the single departure. |
| F09–F10 | Both sparse drivers bound bucket periods by the upwind CFL condition, subdivide oversized base ticks, refresh woken tiles every tick and count their work. Wall-normal transport keeps a uniform tile active. | [Sparse tests](../crates/physis-space/tests/advection_limits.rs) verify non-negativity, mass, duration, wall response, work counts and the four-step binomial pulse. |
| F11–F13, F19–F20 | Lowering binds the named density and rejects unsupported mechanical equations. The checker distinguishes time and spatial partials, validates initializers and both sides of reactions, and reports interface translation failures. Formatting preserves equation boundaries, grouped unary arguments and singleton tuples. | [Lowering cases](../crates/physis-cli/tests/thermal_bindings.rs) and [semantic regressions](../crates/physis-physir/tests/semantic_regressions.rs) exercise accepted and rejected sources. |
| F14 | CLI and FFI enable the same surrogate by default. A disabled build reports why it used the reference solver. | [Host tests](../crates/physis-ffi/src/ffi.rs) compare complete JSON objects excluding elapsed time for learned and fallback cases. The Python and CLI probes both gave 1.0000802687060093 K and a conservation audit. |
| F21–F23 | A singleton axis has zero resolved gradient. Unsupported even lattice sizes return `NotPowerOfTwo`. Text and JSON preserve unequal spacings. | The 32-to-1 [upscale case](../crates/physis-cli/tests/upscale.rs) exited 0. The [export test](../crates/physis-cli/tests/export.rs) matched VTI spacings of 0.000125 and 0.0000625 m. |
| F24–F26 | Materials own their names. Benchmarks and ABI tests resolve fresh Cargo artifacts in the requested profile. The clean-build check compares the two CLI runs with the backend chosen by the library. | A repeated C-host probe showed unchanged live allocated bytes from call 100 through 500. The [artifact test](../xtask/src/main.rs) changes sources and features in a custom target directory. Both GPU stages ran on GL. |

### Adaptive heat transport

The [two- and three-dimensional checks](../crates/physis-discir/tests/amr_thermal.rs)
compare several steps cell by cell with the dense Euler solver. They also
verify physical heat across material and refinement boundaries, regridding,
insulated walls and advective boundary exchange. The unweighted temperature
integral can change as heat moves into material with different capacity.
The [architecture notes](architecture.md#the-adaptive-conduction-run) describe
the units, local face conductance and refinement criterion.

### Performance measurements from the first pass

The [Linux probe](code-review-probes.md#linux-performance-probe) measured
median CPU time per call across seven release runs of each revision on the
same host. The runs alternated order. Other tests shared the machine, so the
numbers describe these workloads and may vary on other systems.

| Work per call | Original (µs) | Updated (µs) | Reduction |
| --- | ---: | ---: | ---: |
| APIC scatter, 2,000 particles on a 40³ grid | 4,194 | 3,148 | 25% |
| Accepted spectral prediction, 32² field | 175 | 134 | 23% |
| Adaptive step, uniform 24³ field | 4,220 | 1,839 | 56% |
| Adaptive step, 24³ base with local refinement | 7,286 | 3,401 | 53% |

Scatter reuses node storage and accumulates the mass residual in one pass.
Every scatter passed the bitwise mass check. The surrogate reuses coefficients
from the smoothness test. Adaptive steps reuse scratch space and skip a second
indicator pass when no bricks merged. Both revisions produced the same cell
counts, final scalar integrals (0 and 64) and zero reported register residuals.

A separate debug probe computed gradients for a uniform 80³ field. With a
maximum refinement level of three, peak virtual memory fell from 2,639,912
to 7,280 KiB. The new view indexes existing bricks on populated levels.
Setting the maximum level to zero gave the same updated peak. Peak resident
memory was below 10 MiB in both revisions.

The coupled GPU solver retains its pipelines and buffers. When a moving mask
changes, coefficients and remapped state are uploaded before the next step.
The [material-refresh tests](../crates/physis-gpu/tests/material_refresh.rs)
check the retained solver against an analytic two-step heat transfer. GPU
speedup was not measured.

### Verification after the first pass

**990 tests passed, 0 failed, 1 ignored** across the workspace with default
features. The ignored test is the opt-in refined cylinder drag benchmark.
The split run used the locked dependencies and a local Cargo profile with
workspace crates at optimisation level 2 and debug assertions enabled.
Three workers ran all 69 `physis-discir` unit and integration test binaries
built by Cargo. Cargo ran the other packages and all doctests.
The CLI fallback test and five FFI tests also passed with default features
disabled.

Formatting, workspace Clippy with warnings denied, the no-default-features
CLI and FFI Clippy checks, documentation links and all three sets of review
probes passed. `cargo run --locked -p xtask -- bench --check` passed all 15
numerical checks. The debug build skips GPU stencil throughput and tau-leap
speedup. The 3D tissue timing test missed its 4× threshold once under load
(3.3×), passed on the final workspace run and measured 4.7× in a separate
release run. The mean oxygen count in that run differed from the continuum
mean by 0.40%.

All 23 documented command stages from `scripts/fresh-build.sh` passed in a
temporary copy with a warm Cargo cache. These covered CPU and GL runs, the C
embedding example and the Python binding.

The [reproduction commands](code-review-probes.md) support both the reviewed
revision and the updated checkout. The moving-mask model holds each phase’s
initial rasterised volume fixed in 2D and 3D. Pooling displaced material can smooth local
temperature differences. The GL adapter
offered 16 storage buffers per shader stage and the 3D pressure projection
requires 19. CPU 3D flow, GL thermal kernels and 2D CPU/GL field agreement
were exercised. Metal and a complete cold build remain unverified.

## Original review

Reviewed revision `69d08e918a6b` on Linux x86-64 with Rust 1.95.0. This review covers the language front end, CLI lowering and reports, CPU and GPU transport, reaction and particle solvers, sparse stepping, upscaling, surrogates, file exports, C and Python bindings, and verification tools. It combines three parallel reviews with source checks and independent reruns. The findings below describe that revision before repairs.

**Original observations.** A closed moving-body run gained **951,940 J** in three steps while reporting zero drift. A tissue model made carbon-bearing products with no glucose, and a three-cell diffusion step turned one molecule into two. All three computations returned success. An independent physical balance and a cell-by-cell reference would catch errors that a solver's own summary can miss.

| Priority | Findings | First action |
| --- | --- | --- |
| High | [F01–F04](#f01--moving-a-hot-body-creates-energy-that-the-report-subtracts), moving solids and particle transfers | Test energy, temperature bounds, displacement and momentum independently of the solver's ledger. |
| High | [F05–F08](#f05--oxygen-uptake-continues-after-a-required-reactant-is-exhausted), reaction and diffusion | Limit transfers to available material and apply the same accepted transfer to every participant. |
| High | [F09–F10](#f09--a-low-amplitude-pulse-selects-an-unstable-time-step), sparse time stepping | Check the actual Courant number and compare fields with a dense upwind step. |
| High | [F11–F13](#f11--an-unused-density-overrides-the-density-in-the-equation), compiler and model selection | Reject unsupported conditions and preserve the symbols and derivative variables used in the source. |
| Medium | [F14–F23](#f14--host-bindings-silently-change-the-selected-solver), interface and solver edge cases | Cover CLI and host agreement, boundary cases, formatter round trips and error returns. |
| Medium | [F24–F26](#f24--repeated-host-solves-retain-material-names), repeated runs and build verification | Fix retained allocations, stale benchmark binaries and platform-specific assertions. |

[Optimization opportunities](#optimization-opportunities) · [Scope and documentation gaps](#scope-and-documentation-gaps) · [Verification](#verification)

**Evidence.** [Reproduction commands](code-review-probes.md) cover F01–F23. The two correctness probes were run against this revision. F26 was checked against actual GL output. F24 and F25 come from source inspection. The four optimization opportunities are separate from the 26 findings.

**Priority.** High-priority findings can silently change the model or violate a physical invariant in a supported workflow. Medium priority covers narrower cases, incorrect diagnostics, crashes and verification gaps. Line numbers refer to the reviewed revision.

## High priority

### F01 · Moving a hot body creates energy that the report subtracts

[simulate.rs](../crates/physis-cli/src/simulate.rs) lines 1110–1127 and 1224–1227. The 3D implementations repeat the pattern at lines 1623–1635 and 1658–1659, and in [gpu.rs](../crates/physis-cli/src/gpu.rs) lines 1071–1073 and 1445–1458.

Add `gravity: (0, -9.81)<m/s^2>,` to the sphere in `hot_sphere_2d.phys`. Run the CPU on a 40×40 grid. The probe reads the exported temperatures, reconstructs the circular mask from the reported centre, and sums `ρ cp T ΔV` for a unit depth.

| Step | Steel cells | Reconstructed energy | Reported drift |
| --- | ---: | ---: | ---: |
| 0 | 4 | 4,907,184,217.99 J | 0 J |
| 3 | 4 | 4,908,136,157.81 J | 0 J |

The solver copies the solid mean into the new mask. It overwrites displaced water without transferring its energy into vacated cells. It then subtracts the entire energy change from the drift as a material swap. The equal endpoint cell counts rule out a simple difference in total steel volume between those snapshots.

**Fix and test.** Transfer enthalpy conservatively for both phases as the mask moves. Report the remapping residual separately and retain the full balance against external heat flux. Repeat the independent field integral through motion in both directions, including steps when the cell count changes. The measured numbers above are for 2D.

### F02 · The GPU changes the face velocities used for moving-body heat transport

[flow.rs](../crates/physis-discir/src/flow.rs) lines 636–640, `gpu.rs` lines 1981–2007 and 2081–2099, [transport.rs](../crates/physis-gpu/src/transport.rs) lines 1227–1231 and 1618–1645.

The F01 fixture uses the same host pressure projection on both backends at this size. After 0.05 s the centre is at y = 0.970345 m in both runs. The CPU uses the projected velocities for thermal transport. The GPU mask sets every face touching the body to zero, including faces moving with the solid.

| One step | Mean solid temperature | Minimum field temperature |
| --- | ---: | ---: |
| CPU | 529.556 K | 293.150 K |
| GPU via GL | 599.997 K | 196.003 K |

The initial minimum is 293.15 K. The 70.44 K gap is too large to attribute to rounding. F01 also affects this fixture, so agreement alone would be insufficient to establish accuracy.

**Fix and test.** Define the thermal flux relative to the moving surface consistently on both paths. Compare fields, wall fluxes and temperature bounds for translation and rotation. The current [coupled transport test](../crates/physis-gpu/tests/coupled_transport.rs) lines 74–100 zeroes the relevant velocities before the comparison. Keep a case with nonzero face motion. Metal was unavailable for this review.

### F03 · A body starting at rest can cross 19 cells in one step

`simulate.rs` lines 986–994, 1033–1046 and 1595–1604. The 3D GPU path has the same check in `gpu.rs` lines 1333–1340.

Set the F01 body's velocity to zero and its temperature to 293.15 K. The first CPU step consumes the full five seconds and moves the body from y = 1 m to the floor at 0.05 m. The requested displacement limit is 0.5 cells. The step selector uses the initial speed and a fluid buoyancy estimate. It misses acceleration of the dense solid under gravity.

**Fix and test.** Include acceleration in the displacement bound, for example `|v| Δt + ½ |a| Δt² ≤ C Δx`. Check the trial displacement before accepting a step if the force depends on the step. Test a release from rest and a changing drag force.

### F04 · A particle near the grid edge gains momentum during free translation

[transfer.rs](../crates/physis-mpm/src/transfer.rs) lines 125–161, 248–258 and 343–367.

One undeformed, force-free particle at x = 0.01 m in an 8³ unit cube starts with y velocity 1 m/s. The default affine particle-in-cell transfer yields 1.05267 m/s after two steps and 1.15802 m/s after three. At x = 0.25 m it stays at 1 m/s to round-off. Clamping stencil indices breaks the zero weighted mean of the node offsets. The affine fit interprets uniform translation as a local velocity gradient and feeds it into the next scatter.

**Fix and test.** Use a boundary stencil that preserves the first moment or consistently centre the gather and scatter fits. Test constant translation beside each face and corner, checking both particle momentum and the affine matrix.

### F05 · Oxygen uptake continues after a required reactant is exhausted

`simulate.rs` lines 3173–3193 and 3825–3839. See also [lower.rs](../crates/physis-cli/src/lower.rs) lines 2642–2650.

Add an explicit zero-valued `Glucose` field to `tissue_oxygen_2d.phys`. On an 8×8 grid the first measured step consumes 1.28322 × 10⁻¹⁰ mol of O₂. Carbon increases from 3.90349 × 10⁻⁸ to 3.91632 × 10⁻⁸ mol with no carbon input. Carbon is already present after warm-up. The solver derives the reaction extent from oxygen alone and clamps the other concentrations independently. The run also says products are untracked while publishing their totals.

**Fix and test.** Limit the reaction extent by every finite reactant's inventory divided by its required coefficient. Use the accepted extent for all changes and the consumption ledger, including warm-up. Test zero and partially depleted glucose, check every element, and label buffered species explicitly. Check the independent clipping in the general RK4 path at lines 3897–3909 with the same invariants.

### F06 · A fixed oxygen wall also supplies an unrelated tracer

`simulate.rs` lines 3153–3159 and 3743–3750, `lower.rs` lines 3221–3222.

Add an inert, initially empty sodium tracer with diffusivity 2 × 10⁻⁹ m²/s. Removing only the permeability binding selects the fixed-concentration oxygen wall. After warm-up and one measured step on a 4×4 grid, the tracer total is 9.65573 × 10⁻⁹ mol. With the original permeable wall it stays zero. The fixed boundary is assigned to every field while only the substrate's flux enters the ledger.

**Fix and test.** Set the Dirichlet condition only on the species named in the wall coupling. Keep other species sealed unless they have their own exchange law. Check tracer totals and element supply on both wall paths.

### F07 · Independent edge transfers duplicate a molecule

[bridge.rs](../crates/physis-reaction/src/bridge.rs) lines 692–735.

On a three-cell unit grid with unit diffusivity, no reactions and counts `[0, 1, 0]`, a valid `dt = 0.5` step gives `[1, 0, 1]` at threshold 64 and seed 9. With threshold 0 and seed 0 it happens on the second step. Both edges independently spend the centre cell's inventory. The debit is clipped after both neighbours have been credited.

**Fix and test.** Draw outgoing hops jointly or reserve the available count across faces. Use the accepted transfer for both cells and any fractional residual. Assert the exact integer total after every step for both seeds and mixed thresholds.

### F08 · Stochastic reactions can fire without enough molecules

[network.rs](../crates/physis-reaction/src/network.rs) lines 443–452 and 470–478, [rate.rs](../crates/physis-reaction/src/rate.rs) lines 309–317.

For `2 A → B` with unit mass-action constant and unit volume, one A yields propensity 1. The direct Gillespie solver then returns `NegativePopulation` instead of an absorbing state. Two A yield 4 because the rate multiplies the same count twice. Under the current deterministic `k c²` convention the corresponding stochastic factor is `n(n−1)`.

**Fix and test.** Group reactants by species, guard gross availability before sampling and event application, and use falling factorials for elementary mass action. Cover zero, one and two molecules, a catalyst present on both sides and an ordinary `A + B` reaction.

### F09 · A low-amplitude pulse selects an unstable time step

[advect.rs](../crates/physis-space/src/advect.rs) lines 269–279 and 366–393, [schedule.rs](../crates/physis-space/src/schedule.rs) lines 396–408 and 503–506.

With four buckets, unit spacing, velocity (1, 0) and default fine step 0.2, a 10⁻⁴ pulse selects an eight-substep update. Its Courant number is 1.6. The first interval produces `[−0.00006, 0.00016]`, preserving mass while creating a negative concentration. The gradient-based activity rule does not know the transport speed or cell size.

**Fix and test.** Cap the bucket period using the upwind stability bound `2ᵇ Δt Σᵢ |vᵢ| / Δxᵢ ≤ 1`. Reject or subdivide an unstable base step. Check non-negativity across pulse amplitudes and bucket counts.

### F10 · Newly woken tiles use stale interior fluxes

`advect.rs` lines 299–309, 330–345 and 371–375. [advect3d.rs](../crates/physis-space/src/advect3d.rs) lines 296–306, 327–342 and 368–372 have the same structure.

With two adjacent 8×8 tiles, a unit pulse at (6, 0), three buckets and `sleep_after = 1`, the receiving tile wakes. It advances every fine step, but the original bucket plan excludes it when updating faces. After four steps of 0.2 at unit speed, cells 8–10 contain `[0.1808, 0, 0]`. First-order upwind gives `[0.1536, 0.0256, 0.0016]`. Both distributions have the same sum.

**Fix and test.** Include woken tiles in every subsequent fine-step flux refresh. Compare the whole row with an always-active reference and repeat the crossing in 3D.

### F11 · An unused density overrides the density in the equation

`lower.rs` lines 4151–4155, 4175, 4301 and 4344–4351.

The water law in `conduction_2d.phys` uses `m.rho0`, set to 998 kg/m³. Adding `rho: 10.0<kg/m³>` without changing that law shifts the mean water temperature from 293.151364 K to 293.282294 K on a 32² grid after two steps. This matches directly changing `rho0` to 10. Validation recognizes both names but passes on only the material name. The builder always looks up `rho` first.

**Fix and test.** Carry the referenced property through lowering or reject ambiguous declarations. Test both binding orders and confirm that changing an unused property cannot change the solution.

### F12 · The compiler accepts and then ignores a different mechanical boundary

[interface.rs](../crates/physis-physir/src/check/interface.rs) lines 19–48, `lower.rs` lines 4236–4255, `simulate.rs` lines 936–955 and 1053–1071.

In `hot_sphere_2d.phys` replace the right side of the no-slip equation with `(3, 1)<m/s>`. The checker accepts it. The CPU report after two steps on 40² is identical to the original apart from timing. Adding `+ 1<K>` to that velocity also passes. The checker compares dimensions only if both translations succeed. The lowering rejects unsupported thermal expressions while silently keeping its fixed mechanical model.

**Fix and test.** Report translation errors with the correct interface symbols in scope. Recognize the supported mechanical condition explicitly and reject other forms at lowering until implemented. Test the valid reference, a dimensionally invalid expression and a valid but unsupported velocity.

### F13 · A spatial partial derivative passes as a time derivative

[term.rs](../crates/physis-physir/src/calculus/term.rs) lines 483–491 and 925–929, [balance.rs](../crates/physis-physir/src/check/balance.rs) lines 780–788.

For a density `r`, `law L conserves mass { ∂r/∂x == 0<kg/(m³*s)> }` passes. Giving the spatial derivative its proper units of kg/m⁴ fails dimensional balance. Every partial divides by time and every partial satisfies the conservation check's time-derivative predicate.

**Fix and test.** Distinguish the differentiation variable during translation, dimension inference and conservation analysis. Reject unsupported variables explicitly. Pair `∂r/∂t` and `∂r/∂x` fixtures so only the first can serve as a time derivative.

## Medium priority

### F14 · Host bindings silently change the selected solver

The default [CLI features](../crates/physis-cli/Cargo.toml) lines 12–14 enable `surrogate`. The [FFI manifest](../crates/physis-ffi/Cargo.toml) lines 9–18 defines no such feature. [lib.rs](../crates/physis-ffi/src/lib.rs) lines 39–47 compiles CLI source in the host crate, so `simulate.rs` lines 1876–1883 select the finite-volume solver unconditionally.

The probe adapts the CLI's accepted 32² fixture to a single trained step with a small temperature contrast. Both paths use the CPU. The CLI reports a learned operator, an audit and a sphere mean of 1.000080269 K. Python via `physis_run_file` returns 1.000089692 K and omits `solver`, `surrogate_target` and `surrogate_audit`. This violates the [C API's JSON agreement](../bindings/include/physis.h) lines 83–103.

**Fix and test.** Share the solver library and feature configuration across both callers. If a build cannot honor a request, expose the fallback explicitly. Compare host and CLI reports for an accepted surrogate and a rejected one, excluding wall-clock timing.

### F15 · The 2D wall impulse uses a different mass from the momentum audit

[body.rs](../crates/physis-discir/src/flow/body.rs) lines 342–355 and 413–416, `simulate.rs` lines 1133–1167.

Place the F03 sphere on the floor at y = 0.05 m for 0.01 s. It stays still but reports `momentum_residual = 1.0`. Acceleration and the audit use body plus added mass. Contact multiplies the cancelled velocity by body mass alone, leaving an uncancelled impulse.

**Fix and test.** Derive the contact impulse using the same effective mass as the velocity update. Check the absolute residual as well as its normalization for resting contact and a nonzero impact speed.

### F16 · Equivalent reaction equations give different diffusion lengths

`lower.rs` lines 2366–2372, 2441–2450 and 2599–2608.

Replacing `6 O2_tissue` with `1 O2_tissue + 5 O2_tissue` changes `analytic_lambda` from 0.000258199 to 0.000632456 m. On a fixed 4×4 grid the oxygen totals match. The reference length uses only the first reactant occurrence. Automatic grid sizing depends on that length, so this can change the numerical solve as well.

**Fix and test.** Derive consumption from the same net stoichiometry used by the update. Check identical reference length, default grid and totals for split and combined terms.

### F17 · An empty spatial grid ignores a reservoir until explicitly seeded

[3D spatial solver](../crates/physis-reaction/src/spatial3d/solver.rs) lines 627–671, 1036–1045 and 1085–1102.

In a one-cell 3D grid with zero diffusion, a permeable wall with unit permeability and reservoir concentration 100 should have a positive incoming rate even for an empty cell. With seed 1 over one second the fresh grid receives zero molecules. Calling `seed_all(&[0])` first produces 98 incoming and 38 outgoing events. The solver only registers wall channels for existing slots.

**Fix and test.** Allocate source-face slots when attaching an active reservoir, or register independent source channels. Compare implicit and explicit zero initialization with the same seed, including a partially populated boundary.

### F18 · Spatial wall events lose the time spent in the previous state

The 3D spatial solver lines 889–917 and [2D spatial solver](../crates/physis-reaction/src/spatial/solver.rs) lines 1096–1114.

Start one cell with a single molecule and unit outward rate. With seed 1 the first departure occurs at about 1.21376 s. The ten-second 3D mean should be 0.121376 molecules. `mean_counts` returns zero. Wall events mutate the count before recording the preceding interval, unlike the neighboring hop branch. The final count alone is correct.

**Fix and test.** Call `flush_slot(slot, next)` before changing wall counts in both dimensions. Compare the time integral with a seeded one-event trajectory.

### F19 · Formatting can turn checked equations into invalid source

[format.rs](../crates/physis-syntax/src/format.rs) lines 239–270, 417–425 and 484–487.

All three inputs in the probe pass `check` and fail after `fmt`. A newline before `-f` joins two equations as a subtraction, `grad(-f)` prints as ambiguous `∇-f`, and `(1,)<m/s>` loses its comma and becomes a scalar.

**Fix and test.** Emit a separator where the next statement can continue the previous expression, parenthesize signed gradient operands and preserve singleton commas. Compare parsed trees before and after formatting, then run the semantic checker again.

### F20 · Independent declaration errors escape the checker

[Checker dispatch](../crates/physis-physir/src/check/mod.rs) lines 252–276, `balance.rs` lines 386–433, [stoichiometry.rs](../crates/physis-physir/src/check/stoichiometry.rs) lines 11–18 and 90–124.

| Input | Observed behavior | Regression expectation |
| --- | --- | --- |
| `field initial : Scalar<K> = 5<Pa>` | Accepted because field checking only examines the declaration | Compare initializer form and dimension with the field. |
| `reaction Wrong over Forgotten { O2 -> O2 }` with only domain `D` declared | The reaction domain is never resolved | Apply the same domain lookup used for laws. |
| `reaction Wrong { Missing -> 0.5 O2 }` | The unknown reactant warning returns early, hiding the invalid product coefficient | Validate coefficients on both sides independently of formula availability. |

These examples concern `check`. Some unsupported declarations will still fail during lowering.

### F21 · A one-cell upscaled grid panics

[upscale.rs](../crates/physis-cli/src/upscale.rs) lines 115–145, [grid.rs](../crates/physis-scale/src/grid.rs) lines 156–175.

`physis run examples/conduction_2d.phys --grid 32 --upscale 32 --backend cpu` exits 101. Divisibility passes and the resulting 1×1 grid reads neighbour index 1. [grid3d.rs](../crates/physis-scale/src/grid3d.rs) lines 137–158 assumes a neighbour on each axis too.

**Fix and test.** Handle singleton axes using defined boundary information or return a clear diagnostic before computing gradients. Exercise 1×1, 1×N and singleton 3D axes. Unsupported CLI configurations should exit 2 with an explanation.

### F22 · The cosine basis constructor panics on an even unsupported size

[spectral.rs](../crates/physis-surrogate/src/spectral.rs) lines 85–106 and [fft.rs](../crates/physis-surrogate/src/fft.rs) lines 184–196.

`SpectralBasis::new(6, 8, 1)` passes the even-length check but reaches the transform's power-of-two assertion. The constructor exposes a `Result` and already has a `NotPowerOfTwo` error variant.

**Fix and test.** Check both axes before allocation, following [fourier.rs](../crates/physis-surrogate/src/fourier.rs) lines 41–47. Assert a typed error for 6×8 and 8×6, and success for 8×8.

### F23 · Rectangular grid spacing is lost in JSON and the Python demo

`simulate.rs` lines 4460–4464 and 5704–5708, [Python demo](../bindings/python/physis/__main__.py) lines 19–26.

Set the vessel and tissue heights to 0.5 mm, leaving tissue width at 1 mm. At `--grid 8` the exported VTI has x/y spacings of 0.000125 and 0.0000625 m. The reaction report supplies only `dx`, so the demo substitutes that value for `dy`. A consumer reconstructing the cell area this way doubles it.

**Fix and test.** Emit each axis spacing for anisotropic grids, including the text report. Compare report metadata with VTI origin and spacing for rectangular cells. Preserve the existing compact representation for square cells if needed.

### F24 · Repeated host solves retain material names

`lower.rs` line 4325, [material.rs](../crates/physis-discir/src/material.rs) lines 13–14 and 58–60, [ffi.rs](../crates/physis-ffi/src/ffi.rs) lines 307–342. **Source inspection.**

Every call to `build_material` clones the name and uses `Box::leak` to satisfy a static lifetime. Name storage survives the simulation, including repeated `physis_run_file` calls in one process and size-query retries. The allocation per name is small but grows with the number of lowerings.

**Fix and test.** Store an owned name or `Cow<'static, str>` and return a borrowed name from the accessor. Measure live allocations over repeated host solves with distinct material names.

### F25 · A benchmark can measure an older CLI

[xtask](../xtask/src/main.rs) lines 868–873 and 909–958. **Source inspection.**

The tissue baseline uses the first existing executable beside `xtask` or under `target/release` and `target/debug`. Cargo only builds the CLI when no candidate exists. After editing CLI-only code, `cargo run -p xtask -- bench --check` can therefore measure a previous binary or a different profile. The FFI test helper in `ffi.rs` lines 394–417 also trusts an existing CLI.

**Fix and test.** Unless `PHYSIS_BIN` is explicitly supplied, ask Cargo to build the intended target and resolve the resulting artifact. Test with an older binary in the other profile and a nondefault target directory.

### F26 · The clean-build script rejects a working non-Metal backend

[fresh-build.sh](../scripts/fresh-build.sh) lines 331–356 and [device.rs](../crates/physis-gpu/src/device.rs) lines 98–136.

The adapter picker accepts multiple backends. Running `physis run examples/hot_sphere_2d.phys --backend gpu --steps 1` on Linux succeeded and printed `backend: gpu (gl)`. The script requires the literal `backend: gpu (metal)` for every successful GPU invocation. Its exit-3 skip cannot cover a working GL backend. The command output was checked against the script's assertion. The full cold-build script was not run.

**Fix and test.** Check that the reported backend matches the selected adapter and reserve Metal-specific baselines for Metal. Exercise success on GL and Metal plus the missing-adapter exit.

## Optimization opportunities

I measured the address space used by a single call to `Patch3D::new(level, [10; 3]).unwrap().gradients()` with a flat 80³ field in separate Linux debug processes. The active level stayed at zero. Raising the maximum level from 0 to 3 increased peak virtual size from 11,912 to 2,639,912 KiB. Peak resident memory stayed below 10 MiB because most pages were untouched. This distinction matters when sizing jobs on systems with address-space limits.

The remaining opportunities come from inspection. Measure release builds on representative hardware before assigning a speedup.

| Location | Extra work | Change and verification |
| --- | --- | --- |
| [amr3d.rs](../crates/physis-discir/src/amr3d.rs) lines 236–255, 645–646, 981, 1241–1260 | Each dense view sizes buffers for **every configured level**. At 80³ and maximum level 3, `80³ × (1 + 8 + 64 + 512)` is 299,520,000 slots. An `f64` and a `bool` per slot request about **2.51 GiB** before any split. | Size to active levels, reuse buffers, and reuse the first indicator pass when no group merges. Compare peak memory and step time for flat and locally refined grids with identical fields and register balances. |
| `simulate.rs` lines 1110–1127 and `gpu.rs` lines 1943–1964, 2022–2029 | Every free-body step rebuilds the coupled GPU solver even when the occupied cells have not changed. | Retain pipelines and buffers. Separate temperature uploads from mask and coefficient changes. Count solver constructions and compare moving-body fields after F01 and F02 are addressed. |
| `transfer.rs` lines 203–230 | Scatter allocates two full node buffers each call and accumulates 27 shares per particle in `split`, which is reset without being read. | Reuse scratch buffers and accumulate the signed residual in the share loop. Benchmark scatter time and allocations while preserving the bitwise mass audit. |
| `spectral.rs` lines 228–230, 317–318, 437–439 and [regime.rs](../crates/physis-surrogate/src/regime.rs) line 228 | The smoothness check transforms the state and prediction immediately transforms the same state again. | Pass validated coefficients into the multiplier. Compare predicted values, rejection decisions and transforms per accepted step. |

## Scope and documentation gaps

- **Adaptive heat transport.** `simulate.rs` lines 2297–2329 and 2453–2488 replace the heterogeneous material fields with mean diffusivity and capacity. This is a [documented demonstration](architecture.md) at lines 580–587. Its drift measures the simplified model. For a physically equivalent adaptive solve, retain local capacities and face conductivities across refinement and test interface flux against the dense reference.
- **Published capabilities.** The [README](../README.md) lines 198–205 and 268–272 disagree on whether a surrogate is reachable. F14 confirms that the default CLI runs one. The opening status lists eight examples while the tree has nine `.phys` files, including `soft_block_fluid_3d.phys`. Lines 423–426 also describe CI jobs whose workflow is absent from this checkout. Reconcile the status with the example harness and clarify where the jobs run.

## Verification

These results apply to the original revision only.

**573 tests passed** across the completed targets below. Counts exclude repeated runs of the same target. I stopped the broader `cargo test --workspace --locked --no-fail-fast` run after the CLI documentation tests, during the example harness. The remaining integration targets and doctests were outside the verified set.

| Check | Result |
| --- | --- |
| `cargo fmt --all --check` | Passed |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | Passed |
| `cargo test --workspace --locked --lib --bins` | 328 passed |
| CLI acceptance, export, lowering guards, mutation sweep, upscale, documentation links and snippets | 102 passed |
| Syntax and PhysIR integration tests | 78 passed |
| Sparse space integration tests | 52 passed |
| C ABI tests including Python, and I/O integration tests | 13 passed |

A successful test run here means the existing assertions held. The [separate probes](code-review-probes.md) exercise the cases described above, including expected failures on the reviewed revision. No release timing baseline or Metal run was performed.
