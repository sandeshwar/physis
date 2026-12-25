# 0013: Material point method for soft tissue

## Context

Blueprint §6.2 gives the Discretization & Conservation IR an explicit duty:
choose the discrete scheme from the structure of the law. Finite volume for
hyperbolic conservation laws, symplectic integrators for rigid bodies, and
"Material Point Method (MPM) for large-deformation soft tissue and fracture".
§5.4 is the body that needs it: a `SoftVolume3D` tissue domain that is perfused,
metabolising and deformable, i.e. a solid that folds, shears, and — by §6.2 —
tears.

A Lagrangian mesh is the wrong carrier for that body. Tissue reaches strains of
0.3–1.0 before it fails, so a tetrahedral mesh inverts and needs remeshing every
few steps; a purely Eulerian grid cannot carry a material history (the
deformation gradient, the plastic part of the strain, the damage variable)
through a free surface without an interface reconstruction. MPM resolves this
by keeping the *material* state on particles that move freely, and solving the
momentum equation on a fixed background grid that is rebuilt each step. No
element distortion, no remeshing, and history variables ride along with the
points. That is the set-up surgical simulators and tissue-cutting models use,
because cutting and tearing are exactly the events a mesh cannot survive.

The scope of this ADR is one CPU reference crate, `crates/physis-mpm`, plus one
workspace dependency line. `physis-discir` already owns `Grid3D` (a cell-centred
cuboid with a ghost ring), and MPM nodes are the corners of that same lattice, so
the crate reuses it rather than introducing a second grid convention: the walls
of an MPM body are the six faces of the cuboid the finite-volume solver already
uses.

## Decision

`crates/physis-mpm` implements three-dimensional MPM with quadratic B-spline
transfer, a neo-Hookean constitutive law, and per-step conservation reporting.
Modules:

| Module | Contents |
| --- | --- |
| `particle` | `Particle` = position, velocity, mass, rest volume, `F`, APIC affine `C`; `block` fills a cuboid with a lattice of points of equal volume |
| `grid` | `NodeGrid` over `physis_discir::Grid3D`: node mass, momentum, force, velocity; `Walls` (`Open`, `FreeSlip`, `NoSlip`) applied to boundary node velocities |
| `transfer` | quadratic B-spline stencil (27 nodes), particle-to-grid scatter, grid-to-particle gather |
| `material` | `NeoHookean` in Lamé parameters: Kirchhoff stress, strain energy, wave speeds |
| `viscoelastic` | `Viscoelastic` standard linear solid (relaxation time `τ`), `ViscoelasticBody` |
| `plasticity` | `J2Plasticity` return mapping with linear isotropic hardening, `PlasticBody`, energy ledger |
| `solver` | `Mpm` step, `MpmConfig`, `StepReport` |
| `sum` | `Kahan` (Neumaier) and `ExactSum` (Shewchuk expansion) accumulators |

### 1. Transfer weights

The kernel is the separable quadratic B-spline with support `±1.5 dx`, three
nodes per axis, 27 per particle. With `f` the fractional cell coordinate,

```text
|f| ≤ ½:  w₋₁ = ½(½ - f)²   w₀ = ¾ - f²   w₊₁ = ½(½ + f)²
|f| > ½:  w₋₁ = ½(½ + g)²   w₀ = ¾ - g²   w₊₁ = ½(½ - g)²,  g = f - 1
```

The third weight is forced to `1 - w₀ - w₁` and its slope to `-(d₀ + d₁)`, so
`Σ w = 1` and `Σ ∇w = 0` hold bit-exactly on each axis and therefore in 3D. The
jump at `f = ½` is only a switch of which three nodes carry the weight; both
branches give the same values at `f = ½`. A particle that drifts into the
outer half cell has its out-of-domain node clamped to the boundary node, which
merges two weights instead of dropping one — again mass-neutral.

### 2. Exact mass transfer

Mass is the one quantity that must not drift at all. Each particle's mass is
split into 27 rounded shares `m w_ip`, and the *exact* rounding residual
`m - Σ shares` — computed in a Shewchuk expansion, where the partial sums are
exact reals rather than rounded `f64` — is added back to the particle's
heaviest node.
Node masses accumulate in Neumaier-compensated `f64`. `StepReport` therefore
carries three numbers:

- `particle_mass` — exact total of the particle masses, rounded once;
- `transferred_mass` — exact total of every increment written to the grid,
  rounded once;
- `node_mass_total` — compensated sum of the stored node masses, which shows
  the last-bit gap between the exact total and the `f64` nodes.

The tests assert `particle_mass == transferred_mass` with `assert_eq!`, not a
tolerance. Measured: bit-identical on all 40 steps with 400 randomly placed
particles of random mass, and on 20 steps with particles pushed into a no-slip
box (where the stencil clamps); `node_mass_total` agreed to the last bit in both
(zero relative gap), because a compensated sum of the finalised node masses
reproduces the exact total.

### 3. Constitutive model and deformation update

A compressible neo-Hookean solid in Lamé parameters, with `J = det F`:

```text
ψ(F) = μ/2 (‖F‖² - 3) - μ ln J + λ/2 (ln J)²
τ    = P Fᵀ = μ (F Fᵀ - I) + λ ln J · I
```

`ψ(I) = 0` and `τ(I) = 0`, so a body released at `F = I` is in equilibrium; to
first order `τ ≈ 2με + λ tr(ε) I`, which is why the bar speed below is the
Young's-modulus speed. `kirchhoff_stress` and `energy_density` return `None` when
`J` is not finite and positive, and the solver turns that into
`StepError::InvertedParticle(i)` instead of a silent `NaN`.

`F` is advanced in the standard first-order way,
`F_p ← (I + dt ∇v_p) F_p` with `∇v_p = Σ_i v_i ⊗ ∇w_ip`, exact for a velocity
gradient that is constant over the step. Particles are updated with
`x_p ← x_p + dt v_p`.

### 4. The step

1. **P2G** — scatter mass (exact), momentum and internal force
   `f_i = -Σ_p V_p⁰ τ_p ∇w_ip`.
2. **Grid update** — `v_i = (p_i + dt f_i)/m_i + dt g`, then walls.
3. **G2P** — gather velocity, velocity gradient, and (APIC) the affine matrix
   `C_p = Σ w v_i (x_i - x_p)ᵀ · diag(Σ w (x_i - x_p)²)⁻¹`; advect `x` and `F`.
4. **Report** — momentum `Σ m v`, energies `K + W + V_g`, the largest particle
   displacement since `t = 0`, and the transfer audit.

The velocity is staggered (half-step) and `Mpm::prime` supplies
`v^{-1/2} = v⁰ - ½ dt a⁰`, making the integrator a leapfrog. With a constant
acceleration and no stress that is exact, which is what the free-fall figure
measures: the residual is transfer error only.

`TransferScheme::Apic` is the default; `Pic` is kept because it is the textbook
transfer-damping case and is used in the energy ADR figures.

### 5. Measured acceptance

`cargo test -p physis-mpm`, debug profile, 2026-12-23:

| Criterion | Target | Measured | Test |
| --- | --- | --- | --- |
| Free fall vs analytic parabola, 50 steps | < 1e-3 relative | **2.3e-12** (1.94e-2 m travelled) | `tests/free_fall.rs` |
| Bar wave speed vs `sqrt(E/ρ)` | 5 % | **-0.14 %** (9.9863 vs 10.0000 m/s) | `tests/wave_speed.rs` |
| Mass across transfers | exact | **bit-identical every step** (40 steps, 400 random particles; 20 steps with walls) | `tests/mass.rs` |
| Undamped vibration energy drift, 200 steps | < 2 % | **0.846 %** | `tests/energy.rs` |

Details behind the numbers:

- **Free fall** — 6³-particle cube of `E = 2e5 Pa` material released at `F = I`
  with `v₀ = (0.3, 0.2, 0.1) m/s` under `g = (0, 0, -9.81) m/s²`, `dt = 1e-3 s`; the
  centre of mass is compared with `x₀ + v₀t + ½gt²` at every step. `F` stayed
  within `1e-9` of the identity, i.e. the body translated rigidly.
- **Bar wave speed** — 0.5 m × 0.04 m × 0.04 m bar, `E = 1e5 Pa`, `ρ = 1000`,
  `ν = 0.35`, dx = 0.02 m, `dt = 3.16e-4 s`, released in the first axial
  eigenmode `u_x = A cos(πx/L)`. Period from zero crossings of the modal
  coordinate over 1.25 periods: `T = 0.10014 s` → `c = 2L/T = 9.9863 m/s`
  against `sqrt(E/ρ) = 10.0000 m/s`. The dilatational speed
  `sqrt((λ+2μ)/ρ) = 12.67 m/s` is 26.7 % away, so the test does distinguish
  "bar mode with free lateral surfaces" from "constrained 1-D compression".
- **Energy** — same bar, gravity off, open walls, domain padded by three cells
  so no stencil clamps. Over 200 steps the maximum `|E - E₀|/E₀` is **0.846 %**
  with APIC, and the excursion is oscillatory (the series runs -0.21 %, -0.43 %,
  -0.64 %, -0.75 %, -0.85 %, -0.79 %, -0.72 %, ... and returns), so it is a
  wobble, not secular loss.
- **Which source dominates** — splitting the APIC figure by changing one knob
  at a time: half the step gives 0.641 % (a 0.205 pp gain, so ~¼ of the band is
  the leapfrog time-integration wobble), while halving dx (50 cells) gives
  0.329 % (a 0.52 pp gain). **Transfer damping dominates the band**: it is the
  grid-resolution term, and the picture is unambiguous when the affine term is
  removed — PIC, same 200 steps, loses **64.0 %**. (Particle *count* at fixed
  dx barely matters: 2 and 4 particles per cell gave **0.885 %** and
  **0.884 %**, a 0.001 pp difference.)

### 6. Viscoelasticity and J2 plasticity

Both models are opt-in additions built beside the unchanged elastic core. They
replace the constitutive evaluation on each particle and reuse the same
transfer, exact mass ledger and leapfrog step.

- **Viscoelasticity** is a standard linear solid: equilibrium neo-Hookean
  spring with fraction `r` of the stiffness in parallel with a neo-Hookean
  Maxwell branch relaxing with time constant `τ`. The particle carries the
  Maxwell overstress `q`; the solver integrates
  `q̇ + q/τ = (1 − r) dτ₀(F)/dt` with the exact exponential integrator, so a
  fixed strain leaves `q(t) = q(0⁺) e^{-t/τ}` (stress relaxes to the
  equilibrium value) and a held load creeps to the equilibrium neo-Hookean
  strain. Setting `τ = ∞` disables relaxation and selects the instantaneous
  stress bit-for-bit.
- **Plasticity** is rate-independent J2 (von Mises) plasticity with linear
  isotropic hardening `H`. Each particle carries the multiplicative split
  `F = F_e F_p` (the return map works on `b_e = F C_p⁻¹ Fᵀ`, so it is
  rotation-invariant), the equivalent plastic strain `α`, and the plastic work
  `D_p = ∫ (σ_y + H α) dα`. The return is a radial return in Kirchhoff stress,
  iterated on `b_e` so the final equivalent stress lands on `σ_y + H α`.

Measured acceptance, `cargo test -p physis-mpm`, debug profile, 2026-12-24:

| Criterion | Target | Measured | Test |
| --- | --- | --- | --- |
| Viscoelastic fixed-strain relaxation vs `exp(−t/τ)` | < 2 % | **1.4e-12 %** (200 steps, `r = 0.5`) | `tests/viscoelastic.rs` |
| Creep strain at `t = 10τ` vs equilibrium strain | < 2 % | **−0.34 %** (equilibrium `2.003e-3`) | `tests/viscoelastic.rs` |
| `τ = ∞` reproduces the elastic path | bitwise / 1e-14 | **bit-identical** over 50 steps (particles and energies) | `tests/viscoelastic.rs` |
| Uniaxial tension first yield at `σ_y = 1000 Pa` | < 2 % | **+0.000 %** (1000.001 Pa) | `tests/plasticity.rs` |
| Residual axial strain after unloading vs `exp(α) − 1` | < 2 % | **0.000 %** (0.019815 vs 0.019815) | `tests/plasticity.rs` |
| Plastic ledger creation | never positive | **−1.3e-8 J/m³** material point; **−1.74e-5 J** MPM bar (max residual) | `tests/plasticity.rs` |

Details:

- **Relaxation / creep** — `E = 1e4 Pa`, `ν = 0.3`, `r = 0.5`, `τ = 0.05 s`.
  The relaxation run holds a 0.1 % uniaxial strain for 200 steps
  (`dt = τ/50`); the overstress ratio matches the exponential. The creep run
  imposes a constant nominal uniaxial stress of 10 Pa with zero lateral stress
  (solved by nested bisection) and reaches `2.003e-3` equilibrium strain at
  `t = 10τ`; the retarded time is `τ/r = 2τ`, so the remaining 0.34 % is the
  expected `e^{-5}` tail. In the elastic limit the solver's 50-step bar
  trajectory and energies are bit-for-bit identical to `Mpm`.
- **J2 yield and unloading** — `E = 1e5 Pa`, `ν = 0.3`, `σ_y = 1000 Pa`,
  `H = 50 Pa`. A strain-driven uniaxial path with zero lateral stress first
  yields at 1000.001 Pa (0.000 % from `σ_y`), and after pulling to 3 % strain
  and unloading to zero stress the residual axial strain is 0.019815, exactly
  `exp(α) − 1` and 0.92 % from the small-strain estimate
  `ε_total − σ_y/E = 0.020`. The MPM bar (dx = 0.02 m, grips at the end
  layers) peaks at a mean equivalent stress of 1000.98 Pa, accumulates
  `α = 0.0211`, and unloads to `log(F_xx) = 0.0197` against `α = 0.0187`
  (5 % transfer difference). The mechanical ledger
  `K + ψ(F_e) + V_g − W_ext + D_p` never goes positive: the largest creation
  residual is −1.74e-5 J (dissipated 1.44e-2 J), so the reported energy is
  bounded by what the grips supplied.

## Alternatives rejected

- **Cubic B-spline transfer (4 nodes/axis, 64 per particle)**: smoother and with
  a constant second moment, so APIC's normalisation is a scalar `4/dx²`. But it
  is ~2.4× the stencil work for a reference kernel, and the quadratic spline
  already hits 0.14 % on the wave-speed test and 0.85 % on the energy test.
- **PIC-only velocity transfer**: dies on the energy criterion (64 % drift).
- **FLIP**: tried and dropped. The prototype's gain per step with pure FLIP
  diverged (particles inverted within ~70 steps of the bar mode). Publishing a
  scheme that needs a blend factor to be stable, plus a stored previous grid
  velocity, is a follow-up, not a reference default.
- **Fixed-corotated constitutive law**: needs a polar decomposition per particle
  per scatter step. Neo-Hookean with the same Lamé parameters gives the same
  linear response, is cheaper, and its energy and stress are exactly consistent
  (`τ = P Fᵀ` derived from `ψ`), which the energy criterion depends on.
- **A local grid type**: `physis_discir::Grid3D` already fixes the domain, the
  spacing and the ghost-ring convention; duplicating it would let the two
  solvers drift apart.
- **Per-node exact expansions for mass**: exact totals are what the acceptance
  criterion asks for, and the single exact ledger plus compensated node sums
  delivers them for one `Vec` per scatter instead of one expansion per node.

## Consequences

- MPM is available to the DiscIR stage for bodies whose law is a hyperelastic
  (or later elastoplastic) solid in the large-deformation regime. The crate is
  3D, SI, `f64`, CPU, and `unsafe`-free, like the rest of the core crates.
- Drift is reported every step (`StepReport`), so a run can be audited rather
  than trusted: momentum before and after the scatter, the three energies, the
  largest displacement, and the mass ledger.
- The transfer is the accuracy budget: energy drift is set by `dx` (0.85 % at
  25 cells, 0.33 % at 50), not by `dt` (0.21 pp over a factor of two). That is
  the knob a caller should turn, and it is why the ADR quotes both.
- Deferred:
  - **Fracture** — §6.2 pairs MPM with fracture. A particle-splitting or
    damage-variable model needs a separation criterion and a way to re-seed
    particles along a crack; neither is in this crate.
  - **Anisotropic tissue mechanics** — the J2 and standard-linear-solid models
    here are isotropic. Fibre-reinforced viscoelasticity and anisotropic yield
    (e.g. Holzapfel–Ogden tissue laws) need a directional material frame per
    particle and are not in this crate.
  - **GPU** — `physis-gpu` owns the device kernels; the scatter/gather pair is
    the natural first kernel (sorted particle-to-node pairs), with the exact
    mass ledger either emulated in `f64` or relaxed to compensated `f32` sums
    on device (it would break the bit-exact claim, which must then be restated).
  - **Coupling to the fluid solver** — the §5.4 capillary perfusion case needs
    an immersed-boundary or cut-cell exchange between this grid and the
    `physis-discir` flow solve, with one shared `Grid3D`. The transfer code here
    is grid-agnostic enough to host it, but the interface stencils are the next
    ADR.
  - **Adaptive grids (SpaceIR)** — the node grid is uniform; sparse nodes come
    with §6.3.
  - **Mass-smearing repulsion** and particle resampling for large deformation,
    which real tissue simulations add to stop particles clumping.
- **Selecting MPM from a law** (what the compiler needs): the law is a solid
  with a strain-energy/stress relation and no free surface in the flow sense;
  the `conserves` and geometry annotations say the domain is a
  `SoftVolume3D`-class body; and the expected strain or the law's declared
  deformation regime is *large* (beyond the small-strain assumption of a fixed
  mesh), or the body is annotated as breakable. Under those conditions DiscIR
  lowers to this MPM kernel with the law's Lamé parameters; small-strain
  elasticity on a bounded body would rather lower to a fixed-mesh solid solve.
