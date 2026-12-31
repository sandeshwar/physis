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
uses. The transfer adds a ring of nodes outside those faces. A point within
half a cell of a face needs them: without them its weights had to be cut and
rescaled, and its velocity gradient was off by up to a factor of two.

## Decision

`crates/physis-mpm` implements three-dimensional MPM with quadratic B-spline
transfer, a neo-Hookean constitutive law, and per-step conservation reporting.
Modules:

| Module | Contents |
| --- | --- |
| `particle` | `Particle` = position, velocity, mass, rest volume, `F`, APIC affine `C`; `block` fills a cuboid with a lattice of points of equal volume |
| `grid` | `NodeGrid` over `physis_discir::Grid3D`: node mass, momentum, force, velocity; `Walls` (`Open`, `FreeSlip`, `NoSlip`) applied to boundary node velocities |
| `mat3` | dense row-major 3×3 matrix used for deformation gradients, stresses and affine matrices |
| `transfer` | quadratic B-spline stencil (27 nodes), particle-to-grid scatter, grid-to-particle gather |
| `material` | `NeoHookean` in Lamé parameters: Kirchhoff stress, strain energy, wave speeds |
| `viscoelastic` | `Viscoelastic` objective standard linear solid (reference-frame Maxwell branch, free energy + viscous dissipation), `ViscoelasticBody` |
| `plasticity` | `J2Plasticity` return mapping with linear isotropic hardening, `PlasticBody`, energy ledger |
| `crack` | the damage field of a cohesive crack of width `ℓ_c` (phase field), shared by both damaging bodies |
| `damage` | scalar crack-band damage `d ∈ [0, 1]`, fracture-energy calibration, tensile equivalent invariant, `FractureBody`, grips and grip-work ledger |
| `plastic_damage` | coupled J2 plasticity on the effective stress, degraded by damage, and one shared dissipation ledger, `PlasticDamageBody` |
| `resample` | particle splitting for over-resolved material points, `ResampledMpm` |
| `coupling` | two-way drag coupling between MPM bodies and `physis_discir::flow3d::Flow3D` |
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
2. **Grid update** — `v_i = (p_i + dt f_i)/m_i + dt g`, then walls, which also hold
   the nodes outside them.
3. **G2P** — gather velocity, velocity gradient, and (APIC) the affine matrix
   `C_p = Σ w v_i (x_i - x_p)ᵀ · diag(Σ w (x_i - x_p)²)⁻¹`; advect `x` and `F`.
4. **Report** — momentum `Σ m v`, kinetic/elastic/gravitational energies, the
   largest particle displacement since `t = 0`, and the transfer audit.

The velocity is staggered (half-step) and `Mpm::prime` supplies
`v^{-1/2} = v⁰ - ½ dt a⁰`, making the integrator a leapfrog. With a constant
acceleration and no stress that is exact, which is what the free-fall figure
measures: the residual is transfer error only. After a step the particle state
holds positions and `F` at the integer time `t` and the **shadow velocity**
`v^{n+1/2}` at `t − dt/2`; `StepReport::velocity_time` labels that instant and
the reported momentum and kinetic energy are evaluated there. `total_energy`
is the consistent leapfrog shadow energy
`K(v^{n+1/2}) + ½(Wⁿ + Wⁿ⁺¹) + ½(V_gⁿ + V_gⁿ⁺¹)`, which removes the O(dt) drift
of pairing a half-step kinetic energy with an integer-step potential;
`StepReport::instantaneous_energy` keeps the raw sum of the three reported
components at `t`. `StepReport` also exposes `velocity_time`; dissipative
bodies (`FractureBody`, `PlasticBody`, `PlasticDamageBody`) report their
instantaneous `K + W + V_g` because a damage or plastic update changes stored
energy within the step. The free-fall test reports position at `t`, momentum at
`velocity_time`, and shadow-energy drift `1.058e-15` (raw instantaneous drift
`3.826e-4`) with momentum error `5.987e-15`.

`TransferScheme::Apic` is the default; `Pic` is kept because it is the textbook
transfer-damping case and is used in the energy ADR figures.

### 5. Measured acceptance

`cargo test -p physis-mpm`, debug profile, 2026-12-29:

| Criterion | Target | Measured | Test |
| --- | --- | --- | --- |
| Free fall vs analytic parabola, 50 steps | < 1e-3 relative | **2.3e-12** (1.94e-2 m travelled) | `tests/free_fall.rs` |
| Bar wave speed vs `sqrt(E/ρ)` | 5 % | **-0.14 %** (9.9863 vs 10.0000 m/s) | `tests/wave_speed.rs` |
| Mass across transfers | exact | **bit-identical every step** (40 steps, 400 random particles; 20 steps with walls) | `tests/mass.rs` |
| Undamped vibration energy drift, 200 steps | < 2 % | **0.579 %** | `tests/energy.rs` |

Details behind the numbers:

- **Free fall** — 6³-particle cube of `E = 2e5 Pa` material released at `F = I`
  with `v₀ = (0.3, 0.2, 0.1) m/s` under `g = (0, 0, -9.81) m/s²`, `dt = 1e-3 s`; the
  centre of mass is compared with `x₀ + v₀t + ½gt²` at every step. `F` stayed
  within `1e-9` of the identity, i.e. the body translated rigidly. The reported
  momentum is the shadow momentum at `velocity_time = t − dt/2` (relative error
  `5.987e-15` against `m(v₀ + g(t − dt/2))`); the shadow energy drifted by
  `1.058e-15` relative, while the raw instantaneous `K + W + V_g` drifted by
  `3.826e-4` at O(dt).
- **Bar wave speed** — 0.5 m × 0.04 m × 0.04 m bar, `E = 1e5 Pa`, `ρ = 1000`,
  `ν = 0.35`, dx = 0.02 m, `dt = 3.16e-4 s`, released in the first axial
  eigenmode `u_x = A cos(πx/L)`. Period from zero crossings of the modal
  coordinate over 1.25 periods: `T = 0.10014 s` → `c = 2L/T = 9.9863 m/s`
  against `sqrt(E/ρ) = 10.0000 m/s`. The dilatational speed
  `sqrt((λ+2μ)/ρ) = 12.67 m/s` is 26.7 % away, so the test does distinguish
  "bar mode with free lateral surfaces" from "constrained 1-D compression".
- **Energy** — same bar, gravity off, open walls, domain padded by three cells
  so no stencil clamps. Over 200 steps the maximum `|E - E₀|/E₀` of the shadow
  total is **0.579 %** with APIC, and the excursion is oscillatory (the series
  every 20 steps runs -0.03 %, -0.08 %, -0.18 %, -0.25 %, -0.39 %, -0.45 %,
  -0.54 %, -0.55 %, -0.55 %, -0.52 %), so it is a wobble, not secular loss.
- **Which source dominates** — splitting the APIC figure by changing one knob
  at a time: half the step gives **0.414 %** (a **0.165 pp** gain, so ~29 % of
  the band is the leapfrog time-integration wobble), while halving dx (50
  cells) gives **0.095 %** (a **0.484 pp** gain). **Transfer damping dominates
  the band**: it is the grid-resolution term, and the picture is unambiguous
  when the affine term is removed — PIC, same 200 steps, loses **64.0 %**
  (printed 64.059 %). The test print labels the 0.414 % half-step residual as
  "resolution share"; the half-dx figure is the 0.095 % double-cells run.

### 6. Viscoelasticity and J2 plasticity

Both models are opt-in additions built beside the unchanged elastic core. They
replace the constitutive evaluation on each particle and reuse the same
transfer, exact mass ledger and leapfrog step.

- **Viscoelasticity** is an objective finite-strain standard linear solid.
  A fraction `r` of the stiffness is an equilibrium neo-Hookean spring; the
  remaining `1 − r` is a Maxwell branch whose elastic Green–Lagrange strain
  `E_e = E − E_v` is stored in the **reference/body frame**, with `E = ½(FᵀF − I)`.
  The free energy is
  `ψ(F, E_e) = r ψ₀(F) + (1 − r)[½λ(tr E_e)² + μ tr(E_e²)]`, the Maxwell spring is
  St. Venant–Kirchhoff, and the stress is
  `τ = r τ₀(F) + F S Fᵀ` with `S = (1 − r) C : E_e`. The viscous flow
  `Ė_v = E_e/τ` (so `Ė_e = Ė − E_e/τ`) gives an objective update — a rigid
  rotation `F → R F` leaves `E_e` unchanged and rotates the stress as `R τ Rᵀ` —
  and a non-negative dissipation
  `D = (1 − r)/τ [λ(tr E_e)² + 2μ tr(E_e²)] = 2ψ_m/τ`. A fixed deformation
  decays `E_e` and the overstress exactly as `e^{-t/τ}`; the solver uses the
  exact exponential integrator for piecewise-linear `E(t)` and evaluates the
  viscous work from the exact integral of `S : Ė` over the step. Reports carry
  `equilibrium_energy`, `maxwell_energy` and `dissipated`;
  `elastic_energy = equilibrium_energy + maxwell_energy`; `velocity_time` labels
  the staggered velocity instant and `total_energy` is the shadow total whose
  two-sided closure with `dissipated` is tested on the axial-mode bar. Setting `τ = ∞`
  disables relaxation and selects the instantaneous neo-Hookean stress and
  energy bit-for-bit. Full details and tests are in `crates/physis-mpm/src/viscoelastic.rs`
  and `tests/viscoelastic.rs`.
- **Plasticity** is rate-independent J2 (von Mises) plasticity with linear
  isotropic hardening `H`. Each particle carries the multiplicative split
  `F = F_e F_p` (the return map works on `b_e = F C_p⁻¹ Fᵀ`, so it is
  rotation-invariant), the equivalent plastic strain `α`, and the plastic work
  `D_p = ∫ (σ_y + H α) dα`. The return is a radial return in Kirchhoff stress,
  iterated on `b_e` so the final equivalent stress lands on `σ_y + H α`.

Measured acceptance, `cargo test -p physis-mpm`, debug profile, 2026-12-29:

| Criterion | Target | Measured | Test |
| --- | --- | --- | --- |
| Viscoelastic fixed-strain relaxation vs `exp(−t/τ)` | < 2 % | **1.496e-12 %** (200 steps, `r = 0.5`) | `tests/viscoelastic.rs` |
| Creep strain at `t = 10τ` vs equilibrium strain | < 2 % | **−0.348 %** (equilibrium `2.003e-3`) | `tests/viscoelastic.rs` |
| `τ = ∞` reproduces the elastic path | bitwise / 1e-14 | **bit-identical** over 50 steps (particles and energies) | `tests/viscoelastic.rs` |
| Finite-rotation objectivity (`R = 1.15 rad`, two axes) | 1e-10 relative | stress/overstress `R(·)Rᵀ`, reference `E_e` and free energy invariant | `tests/viscoelastic.rs` |
| Maxwell free energy + viscous dissipation material ledger | two-sided | work `16.465 J/m³`, dissipation `1.5275 J/m³`, worst closure `2.765e-4 J/m³` (0.002 %) | `tests/viscoelastic.rs` |
| Viscoelastic body shadow-energy + dissipation drift | small vs elastic reference | **0.807 %** vs elastic reference **0.519 %**; final Maxwell energy `3.51e-5 J`, dissipated `1.413e-4 J` | `tests/viscoelastic.rs` |
| Uniaxial tension first yield at `σ_y = 1000 Pa` | < 2 % | **+0.000 %** (1000.001 Pa) | `tests/plasticity.rs` |
| Residual axial strain after unloading vs `exp(α) − 1` | < 2 % | **0.000 %** (0.019815 vs 0.019815) | `tests/plasticity.rs` |
| Plastic ledger two-sided closure | small both signs | material point `[-8.87e-5, -1.29e-8] J/m³`; MPM bar `[-1.91e-4, -1.74e-5] J` | `tests/plasticity.rs` |

Details:

- **Relaxation / creep** — `E = 1e4 Pa`, `ν = 0.3`, `r = 0.5`, `τ = 0.05 s`.
  The relaxation run holds a 0.1 % uniaxial strain for 200 steps
  (`dt = τ/50`); the overstress ratio matches the exponential. The creep run
  imposes a constant nominal uniaxial stress of 10 Pa with zero lateral stress
  (solved by nested bisection) and reaches `2.003e-3` equilibrium strain at
  `t = 10τ`; the retarded time is `τ/r = 2τ`, so the remaining 0.348 % is the
  expected `e^{-5}` tail. In the elastic limit the solver's 50-step bar
  trajectory and energies are bit-for-bit identical to `Mpm`. The body energy
  test uses the 25-cell axial-mode bar: the initial stored free energy is
  `3.150278e-4 J` (`1.587912e-4` equilibrium + `1.562367e-4` Maxwell), the final
  Maxwell energy is `3.510749e-5 J`, the accumulated viscous dissipation is
  `1.413121e-4 J`, and `total_energy + dissipated` drifts by `0.807 %` against
  `0.519 %` for the elastic-limit reference. The material-point ledger closes
  to `2.765e-4 J/m³` (0.002 % of work).
- **J2 yield and unloading** — `E = 1e5 Pa`, `ν = 0.3`, `σ_y = 1000 Pa`,
  `H = 50 Pa`. A strain-driven uniaxial path with zero lateral stress first
  yields at 1000.001 Pa (0.000 % from `σ_y`), and after pulling to 3 % strain
  and unloading to zero stress the residual axial strain is 0.019815, exactly
  `exp(α) − 1` and 0.92 % from the small-strain estimate
  `ε_total − σ_y/E = 0.020`. The MPM bar (dx = 0.02 m, grips at the end
  layers) peaks at a mean equivalent stress of 1000.98 Pa, accumulates
  `α = 0.0211`, and unloads to `log(F_xx) = 0.0197` against `α = 0.0187`
  (5 % transfer difference). The two-sided mechanical ledger
  `K + ψ(F_e) + V_g − W_ext + D_p` has residual range `[-1.91e-4, -1.74e-5] J`
  on the bar (dissipated `1.4388e-2 J`); its gross grip work is `1.4644e-2 J`
  (`ΔK = 9.5933e-4 J` plus override work `1.3685e-2 J`). The material-point
  ledger residual range is `[-8.87e-5, -1.29e-8] J/m³` (dissipated
  `19.63098 J/m³`). The old one-sided creation check is replaced by these
  two-sided ranges.

### 7. Damage calibration, fracture energy and grip work accounting

- **Scalar damage** degrades stiffness by `(1 − d)`,
  `ψ(F, d) = (1 − d) ψ₀(F)`, `τ(F, d) = (1 − d) τ₀(F)`, with
  `d ∈ [0, 1]` and no healing (the crack phase that sets `d` never decreases,
  see [below](#fracture-energy-of-a-crack)).
- **Multiaxial driving invariant.** The damage variable is driven by the
  energy-equivalent tensile strain
  `κ = σ_eq/E`, where `σ_eq = √(2 E ψ₀(F))` if the largest principal Kirchhoff
  stress of `τ₀(F)` is positive and at least 10 % of `σ_eq`, and `κ = 0`
  otherwise. The gate removes compression-dominated states, including the
  Poisson lateral expansion of a compressed bar; rigid rotation leaves `ψ₀`
  and the principal stresses unchanged. In uniaxial stress `ψ₀ = ½ E ε²`, so
  `κ` is the axial strain to first order; under general 3-D stress the full
  energy norm enters, so `ψ₀ = ½ E κ²` in every stress state. (The strength
  envelope is therefore energy-equivalent: in equibiaxial tension the
  equivalent stress `E κ` reaches `f_t` at a largest principal stress of
  about `0.845 f_t`, not at Rankine `f_t`.)
- **Crack-band law.** With `ε₀ = f_t/E` and `ε_f = 2 G_c/(f_t ℓ_c)`, the
  undamaged stress ramps to `f_t` and the softening branch falls linearly to
  zero at `ε_f`. The **total** work per unit reference volume to fail the band
  is `½ f_t ε_f = G_c/ℓ_c` (the elastic energy at onset is part of the
  fracture budget, not an extra cost); the post-peak softening triangle alone
  is `G_c/ℓ_c − ½ f_t ε₀`. A fully failed band of volume `A ℓ_c` therefore
  dissipates `G_c A`. When `2 G_c/(f_t ℓ_c) ≤ ε₀` there is no softening range;
  `failure_strain()` is clamped to `ε₀` and such a band releases at least its
  stored onset energy `½ f_t ε₀` at failure. `FractureParams` exposes
  `failure_strain()`, `has_softening_range()`, `softening_work_density()` and
  `fracture_work_density()`.
- **Dissipation update.** `update_damage` dissipates `ψ₀(F) Δd`, so the
  accumulated damage dissipation integrates `∫ ψ₀ ḋ V₀`; because
  `κ = √(2ψ₀/E)`, a fully failed homogeneous band integrates to `G_c/ℓ_c`
  independently of stress triaxiality. Measured homogeneous-band tests:
  uniaxial `32.014111 J/m³` vs `32` (`+0.0441 %`, onset equivalent stress
  `200.474 Pa`), equibiaxial `32.027907 J/m³` (`+0.0872 %`, onset `200.269 Pa`),
  pure shear `32.027533 J/m³` (`+0.0860 %`, onset `200.006 Pa`), all at
  `d = 1`; the compression band gives `d = 0` and zero dissipation.
- **MPM bars.** On the z-bar/x-bar tension fixture `f_t = 200 Pa`,
  `G_c = 1.6 J/m²`, `ℓ_c = 0.05 m`, `E = 10 kPa`, spacing `0.01 m`, pulled at
  `0.02 m/s`, the peak mean axial stress is `190.909 Pa` (`−4.55 %` from
  `f_t`; the mean lags the crack, whose stress reaches `f_t` first), the
  internal damage dissipation is `6.1309e-3 J` against `G_c A = 5.7600e-3 J`
  (`+6.4 %`), with broken fraction `0.050`, mean damage `0.363`, released
  elastic energy `2.1736e-3 J` and stored elastic energy `9.8147e-5 J`. The
  two-sided closure residual range is `[-1.05e-3, -1.56e-5] J`, which is APIC
  transfer damping of the opening crack; tight two-sided closure is measured on
  the homogeneous band and on the free damaging bar below.
- **Grip work and override work.** A velocity grip replaces a node's natural
  velocity `v_nat` by `target`. The constraint's gross work is the impulse at
  the prescribed velocity,
  `W_grip = Σ m (target − v_nat) target = grip_kinetic_work + grip_override_work`,
  where `grip_kinetic_work = Σ ½ m (target² − v_nat²) = ΔK` and
  `grip_override_work = Σ ½ m (target − v_nat)²`. The override term is the
  **work surplus** supplied by the velocity constraint beyond `ΔK` and passed
  into the rest of the body through the forced velocity; it is **not**
  physical entropy and is not added to `dissipated`. Reports expose
  `external_work` (gross), `grip_kinetic_work` and `grip_override_work`; only
  internal damage/plastic work is in `dissipated`. The conservation identity
  is `K + ψ + V_g − initial − external_work + dissipated = 0`, asserted
  two-sidedly.
- **Two-sided closure measurements.** Elastic bar with grips (`f_t = 1e12 Pa`,
  no damage): gross work `6.7014e-2 J` (`ΔK = 2.9924e-2` + override
  `3.7089e-2`), stored+kinetic `6.6069e-2 J`, closure range
  `[-9.447e-4, -1.089e-4] J` (`1.41 %` of gross work); `damage_dissipation`
  and `dissipated` are exactly zero. Free damaging bar (pre-strained
  `diag(1.1, 0.97, 0.97)`, no grips): initial energy `3.4326e-2 J`, final
  stored `1.3554e-4 J`, dissipation `2.9073e-2 J`, closure range
  `[-1.962e-3, -2.453e-4] J` (`5.71 %` of initial), mean damage `0.853`.
  Plastic bar: gross work `1.4644e-2 J` (`ΔK = 9.5933e-4` + override
  `1.3685e-2`), closure range `[-1.912e-4, -1.742e-5] J`; the material-point
  plastic ledger closes to `[-8.87e-5, -1.29e-8] J/m³`.

#### Fracture energy of a crack

The law gives each unit of volume `G_c/ℓ_c`, so a crack costs `G_c` per area
only if the failed volume per area is `ℓ_c`. Computed point by point, the damage
localised on one or two layers whatever `ℓ_c` was, and the energy followed the
spacing: `D/(G_c A)` was 2.42 at the old default `ℓ_c = Δ` and fell in
proportion as `ℓ_c` grew.

`crack.rs` therefore solves the damage as a field, with the phase-field
regularised cohesive zone model of Wu (J. Mech. Phys. Solids 103, 2017) for
linear softening. With the crack phase `s ∈ [0, 1]` and `x = (1 − s)²`, it
minimises

```text
E(s) = ∫ g(x) ψ₀ + (G_c/ℓ_c) (1 − x) + (G_c ℓ_c/π²) |∇s|² dV
g(x) = 1 − d = x / (b + (1 − b) x),      b = ε_f/ε₀
```

subject to `s` never decreasing. Where the strain is uniform the gradient
vanishes and the minimum is the crack-band law above, so the calibration, the
onset at `f_t` and the homogeneous-band figures are unchanged. Where the damage
localises, the last two terms integrate to `G_c` per area over a profile of
width `ℓ_c`. The field lives on the reference positions of the points, linked
to their nearest neighbours, and is solved by projected Gauss–Seidel sweeps.
Points inside a grip are held intact: a crack at a free end has half a profile
and would cost half of `G_c`.

The default width is five spacings. Measured on slowly pulled bars, with `D`
the damage dissipation:

- one failed layer gives `D/(G_c A)` of 0.99 to 1.02, two layers 1.07 to 1.15,
  over widths of 3 to 8 spacings and openings `2 G_c/f_t` up to 1.6 spacings;
- the test bar above gives 1.27 with 2.5 points across the width and 1.06 with
  five, so refinement at a fixed `ℓ_c` converges;
- at an opening of 2.4 spacings the points can lose contact before the crack
  has failed, and `D/(G_c A)` can fall to 0.74.

A run prints a warning when `ℓ_c` is below three spacings or cells, when it is
so wide that no softening is left (`ℓ_c ≥ 2 E G_c/f_t²`), or when the opening
exceeds 1.6 spacings. A pull that is fast against the wave speed damages the
whole bar before it localises and costs more than one crack.

## Alternatives rejected

- **Cubic B-spline transfer (4 nodes/axis, 64 per particle)**: smoother and with
  a constant second moment, so APIC's normalisation is a scalar `4/dx²`. But it
  is ~2.4× the stencil work for a reference kernel, and the quadratic spline
  already hits 0.14 % on the wave-speed test and 0.579 % on the energy test.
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

- MPM is available to the DiscIR stage for bodies whose law is a hyperelastic,
  J2-elastoplastic, scalar-damage, coupled plastic-damage or objective
  viscoelastic solid in the large-deformation regime. The crate is 3D, SI,
  `f64`, CPU, and `unsafe`-free, like the rest of the core crates.
- Drift is reported every step (`StepReport`), so a run can be audited rather
  than trusted: momentum before and after the scatter, the three energies, the
  largest displacement, and the mass ledger.
- The transfer is the accuracy budget: energy drift is set by `dx` (0.579 % at
  25 cells, 0.095 % at 50), not by `dt` (0.165 pp over a factor of two). That is
  the knob a caller should turn, and it is why the ADR quotes both.
- Deferred:
  - **Explicit crack geometry** — the damage field gives a crack its energy
    and a finite width (§7). Re-seeding or splitting particles along the crack
    path, and an explicit discontinuity between its faces, are not implemented,
    so an opening beyond about 1.6 spacings can lose contact early.
  - **Anisotropic tissue mechanics** — the J2 and standard-linear-solid models
    here are isotropic. Fibre-reinforced viscoelasticity and anisotropic yield
    (e.g. Holzapfel–Ogden tissue laws) need a directional material frame per
    particle and are not in this crate.
  - **GPU** — `physis-gpu` owns the device kernels; the scatter/gather pair is
    the natural first kernel (sorted particle-to-node pairs), with the exact
    mass ledger either emulated in `f64` or relaxed to compensated `f32` sums
    on device (it would break the bit-exact claim, which must then be restated).
  - **Pressure/immersed-boundary coupling and capillary perfusion** — two-way
    drag coupling to `physis_discir::flow3d::Flow3D` is implemented and tested
    (`coupling.rs`, `coupling3d.rs`, fluid coupling on elastic/plastic/damage/
    plastic-damage bodies); the §5.4 capillary perfusion case still needs an
    immersed-boundary or cut-cell exchange with one shared `Grid3D`, and the MPM
    coupling carries drag (Stokes/Schiller–Naumann) rather than the full
    hydrodynamic pressure/added-mass force.
  - **Adaptive grids (SpaceIR)** — the node grid is uniform; sparse nodes come
    with §6.3.
  - **Mass-smearing repulsion** — not implemented; particle resampling for
    over-resolved points is implemented in `resample.rs` (`ResampledMpm`).
- **Selecting MPM from a law** (what the compiler needs): the law is a solid
  with a strain-energy/stress relation and no free surface in the flow sense;
  the `conserves` and geometry annotations say the domain is a
  `SoftVolume3D`-class body; and the expected strain or the law's declared
  deformation regime is *large* (beyond the small-strain assumption of a fixed
  mesh), or the body is annotated as breakable. Under those conditions DiscIR
  lowers to this MPM kernel with the law's Lamé parameters; small-strain
  elasticity on a bounded body would rather lower to a fixed-mesh solid solve.
