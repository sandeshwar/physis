# Physics domains: radiation, EOS, thermoelasticity, induction, polarisation, Earth/atmosphere/ocean, flight, orbits, ecology, scenarios, MD, quantum, astro and reacting flow

Formulation reference for the Phase 5 domain slices in `physis-sim`, the
reduced coupled scenarios, and the molecular/quantum/astrophysical
library modules. Every model here is a Rust library API in `physis-sim`
(not `.phys` syntax), SI units unless stated, with explicit domain
errors instead of fabricated results. Passing tests cover the stated
inputs and observables; they do not establish accuracy across a whole
domain (see the [capability matrix](capability-matrix.md) for assessed
evidence levels).

## Radiation exchange (`radiation.rs`)

Blackbody emission `E = sigma T^4` with the exact SI Stefan-Boltzmann
constant `sigma = 5.670374419e-8 W/(m^2 K^4)`, Wien displacement
`lambda_max T = 2.897771955e-3 m K`, and net radiative exchange
between the two diffuse-gray surfaces of a complete enclosure. The
exchange is that of three resistances in series,
`q = sigma (T1^4 - T2^4) / ((1-e1)/(e1 A1) + 1/(A1 F12) + (1-e2)/(e2 A2))`,
for any two areas and view factor with `A1 F12 <= A2` (reciprocity). A
reradiating third surface is out of scope.

## Equations of state (`eos.rs`)

Van der Waals pressure `P = nRT / (V - nb) - a n^2 / V^2` (rejected
unless `V > nb`), critical-point relations
`Tc = 8a / (27Rb)`, `Pc = a / (27b^2)`, `Vc = 3nb`, a
constant-heat-capacity adiabatic reaction temperature, and the
ideal-gas entropy change `dS = nR ln(V2/V1) + nCv ln(T2/T1)`.
Measured check (test `vd_w_critical_point_co2`, asserting `< 2%`):
CO2 with handbook `a`, `b` gives `Tc = 303.78 K` (experiment
304.1 K, within 0.2%) and `Pc = 7.394e6 Pa`. The agreement is a
property of the fitted `a`, `b`, not a prediction for arbitrary gases.

## Thermoelasticity (`thermoelastic.rs`)

A uniform prismatic bar (`BarThermal`: length, area, Young's modulus,
expansion coefficient `alpha`, which may be zero or negative). Free
thermal strain is `alpha * dT`; fully constrained heating gives the
compressive stress `-E alpha dT` and force `-E A alpha dT` (tensile
positive). Uniform temperature and uniaxial response only: no
gradients, bending, plasticity or creep.

## Electromagnetic induction (`induction.rs`)

Faraday/Lenz EMF `emf = -dPhi/dt` (and `-N dPhi/dt` for an `N`-turn
coil, `-M dI1/dt` mutual), solenoid self-inductance
`L = mu0 N^2 A / l`, magnetic-circuit reluctance and flux, and
inductor stored energy `1/2 L I^2`. `MU0` here is the CODATA
approximate value `1.25663706127e-6 H/m` (for hand-checkable solenoid
values); `em::MU_0` is the exact derived `1/(epsilon_0 c^2) =
1.25663706144e-6` — they differ in the last shown digits by design.
Lumped magnetic circuits only; no eddy currents or distributed fields
(the FDTD solver in `em.rs` is separate).

## Polarisation and radiative transfer (`polarization.rs`)

Jones calculus for fully polarized plane waves (partially polarized
light would need Stokes vectors): Jones vectors/matrices with
rotation, horizontal/vertical/angled polarizers, intensity
`|Ex|^2 + |Ey|^2`, and polarized Fresnel reflectance/transmittance
(`fresnel_rt_polarized`, s and p separately). Two-stream radiative
transfer: hemispheric reflect/transmit for asymmetry factor `g` and
optical depth `tau` (`two_stream`, `two_stream_atmosphere`). The absorbing
model solves the two-stream equations with the back-scattering rate
`omega (1 - g)`. It gives the Beer–Lambert pure-absorption limit (`omega = 0`,
`T = exp(-tau)`), the pure-forward-scattering limit (`g = 1`, where only
absorption attenuates) and `T = 1/(1 + (1 - g) tau)` without absorption. It is
not a delta-Eddington or discrete-ordinates solver. Complements the unpolarized geometric rays in `optics.rs`, which
carry no polarization state.

## Earth, atmosphere and ocean (`earth.rs`, `atmosphere.rs`, `ocean.rs`)

- **Groundwater (`earth.rs`):** Darcy flux `q = -K dh/dx` in a
  confined aquifer, a 1D head solver (`solve_head_1d`) with face
  fluxes, and the 1D elastic wave equation used for seismic-wave
  checks (`wave1d_displacement`, which rejects a Courant number above
  one). Confined, saturated, 1D only.
- **Atmosphere (`atmosphere.rs`):** planetary emission temperature
  `Te = (S (1 - a) / (4 sigma eps))^(1/4)`, dry adiabatic lapse rate
  `g / cp`, potential temperature
  `theta = T (pref / p)^(R/cp)` and its inverse. Analytic endmember
  relations with no state; the integrating convective atmosphere is
  the separate `weather` module (its own `cp = 1004`, `R = 287.05`).
  Out-of-range inputs (negative radicand) yield the IEEE result
  rather than a silent clamp.
- **Ocean tides (`ocean.rs`):** harmonic constituents
  `A cos(speed t - phase)` summed by `tide_height`. The standard set
  `m2_s2_n2_o1_standard` ships M2, S2, N2, K1 and O1 at equilibrium
  amplitudes/rates with zero phase. This is the equilibrium-tide
  harmonic form: local amplitudes and phases for a real port come
  from observation, and no shallow-water tide-gauge physics is
  included.

## Flight attitude dynamics (`aero6dof.rs`)

Rigid-body rotation: quaternion kinematics (`q = [w, x, y, z]` scalar
first, body-to-world) coupled to the Euler equations for body angular
velocity with diagonal body-frame inertia, integrated by RK4. Torque
is a caller input in the body frame: there is no gravity,
aerodynamic or control model, so this is attitude propagation, not a
flight model. Torque-free checks (angular-momentum/energy behaviour
of the discretisation) are the tested fixtures.

## Orbital perturbations (`perturbations.rs`)

First-order secular J2 rates: nodal regression
`Omega_dot = -(3/2) J2 (Re/p)^2 n cos i` and apsidal precession,
with mean motion `n = sqrt(mu / a^3)`. Measured check: an ISS-like
orbit (`a = 6771 km`, `e ~ 0`, `i = 51.6 deg`) gives a nodal rate of
**-5.02 deg/day** (test asserts within 20% of -5 deg/day). Secular
rates only — no short-periodic terms, drag, or third-body effects;
point-mass orbits live in `orbit.rs`, relativistic precession in
`astro.rs` below.

## Ecology population dynamics (`ecology.rs`)

Lotka-Volterra predator-prey (`dx/dt = alpha x - beta x y`,
`dy/dt = delta x y - gamma y`) and logistic growth
(`dx/dt = r x (1 - x/K)`), integrated with classic RK4. The
coexistence equilibrium is `(gamma/delta, alpha/beta)`; near it the
cycle period linearises to `2 pi / sqrt(alpha gamma)` — far from it
the (conservative, neutrally stable) cycle period is
amplitude-dependent, and RK4 phase error accumulates over many
cycles. No stochasticity, age structure or spatial dynamics.

## Integrated environment scenarios (`scenarios.rs`)

Eight reduced coupled models, each with prescribed forcing,
hand-set constant parameters and an internal balance or analytic
check: coastal flooding (rain to flood load), earthquake response
(shaking to roof motion), bridge failure, landslide (slope
saturation), aircraft flight (gust displacement), ocean ecosystem
(temperature-dependent; logistic growth above 0 °C, plain mortality
below), planetary environment (orbital heating with
eclipse), and wildfire (wind-biased spread). **Honesty scope:** these
are deliberately reduced toy couplings (one to four state variables)
demonstrating the direction of an interaction. None is a validated
forecast; predictive use at a real site requires measured boundary
conditions, calibrated parameters, convergence studies and comparison
against observations (see [environment](environment.md)).

**Coupling-graph migration (depth round 3).** Two of the eight scenarios — `coastal_flooding` and `ocean_ecosystem` — now execute internally through `physis_runtime::coupling::run_exchange` with **zero measured deviation** from their pre-migration implementations (bitwise for coastal, exact totals for ocean; rollback test included — see [runtime](runtime.md)). The remaining six stay bespoke per-scenario code. Migration changes the execution driver only: model equations, hand-set parameters and the honesty scope above are unchanged — still reduced toy couplings, not validated forecasts.

## Molecular dynamics (`md.rs`)

Lennard-Jones dynamics in a periodic orthorhombic box (SI units;
direct `O(n^2)` summation, no neighbour lists/Ewald/constraints).
Potential `U(r) = 4 eps [(sigma/r)^12 - (sigma/r)^6]`, truncated at
the cutoff (2.5 sigma by default) and shifted so `U(cutoff) = 0`; the
force is the unshifted LJ force, also truncated, so it jumps at the
cutoff (the shifted potential stays continuous; pairs crossing the
cutoff cost some integrator accuracy on that step). Minimum-image
convention, so a cutoff above half the shortest box length is
rejected; positions are unwrapped for mean-squared displacement.
Velocity-Verlet integration; temperature counts `3N - 3` degrees of
freedom (centre-of-mass motion removed analytically). Measured
check: NVE argon-like system, relative energy drift **3.3e-5 over
2000 steps** (test asserts `< 1e-4`; momentum drift asserted
`< 1e-12` relative). No electrostatics, Ewald summation, constraints
or free-energy machinery.

## Quantum wavepacket propagation (`quantum.rs`)

One-dimensional time-dependent Schrodinger equation by the split-step
Fourier (Strang) method on a periodic box (`x_j = (j - n/2) dx`),
plus exact particle-in-a-box and harmonic-oscillator spectra.
Gaussian wavepackets are normalised on entry. Measured checks:
norm drift **8e-14** over the tested propagation (unitary split-step)
and the harmonic-oscillator half-period sign flip reproduced to
**1e-6**. 1D, single-particle, box-periodic only: no
multi-particle, 3D, or self-consistent-field physics.

## Astrophysical reference models (`astro.rs`)

- **N-body:** softened Newtonian gravity with kick-drift-kick
  leapfrog; the tested case is a bound binary (conserved quantities
  of the softened system). Softening is explicit — coincident bodies
  with zero softening are rejected.
- **Lane-Emden polytropes:** `theta'' + (2/xi) theta' + theta^n = 0`
  integrated with RK4 from the centre series solution to the first
  zero (`0 <= n < 5`). Measured checks: the `n = 1` first zero is
  3.141592730427 against `pi` (2.4e-8 relative), the `n = 1` profile at
  `xi = 1, 2, 3` matches the analytic `sinc` form `sin(xi)/xi` to
  `<= 1.4e-12` relative, and the `n = 3` first zero is 6.8968486380
  against 6.89684862 (2.6e-9 relative). The tests now assert
  `< 1e-6` for both zeros and `< 1e-9` for the profile.
- **Schwarzschild precession:** perihelion advance from the
  `u(phi)` orbit equation, compared with the first-order formula
  `6 pi mu / (c^2 a (1 - e^2))` per orbit. For the tested
  configuration the measured value is 0.0104004288 rad/orbit against
  0.0103568989 expected, i.e. **0.42%** relative; the test asserts
  agreement within **0.5%**. The first-order formula is itself an
  approximation, so this is a consistency check against that
  approximation on one configuration, not an independent GR benchmark
  or a convergence study.

## Reacting flow (`reacting_flow.rs` in `physis-sim`)

Module: [`reacting_flow.rs`](../crates/physis-sim/src/reacting_flow.rs)
API: `ReactingFlow1d` + `ReactingFlowParams` over a uniform periodic
1D grid carrying temperature `T` (K) and fuel mass fraction `Y`:

```text
dT/dt = alpha_T * d2T/dx2 + Q * k(T) * Y
dY/dt = D_Y * d2Y/dx2 - k(T) * Y,   k(T) = A * exp(-Ea / (R T))
```

with separate thermal/species diffusivities and the Arrhenius factor
evaluated by `physis_reaction::Arrhenius` (no local copy;
`physis-sim -> physis-reaction` is acyclic). There is **no advection**:
the front propagates purely by diffusion-assisted ignition, as in a
planar laminar premixed flame in a quiescent mixture. Time integration
uses **Strang splitting** (half diffusion / full reaction / half
diffusion): explicit FTCS diffusion under the `dt * max(alpha_T, D_Y) /
dx^2 <= 1/2` bound enforced by the constructor, and a pointwise RK4
reaction step substepped so `h * k_max <= 0.05`, with `k_max` the rate at
the hottest temperature a cell can reach by burning all its fuel, so an
ignition inside a step stays resolved.
The heat proxy `H = T + Q (1 - Y)` is invariant under the reaction step
and conserved by periodic diffusion.

Measured evidence: the inert (no-reaction) heat proxy drifts by
`1.455e-11` over 100 steps (asserted `<= 1e-10`); a propagating flame
measures **flame speed 0.02768 m/s against a thermal-theory (ZFK-type)
estimate of 0.03340 m/s, ratio 0.829** (the test asserts the ratio lies
in **0.75–0.90**, a bounded comparison to the estimate, not equality or
validation against measured flame data);
fuel/temperature stay bounded and the `900 K` isotherm position
interpolates between cells; invalid parameters (grid size, spacing,
step, diffusivities, rates) are rejected. Bounded E2 (PM-28). Limits:
1D planar, quiescent, prescribed constant diffusivities and single-step
first-order kinetics with a fitted `Q`; no advection/flow coupling, no
density/velocity coupling, no detailed chemistry or transport
coefficients. Reaction-diffusion coupling lives in this `physis-sim`
model, not in a `physis-discir` flow solver (see also the pointer in
[numerics](numerics.md)).

## Reproduce

```sh
cargo test --locked -p physis-sim --lib radiation --lib eos -- --nocapture
cargo test --locked -p physis-sim --lib md --lib quantum --lib astro -- --nocapture
cargo test --locked -p physis-sim --lib scenarios
cargo test --locked -p physis-sim --lib reacting_flow -- --nocapture
```

Measured values quoted above (`eprintln!` output in the tests) appear
with `--nocapture`.
