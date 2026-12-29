# Wave 1 (Phase 0) independent review — physical evidence slice

Reviewer: independent reviewer (not the author), team task `task-2`, agent `rev-physical`.
Slice reviewed: `docs/evidence/physical.json` at revision `d48b05e` (PM-01 … PM-12).
Edits made only to `docs/evidence/physical.json` (this file is the second permitted file). No other slice, the merged registry, or any code was touched.

## Method and level definitions

- Every `formulation_doc` was opened and checked for the governing equations/regime the entry claims; every linked test was opened and its assertions (exact values, tolerances, convergence ratios, budgets) compared with `evidence_level`/`level_scope`.
- Levels per `docs/scientific-validation.md:23-24`: E1 = functionally tested (automated examples, validation, failure handling, regressions); E2 = numerically verified (exact/manufactured solutions, convergence, relevant physical balances).
- Every `reproduce` command was run from the repo root where cheap (all 12 were run; see table). Runs were made in the current Wave-1 working tree, which contains **uncommitted changes by other slices** — notably a constants migration changing gravity `9.81 -> 9.80665` in `crates/physis-sim/src/marine.rs`, `weather.rs`, `shallow.rs`, `liquid.rs`, `flood3d.rs` (`git diff`, 1–3 lines each). Two reproduce targets are red for that reason alone (PM-07, PM-09); this is flagged in the JSON limitations, not hidden.
- All 12 `formulation_doc` paths and all 28 linked test paths exist. IDs and schema unchanged; `python3 scripts/check-evidence.py` passes (12 physical entries).

## Summary

| ID | Level (before -> after) | Verdict | Reproduce run (working tree) |
| --- | --- | --- | --- |
| PM-01 | E1 -> E1 | confirmed | PASS (experiments 6/6, experiment_modules all pass) |
| PM-02 | E1 -> E1 | corrected (doc split) | PASS (contact 31/31) |
| PM-03 | E2 -> E2 | corrected (doc split) | PASS (frame 8/8) |
| PM-04 | E2 -> E2 | corrected (doc gap) | PASS (material_3d 4/4) |
| PM-05 | E2 -> E2 | confirmed | PASS (shallow 4/4) |
| PM-06 | E2 -> E2 | corrected (doc split) | PASS (gas 9/9) |
| PM-07 | E1 -> E1 | corrected (doc + reproduce status) | **FAIL 19/21** (g-migration, see below) |
| PM-08 | E1 -> E1 | confirmed | PASS (coast 2/2) |
| PM-09 | E1 -> E1 | corrected (reproduce status) | **FAIL 7/8** (g-migration, see below) |
| PM-10 | E1 -> E1 | confirmed | PASS (electrostatic 4/4) |
| PM-11 | E2 -> E2 | confirmed | PASS (acoustics 3/3) |
| PM-12 | E2 -> E2 | corrected (scope precision) | PASS (orbit 7/7) |

**Downgraded: none.** Every E2 scope claim is backed by asserted exact/convergence/budget checks in its linked tests (details below), and every E1 scope accurately bounds its tests. Five E1 entries (PM-02, PM-08 landscape part, PM-09, PM-10, parts of PM-07) contain analytic exact-value assertions; their E1 levels are conservative (no convergence claim is made), so they are not overstated. Whether PM-02/PM-09/PM-10 should become E2 (bounded) is a lead policy decision — this review does not upgrade claims.

## Per-entry verdicts and evidence

### PM-01 Simulation experiments — confirmed (E1)

- Doc: `docs/simulations.md` is the experiment guide for exactly these entry points (CLI `simulate`/`run`, SI units, failure behaviour, Verification section). Regime match.
- Tests: `experiments.rs` asserts CSV row counts, SI values (e.g. 500 V/m plates, wave sample times `0.5/32`), and failure atomicity (pre-existing CSV content `keep me` preserved at line 141; no file created on failure, line 158). `experiment_modules.rs` asserts compile plans, SI conversions and budgets at 1e-9–1e-12. `geometry.rs` asserts exact mesh volumes/bounds (lines 42–58). Functional/CLI scope as claimed.
- Reproduce: PASS. Note (no JSON change): the reproduce command covers the two CLI targets but not `geometry.rs`; this matches the slice-wide convention of one representative target per entry.
- Limitations/next_work (GPU wave/acoustics only; conservation does not qualify splash/cloud shapes) match `docs/simulations.md` lines 5–6 and Verification section. Honest.

### PM-02 Rigid contact and fracture — corrected (E1 confirmed)

- Doc: `docs/contact-solver.md` documents slider constraints, solver counters, warm-start/Coulomb-limit behaviour — it does **not** document the impulse/restitution equations or fracture splitting. Fracture formulation is in `docs/fracture.md` (impulse threshold, plane cut, momentum/energy preservation at the cut). Corrected by noting the split in `level_scope`.
- Tests: `contact.rs:32` `unequal_elastic_masses_match_analytic_impact`, symmetric/oblique exact cases, Coulomb-limit spin (line 58); `contact_tensor.rs:111` `symmetric_top_agrees_with_exact_precession`, exact bar/tetrahedron inertia (lines 23, 54); `fracture.rs:27` exact rectangular inertia after offset cut, momentum/energy totals for oblique cuts (line 79). Analytic + balance assertions as scoped; no refinement-convergence claim — E1 is conservative, not overstated.
- Reproduce (`--test contact`): PASS 31/31.
- Limitations (check penetration/impulse balance; fracture needs material calibration) match `docs/fracture.md` (threshold/plane are caller inputs; no crack-path or strength prediction). Honest.

### PM-03 Structures and earthquakes — corrected (E2 confirmed)

- Doc: `docs/truss.md` documents truss strain `ε=(l−L)/L`, plasticity/fatigue laws, frame Hermite/geometric-stiffness buckling with the Euler table — but not seismic dynamics. The seismic equations `M u'' + C u' + K u = −M 1 a_ground`, Rayleigh damping, Newmark β=1/4 γ=1/2 are in `docs/seismic.md`. Corrected in `level_scope`.
- Tests: `frame.rs:77` critical-load error strictly decreases under refinement for multiple end conditions (`error < previous`, final `< 4e-5`); beam-column displacement vs closed form at 1e-6 (line 199). `seismic.rs:50` Newmark error ratio `> 3.9` per halving (quadratic) to the damped step response; modal-superposition match (line 84). `truss.rs:246` axial wave second-order (ratio 3.9–4.1), closed-form plastic loading/unloading (line 54). Genuine convergence + exact checks: E2 justified.
- Reproduce (`--test frame`): PASS 8/8.
- Limitations (elastic buckling vs prescribed ground motion are separate models; no nonlinear collapse/soil) match both docs. Honest.

### PM-04 Deformable materials — corrected (E2 confirmed)

- Doc: `docs/adr/0013-material-point-method.md` documents neo-Hookean `ψ(F)`, `τ = μ(FFᵀ−I) + λ lnJ·I`, transfers, and J2 plasticity with hardening (§6). It does **not** document the scalar damage law — §Consequences still lists fracture/damage-variable modelling as deferred, which the current `FractureParams` code contradicts. Corrected in `limitations` (damage law lives in the tests, `docs/architecture.md:1198,1416`, and code).
- Tests: `material_3d.rs` z-bar wave speed vs `sqrt(E/ρ)` within 5% and distinguished from dilatational speed (lines 158–163); J2 first yield at `σ_y` within 2%, von Mises equivalent within 2%, residual strain vs `exp(α)−1` at 1e-9 (lines 249–285); damage peak stress vs `f_t` within 5% and dissipated energy vs `G_c·A` within 10% with non-creation ledger (lines 479–498). `wave_speed.rs` analytic bar speed; `plastic_damage.rs` exact limit reductions (damage-off reproduces J2, plasticity-off reproduces scalar damage at 1e-14) and summed dissipation ledger. Exact/balance assertions as scoped; no convergence claim is made — E2 (bounded) justified.
- Reproduce (`--test material_3d`): PASS 4/4.
- Limitations (specific constitutive laws only; compare against independent measurements) honest; the added doc-gap note is now explicit.

### PM-05 Water and flooding — confirmed (E2)

- Doc: `docs/fluids.md` documents the depth-averaged Saint-Venant model with hydrostatic reconstruction/HLL and its exclusions (viscosity, friction, droplets, air), and the 3D marker/FLIP projection solver with whole-cell interface and first-order advection. The liquid splash solver is only sketched there; the entry correctly bounds `liquid` to exact droplet ballistics.
- Tests: `shallow.rs` Ritter dam-break error `< 0.012` and shrinking at every refinement (lines 49–53), lake-at-rest to 1e-13 with dry islands (lines 4–21); `flood3d.rs` hydrostatic pressure to 1e-4 (line 31), Laplace gate-pressure convergence ratio `< 0.3` per refinement (lines 133–165); `liquid.rs:11` exact ballistic trajectory to 1e-12. Convergence + exact checks: E2 justified with the stated bounds.
- Reproduce (`--test shallow`): PASS 4/4 (also passes after the working-tree g change, since both sides share the same `G`).
- Limitations (depth averaging; whole-cell terrain; no resolved air/surface tension; no droplet-size prediction) match `docs/fluids.md` and `docs/simulations.md` Splash section. Honest.

### PM-06 Gas and reactions — corrected (E2 confirmed)

- Doc: linked `docs/simulations.md` describes blast/finite-rate behaviour qualitatively (§Blast, §Reacting gas) but states no Euler equations, no finite-rate law, and nothing about the spatial SSA solver. The governing formulations are split: Euler gas in `docs/fluids.md` (§Compressible gas), reaction rate laws (`k ∏ cᵢ`, Arrhenius, etc.) and the continuum bridge in `docs/adr/0008-reaction-kinetics.md` — which itself predates `SpatialSsa` ("No spatial SSA"), so no single doc covers all three test files. Corrected in `limitations`/`next_work`.
- Tests: `gas.rs` Sod exact Riemann profile (star pressure 0.30313018, velocity 0.92745262 asserted; mean density error `< 0.012` and `< 0.65×` coarse, lines 33–44) — two-grid convergence, weaker than PM-03/11/12 but present and accurately scoped; `gas_chemistry.rs:84` mass-action vs exact equal/unequal-reactant solutions at 5e-14, species/energy budgets at 5e-13; `spatial.rs:85` fitted diffusion length vs analytic `sqrt(D/k)` within 10% (seeded SSA, `0x5EED`). E2 justified.
- Reproduce (`--test gas`): PASS 9/9.
- Limitations (simplified rate laws; per-fuel/mixture/temperature checks needed) match `docs/simulations.md` §Reacting gas ("cannot predict real ignition or flame speeds"). Honest; `next_work` now also owns the missing formulation doc.

### PM-07 Weather — corrected (E1 confirmed at slice revision; reproduce red in working tree)

- Doc: linked `docs/weather-profile.md` documents only vertical-profile initialization (hydrostatic pressure integration from a sounding) — it does not document the moist-atmosphere model (incompressible buoyant flow, cloud/rain microphysics, budgets) that `weather.rs`/`weather_frozen.rs` test. That regime is documented in `docs/simulations.md` §Weather and §Ground, wind and rain (flat ground/lid column, moisture budget, terrain/forecast exclusions). **Corrected: `formulation_doc` changed to `docs/simulations.md`**, with the profile doc noted in `level_scope`.
- Tests: `weather.rs` equilibrium humidity vs independent Tetens fit within 0.5% (line 36), evaporation cooling exact at 1e-12 (line 51), settling flux `side·1.2·rain·fall_speed` at 1e-12 (line 66), water/moist-static-energy budgets at 1e-12–1e-14; `weather_frozen.rs` freeze/melt/sublimation budgets and solar ledger. Balance/functional checks as scoped; no observed-weather claim. E1 justified.
- Reproduce (`--test weather`): **FAIL 19/21 in the current working tree** — `background_profile_matches_prescribed_humidity_and_temperature_inversion` (weather.rs:316, tolerance 1e-12) and `unstable_layer_mixes_vertical_smoke_while_an_inversion_prevents_it` (weather.rs:430, tolerance 1e-13). The only uncommitted change to `crates/physis-sim/src/weather.rs` is `G: 9.81 -> 9.80665`; at slice revision `d48b05e` code and test constants agree. Recorded in `limitations`: must be re-run green after the constants migration lands. Level retained at the slice revision; the working-tree failure is another slice's in-flight edit, not a scope overstatement in this entry.
- Limitations (flat lower boundary; no observed comparison) match `docs/simulations.md`. Honest.

### PM-08 Integrated environments — confirmed (E1)

- Doc: `docs/environment.md` documents the coupled scene (systems/limits table, synchronization, Verification scope section) including single-mode trees and point-mass aircraft — matching the entry's limitations verbatim in substance.
- Tests: `coast.rs` subsystem clocks synchronized to 1e-9 (lines 16–17), water-balance error `< 1e-10` (line 39); `landscape.rs` tree cantilever displacement vs analytic at 1e-9 and bending stress at 1e-8 (lines 79–81), aircraft bank acceleration exact at 1e-12 (line 63); CLI `environment.rs` frame/export output and invalid-input exit code 2 with no file created. Functional + one analytic check, as scoped. E1 justified (no convergence claim for the coupled scene).
- Reproduce (`--test coast`): PASS 2/2.
- Limitations/next_work (single bending mode; point-mass aircraft; attitude dynamics open) match the doc table. Honest.

### PM-09 Marine motion — corrected (E1 confirmed at slice revision; reproduce red in working tree)

- Doc: `docs/marine.md` (§Forces and behaviour) documents Archimedes acceleration `g(ρwater/ρfish − 1)`, quadratic drag `−k|v|v` with `k = 3Cdρwater/(4Lρfish)`, exact passive decay/terminal speed claims, and no-back-reaction coupling. Regime match.
- Tests: `marine.rs` drag travel distance vs closed form (line 38), Archimedes acceleration exact at 1e-12 (lines 57–58), terminal velocity vs `(a/k)^½` at 1e-5 (line 64). As scoped; E1 conservative (analytic checks present, no convergence/field claim).
- Reproduce (`--test marine`): **FAIL 7/8 in the current working tree** — `archimedes_force_and_terminal_speed_match_closed_forms` panics at `marine.rs:57` (`position[2] − 2·acceleration < 1e-12`). Cause verified by diff: uncommitted `buoyancy()` change `9.81 -> 9.80665` in `crates/physis-sim/src/marine.rs` vs the test's hard-coded `9.81` (test line 45); at `d48b05e` both are 9.81. Recorded in `limitations`; re-verify green after the constants migration.
- Limitations (prescribed flow; no two-way feedback) match §Connecting a water model. Honest.

### PM-10 Electrical and thermal fields — confirmed (E1)

- Doc: `docs/simulations.md` (§Couple heat and electricity, §Plates) documents the regime qualitatively: linear resistivity, instantaneous electrical equilibration, insulated solid, omits contact resistance/phase change; uniform 500 V/m plate field. No Poisson/Joule equations are written — acceptable for an E1 entry whose scope claims only tested-configuration checks.
- Tests: `electrostatic.rs` constant field on every axis (line 22), manufactured parabolic slab `x(1−x)` voltage to 1e-10 and field `(2x−1)` to 1e-9 (lines 48–49); `electrothermal.rs:17` homogeneous box vs integrated analytic temperature/current (`dθ/dt = 5/(1+0.004θ)`, rise asserted at 3e-5, current at 2e-6). Exact checks at tested configurations, no refinement study — as scoped. E1 is conservative; an E2 (bounded) upgrade would need a lead policy decision plus a refinement study to match PM-03/11/12.
- Reproduce (`--test electrostatic`): PASS 4/4.
- Limitations/next_work (check conductivity/boundary assumptions per device) match the doc exclusions. Honest.

### PM-11 Sound, light and electromagnetic waves — confirmed (E2)

- Doc: `docs/simulations.md` (§Sound and diffraction: linear wave equation, constant speed, reflecting walls; §Wave: staggered E/B, speed `c/n`, Yee CPU/GPU; §Optics: Fresnel losses, Snell refraction/reflection, omits diffraction/interference). Governing regime documented at experiment level.
- Tests: `acoustics.rs` duct error ratio `3.9..4.1` per refinement (second order, line 24) and energy conservation at 1e-10; `em.rs` plane-wave error coarse/fine `> 3.85` with fine `< 0.001` on all axes at n=1, 1.5 (lines 62–68), Gauss-law divergences `< 1e-20`, dielectric-interface Fresnel amplitudes −1/3, 2/3 at 0.005; `optics.rs` Snell/Fresnel interface helper exact at 2e-12 (line 7). Convergence + analytic cases as scoped (optics explicitly bounded). E2 justified.
- Reproduce (`--test acoustics`): PASS 3/3.
- Limitations (ray tests cover refraction/reflection only; separate resolution/dispersion checks needed) match §Optics/§Sound. Honest.

### PM-12 Gravity and orbits — corrected (E2 confirmed)

- Doc: `docs/orbit.md` documents Newtonian gravity without softening, Yoshida fourth-order symplectic composition with substep limits, `L/(4πr²)` irradiance, equilibrium temperature, and explicit omissions (relativity, tides, eclipses, stellar evolution). Regime match. Scope precision corrected: `solar.rs` budgets (`solar_energy` 7.5e8, reflected 2.5e8 asserted at lines 12–14, 32–33) belong to the weather-air solar ledger, distinct from the orbit flux/equilibrium checks (`orbit.rs` lines 62–104: 1361 W/m², 254.6 K, `L=4πR²σT⁴`) — now stated in `level_scope`.
- Tests: `orbit.rs` Kepler return ratio `15.5..16.5` per step halving (fourth order, line 40), fine error `< 1e-6`; 100-orbit energy/angular-momentum invariants to 1e-9/1e-12 (lines 54–57). `solar.rs` incident/albedo/energy budgets exact as above. E2 justified.
- Reproduce (`--test orbit`): PASS 7/7.
- Limitations (Newtonian gravity, idealized radiation; stellar interiors planned) match doc. Honest.

## Cross-cutting findings for the lead

1. **No level is overstated; no downgrades.** Each E2 entry's scope is backed by at least one asserted convergence ratio or exact-solution/budget check in its linked tests (PM-06's Sod claim is two-grid only — the weakest E2 here, but it also has exact star-state and 5e-14 mass-action asserts). Each E1 scope's wording matches its tests.
2. **E1 entries are conservative where analytic asserts exist** (PM-02 exact impacts/precession, PM-09 closed-form drag/terminal velocity, PM-10 manufactured Poisson slab + integrated electrothermal solution). Under the `scientific-validation.md` table these are E2-style evidence at tested configurations, but without refinement/convergence the matrix authors kept E1. Upgrading is a policy call for the lead; this review recommends deciding once and applying it consistently (PM-04 is E2 on analytic+budget checks alone, which is the closest precedent).
3. **Single-`formulation_doc` schema strains multi-system rows.** PM-02 (contact+fracture), PM-03 (truss/frame+seismic), PM-06 (Euler gas+finite-rate chemistry+spatial SSA) each span docs no one of which covers all parts; PM-04's ADR additionally trails the code (damage implemented, ADR says deferred). The JSON now names the split in `level_scope`/`limitations` instead of implying one doc covers all. Consider allowing a doc list in a future schema revision.
4. **Reproduce convention**: each command names one representative target (PM-01 names two CLI targets), not the full linked test set. All 12 commands are concrete and runnable from the repo root (all were executed).
5. **Action required before merge (outside this slice's write scope)**: PM-07 and PM-09 reproduce targets are red in the Wave-1 working tree solely because of the uncommitted `9.81 -> 9.80665` constants migration (`crates/physis-sim/src/weather.rs`, `marine.rs`) whose tests were not updated in lockstep. Whoever lands the constants migration must update `weather.rs:316,430` and `marine.rs:45-57` expectations (or pin tolerances) and re-run both commands green; the JSON limitations now say so explicitly.
6. JSON changes were limited to: PM-02/PM-03/PM-12 `level_scope` clarifications, PM-04/PM-06 `limitations` doc-gap notes (PM-06 `next_work` likewise), PM-07 `formulation_doc` correction (`docs/weather-profile.md` -> `docs/simulations.md`) plus `level_scope` note, and PM-07/PM-09 reproduce-status caveats in `limitations`. No IDs, levels, tests, or schema changed.
