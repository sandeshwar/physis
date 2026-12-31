# Changelog

## What this is

Physis is a declarative, physics-native language for describing domains,
materials, fields, conservation laws, reactions, multiphysics couplings and
solver strategy in math-aligned syntax, with the long-term goal of a compiler
that checks dimensions, topological form, frame and conservation before
generating numerical code. The current tree is a 21-member workspace (20
crates in `crates/` plus `xtask`) that runs a vertical slice end to end:
**Stage 1 (syntax, typed PhysIR and the checker) is done**, much of
**Stages 2–3 (lowering and library-level solvers) is implemented across the
crates**, and **Stages 4–5 (hardware backend for the whole stack and the
scale/renormalisation runtime) have not been attempted** beyond the slices
listed below.

## Unreleased

### Conservation and solver selection

- Moving thermal bodies keep their represented volumes when the cell mask
  changes. The report exposes the per-phase weights and the energy error
  introduced by the transfer. Body travel includes a trial displacement check.
- Adaptive heat transport uses local capacity and conductivity on CPU and GPU.
  The CPU accounts for heat crossing the boundary when velocity is nonzero.
- Explicit co-reactants limit reaction extent during warm-up and measurement.
  Implicit reservoirs contribute to the element supply. Sparse stochastic
  channels retain fractional transfers as the active region grows.
- 3D reactions exchange substrate between cells and walls at rates that depend on
  the species, share it independently of channel order, and start from the settled
  steady state. The published tissue figures changed (see `docs/claims-audit.md`).
- Coupled fields that feed back on each other use SSP-RK3. Thermal stress in
  `.phys` may be declared for plane stress or plane strain.
- 2D heat carried by a moving fluid takes Heun steps on CPU and GPU, since the
  former Euler half steps amplified the second-order upwind flux.
- `physis resume` continues by simulated time. `--upscale` accounts for heat
  capacity and box size. Soft bodies reject properties they would ignore, and
  buoyancy follows the declared gravity.
- Library solvers: PIC/FLIP takes its velocity change against the scattered
  particles and closes the walls; lattice Boltzmann adds the full body force at any
  `tau`; the k-omega SST blending and diffusion and the Spalart-Allmaras `fv2`
  follow the published models; `reacting_flow` resolves an ignition inside a step;
  `two_stream` solves the two-stream equations.
- A crack in a soft body costs its declared fracture energy. Damage is solved as a
  field that gives a crack the width `fracture_band`, by default five particle
  spacings instead of one, so every damaging run changes: a crack used to cost 2.2
  to 2.6 times `fracture_energy` at the default settings and now costs 1.0 to 1.15
  times. `broken_fraction` counts points with damage of at least 0.999. A run warns
  when the width is not resolved or the opening is too large (see
  [ADR 0013](docs/adr/0013-material-point-method.md#fracture-energy-of-a-crack)).
- Flow that enters through an inlet or a prescribed-value side carries the
  prescribed value, on CPU and GPU and with tiles. It used to carry the first
  cell's own value, which removed advection from that cell and lowered the drag of
  the cylinder benchmark.
- The pressure force on a body that touches a wall no longer depends on the
  arbitrary constant in the pressure.
- A coupled run whose driving acceleration is tiny beside its speed no longer stops
  with a zero time step.
- `--tiles` holds every brick to its own stability limit, even where little happens.
- The GPU pressure solve scales its right side, so very slow flows are solved to the
  same tolerance as fast ones, and it reports an error whenever its result misses
  the tolerance. The 3D device momentum step wraps correctly on periodic sides.
- `physis converge` takes the order from the three finest grids without treating the
  finest as exact. It used to print 2.32 for a second-order method and 1.58 for a
  first-order one.
- Comparing equations no longer simplifies `(x^2)^(1/2)` to `x`, which has the wrong
  sign for negative `x`.
- Soft bodies keep exact velocity gradients up to the faces of the domain and may
  have walls (`boundary: free_slip` or `no_slip`); one that leaves the domain is
  an error. Plastic-damage bodies apply `(1 − d)` once, not twice. Soft-body and
  population modules reject declarations they would not run.
- A local check in an energy law is evaluated against the result. One that is
  false, or that cannot be evaluated, ends the run with an error.
- A field that an algebraic law defines appears in reports, `--field` and exports.
  Reports name the solver that ran. Algebraic, Helmholtz, BDF2, Newton-Krylov and
  eigenvalue solves use tolerances relative to the state, so small values are
  solved as well as large ones.
- GPU sums are normalised after every addition, which stops a slow energy drift in
  long runs. The tiled energy drift accounts for heat carried through the boundary,
  and the GPU slip speed is measured relative to the moving body.
- More library fixes: grid exchange conserves heat over substeps; the 2D cell
  problem is solved exactly at any contrast; the reaction bridges bound their step
  and do not save up reactions; insulated walls in electrostatics are second-order
  accurate; radiation exchange takes unequal areas and view factors; the ocean
  model has mortality below 0 °C; `wave1d_displacement` rejects unstable steps; and
  molecular dynamics rejects a cutoff beyond half the box, which changed the
  published figures of the materials-by-design example.
- Additional checks cover field initialization, density bindings, derivative
  coordinates, unsupported mechanical conditions and surrogate input ranges.
  The FFI enables the same surrogate feature as the CLI by default.

The [original review](https://github.com/sandeshwar/physis/blob/4d067d6b164c387ec94b25ade9917d4ddb493a8d/docs/code-review.md)
and [reproduction commands](https://github.com/sandeshwar/physis/blob/4d067d6b164c387ec94b25ade9917d4ddb493a8d/docs/code-review-probes.md)
describe the earlier branch and its measurements.

- Accuracy and realism review (2026-12-29; [review](docs/reviews/accuracy-realism-2026-12-29.md)): flow pressure force/moment is delivered to immersed bodies in 2D and 3D on CPU and GPU (including the 3D device projection and its momentum/angular audits); CFL clamps include acceleration and temperature and report post-step Courant; pressure solves gate on absolute divergence (`1e-4 s^-1` default); `FlowConfig3D` defaults to TVD-limited upwind; 2D/3D momentum ledgers include boundary pressure/net momentum and the 3D outlet is a homogeneous Dirichlet pressure outlet; SST omega production uses the limited `P_k`. Checker: strict `conserves` rejects unaccounted sources and contradictory signs, reaction conservation is restricted to `atoms`/`mass`/`charge` with known formulas, integer charge expressions, real ATP/ADP/Pi formulas and material/species property validation (`atoms` rejects; optional wall `permeability` remains the documented fixed-concentration limit). MPM: total-work fracture calibration, multiaxial energy-equivalent tensile damage with a tension gate, gross grip work with separate kinetic/override components (override is a work surplus, not dissipation), reference-frame objective SLS with Maxwell free energy/dissipation, labelled shadow velocity and two-sided closures. Materials/validation: water/air density fits with physical admissibility and SI canonicalization; validation statistics renamed `tolerance_coverage`/`chi2_per_observation`/`reduced_chi2(p)`. Contact: opt-in manifolds, rolling/torsional friction, material pairs, impulse restitution and solver convergence diagnostics. Visual: 256-entry inferno LUT, annotated aspect-fit PNG figures, field-viewer axes/colorbar/range/sidecar, data-derived gallery scales/times/video settings, and an offline WebGL2 cinematic viewer for rigid, splash, reacting-gas and weather scenes. Evidence: all 91 entries at the `2026-12-29-review` revision (27 independently reviewed, 64 provisional), DOM01–DOM08 guards, tighter astro/reacting bounds, refreshed claims audit/test count (2630 listed) and dashboard. P11 (compiler DG initial data) and P16 (two top-level MPM examples still use 9.81) remain open, as do the bounded realism limits listed in the review.

- Flagship materials-by-design loop (PM-31, E2 bounded pipeline demonstration; [docs/materials-design.md](docs/materials-design.md)): static T=0 MD virial elastic estimate for an argon-like LJ FCC model solid (`physis-sim` `md.rs`: reduced C11=108.1, C12=62.6, E=62.2, nu=0.367, K=77.7) recorded as `lj_fcc_argon_model` rev 1 (E=2.620668e9 Pa, nu=0.366718, K=3.277106e9 Pa) in a 21-material registry with validated beam-mesh assignment; P2 FEM imposed-extension check recovers the MD modulus within 2.78% (n=6; ~8% at n=2 documented as boundary layer); BFGS aspect optimisation meets required stiffness (aspect 1.387502, 3.931157e8 vs 3.931002e8 N/m); Python driver `examples/materials_design_loop.py` verifies outputs end to end. Pipeline consistency only — not experimental validation of any real material. Evidence registry grown to 91 entries / 84 areas.

- Tiers 1-6 integration round: regression dashboard (`scripts/bench-dashboard.py` + generated `docs/dashboard.md`, 18 metrics, reproducible; NAFEMS-style beam/buckling/truss/thermal/pendulum tests within 2-3%); RANS Spalart-Allmaras + k-omega SST closures in discir (library source terms, honest eddy-viscosity coupling boundary, E1); implicit matrix-free Newton-Krylov BDF1/BDF2 GMRES (reaction-diffusion vs dense BDF2 9.6e-14, stiff manufactured 6.3e-5); reacting flow Strang species+heat in sim (flame-speed ratio 0.83 vs thermal-theory estimate, heat proxy conserved 1.5e-11); DG-in-compiler routing (DgAdvection1d fiber/DgAdvection2d bitwise, no-1D-domain fiber caveat, override rejection); Delaunay3D Bowyer-Watson + prism boundary layers (documented vertex-normal deviation) and 7-round Rivara adaptation loop; STEP planar-face meshing (cube volume 1.0 to 1e-9, skips counted); NetCDF Classic pure-Rust CDF-1 writer/reader; linked HDF5 writing behind the `hdf5` io feature (h5dump-verified); process pipe + MPI (feature `mpi`, real mpirun -n 3 bitwise) distributed transports (localhost weak eff 0.26-0.62 honest); published-correlation datasets (Whitaker, flat-plate, sphere drag, NACA0012) with compare() discrimination and no E4 claimed; CLI `sweep`/`optimize` (BFGS, bounds penalty, 30-iteration cap); studio `.npy` field viewer endpoints (heatmap/streamlines/Python raymarch under 64^3 guard, server-required offline); evidence registry grown to 90 entries / 83 areas with no E4 upgrade (docs: numerics/mesh/distributed/visualization/validation/domains/studio/dashboard, capability matrix, roadmap).

- Depth integration round 3: 3D tensor-product nodal DG (p2 errors
  6.15e-2/1.61e-2/6.32e-3 at ne=4/6/8, diffusion rel err 1.9e-3);
  PIC/FLIP opt-in multiphase (harmonic face densities) + CSF surface
  tension (Brackbill sign convention documented; Young-Laplace jump
  0.936 vs sigma/R=1.0; hydrostatic filled-tank variant rejected,
  free-surface pool used); AMG robustness-2 (rotated 9-point stencil
  exactly symmetric, anonymized strength symmetrisation fix, ILU(0)
  exact on tridiagonal 1.9e-15, stationary AMG diverges high-Peclet
  while AMG-GMRES 6 vs plain 99, ILU-GMRES 7); spatially-coupled DAE
  Helmholtz laws in the compiler (canonical forms; discrete-eigenvalue
  honest note: asserted against 1/(1+a*lambda_h)); anisotropic tensor
  dispatch (Voigt C packed [C11,C22,C12,C66,C16,C26], Sylvester PD,
  Lame+C / alpha+C compile errors, isotropic-C bitwise; session/lower
  arms landed); P2 vector elasticity FEM (L2 0.0954/0.0275/0.0120,
  ratio 7.95, P1-lifted 6.63, rigid modes preserved); Delaunay 2D
  Bowyer-Watson (empty-circle verified 200pts, hull area exact,
  jittered-grid min angle 35.7deg interior-jittered bound); coupling
  adoption: coastal_flooding + ocean_ecosystem migrated to
  run_exchange with ZERO measured deviation (bitwise coastal, exact
  ocean totals) + rollback test; spectral nonlinear Burgers dealiased
  (inviscid drift 3.46e-15, linear-limit decay 4.95e-9, viscous
  steepening measured); studio viz (IDW/RK4 streamlines endpoint +
  canvas toggle, probe readout with units, Alt-highlight; raymarch
  skipped — no density field in scene schema); evidence registry grown
  to 77 entries / 70 areas (see `docs/numerics.md`, `docs/mesh.md`,
  `docs/runtime.md`, `docs/studio.md`, `docs/scientific-roadmap.md`).

- Depth integration round 2: Session eligibility extended (time-dependent
  terms bitwise via the seeded clock, Auto non-constant diffusion bitwise
  via integrator pinning, isotropic/thermoelastic tensor bitwise via the
  `Elasticity2d` stepper branch, pointwise DAE tolerance-level at <1e-12
  measured drift 1.9e-13; `TensorLaw` keeps the direct explicit-error
  fallback); tensor-classified `.phys` programs now reach the equations
  path through runtime lowering instead of panicking (`physis run` exits 0
  for isotropic/thermoelastic, exit 2 for `TensorLaw`;
  `crates/physis-cli/tests/classification_cli.rs`); 2D tensor-product DG
  (`dg2d.rs`, EQ-26) and P2 quadratic Poisson FEM (`fem_p2.rs`, EQ-25)
  library slices; PIC/FLIP opt-in free-surface pressure (Dirichlet
  half-cell packed CG, off by default) and opt-in Fedkiw vorticity
  confinement (off by default, ~35x retained KE vs baseline measured);
  `GridExchangeParticipant` adoption of the legacy overlapping-grid heat
  exchange (matches `HeatExchange` to <1e-9 K asserted, bitwise rollback);
  solid OBJ+STL migrated onto `physis-mesh` with a validation layer
  (fixtures identical); evidence registry grown to 72 entries / 65 areas
  (see `docs/numerics.md`, `docs/runtime.md`, `docs/scientific-roadmap.md`).
- Depth integration (roadmap items 1/2/4): test count re-pinned at 2314
  listed (2265 + 49 new, 2313 non-ignored); PIC/FLIP incompressible pressure
  projection on by default in `PicFlip2d::new` (`with_projection(false)`
  reproduces the old unprojected pipeline); 1D DG gains SIPG diffusion
  (`with_diffusivity`, combined `stable_dt`, `nu=0` bitwise unchanged); AMG
  gains anisotropic (`poisson2d_aniso`), convection-diffusion, restarted
  GMRES and AMG-preconditioned GMRES robustness; nonlinear pointwise DAE
  laws solve in-loop by per-cell Newton in the compiler runtime
  (`Program::dae_pointwise()`, spatially coupled laws still library-error);
  tensor dispatch gains the `ThermoElastic2d` frozen-temperature variant;
  new library P1 vector-elasticity FEM (`fem_elastic.rs`); and eligible CPU
  equation programs now execute through the runtime `Session` in the CLI
  loop, bitwise identical to the direct run (EX-13, EQ-24; see
  `docs/numerics.md`, `docs/runtime.md`).
- Added the `physis-sim` Rust library and [eight CPU experiments](docs/simulations.md)
  under `physis simulate`. Models cover mesh geometry, collisions, liquid
  splashes, gas pressure waves, moist convection, electrostatics, electromagnetic
  waves and ray optics. Export samples to CSV or build the offline gallery.
- Added standalone `experiment` modules with checked SI parameters, moving
  mesh contacts, three-dimensional warm clouds with wind and rain evaporation,
  idealized premixed combustion and periodic GPU Maxwell wave propagation.
  The extended gallery shows results from the new example modules.
- Restored 3D GPU pressure projection for coupled flow and rejected non-finite
  pressure residuals. CPU projection still requires convergence.
- Separated the cubic Taylor–Green accuracy checks from the spatial convergence
  study and refreshed example outputs for the current solvers.
- The workspace test count has grown with this Unreleased work; the current
  listed count is recorded in `README.md`.
- Wave 1 (roadmap Phase 0): added a machine-readable evidence registry
  (`docs/evidence-registry.json`, slices in `docs/evidence/`; 27 entries
  covering every capability-matrix row plus engineering gates, and an
  8-constant registry with sources, uncertainties and code sites),
  validated by `scripts/check-evidence.py` (`--check --check-matrix`,
  plus `--check-registry` freshness gate), run locally; a drafted CI
  workflow was removed before push (push token lacks `workflow` scope).
  Production gravity migrated from `9.81` to
  the defined standard gravity `9.80665` at all 10 sites (CONST-01;
  −0.034% deviation removed), with affected test pins and documented
  numbers re-pinned. The 27 Wave-1 entries (EQ-01..05, PM-01..12, EX-01..03, EN-01..07)
  received an independent review pass (`docs/reviews/wave1-*.md`) separate
  from their authors; the other 64 entries remain provisional owner
  assessments. Overstated scopes were corrected (notably the E3 cavity
  claim now covers only Ghia and de Vahl Davis). The capability matrix carries
  E1–E3 evidence levels (no E4/E5 claimed) and the roadmap gained a
  per-phase status table with Waves 1–3 committed. There is no CI workflow
  in the tree; gates run locally via `scripts/fresh-build.sh`.
- Wave 2 (roadmap Phase 1): added the shared `physis-runtime` crate
  (`crates/physis-runtime`): a solver `Session` lifecycle
  (commit-on-success stepping via a `Stepper` trait, rollback of rejected
  steps including the RNG stream, pending events, owned clock/step count)
  and a versioned `Checkpoint` JSON format (v1) preserving step/time,
  declared fields, RNG state and pending events, with explicit rejection
  of incompatible restarts. Acceptance tests show interrupted and
  uninterrupted runs agree exactly, including restart at a coupled
  exchange boundary. Wave 2 extraction has since landed: `lower`/`constitutive` moved
  from the CLI into `physis-runtime` (FFI no longer `#[path]`-includes the
  lowering; `simulate.rs` remains by-path transitional in `physis-ffi`),
  `physis run --checkpoint-out` writes checkpoints for equation programs,
  `physis resume` validates/inspects a checkpoint (it does not continue a
  run), and Python gained `checkpoint_info`; the runtime `Session` does not
  yet drive the CLI run loop. See `docs/runtime.md` and ADR 0015.
  Refreshed drifted GPU run pins and claims-audit totals (278 verified /
  327 rows). (A CI workflow draft implementing the documented matrix was
  removed before push — see the Wave 1 bullet above.)

- Wave 3 (roadmap Phases 2-3): added library-level numerical modules in
  `physis-equations` (semi-explicit index-1 DAE solver, 2D periodic tensor
  elasticity, P1 weak-form Poisson FEM, dense symmetric Jacobi eigensolver +
  BFGS optimisation, stochastic Euler-Maruyama/Milstein) and in
  `physis-discir` (BDF2/velocity-Verlet/RK45 integrators, D2Q9 lattice
  Boltzmann, fixed-particle SPH kernel/heat diffusion, CSR-PCG sparse
  algebra with Gershgorin diagnostics), documented in `docs/numerics.md`
  with honest applicability limits and measured test evidence (BDF2 order
  ~2.0, FEM L2 order ~2.0, tensor shear-period error 2.61% -> 0.16%, LBM
  Poiseuille centreline -0.3%, SPH lattice density +0.09%, SSOR 21 vs Jacobi
  58 PCG iterations). These are Rust library APIs, not new `.phys` syntax.
  The evidence registry grew from 27 to 36 entries (EQ-06..EQ-14) with
  matching capability-matrix rows; bounded E2 where analytic/convergence
  tests exist, E1 for stochastic moments and the fixed-particle SPH slice,
  and no E4/E5 claimed.
- Wave 4 (roadmap Phase 4): added dependency-free `physis-mesh` and
  `physis-materials` crates plus `physis mesh <file>` and
  `physis materials list/show` CLI commands (ADR 0016; boundary
  exploratory slice — needs spike/acceptance before broader commitment).
  `physis-mesh` provides mesh types, quality diagnostics, repair
  (weld/flip/remove), OBJ/STL/Gmsh 2.2 import, a STEP `CARTESIAN_POINT`
  extractor (not a brep kernel), SDF primitives/CSG with
  marching-tetrahedra meshing (measured sphere-volume convergence:
  3.13% relative error at resolution 12 -> 0.79% at 24 for r=0.5), and
  tet/hex refinement preserving volume to `<1e-12` relative (single-tet
  max edge 1.414 -> 0.866). `physis-materials` provides 14 builtin
  records covering all 13 classes with handbook nominal values,
  typical-spread uncertainties, linear-T curves and applicability
  ranges (not certified design data), a format-v1 JSON registry with
  revision bumping, and assignment provenance validation. Evidence
  entries PM-13..PM-15 (39 total) and three capability-matrix rows
  (32 areas) record the bounded claims; `physis solid` is unchanged
  at that point (its Gmsh volumes have since migrated onto
  `physis-mesh`; see the Waves 5-12 bullet below).
- Waves 5-12 slices (library-level unless stated; each under its
  exploratory wave — see `docs/scientific-roadmap.md`): `physis-runtime`
  gained the `simulate` driver (extraction complete, no cross-crate
  by-path sharing), a Jacobi coupling graph with conservative 1D remap
  and all-or-nothing rollback, and an in-process domain-extension
  registry trait; `physis resume --model` continues equation runs from
  checkpoint fields (fixed-timestep exactness only). Added the
  `physis-validation` crate (convergence fit, FD Jacobian + Morris,
  Monte Carlo/Sobol UQ, experiment compare) behind the CLI study
  commands `verify`/`converge`/`uncertainty`/`validate`/`benchmark`/
  `inspect` and `compile --explain`; the `physis-distributed` crate
  (thread halo exchange bitwise vs serial, scaling metrics, MPI and
  multi-GPU explicitly `BackendUnavailable`); `physis-io` XDMF/Zarr/
  npy dataset formats (HDF5/NetCDF return `UnsupportedBackend`) and
  visualisation primitives (ray marching, streamlines, sections,
  uncertainty overlays); `physis-sim` domain modules (radiation
  enclosure, van der Waals EOS with the CO2 critical point within 0.2%,
  thermoelasticity, induction, Jones/Fresnel/two-stream, Darcy
  groundwater + seismic wave1d, atmosphere, tides, aero6dof attitude,
  J2 perturbations, ecology) plus eight reduced coupled scenarios with
  balance checks (reduced models, not validated forecasts), Lennard-
  Jones molecular dynamics (NVE drift 3.3e-5 over 2000 steps) and TDSE
  split-step FFT quantum propagation (norm drift 8e-14), and astro
  reference models (N-body binary, Lane-Emden zeros, Schwarzschild
  precession 0.42%); `physis-mesh` Gmsh 4.1 ASCII, STEP brep walker,
  cut-cell fractions and Rivara remeshing; `physis-materials` 20-record
  quadratic-T v2 with backward-compatible JSON; laminate
  homogenisation with POD and surrogate fidelity selection; and the
  Python `Model`/`Plan`/`Result` API over FFI
  `run_source`/`run_source_with_duration`. Evidence registry and
  capability matrix grew to 60 entries / 53 areas (EQ-15..17,
  PM-16..26, EX-04..10; bounded E2 where analytic/balance tests exist,
  E1 for registry/formats/Python/study/distributed gates; no E4/E5).

- Bucket-3 slices: `.phys` DAE/tensor classification in the equation
  compiler (explicit algebraic laws with no time derivative eliminated by
  substitution in dependency order and recorded in
  `Program::algebraic_eliminated()`; nonlinear algebraic laws are compile
  errors directing to `dae::solve_semi_explicit`; `TensorClassification`
  `None`/`TensorLaw`/`IsotropicElasticity2d{lambda, mu}` with `lame_mu`/
  `shear_modulus` binding names — `mu` is reserved for viscosity — runtime
  dispatch to `tensor::Elasticity2d` for isotropic 2D programs only, other
  tensor laws classifying but erroring honestly at run; 9 classification
  tests, analytic `y(1) = -0.5` within `1e-9`), plus library-level 1D DG
  (nodal LGL periodic advection, degree-2 order ~3), Fourier spectral
  (spectral accuracy `<1e-10`), PIC/FLIP on a MAC grid (no pressure
  projection — incompressible accuracy is not claimed), and smoothed-
  aggregation AMG (Gauss-Seidel V-cycle smoothing; weighted Jacobi was
  measured amplifying) in `physis-discir`, documented in
  `docs/numerics.md` (EQ-18..EQ-23); studio scene editing (copy-on-write
  add/remove/move/velocity ops with stable never-reused ids,
  `POST /edit/*` endpoints, HTML add/delete/click-move/inputs, offline
  local-edit fallback) and ffmpeg MP4 video export (`physis-io::viz`
  concat pipeline, studio Export video button and `--export-video` CLI,
  honest `FfmpegUnavailable` when ffmpeg is absent) in
  `docs/studio.md` / `docs/visualization.md` (EX-11/EX-12). Evidence
  registry and capability matrix grew to 68 entries / 61 areas; bounded
  E2 where analytic/order tests exist, E1 for PIC/FLIP (no pressure
  projection, qualitative energy ordering) and the studio/video process
  slices; no E4/E5.

## 0.2.1 — 2026-12-26

The second release of the 0.2 series, covering the 280 commits landed since
0.2.0 (`556bb4c`): the language/checker wave, the expanded GPU runtime,
MPM plastic-damage and coupling, and the validation wave.

### Language

- `physis-syntax`: material `phase` blocks; string literals with interpolation,
  raw strings (`r"..."`, `r#"..."#`) and narrow number-before-parentheses
  implicit multiplication; vector indexing and `%`; pure user-defined
  expression functions; member and compound assignment; the ASCII integral
  prefix; explicit `[frame: eulerian|lagrangian]` field attributes; and a
  source span on every expression.
- `physis-physir`: typed domain attributes, material/species bindings, and
  body and population properties; `Reaction<A -> B>` with typed rate laws and
  `activation_energy`; material `constitutive` equations and per-binding
  constitutive frames; explicit `eulerian()`/`lagrangian()` conversions;
  population declarations; and distinct `Angle`, `Strain` and `Stoichiometry`
  ratio kinds in `physis-core`.

### Checker

- Couple declarations are enforced: the named surface must bound the coupled
  set, flux-continuity equations must agree in sign, dimension and known
  constitutive symbols, and a `traction` binding must be a `Vector<Pa>`.
- Conservation checking rejects density rates balanced only by a source and
  non-zero boundary terms, and diagnoses named divergences that use different
  flux symbols. Static exterior identities are proved.
- Solve horizons, `refine`/`sleep` guards, `timestep` and the `gpu_auto`
  target are validated; units are checked in untyped declaration positions;
  field markers select the topological form.
- Semantic diagnostics carry the offending expression's source span.

### CLI and diagnostics

- `physis check <module>.phys --json` writes one JSON object (`ok`, `items`,
  `diagnostics` with `severity`, `file`, `line`, `column`, `message`,
  `declaration`) to stdout, keeping the exit codes (`0` clean, `1` errors).
- `physis fmt --check <file>` is a formatting gate: it prints nothing and exits
  `0` when the file is already formatted, `1` when formatting would change it,
  and `2` on an I/O failure.
- `docs/reference/diagnostics.md` is the complete catalogue of
  `DiagnosticKind` variants, their severities and the CLI exit codes.

### Runtime

- `physis run` puts 2D and 3D `--tiles` brick layouts and 2D and 3D `--amr`
  adaptive bricks on the device (`DsTiledTransportSolver`,
  `DsTiledTransportSolver3D`, `DsAmrTransport2D`, `DsAmrTransport3D`), with
  split/merge decisions on the host. A 2D `--amr --backend gpu` run steps its
  per-level upwind sweeps through `DsAmrTransport2D` and reports
  `backend: gpu (metal) (amr)`.
- 3D momentum prediction runs on the device; the 3D coupled path runs
  momentum prediction, Brinkman penalization, pressure projection and coupled
  advection–diffusion on the device at 32,768 cells or more.
- The 3D spatial reaction solver's continuum diffusion step runs on the device
  at 65,536 cells or more; 2D reaction diffusion puts Michaelis–Menten uptake,
  wall exchange (permeable and fixed-concentration) and the ledger on the
  device.
- The learned surrogate runs in the 3D periodic regime (including a banded
  Fourier `NonUniformOperator3D` trained on the Taylor–Green vortex and used
  in the held-body coupled 3D path driven by `taylor_green(<amplitude>)`, up to
  `0.06 m/s`) and in the held-body, zero-velocity 3D coupled thermal–flow slice,
  falling back to the FVM reference outside its regime; the 2D advection regime
  is reachable from the CLI.
- `--zoom-runtime` runs the unsteady zoom runtime and `--upscale` covers 3D
  conduction; `--amr` covers 2D and 3D conduction.
- A declared constant couple `traction` is integrated on the 2D and 3D bodies
  (`traction × 2πR` N and `traction × 4πR²` N), and `vel`/`omega` release a
  body without `gravity`. Open boundaries are read from the declaration; a
  well-mixed `population` lowers to a Gillespie birth–death run
  (`examples/population_growth.phys`).
- The coupled momentum, thermal and 3D momentum operators advect with the
  TVD-limited second-order upwind scheme, with the same minmod limiter in the
  GPU thermal kernel.

### MPM

- The combined J2 plasticity + scalar damage model (`PlasticDamageBody`, one
  shared dissipation ledger) is implemented and exposed through body
  properties, as are J2 plasticity and scalar damage separately.
- Fluid coupling lowers for elastic, plastic, damaging and plastic-damage
  bodies (`fluid: <material>`); particle resampling and the
  `examples/soft_block_fluid_3d.phys` clinging/sphere validation are
  available.

### Validation and guards

- New inflow/outflow channel, cylinder drag, Rayleigh–Bénard (critical and
  finite-amplitude), de Vahl Davis and conjugate natural convection, 3D
  Taylor–Green, 3D multigrid Poisson, 3D square-duct, temporal-order, 3D MPM
  resampling and 3D SSA threshold fixtures, plus refreshed benchmark baselines,
  a CLI flag matrix and all-example / GPU-vs-CPU harnesses.
- The 3D coupled temporal-order study (`mms_temporal3d`) measures first-order
  splitting on a fixed 16³ grid (`u` order `1.047`/`1.083`, `T` order
  `1.035`/`1.077`); the 3D thermal Heun sub-step alone is second order
  (`T` order `2.039`/`2.044` on 24³).
- Refreshed 2D GPU speedups after the momentum predictor: the GPU backend is
  6.2× faster than the CPU at 256² and **59× faster at 512²** (0.193 s against
  11.4 s), and 7.9× (59×) faster than the mixed path.
- The benchmark guard adds `coupled3d_gpu_throughput` for the 32³ 3D coupled
  device step (3.442e7 cells/s, ±30% band) and re-measures
  `gpu_f32_throughput` (7.791e9 cells/s).
- `docs/coverage.md` adds a listing-based coverage audit per crate (source
  lines, public functions, tests and untested functions) and fills three test
  gaps (timestep, rate, key). `docs/reference/json.md` documents the
  `physis run --json` report shape with docs-snippet tests.
  `examples/thermal_phases_2d.phys` tours the new language features and
  `docs/quickstart.md` is a verified walkthrough.
- `docs/claims-audit.md` is refreshed to 268 verified rows with no stale or
  unguarded changes in the checked subset.

### Behaviour changes

- The workspace test count is **1107** (at 0.2.1; 1073 library/integration + 34
  doctests; one ignored cylinder refinement), up from 1011 in 0.2.0.
- Semantic diagnostics now point at the offending expression span instead of
  only naming the declaration.
- Conservation and couple checks are stricter: a law balanced only by a
  source/sink, a non-zero boundary term under `conserves`, an unbounded or
  mismatched couple surface, or a non-`Vector<Pa>` traction is now rejected.
- The README's unresolved merge text from the 3D AMR merge is resolved; 3D
  `--tiles` and 3D `--amr` are both device paths.

### Known limits

The remaining limits are tracked in one place per topic instead of being
repeated here: the [not-wired table](docs/architecture.md#what-is-not-wired-yet)
for the library/CLI split and the [runtime limits](docs/language-reference.md#not-yet-implemented)
for the checked language and `physis run` scope.

## 0.2.0 — 2026-12-24

The first tagged release, covering the 215 commits landed since the Stage 1
scaffold (`7c671f6`).

### Language

- `physis-core`: exact dimensional type system with rational exponents.
- `physis-syntax`: lexer, AST, parser, formatter and the reference examples;
  3D domain and body declarations with geometry checks.
- `physis-physir`: typed symbolic calculus and discrete forms; 3D physical IR.

### Checker

- Dimensional, conservation, stoichiometry, frame and interface checking in
  `physis-physir`; all six reference examples check cleanly (`ok: 4`–`12`
  items depending on the module).
- Spec resolutions recorded in ADR 0005 (topological form from the type
  constructor, `conserves` term matching, species resolution, interface frames,
  domain set difference and boundary variables).

### Solvers

- `physis-discir`: 2D finite-volume core with CFL control and conservation
  accounting; 3D grid, field and flux-form solver; direction-consistent upwind
  faces in 2D and 3D with a four-direction regression test; incompressible
  momentum, pressure projection, Boussinesq buoyancy and immersed no-slip;
  rigid-body translation and rotation in the coupled flow; 3D lid-driven
  cavity benchmark with a strengthened pressure preconditioner; tiled solver,
  adaptive refinement (`--amr`) and 4-bucket reporting.
- `physis-space`: sparse hierarchical bricks with two-level local
  time-stepping and sleep/wake; brick split/merge with conservative reflux;
  n-bucket time stepping with refinement triggers; 3D sparse tiles, schedule
  and 3D octree refine split/merge.
- `physis-scale`: upscaled effective coefficients with bounds and on-demand
  zoom; unsteady zoom runtime with patch lifetime; 3D upscaling.
- `physis-mpm`: 3D material point method with neo-Hookean elasticity, APIC
  transfer, exact mass ledger, damage and fracture-energy accounting,
  viscoelasticity, J2 plasticity, and a library-level two-way coupling to the
  incompressible flow; 3D material validation.
- `physis-reaction`: mass-action, Michaelis–Menten and Arrhenius rate laws,
  RK4 and stochastic solvers, a continuum bridge; spatial stochastic chemistry
  on tiles with finite-permeability walls; multiple reactions and tracked
  products; 3D spatial stochastic chemistry and spatial tau-leaping.
- `physis-surrogate`: a conservation-bounded learned coarse step, plus
  advection–diffusion and 3D periodic regimes with regime fallback in the CLI.
- `physis-cli`: `run` lowers examples onto the FVM, reaction, MPM and 3D
  paths; coupled thermal-flow, tiled conduction (`--tiles BX BY`), adaptive
  refinement (`--amr`), surrogate `solve` clause, and `--vti`/`--png`/`--pvd`
  export flags.

### GPU

- `physis-gpu`: wgpu/Metal compute path with a throughput example; dense
  five-point stencil; double-single `(hi, lo)` mixed precision with a
  host-side conservation audit; delegated thermal transport kernels; pressure
  projection on the device with angular-body motion; coupled thermal step with
  a staggered velocity; fused transport, batched submission and device timing;
  device-resident velocity between 3D projection and transport; 3D pressure
  projection with coarse-grid correction; reaction diffusion on the device;
  Dirichlet and periodic boundaries for 3D transport.
- Device thresholds are documented in the README and language reference:
  reaction diffusion and the 2D coupled projection at 65,536 cells, the 3D
  coupled projection and thermal diffusion at 32,768 cells, with a host note
  below each threshold.

### Biology

- `examples/tissue_oxygen_2d.phys`: Michaelis–Menten aerobic respiration with a
  finite-permeability capillary wall coupled to the reservoir concentration;
  runs through the reaction path and `physis run --json`.
- 3D tissue example on the spatial 3D solver; multiple reactions with tracked
  products.

### Adaptation

- Sparse bricks with conservative reflux, local time stepping, sleep/wake,
  n-bucket stepping and refinement triggers; AMR with 3D flux-residual
  reporting (four buckets); unsteady zoom runtime with patch lifetime and
  retirement; tiled conduction example `examples/conduction_2d.phys`.

### Embedding

- `physis-ffi`: C ABI and pure-`ctypes` Python bindings; hosts emit the same
  JSON report as the CLI; rebuild lock serialises host library rebuilds.
- `physis-io`: 2D/3D and vector field export (VTK, PNG) and PVD time series.
- `examples/embed`: C and Python host examples.

### Docs / guards

- `docs/architecture.md`, language reference, grammar, quickstart,
  reproducibility and examples README, kept level with the running code.
- `docs/adr/0001`–`0014`: the implementation decisions behind each slice.
- `xtask bench` baseline guard (`docs/benchmarks.json`), `scripts/check-claims.sh`
  and `docs/claims-audit.md`, `scripts/fresh-build.sh` clean-checkout
  verification, CI matrix, and a mutation sweep for parser, checker and
  lowering.

### Measured highlights

Numbers below are quoted from the ADRs, README and `docs/benchmarks.md`; the
command listed reproduces each one.

| Area | Measurement | Reproduce |
| --- | --- | --- |
| GPU | `2.6e9` cell updates/s on an Apple M4 Max (512×512, 100 iterations, 40-core GPU) | `cargo run --release -p physis-gpu --example throughput` |
| GPU precision | double-single costs `1.30–1.56×` plain `f32`; 500-step error `1.26e-13`; 5000-step drift `2.81e-14` | `cargo test -p physis-gpu` (ADR 0009) |
| 2D accuracy | `advection_2d_order` `1.9498`, `advection_3d_order` `1.8821` | `cargo run --release -p xtask -- bench` |
| Conservation | hot-sphere energy drift `0`, tissue oxygen drift `2.764e-16` | `cargo run --release -p xtask -- bench` |
| MPM | bar wave speed error `−1.373e-3`, free-fall `2.3e-12` relative, undamped vibration energy drift `0.846 %` | `cargo test -p physis-mpm` (ADR 0013) |
| Spatial SSA | diffusion length `3.0029` cells | `cargo run --release -p xtask -- bench` |
| Upscaling | laminate tensor error `0` to `1.25e-15`; uniform coarse solve `< 1e-9` | `cargo test -p physis-scale` (ADR 0010) |
| Surrogate | held-out L2 `3.6e-5` worst, `0.0` bitwise drift every step | `cargo test -p physis-surrogate` (ADR 0014) |
| Coupled GPU | 4.5× faster at 256², 25.8× faster at 512² against the mixed path (release) | `physis run examples/hot_sphere_2d.phys --grid 256 --backend gpu` (README) |

### Known gaps

- `physis run` is not a general physics engine: five lowered paths only, with
  `SoftVolume3D` and the surrogate `solve` clause unsupported on the run path.
- `--tiles` and `--amr` are limited to the 2D conduction path; coupled, 3D and
  reaction runs reject them.
- MPM fluid coupling and damage integration are library-level only.
- The 3D coupled default grid stays conduction-only above the solver budget;
  semantic diagnostics name declarations rather than source spans.
- `docs/claims-audit.md` records 6 stale and 17 unguarded claims at this
  release; the README test count is among the stale entries.
