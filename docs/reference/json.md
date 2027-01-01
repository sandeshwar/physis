# JSON report reference

`physis run <module>.phys --json` writes one JSON object to standard output.
Diagnostics, notes and export messages stay on standard error, so the standard
output can be piped directly into a JSON reader. Units are SI; `1` means a
dimensionless quantity. Counts (`steps`, `cells`, `particles`, `molecules`) are
integers.

`physis check <module>.phys --json` reports its result the same way; see
[check diagnostics](#check-diagnostics).

Every report carries the [common fields](#common-fields). A run also adds the
fields of the solver kind it lowered to, and the optional
[surrogate fields](#surrogate-fields) when the module declares a `surrogate`
solve clause. A field marked **always** is present in every report of that
kind; the other fields appear only when the condition in the **When** column
holds. Keys whose value would be non-finite are written as `null`.

## Compiled scalar equations

For [compiled equations](../equations.md), `solver` is
`compiled finite volume (SSP-RK2)`, or `(SSP-RK3)` when fields feed back on each
other. A model that the discontinuous Galerkin or elasticity solver takes names
that solver instead. The `boundary` is `periodic` or `no_flux`.
`output_field` names the scalar selected for export. The `grid` object gives
counts (`nx`, `ny`, and in 3D `nz`) and spacing in metres (`dx`, `dy`, `dz`).

Each `fields` entry is keyed by the original scalar name. It includes the
source `declared_unit`, an `evolved` boolean, an `operators` array, and
`min_si`, `mean_si`, `max_si`, `initial_integral_si` and `integral_si`.
The integrals multiply each SI value by cell area in 2D or volume in 3D.
A field that an algebraic law defines has an entry too, computed from the
solution at the end; its `initial_integral_si` is `null`.

## Building blocks

A [scene](../blocks.md#in-a-phys-file) has its own report, without the common
fields for steps and grids. Everything is in SI units.

| Field | Holds |
| --- | --- |
| `scene`, `backend`, `simulated_seconds`, `elapsed_seconds`, `at_rest` | The run |
| `objects` | `name`, `mass`, `position` of the balance point, `velocity`, `spin`, `orientation` as `[w, x, y, z]`, and mean `temperature`; fragments are objects too |
| `energy` | `start`, `kinetic`, `potential`, `lost_in_hits`, `lost_in_contact`, `lost_in_breaks`, `lost_in_bends`, `lost_to_air`, `unexplained_motion`, `heat_to_air`, `heat_stored`, `unexplained_heat` |
| `hits` | `time`, `between`, `position`, `speed`, `restitution`, `impulse`, estimated `force` and `duration` or `null`, `dented`, depth of the `dent` or `null`, `energy_lost` |
| `loads` | `of`, `failure` (`breaks`, `bends` or `crushes`), `share` of the strength, `share_range`, `time`, `crack_energy_share` |
| `breaks` | The fields of a load, and `at`, `hit`, `into`, `energy_lost`, `crack_energy`. `into` names the two parts, or only the whole if a cracked wall still holds together |
| `bends` | The fields of a load, and `at` in the coordinates of the bar, `angle` in rad, `hit`, `energy` |
| `hinges` | `between`, `position` of the middle and `axis` at the end, highest `force` averaged over 0.05 s and without hits, and its `time` |
| `values` | `of`, `name`, `value`, `spread`, `unit`, `assumed`, `source` |
| `effects` | `of`, `name`, `treatment` (`computed`, `negligible` or `not_available`), `detail` |

## Check diagnostics

`physis check <module>.phys --json` writes one JSON object to standard output
and nothing to standard error, for both clean and rejected modules. The exit
status is unchanged: `0` when the module checks clean (`ok` is `true`), `1`
when any error-severity diagnostic is reported (`ok` is `false`).

```text
$ physis check examples/hot_sphere_2d.phys --json
{"ok":true,"items":12,"diagnostics":[]}
$ physis check broken.phys --json
{"ok":false,"items":2,"diagnostics":[{"severity":"error","file":"broken.phys","line":3,"column":5,"message":"equation `1<m> == 1<s>` is dimensionally unbalanced","declaration":"Broken"}]}
```

<!-- json-report-keys: check -->
| Field | Type | When | Meaning |
| --- | --- | --- | --- |
| `ok` | boolean | always | `true` when no error-severity diagnostic was reported. |
| `items` | integer | always | Top-level declarations parsed; `0` for syntax errors. |
| `diagnostics` | array | always | Diagnostics in source order; empty when the module checks clean. |
| `severity` | — | in each diagnostic | `"error"` or `"warning"`. |
| `file` | — | in each diagnostic | Path exactly as passed on the command line. |
| `line` | integer | in each diagnostic | 1-based line of the diagnostic span. |
| `column` | integer | in each diagnostic | 1-based column, counting Unicode scalar values. |
| `message` | — | in each diagnostic | Diagnostic text without the `Declaration:` prefix. |
| `declaration` | — | in each diagnostic | Name of the declaration the diagnostic came from, or `null` for a syntax error. |
<!-- /json-report-keys -->

## Common fields

<!-- json-report-keys: common -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `backend` | — | always | Backend that produced the run, e.g. `cpu`, `gpu (metal)`, `cpu (mpm)` or `cpu (Gillespie direct)`. |
| `steps` | steps | always | Time steps completed (for a population run, the number of replicates). |
| `simulated_seconds` | s | always | Simulated time covered by the run. |
| `max_courant` | 1 | always | Largest local CFL number observed; `0.0` when the solver does not report one. |
| `elapsed_seconds` | s | always | Wall-clock duration of parse, check, lowering and stepping. |
| `notes` | — | always | Array of advisory strings for declarations the reference solver accepted but did not integrate. |
<!-- /json-report-keys -->

## Surrogate fields

These fields are added when the module declares a `surrogate` solve clause.
`solver` and `surrogate_target` are always present in that case; the other
fields depend on how the clause was resolved.

<!-- json-report-keys: surrogate -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `solver` | — | a `surrogate` clause is declared | `"surrogate (learned_operator)"` when the learned operator ran, otherwise `"fvm (reference finite-volume)"`. |
| `surrogate_target` | — | a `surrogate` clause is declared | Name of the law or reaction the clause targets. |
| `surrogate_regime` | — | the learned operator ran | Learned regime key: `diffusion`, `advection`, `advection3d` or `taylor_green3d`. |
| `surrogate_agreement` | 1 | the learned operator ran | Relative L2 difference between the surrogate trajectory and the FVM reference of the same regime. |
| `surrogate_audit` | — | the learned operator ran | Per-step conservation audit object; see [surrogate audit](#surrogate-audit). |
| `surrogate_fallback` | — | the run fell back to the FVM reference | Reason the state was outside the learned operator's accepted regime. |
<!-- /json-report-keys -->

## Thermal (2D conduction)

The 2D conduction-only path (`Config::Thermal`), used when a 2D module has no
momentum law.

<!-- json-report-keys: thermal -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `mass_drift` | kg | always | Drift of the constant material mass; thermal transport moves no mass, so this path reports `0.0`. |
| `mass_drift_relative` | 1 | always | `mass_drift` relative to the initial material mass (`0.0`). |
| `energy_drift` | J/m | always | Drift of the capacity-weighted thermal energy per unit depth. |
| `energy_drift_relative` | 1 | always | `energy_drift` relative to the initial energy (or the net boundary amount, whichever is larger). |
| `sphere_mean_temperature` | K | always | Mean temperature over the body region. |
| `water_mean_temperature` | K | always | Mean temperature over the fluid region. |
| `grid` | — | always | `{"nx", "ny", "dx"}`: cell counts and spacing in m; see [grid](#grid). |
<!-- /json-report-keys -->

## Flow (2D coupled)

The 2D coupled incompressible-flow and thermal path (`Config::Flow`), used when
a 2D module declares a momentum law. It includes the thermal fields plus the
flow and body figures.

<!-- json-report-keys: flow -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `mass_drift` | kg | always | Drift of the constant material mass; thermal transport moves no mass, so this path reports `0.0`. |
| `mass_drift_relative` | 1 | always | Relative material-mass drift (`0.0`). |
| `energy_drift` | J/m | always | Thermal energy drift per unit depth. |
| `energy_drift_relative` | 1 | always | Relative energy drift. |
| `sphere_mean_temperature` | K | always | Mean temperature over the body region. |
| `water_mean_temperature` | K | always | Mean temperature over the fluid region. |
| `max_velocity` | m/s | always | Largest face speed after any step. |
| `mean_upward_velocity_above_sphere` | m/s | always | Mean upward velocity in the column above the body. |
| `peak_upward_velocity_above_sphere` | m/s | always | Fastest upward velocity in that column. |
| `peak_upward_velocity_offset` | m | always | Distance of the peak from the body axis. |
| `return_flow_at_column_edge` | m/s | always | Mean upward velocity at the outer band of the column at the peak height; negative for a closed circulation. |
| `plume_cells` | cells | always | Cells the column average was taken over. |
| `pressure_iterations_mean` | iterations | always | Mean conjugate-gradient iterations per pressure projection. |
| `pressure_iterations_max` | iterations | always | Largest conjugate-gradient iteration count in one projection. |
| `max_divergence` | 1/s | always | Largest `abs(div v)` immediately after a projection. |
| `max_slip_speed` | m/s | always | Largest residual slip on a face touching the body. |
| `remap_energy_residual` | J/m | always | Cumulative energy change from moving the body mask. |
| `solid_volume_weight` | 1 | always | Initial solid cell count divided by current count. |
| `fluid_volume_weight` | 1 | always | Initial fluid cell count divided by current count. |
| `body_position` | m | always | Two-element `[x, y]` body centre. |
| `body_velocity` | m/s | always | Two-element `[vx, vy]` body velocity. |
| `body_net_force` | N | always | Two-element `[Fx, Fy]` net force on the body. |
| `body_traction` | Pa | always | Two-element declared uniform interface traction, or `null` when the couple declares none. |
| `body_traction_force` | N | always | Two-element traction integrated over the body surface, or `null`. |
| `body_torque` | N·m | always | Final torque about the body centre. |
| `body_angular_velocity` | rad/s | always | Final angular velocity about the body centre. |
| `body_angle` | rad | always | Final body orientation. |
| `body_distance_travelled` | m | always | Path length the body travelled. |
| `momentum_residual` | 1 | always | Worst per-step relative residual of the body + fluid momentum budget. |
| `angular_momentum_residual` | 1 | always | Worst per-step relative residual of the body + fluid angular-momentum budget. |
| `operator_split` | — | always | Text of the operator split applied each step. |
| `grid` | — | always | `{"nx", "ny", "dx"}`; see [grid](#grid). |
<!-- /json-report-keys -->

## Channel (2D open boundary)

The open-channel momentum path (`Config::Channel`) for a domain with an
`inflow` attribute.

<!-- json-report-keys: channel -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `inflow_velocity` | m/s | always | Declared inflow velocity. |
| `max_velocity` | m/s | always | Largest face speed after any step. |
| `mean_outlet_velocity` | m/s | always | Mean `u` across the near-outlet section. |
| `poiseuille_l2_error` | 1 | always | Relative L2 error of the near-outlet profile against the analytic Poiseuille parabola. |
| `pressure_iterations_mean` | iterations | always | Mean conjugate-gradient iterations per pressure projection. |
| `pressure_iterations_max` | iterations | always | Largest conjugate-gradient iteration count in one projection. |
| `max_divergence` | 1/s | always | Largest `abs(div v)` immediately after a projection. |
| `inlet_flux` | m²/s | always | Volume flux through the inlet per unit depth. |
| `outlet_flux` | m²/s | always | Volume flux through the outlet per unit depth. |
| `grid` | — | always | `{"nx", "ny", "dx", "dy"}`; see [grid](#grid). |
<!-- /json-report-keys -->

## Thermal 3D (3D conduction)

The 3D conduction-only path (`Config::Thermal3D`).

<!-- json-report-keys: thermal3d -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `mass_drift` | kg | always | Drift of the constant material mass; this path reports `0.0`. |
| `mass_drift_relative` | 1 | always | Relative material-mass drift (`0.0`). |
| `energy_drift` | J | always | Thermal energy drift. |
| `energy_drift_relative` | 1 | always | Relative energy drift. |
| `sphere_mean_temperature` | K | always | Mean temperature over the body region. |
| `water_mean_temperature` | K | always | Mean temperature over the fluid region. |
| `grid` | — | always | `{"nx", "ny", "nz", "dx", "dy", "dz"}`; see [grid](#grid). |
<!-- /json-report-keys -->

## Flow 3D (3D coupled)

The 3D coupled incompressible-flow and thermal path (`Config::Flow3D`). Run
`hot_sphere_3d.phys` with an explicit `--grid` to take this path.

<!-- json-report-keys: flow3d -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `mass_drift` | kg | always | Drift of the constant material mass; this path reports `0.0`. |
| `mass_drift_relative` | 1 | always | Relative material-mass drift (`0.0`). |
| `energy_drift` | J | always | Thermal energy drift. |
| `energy_drift_relative` | 1 | always | Relative energy drift. |
| `sphere_mean_temperature` | K | always | Mean temperature over the body region. |
| `water_mean_temperature` | K | always | Mean temperature over the fluid region. |
| `max_velocity` | m/s | always | Largest face speed after any step. |
| `mean_upward_velocity_above_sphere` | m/s | always | Mean upward velocity in the column above the body. |
| `peak_upward_velocity_above_sphere` | m/s | always | Fastest upward velocity in that column. |
| `peak_upward_velocity_offset` | m | always | Distance of the peak from the body axis. |
| `return_flow_at_column_edge` | m/s | always | Mean upward velocity at the outer band of the column at the peak height. |
| `plume_cells` | cells | always | Cells the column average was taken over. |
| `pressure_iterations_mean` | iterations | always | Mean conjugate-gradient iterations per pressure projection. |
| `pressure_iterations_max` | iterations | always | Largest conjugate-gradient iteration count in one projection. |
| `max_divergence` | 1/s | always | Largest `abs(div v)` immediately after a projection. |
| `max_slip_speed` | m/s | always | Largest residual slip on a face touching the body. |
| `remap_energy_residual` | J | always | Cumulative energy change from moving the body mask. |
| `solid_volume_weight` | 1 | always | Initial solid cell count divided by current count. |
| `fluid_volume_weight` | 1 | always | Initial fluid cell count divided by current count. |
| `body_position` | m | always | Three-element `[x, y, z]` body centre. |
| `body_velocity` | m/s | always | Three-element `[vx, vy, vz]` body velocity. |
| `body_angular_velocity` | rad/s | always | Three-element angular-velocity vector. |
| `body_net_force` | N | always | Three-element net force vector. |
| `body_traction` | Pa | always | Three-element declared uniform interface traction, or `null` when the couple declares none. |
| `body_traction_force` | N | always | Three-element traction integrated over the sphere surface, or `null`. |
| `body_torque` | N·m | always | Three-element torque vector about the body centre. |
| `body_distance_travelled` | m | always | Path length the body travelled. |
| `body_held` | — | always | `true` when the body was held at its initial position. |
| `momentum_residual` | 1 | always | Worst per-step relative residual of the body + fluid momentum budget. |
| `angular_momentum_residual` | 1 | always | Worst per-step relative residual of the body + fluid angular-momentum budget. |
| `operator_split` | — | always | Text of the operator split applied each step. |
| `grid` | — | always | `{"nx", "ny", "nz", "dx", "dy", "dz"}`; see [grid](#grid). |
<!-- /json-report-keys -->

## Reaction (2D finite-volume)

The 2D reaction–diffusion path (`Config::Reaction`).

<!-- json-report-keys: reaction -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `o2_initial` | mol | always | Tissue O₂ after the steady-state warm-up. |
| `o2_final` | mol | always | Tissue O₂ at the end of the accounting window. |
| `o2_supplied` | mol | always | O₂ that entered through the capillary wall. |
| `o2_consumed` | mol | always | O₂ removed by the reaction. |
| `o2_wall_flux` | mol/(m²·s) | always | Mean O₂ flux through the capillary wall. |
| `o2_conservation_residual` | mol | always | `o2_initial + o2_supplied - o2_consumed - o2_final`. |
| `o2_conservation_relative` | 1 | always | The same residual relative to the supplied amount. |
| `min_tissue_o2` | mol/m³ | always | Smallest tissue O₂ concentration. |
| `mean_tissue_o2` | mol/m³ | always | Mean tissue O₂ concentration. |
| `penetration_depth` | m | always | Measured distance where O₂ falls to `1/e` of the vessel value. |
| `analytic_lambda` | m | always | First-order reaction–diffusion length, or `null` when it is undefined. |
| `warmup_steps` | steps | always | Steps advanced before accounting to reach steady state. |
| `species_totals` | — | always | Object mapping each species name to its total amount in mol; see [species totals](#species-totals). |
| `stoichiometry_balanced` | — | always | `true` when every reaction balances every known element. |
| `element_drift` | 1 | always | Largest element relative drift over the run. |
| `elements` | — | always | Array of element ledgers; see [elements](#elements). |
| `grid` | — | always | `{"nx", "ny", "dx"}`; see [grid](#grid). |
<!-- /json-report-keys -->

## Reaction (3D spatial engine)

The 3D spatial compartment reaction path (`Config::ReactionSpatial3D`). The
integer ledger counts individual molecules.

<!-- json-report-keys: reaction3d -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `spatial_engine` | — | always | Engine label: `exact` (default hybrid limit) or `tau-leaping` (`--spatial-tau`). |
| `o2_before` | molecules | always | Tissue O₂ molecules before the accounting window. |
| `o2_after` | molecules | always | Tissue O₂ molecules after the accounting window. |
| `o2_inflow` | molecules | always | O₂ molecules that entered through the capillary wall. |
| `o2_outflow` | molecules | always | O₂ molecules that left through the capillary wall. |
| `o2_consumed` | molecules | always | O₂ molecules consumed by the reactions. |
| `integer_ledger_exact` | — | always | `true` when every species' integer ledger closes exactly. |
| `o2_wall_flux` | mol/(m²·s) | always | Mean O₂ flux through the capillary wall. |
| `min_tissue_o2` | mol/m³ | always | Smallest time-averaged tissue O₂ concentration. |
| `mean_tissue_o2` | mol/m³ | always | Mean time-averaged tissue O₂ concentration. |
| `diffusion_length` | m | always | Diffusion length fitted from the time-averaged profile, or `null` when it does not decay. |
| `analytic_lambda` | m | always | First-order reaction–diffusion length, or `null` when it is undefined. |
| `diffusion_error` | 1 | always | Relative difference between `diffusion_length` and `analytic_lambda`, or `null` when either is. |
| `warmup_steps` | steps | always | Steps advanced before accounting to reach steady state. |
| `warmup_converged` | — | always | `true` when the substrate profile settled during the warm-up. |
| `species_totals` | — | always | Object mapping each species name to its total amount in mol; see [species totals](#species-totals). |
| `stoichiometry_balanced` | — | always | `true` when every reaction balances every known element. |
| `element_drift` | 1 | always | Largest element relative drift over the run. |
| `elements` | — | always | Array of element ledgers; see [elements](#elements). |
| `grid` | — | always | `{"nx", "ny", "nz", "dx"}`; see [grid](#grid). |
<!-- /json-report-keys -->

## MPM (soft body)

The material-point soft-body path (`Config::Mpm`). The optional nested objects
appear when the body/fluid declarations request them.

<!-- json-report-keys: mpm -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `particles` | particles | always | Number of material points. |
| `centre_of_mass_height` | m | always | Final centre-of-mass height (the y component). |
| `initial_centre_of_mass_height` | m | always | Initial centre-of-mass height. |
| `centre_of_mass` | m | always | Final centre of mass `[x, y, z]`. |
| `centre_of_mass_velocity` | m/s | always | Mass-weighted centre-of-mass velocity `[vx, vy, vz]`, from the staggered particle velocity at `t − dt/2`. |
| `max_speed` | m/s | always | Fastest material point (staggered shadow velocity at `t − dt/2`). |
| `total_mechanical_energy` | J | always | Kinetic + elastic + gravitational energy. For elastic MPM (including its fluid-coupled run) this is the consistent leapfrog shadow energy: kinetic energy at `velocity_time = t − dt/2` plus mid-step elastic and gravitational potential (`K(v^{n+1/2}) + ½(Wⁿ + Wⁿ⁺¹) + ½(V_gⁿ + V_gⁿ⁺¹)`). Resampled elastic runs and plastic/damage/plastic-damage runs report the instantaneous `K + W + V_g` at `t`. |
| `mass` | kg | always | Exact particle mass at the end of the run. |
| `mass_drift` | kg | always | Absolute change in particle mass over the run. |
| `mass_drift_relative` | 1 | always | Relative change in particle mass over the run. |
| `mass_transfer_gap` | kg | always | Largest particle-to-node transfer mass gap over the run, or `null`. |
| `plasticity` | — | the body declares `yield_stress` | J2 plasticity figures; see [plasticity](#plasticity). |
| `damage` | — | the body declares a fracture model | Scalar damage figures; see [damage](#damage). |
| `plastic_damage` | — | the body declares both yield stress and fracture parameters | Combined plastic-damage figures; see [plastic damage](#plastic-damage). |
| `coupling` | — | the body declares `fluid: <material>` | Fluid–body coupling figures; see [coupling](#coupling). |
| `resample` | — | the body declares `max_stretch` | Particle resampling figures; see [resample](#resample). |
| `grid` | — | always | `{"nx", "ny", "nz", "dx", "dy", "dz"}`; see [grid](#grid). |
<!-- /json-report-keys -->

The runtime JSON does not serialize the crate-level audit fields. The elastic
`StepReport` exposes `velocity_time` (the shadow instant `t − dt/2`; `time` is
the integer report time), `instantaneous_energy` (the raw `K + W + V_g`) beside
the shadow `total_energy`, and the grip-work split
`grip_kinetic_work = Σ ½ m (target² − v_nat²) = ΔK` and
`grip_override_work = Σ ½ m (target − v_nat)²`. `external_work` is their gross
sum. `grip_override_work` is the work supplied by the velocity constraint
beyond `ΔK` (a work surplus delivered to the rest of the body), not physical
dissipation; only internal damage/plastic work is in `dissipated`. The
dissipative bodies' reports (`DamageReport`, `PlasticReport`,
`PlasticDamageReport`) and `ViscoelasticReport` also carry `velocity_time`, and
the damage/plastic/plastic-damage reports carry the two grip-work fields.
`DamageReport::total_energy` is the instantaneous sum used for the two-sided
closure `K + W + V_g − initial − external_work + dissipated = 0` (up to the MPM
transfer error); the plastic reports expose the component energies, and the
viscoelastic report includes both equilibrium and Maxwell free energy in
`elastic_energy` plus accumulated viscous `dissipated`.

## Population

A well-mixed stochastic birth–death run (`Config::Population`) reports all of
its figures inside one `population` object.

<!-- json-report-keys: population -->
| Field | Units | When | Meaning |
| --- | --- | --- | --- |
| `population` | — | always | Species, statistics and integer ledger; see [population object](#population-object). |
<!-- /json-report-keys -->

## Nested objects

The fields below live inside the top-level objects named in the tables above.

### Grid

The `grid` object gives cell counts and spacing (m). In compact reports,
omitted spacings equal `dx`.

| Kind | Fields | Units |
| --- | --- | --- |
| Thermal, Flow, Reaction | `nx`, `ny`, `dx`, optional `dy` | cells, cells, m, m |
| Channel | `nx`, `ny`, `dx`, `dy` | cells, cells, m, m |
| Thermal 3D, Flow 3D, MPM | `nx`, `ny`, `nz`, `dx`, `dy`, `dz` | cells, cells, cells, m, m, m |
| Reaction (3D spatial) | `nx`, `ny`, `nz`, `dx` | cells, cells, cells, m |

### Surrogate audit

The `surrogate_audit` object records the per-step conservation audit of a
learned-operator run.

| Field | Units | Meaning |
| --- | --- | --- |
| `steps` | steps | Steps the learned operator took. |
| `step_seconds` | s | Coarse step length. |
| `max_drift` | field-integral units | Largest exact drift across the run; must be `0.0`. |
| `max_drift_bits` | bits | IEEE-754 bit pattern of `max_drift`. |
| `zero_drift_steps` | steps | Steps whose exact drift was bitwise zero. |
| `max_shift_percent_of_range` | % of field range | Largest correction applied. |
| `field_range` | field units (K for temperature) | Spread of the initial field. |
| `max_field_residual` | field units | Largest exact residue of a naive re-sum after correction. |
| `max_abs_ratio` | 1 | Largest `max abs(field)` over the run relative to the initial one. |

### Species totals

`species_totals` is an object mapping each tracked species name to its total
amount in mol at the end of the accounting window. The field names follow the
species declarations (for example `"O2_tissue"`).

### Elements

`elements` is an array of one object per known element:

| Field | Units | Meaning |
| --- | --- | --- |
| `element` | — | Element symbol, e.g. `C`, `H`, `O` or `P`. |
| `before` | mol | Total amount at the start of the accounting horizon. |
| `after` | mol | Total amount at the end of the run. |
| `supplied` | mol | Amount supplied through the capillary wall during accounting. |
| `relative_drift` | 1 | `abs(after - before) / max(abs(before), abs(after))`. |

### Population object

| Field | Units | Meaning |
| --- | --- | --- |
| `species` | — | Species whose molecules make up the population. |
| `domain` | — | Domain the population was declared over, or `null`. |
| `initial_count` | molecules | Initial molecule count per replicate. |
| `replicates` | paths | Number of independent sample paths. |
| `duration` | s | Simulated horizon. |
| `birth_rate` | 1/s | Per-capita birth rate. |
| `death_rate` | 1/s | Per-capita death rate. |
| `mean_final_count` | molecules | Ensemble mean of the final count. |
| `std_final_count` | molecules | Sample standard deviation of the final count. |
| `analytic_mean` | molecules | Analytic mean `N0 exp((b - d) t)`. |
| `analytic_std` | molecules | Analytic standard deviation of the linear birth–death process. |
| `mean_relative_error` | 1 | Relative error of `mean_final_count` against `analytic_mean`. |
| `std_relative_error` | 1 | Relative error of `std_final_count` against `analytic_std`. |
| `events` | events | Total Gillespie events across the ensemble. |
| `ledger` | — | Integer ledger `{"initial", "births", "deaths", "final", "exact"}`; counts are molecules and `exact` is a boolean. |

### Plasticity

| Field | Units | Meaning |
| --- | --- | --- |
| `yield_stress` | Pa | Declared yield stress `σ_y`. |
| `hardening` | Pa | Declared isotropic hardening modulus `H`. |
| `peak_mean_equivalent_stress` | Pa | Largest mean von Mises stress seen over the run. |
| `peak_axial_stress` | Pa | Largest mean axial stress seen over the run. |
| `mean_equivalent_stress` | Pa | Final mean von Mises stress. |
| `mean_plastic_strain` | 1 | Final mean equivalent plastic strain. |
| `max_plastic_strain` | 1 | Largest equivalent plastic strain of any material point. |
| `dissipated` | J | Accumulated internal plastic dissipation (grip override work is not included). |

### Damage

| Field | Units | Meaning |
| --- | --- | --- |
| `tensile_strength` | Pa | Declared tensile strength `f_t`. |
| `fracture_energy` | J/m² | Declared fracture energy `G_c`. |
| `band_width` | m | Width of a crack `ℓ_c`. |
| `mean_damage` | 1 | Mean damage over the body. |
| `broken_fraction` | 1 | Fraction of material points with `d ≥ 0.999`. |
| `dissipated` | J | Accumulated internal damage dissipation `Σ ∫ ψ₀ ḋ V₀` (grip override work is not included). |
| `released` | J | Elastic energy released from its peak. |
| `elastic_energy` | J | Stored elastic energy `Σ (1 − d) ψ₀ V₀` at the end of the run. |
| `peak_axial_stress` | Pa | Largest mean axial stress seen over the run. |
| `mean_axial_stress` | Pa | Final mean axial stress. |

### Plastic damage

| Field | Units | Meaning |
| --- | --- | --- |
| `yield_stress` | Pa | Declared yield stress `σ_y`. |
| `hardening` | Pa | Declared isotropic hardening modulus `H`. |
| `tensile_strength` | Pa | Declared tensile strength `f_t`. |
| `fracture_energy` | J/m² | Declared fracture energy `G_c`. |
| `band_width` | m | Width of a crack `ℓ_c`. |
| `mean_equivalent_stress` | Pa | Final mean degraded von Mises stress. |
| `peak_mean_equivalent_stress` | Pa | Largest mean degraded von Mises stress seen over the run. |
| `mean_plastic_strain` | 1 | Final mean equivalent plastic strain. |
| `max_plastic_strain` | 1 | Largest equivalent plastic strain of any material point. |
| `mean_damage` | 1 | Final mean damage over the body. |
| `broken_fraction` | 1 | Fraction of material points with `d ≥ 0.999`. |
| `dissipated` | J | Accumulated internal combined dissipation `D_p + D_d` (grip override work is not included). |
| `plastic_dissipation` | J | Accumulated degraded plastic work `D_p`. |
| `damage_dissipation` | J | Accumulated internal damage energy release `D_d`. |
| `elastic_energy` | J | Stored elastic energy `Σ (1 − d) ψ₀(F_e) V₀` at the end of the run. |
| `peak_axial_stress` | Pa | Largest mean axial stress seen over the run. |
| `mean_axial_stress` | Pa | Final mean axial stress. |

### Coupling

| Field | Units | Meaning |
| --- | --- | --- |
| `fluid` | — | Name of the fluid material. |
| `fluid_density` | kg/m³ | Fluid density `ρ_f`. |
| `dynamic_viscosity` | Pa·s | Fluid dynamic viscosity `μ`. |
| `effective_radius` | m | Effective sphere radius `a` of the body. |
| `body_density` | kg/m³ | Body density `ρ_p`. |
| `terminal_velocity` | m/s | Mean body speed projected onto gravity over the final window. |
| `stokes_velocity` | m/s | Stokes terminal velocity `2 Δρ abs(g) a² / (9 μ)`. |
| `reynolds` | 1 | Reynolds number `ρ_f abs(v) 2a / μ` at the measured terminal velocity. |
| `schiller_naumann` | 1 | Schiller–Naumann correction `1 + 0.15 Re^0.687`. |
| `corrected_velocity` | m/s | Schiller–Naumann corrected terminal velocity. |
| `velocity_error` | 1 | `abs(v_measured − v_corrected) / v_corrected`. |
| `momentum_residual` | 1 | Worst per-step relative momentum-ledger residual. |
| `worst_divergence` | 1/s | Largest post-projection divergence. |
| `pressure_iterations` | iterations | Largest pressure-solve iteration count. |

### Resample

| Field | Units | Meaning |
| --- | --- | --- |
| `max_stretch` | spacing multiples | Declared particle-stretch bound. |
| `spacing` | m | Material-point spacing. |
| `resolution` | m | Resolution threshold `max_stretch × spacing`. |
| `splits` | splits | Splits performed over the run. |
| `particles_before` | particles | Particle count before the first step. |
| `particles_after` | particles | Particle count at the end of the run. |
| `max_extent` | m | Largest particle axis observed after a step. |
| `max_extent_ratio` | spacing multiples | Largest particle axis in multiples of spacing. |
| `mass_exact` | — | `true` when every pass preserved the exact mass total. |
| `worst_mass_change` | kg | Largest absolute mass change across one pass. |
| `worst_energy_change` | 1 | Largest relative energy change of one resampling pass. |

## Grid-mode reports

`--tiles`, `--amr`, `--upscale` and `--zoom-runtime` replace the per-kind
report above with a mode-specific JSON object:

- `--tiles` reports `backend`, `steps`, `simulated_seconds`, `elapsed_seconds`,
  drift fields (`mass_drift`, `mass_drift_relative`,
  `temperature_integral_drift`, `temperature_integral_drift_relative`,
  `energy_drift`, `energy_drift_relative`), `grid`, a nested `tiling` object,
  and on the 2D GPU path the `sphere_mean_temperature` and
  `water_mean_temperature` means. On the 3D GPU path (`tiled3d_gpu_to_json`),
  it emits `thermal_integral_note`, `sphere_mean_temperature`,
  `water_mean_temperature`, `grid` (`nx`, `ny`, `nz`, `dx`), and `tiling`
  (`bricks`, `bricks_xyz`, `brick_extents`, `steps`, `dt`,
  `dispatches_per_step`, `elapsed_seconds`, `note`); it does not emit
  `max_courant` or sleeping/skipped-brick counters because every brick advances
  together on the device.
- `--amr` reports the common counters, the same drift fields, `grid` and a
  nested `amr` object.
- `--upscale` reports `backend`, `grid`, `upscale_ratio`, `coarse_grid`,
  `cells_checked`, `bounds_check`, `l2_error_coarse`, `l2_error_zoomed`, a
  nested `zoom` object (with `threshold` set to `null` when no cells are zoomed,
  plus `cells`, `rounds`, `steps`, `retired`, `converged` and
  `flux_continuity`) and `elapsed_seconds`.
- `--upscale --zoom-runtime` reports `backend`, `grid`, `upscale_ratio`,
  `coarse_grid`, a nested `zoom` object (with `threshold`, `dt`, `steps`,
  `rounds`, `created`, `retired`, `peak_live`, `patch_solves`, `energy_drift`
  and `converged`), `l2_error_coarse`, `l2_error_zoomed` and
  `elapsed_seconds`.

## Thermal conservation diagnostics

For moving thermal bodies, `solid_volume_weight` and `fluid_volume_weight`
give each phase's initial cell count divided by its current count. To
reconstruct energy from the exported field, multiply each temperature by
its material's volumetric heat capacity, the phase weight and cell volume,
then sum over the grid. `remap_energy_residual` is the accumulated change
during mask transfers in J/m in 2D or J in 3D. It remains part of `energy_drift`.

Adaptive heat reports include `boundary_heat` in joules, positive for net
inflow. `energy_drift` measures the change in stored heat after subtracting
that inflow. `temperature_integral_drift` is the unweighted change.
