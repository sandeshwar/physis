# Validation studies: convergence, sensitivity, uncertainty and experiment comparison

`physis-validation` collects the small, model-agnostic numerical-analysis
tools used to check that a Physis simulation is solving the equations it
claims to solve, and to say something honest about how sensitive its
outputs are and how well they agree with measurements. The same studies
are exposed on the command line as the `physis` study commands. This page
documents the library APIs, the CLI mapping, and the evidence honesty
bounds. Evidence levels follow the
[scientific validation guide](scientific-validation.md); the
[capability matrix](capability-matrix.md) records the assessed levels.

## Library: `physis-validation`

Every fallible entry point returns `ValidationError`; nothing in the crate
panics on bad input, and non-finite values are rejected explicitly rather
than propagating silently through a statistic.

| Module | API | What it does |
| --- | --- | --- |
| `convergence` | `fit_order`, `observed_order`, `study`, `ConvergenceStudy` | Fit an observed order of accuracy from a refinement study by log-log least squares over `(h, error)` pairs the caller measured; `study` runs the fit over a supplied study. `observed_order` needs no exact value: it takes the order from the three finest results, solving `(v1 - v2) / (v2 - v3) = (h1^p - h2^p) / (h2^p - h3^p)`. |
| `sensitivity` | `jacobian_fd`, `elementary_effects` | Finite-difference Jacobians of a caller-supplied model, and a simplified Morris elementary-effects screening. Deterministic given the caller-supplied `SimpleRng` seed where randomness is involved. |
| `uq` | `summarize`, `monte_carlo`, `sobol_first_order`, `UqStats` | Summary statistics with interpolated quantiles, a seeded Monte Carlo driver, and Saltelli pick-freeze first-order Sobol indices. |
| `experiment` | `compare`, `Measurement`, `ValidationReport` | Compare predictions against labelled measurements with stated uncertainty bands: `n`, `n_with_uncertainty`, bias, RMSE, `tolerance_coverage` (fraction within ±2× the stated band), raw `chi2`, `chi2_per_observation` (`chi2/n`), and `reduced_chi2(n_parameters)` (`chi2/(n_with_uncertainty − p)`). |
| `experiments_data` | `whitaker_sphere_nusselt_dataset`, `flat_plate_skin_friction_dataset`, `sphere_drag_dataset`, `naca0012_lift_dataset` (plus evaluators) | Published-correlation datasets encoded as labelled `Measurement` fixtures with stated uncertainties, for use with `compare` (see the datasets section below). |

The dataset `uncertainty` values are documented **tolerance bands**, not
standard deviations. `tolerance_coverage` is therefore reported as a
tolerance-band fraction, not as a statistical 1σ/2σ coverage probability;
`chi2_per_observation` is not a reduced chi-square (it divides by the
observation count), and `reduced_chi2(p)` is only meaningful when the
stated bands are honestly interpreted as standard uncertainties. Exact
matches with zero uncertainty count in `n` with zero residual; zero-
uncertainty observations with a non-zero residual are rejected. The CLI
`physis validate` report exposes `field`, `n`, `n_with_uncertainty`,
`bias`, `rmse`, `tolerance_coverage`, `chi2`, and
`chi2_per_observation`.

```rust
use physis_validation::{Measurement, compare};

let report = compare(
    &[1.0, 2.0],
    &[
        Measurement { label: "a".to_string(), value: 1.0, uncertainty: 0.5 },
        Measurement { label: "b".to_string(), value: 2.5, uncertainty: 0.5 },
    ],
)
.unwrap();
assert_eq!(report.n, 2);
assert_eq!(report.bias, -0.25);
```

## CLI study commands

The run-based studies execute the model in process through the same
parse/check/lower path as `physis run` and the CPU equation executor.
They currently support compiled equation programs only; other lowerings
are rejected with exit status 2 instead of being silently approximated.
User errors exit with status 2 and a message on stderr, following the
existing CLI conventions.

| Command | Library mechanism | Behaviour and restrictions |
| --- | --- | --- |
| `physis verify <file.phys>` | parse, check, lower (no stepping) | Prints declaration counts (fields, laws, solve clauses). Exits nonzero when parsing, checking or lowering fails. |
| `physis converge <file.phys> --grids 4,8,16 [--observable FIELD]` | `convergence::observed_order` | Runs at each listed grid count, reports the observable error proxy against the finest grid, and gives the observed order of the three finest grids. The order is `unavailable` for fewer than three grids or when the results do not approach a limit. The observable defaults to the first declared field mean. |
| `physis uncertainty <file.phys> --param NAME=VALUE±SIGMA [--samples N] [--seed S] [--observable FIELD]` | `uq::monte_carlo` + `summarize` | Perturbs the named field by rewriting its plain numeric literal initial value in the AST for each seeded Gaussian sample, then re-lowers and re-runs. Fields whose initial value is a compound expression are rejected explicitly. Defaults: 16 samples, seed 42; the observable defaults to the perturbed field. |
| `physis sweep <file.phys> --param NAME=VAL1,VAL2,... [--observable FIELD]` | rewrite + re-run per value | For each listed value, rewrites the named field's plain numeric literal initial value in the AST, re-lowers and re-runs the equation program in process on the CPU, printing one line per value with the final mean of the observable (default: the swept field). Compound-expression initials are rejected as in `uncertainty`. Process-level E1 (EX-18). |
| `physis optimize <file.phys> --param NAME=INIT ... --objective FIELD [--mode minimize|maximize] [--bounds LO:HI ...] [--tolerance T] [--initial V ...]` | `physis_equations::optimize::bfgs` (finite-difference gradients) | BFGS over 1–3 rewritten plain-literal initial parameters; each evaluation rewrites, re-lowers and re-runs, reading the final mean of the objective field (negated for maximize). Bounds align by parameter order (missing trailing bound = unbounded): the initial guess is clamped in, evaluation adds a quadratic penalty (`1e6 *` squared violation) outside, and the reported result is clamped in. **The evaluation budget is capped at 30 BFGS iterations** as documented in `study.rs`. Initial values come from `--param NAME=INIT` or repeated `--initial`. Process-level E1 (EX-18). |
| `physis validate <file.phys> --dataset DATA.csv [--observable FIELD]` | `experiment::compare` | The dataset has header `field,value,uncertainty`, one row per measurement; each row prediction is the final mean of the row field from one run of the model. |
| `physis benchmark --suite scientific [--check]` | `docs/benchmarks.json` baselines | Prints the recorded scientific benchmark baselines. Only the `scientific` suite exists. `--check` also runs `cargo run --release -p xtask -- bench --check` and propagates its exit code. |
| `physis inspect <target>` | checkpoint/report/Zarr readers | Inspects a checkpoint JSON, a JSON run report, or a Zarr directory (a directory containing `zarr.json`; see [visualization](visualization.md)). |
| `physis compile <file.phys> --explain` | explanation lines in `crates/physis-cli/src/study.rs` | After the plan, explains the declared fields, laws and solve clauses (and, for equation systems, the compiled per-field operators and integrator). Default `compile` output is unchanged when the flag is absent. |

```sh
cargo run --locked -p physis-cli -- verify examples/equations/oscillator.phys
cargo run --locked -p physis-cli -- converge examples/equations/oscillator.phys --grids 4,8,16
cargo run --locked -p physis-cli -- validate examples/equations/oscillator.phys --dataset measurements.csv
cargo run --locked -p physis-cli -- sweep examples/equations/oscillator.phys --param displacement=0,0.5,1
cargo run --locked -p physis-cli -- optimize examples/equations/oscillator.phys --param displacement=0.5 --objective displacement
cargo run --locked -p physis-cli -- benchmark --suite scientific
cargo run --locked -p physis-cli -- inspect path/to/checkpoint.json
```

## Published-correlation datasets (`experiments_data`) — correlation-level honesty

`experiments_data` encodes four published results as labelled
`Measurement` fixtures (value + stated uncertainty) for `compare`:

- **Whitaker sphere Nusselt number** (Whitaker 1972): `Nu = 2 +
  (0.4 Re^(1/2) + 0.06 Re^(2/3)) Pr^0.4 (mu_inf/mu_s)^0.25`, dataset at
  `Re in [10, 100, 1000, 10000, 76000]` with `mu_inf/mu_s = 1` fixed,
  uncertainty `0.20 * Nu` (a generous band; scatter about the
  correlation is commonly quoted at order tens of percent).
- **Flat-plate skin friction** (Blasius laminar + Schlichting
  mixed-layer textbook formulas, zero pressure gradient): laminar
  below `Re = 5e5`, mixed to `1e9`, fully turbulent beyond;
  uncertainty `0.10 * Cf`.
- **Sphere drag standard curve** (Clift, Grace & Weber 1978
  compilation): digitized smooth-sphere `Cd` at decade Reynolds numbers
  `1e2..1e6` including the approximate drag crisis; uncertainty
  `0.10 * Cd`.
- **NACA 0012 section lift, linear range only**: NACA 0012 is a
  symmetric section, so zero lift occurs at `0` degrees (`Cl(0) = 0`)
  and the nominal linear-range lift slope is `0.104` per degree
  (`Cl = 0.104 * alpha_deg`; the thin-airfoil reference is about
  `0.11` per degree). The `-2.08` degree zero-lift angle sometimes
  quoted nearby belongs to the cambered NACA 2412 section and is not
  used here. The slope is a nominal fixture value, not a digitized
  section polar. Dataset angles `-4..8` degrees (stall beyond ~12
  degrees excluded, no `Cd` polar); uncertainty `0.02` absolute in
  `Cl`.

**Correlation-level honesty.** Three of the four datasets are values
generated from the stated equations (published correlations for Whitaker
and flat plate, and a nominal linear lift slope for NACA 0012) —
correlation/form values, not digitized raw measurements, carrying no
precision beyond the stated band. The sphere-drag
table is an approximate decade-resolution digitization. Running
`compare` against them is therefore correlation-level validation for
the named quantity and regime: it can show a model reproduces the
established correlation within the band. The `compare()` tests
discriminate honestly — perfect predictions pass and perturbed
predictions fail (e.g. tolerance-band coverage drops when predictions are scaled to
`1.5x` the Whitaker values) — but **no E4 is claimed by this slice**
(E1 machinery, EQ-34): the worker that landed it claimed no upgrade,
and none is inferred here.

**What would upgrade the level, precisely.** E4 for a named quantity
requires a solver-vs-dataset comparison wired end to end: a committed
solver run (not a correlation evaluator) predicting the named quantity
in the named regime, compared through `compare`/`physis validate`
against a dataset with documented provenance, stated uncertainties
and conditions, with the comparison criteria fixed before the run. The
natural first wiring is a coupled flat-plate/channel solve (the RANS
closures in [numerics](numerics.md) fed into a momentum solve) compared
against `flat_plate_skin_friction_dataset` — until that exists, the
datasets remain E1 comparison machinery plus correlation fixtures.

## Evidence honesty: mechanism exists, no E4 claim

The convergence-order fit, the finite-difference Jacobian, the Morris
screening, the Monte Carlo/Sobol drivers and the experiment comparison
are verified mechanisms (E2 bounded for the convergence fit against
analytic error sequences; E1 for the comparison statistics, whose tests
use synthetic labelled data). **No E4 (experimentally validated) claim
follows from these tools existing, and none follows from the
`experiments_data` correlation fixtures either** (previous section).
E4 requires a measurement campaign: real measurements with stated
uncertainties, compared the way `physis validate` compares them, for
a named regime and quantity — and, for the correlation datasets, the
solver-vs-dataset wiring stated precisely above. See the
[scientific validation guide](scientific-validation.md).
The capability matrix therefore records no E4/E5 for these areas. What
would raise the level is a committed dataset-plus-model pair with
documented provenance, not another unit test.

## Reproduce

```sh
cargo test --locked -p physis-validation
cargo test --locked -p physis-cli --test study_commands
```
