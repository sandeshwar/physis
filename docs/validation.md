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
| `convergence` | `fit_order`, `study`, `ConvergenceStudy` | Fit an observed order of accuracy from a refinement study by log-log least squares over `(h, error)` pairs the caller measured; `study` runs the fit over a supplied study. A fit needs at least three grids (two positive error proxies) and distinct positive step sizes. |
| `sensitivity` | `jacobian_fd`, `elementary_effects` | Finite-difference Jacobians of a caller-supplied model, and a simplified Morris elementary-effects screening. Deterministic given the caller-supplied `SimpleRng` seed where randomness is involved. |
| `uq` | `summarize`, `monte_carlo`, `sobol_first_order`, `UqStats` | Summary statistics with interpolated quantiles, a seeded Monte Carlo driver, and Saltelli pick-freeze first-order Sobol indices. |
| `experiment` | `compare`, `Measurement`, `ValidationReport` | Compare predictions against labelled measurements with uncertainties: `n`, bias, RMSE, coverage (measurements inside the stated uncertainty) and chi-squared per degree of freedom. |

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
| `physis converge <file.phys> --grids 4,8,16 [--observable FIELD]` | `convergence::fit_order` | Runs at each listed grid count, reports the observable error proxy against the finest grid, and fits an observed order where determined. The observable defaults to the first declared field mean; a fitted order needs at least three grids. |
| `physis uncertainty <file.phys> --param NAME=VALUE±SIGMA [--samples N] [--seed S] [--observable FIELD]` | `uq::monte_carlo` + `summarize` | Perturbs the named field by rewriting its plain numeric literal initial value in the AST for each seeded Gaussian sample, then re-lowers and re-runs. Fields whose initial value is a compound expression are rejected explicitly. Defaults: 16 samples, seed 42; the observable defaults to the perturbed field. |
| `physis validate <file.phys> --dataset DATA.csv [--observable FIELD]` | `experiment::compare` | The dataset has header `field,value,uncertainty`, one row per measurement; each row prediction is the final mean of the row field from one run of the model. |
| `physis benchmark --suite scientific [--check]` | `docs/benchmarks.json` baselines | Prints the recorded scientific benchmark baselines. Only the `scientific` suite exists. `--check` also runs `cargo run --release -p xtask -- bench --check` and propagates its exit code. |
| `physis inspect <target>` | checkpoint/report/Zarr readers | Inspects a checkpoint JSON, a JSON run report, or a Zarr directory (a directory containing `zarr.json`; see [visualization](visualization.md)). |
| `physis compile <file.phys> --explain` | explanation lines in `crates/physis-cli/src/study.rs` | After the plan, explains the declared fields, laws and solve clauses (and, for equation systems, the compiled per-field operators and integrator). Default `compile` output is unchanged when the flag is absent. |

```sh
cargo run --locked -p physis-cli -- verify examples/equations/oscillator.phys
cargo run --locked -p physis-cli -- converge examples/equations/oscillator.phys --grids 4,8,16
cargo run --locked -p physis-cli -- validate examples/equations/oscillator.phys --dataset measurements.csv
cargo run --locked -p physis-cli -- benchmark --suite scientific
cargo run --locked -p physis-cli -- inspect path/to/checkpoint.json
```

## Evidence honesty: mechanism exists, no E4 claim

The convergence-order fit, the finite-difference Jacobian, the Morris
screening, the Monte Carlo/Sobol drivers and the experiment comparison
are verified mechanisms (E2 bounded for the convergence fit against
analytic error sequences; E1 for the comparison statistics, whose tests
use synthetic labelled data). **No E4 (experimentally validated) claim
follows from these tools existing.** E4 requires a measurement campaign:
real measurements with stated uncertainties, compared the way
`physis validate` compares them, for a named regime and quantity — see
the [scientific validation guide](scientific-validation.md).
The capability matrix therefore records no E4/E5 for these areas. What
would raise the level is a committed dataset-plus-model pair with
documented provenance, not another unit test.

## Reproduce

```sh
cargo test --locked -p physis-validation
cargo test --locked -p physis-cli --test study_commands
```
