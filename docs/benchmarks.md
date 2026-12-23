# Benchmark baselines

Every performance and accuracy claim in this repository is a measurement. The
`xtask bench` suite re-measures the ones that would otherwise regress silently
and compares them with the committed baseline in
[`benchmarks.json`](benchmarks.json). CI runs the check on macOS, where the
timing numbers are meaningful.

```sh
# Measure and print the metrics as JSON.
cargo run --release -p xtask -- bench

# Compare with docs/benchmarks.json; exit non-zero with a per-metric diff on breach.
cargo run --release -p xtask -- bench --check

# Regenerate the baseline (the reason is mandatory).
cargo run --release -p xtask -- bench --save --reason "why the numbers moved"
```

`--check` accepts `--baseline <path>` so a deliberately tightened baseline can
be tried locally, which is how the guard itself is exercised.

## What each metric means

| Metric | What is measured | Fixture it mirrors |
| --- | --- | --- |
| `advection_2d_order` | Mean observed order of the flux-form upwind advection error for a Gaussian in uniform periodic flow, on 32/64/128/256² grids | `crates/physis-discir/tests/advection.rs` (`gaussian_advection_is_second_order_in_space`) |
| `advection_3d_order` | The same refinement study in 3D on 24/48/96³ grids | `crates/physis-discir/tests/d3_advection.rs` (the test checks only mass; `xtask` measures the L2 error of the same Gaussian) |
| `hot_sphere_energy_drift` | Relative energy drift of the 5 s, 100×100 reference hot-sphere run under a CFL≤0.5 control | `crates/physis-discir/tests/hot_sphere.rs`, `HotSphereCase::standard` |
| `tissue_oxygen_drift` | `o2_conservation_relative`: `(initial + supplied − consumed − final) / supplied` for the tissue oxygen example | `crates/physis-cli/tests/acceptance.rs` (`tissue_oxygen_penetration_matches_lambda_and_conserves_oxygen`) via `physis run --json` |
| `mpm_wave_speed_error` | Signed relative error of the axial bar wave speed against `sqrt(E/ρ)` | `crates/physis-mpm/tests/wave_speed.rs` |
| `ssa_diffusion_length` | Fitted reaction–diffusion length (in cells) of a spatial-SSA profile with `D = 9`, `k = 1` | `crates/physis-reaction/tests/spatial.rs` (`diffusion_limit_profile_matches_analytic_length_within_10_percent`) |
| `gpu_f32_throughput` | Plain-`f32` stencil throughput in cells/s: 512×512 cells, 100 iterations after 5 warm-up, median of 5 batches | `crates/physis-gpu/examples/throughput.rs` protocol |

The hot-sphere mass total is constant by construction in the closed tank, so the
energy drift is the meaningful conservation measurement there; the tissue case
carries the mass (oxygen) balance. The CPU metrics are deterministic: they come
from fixed grids, fixed seeds and fixed step counts, so a re-run reproduces the
same bits. Only the GPU throughput is timing-sensitive.

`xtask` is an xtask-style workspace binary: it calls the library APIs directly
rather than parsing test output, and mirrors the fixture constants. If a
fixture's grid or seed changes, update `xtask/src/main.rs` in the same change.

## Current baseline

Taken at commit `2abf4a0` on 2026-12-23 (Apple M4 Max GPU).

| Metric | Baseline | Band |
| --- | --- | --- |
| `advection_2d_order` | 1.9498 | ±0.2 absolute |
| `advection_3d_order` | 1.8821 | ±0.2 absolute |
| `hot_sphere_energy_drift` | 0 | ≤ max(10× baseline, 1e-12) |
| `tissue_oxygen_drift` | 2.764e-16 | ≤ max(10× baseline, 1e-12) |
| `mpm_wave_speed_error` | −1.373e-3 | ±0.01 absolute |
| `ssa_diffusion_length` | 3.0029 cells | ±10% of baseline |
| `gpu_f32_throughput` | 7.421e9 cells/s | ±30% of baseline |

Bands in detail:

- **Orders** move by at most `0.2` in measured order of accuracy. A second-order
  scheme that degrades to first order is a breach.
- **Drifts** may grow to `10×` the baseline, with an absolute floor of `1e-12`.
  A round-off-level baseline would otherwise give a zero-width band and flag
  pure noise; the floor still catches the real regressions the acceptance tests
  care about (those bounds are `1e-9` and `1e-6`).
- **Masked GPU metrics**: when no adapter is available (headless CI, a VM), the
  throughput measurement is skipped and the check still passes. It is also
  skipped when `xtask` is a debug build (host dispatch overhead halves the
  measured rate) and when the adapter name differs from the baseline's:
  cells/second on a different GPU is not a comparison. Regenerate the baseline
  on the machine in question to record its throughput.
- **MPM wave speed** and **SSA diffusion length** have their own explicit bands
  (`±0.01` absolute and `±10%` relative), both tighter than the acceptance tests
  those fixtures guard (`5%` and `10%` relative to the analytic value).

## Changing a baseline

A baseline change must be deliberate: `--save` refuses without
`--reason "…"`. The reason and the commit are stored in the JSON, so
`git log -p docs/benchmarks.json` reads as the history of the measured claims.
Regenerate only when a numerical change intentionally moves a metric, and expect
reviewers to ask why. A tightened baseline for a local experiment belongs in
`--baseline <path>`, not in the committed file.

`--check` prints the metrics table to stderr and a machine-readable report to
stdout:

```json
{
  "status": "breach",
  "failures": [
    { "metric": "advection_2d_order", "baseline": 2.2, "measured": 1.9498, "band": "±0.200 absolute", "detail": "…" }
  ],
  "metrics": { "…": { "baseline": 2.2, "measured": 1.9498, "band": "…", "status": "fail" } }
}
```

## CI

`.github/workflows/ci.yml` runs:

- `fmt, clippy, test` on macOS, Ubuntu and Windows. GPU tests skip cleanly when
  no adapter is present (`device_or_skip` in `crates/physis-gpu/tests`).
- `benchmark baseline` on macOS only: builds `physis-cli` in release mode (the
  tissue fixture runs through it) and runs
  `cargo run --release -p xtask -- bench --check`. Timing on other runners is
  meaningless, so it is not attempted there.
