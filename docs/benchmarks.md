# Benchmark baselines

Every performance and accuracy claim in this repository is a measurement. The
`xtask bench` suite re-measures the ones that would otherwise regress silently
and compares them with the committed baseline in
[`benchmarks.json`](benchmarks.json). There is no CI workflow in the tree,
so run the check locally from a release build; the deterministic CPU
metrics are the guard, while the GPU throughput metrics are
timing-dependent and masked/skipped unless measured on baseline-class
hardware (see Masked GPU metrics below).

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
| `coupled3d_gpu_throughput` | 3D coupled thermal-step throughput in cells/s on the device: 32³ grid, 20 Heun steps with a staggered-velocity upload per step, best of 3 repeats | `crates/physis-gpu/examples/coupled_transport3d_throughput.rs` (32³ fixture) |
| `pressure_3d_warm_iterations` | Mean warm-started multigrid-preconditioned CG iterations of the 3D pressure projection over a sphere-carved predictor at 32³ (after a cold first step) | `crates/physis-discir/tests/flow3d_pressure.rs` (`body_in_fluid_pressure_solve_at_64_cubed`, run at 32³) |
| `cavity_2d_ghia_error` | Max `|Δu|` against Ghia et al. (1982) Table I for the 2D lid-driven cavity at Re = 100 and 16² | `crates/physis-discir/tests/flow3d_cavity.rs` (`run_2d(16)` and `ghia_error`) |
| `cavity_3d_midplane_error` | Max `|Δu|` between the 3D lid-driven cavity mid-plane profile and the 2D cavity at Re = 100 and 16³ | `crates/physis-discir/tests/flow3d_cavity.rs` (`lid_driven_cavity_re100_matches_2d`) |
| `conjugate_3d_temperature_error` | Max temperature error at `r = 0.25` m, relative to the 306.85 K hot–cold span, for the steady 3D steel-sphere-in-water problem at `n = 48` | `crates/physis-discir/tests/conjugate3d.rs` (`solve_steady(48)`) |
| `mms_coupled_velocity_order` | Mean observed order of the coupled Boussinesq manufactured solution's velocity L2 error on 32/64/128² grids | `crates/physis-discir/tests/mms_coupled.rs` (`coupled_manufactured_solution_order_is_second_order`) |
| `mms_coupled3d_temperature_order` | Mean observed order of the 3D coupled thermal manufactured solution's temperature L2 error on 16/32/64³ grids | `crates/physis-discir/tests/mms_coupled3d.rs` (`coupled_3d_manufactured_solution_order_is_second_order`) |
| `rayleigh_benard3d_critical_ra` | Interpolated critical Rayleigh number from the linear growth rates at Ra = 1500 and Ra = 1800 on the 16×16×4 periodic slab | `crates/physis-discir/tests/rayleigh_benard3d.rs` (`onset_brackets_the_critical_rayleigh_number_in_3d`) |
| `natural_convection3d_plume_peak` | Peak upward velocity in the plume column above the hot sphere at `n = 12` for the 3D natural-convection case | `crates/physis-discir/tests/natural_convection3d.rs` (`run_case(12)`) |
| `tau_leap_accuracy` | Relative error of the tau-leaped mean O2 against the threshold-1 continuum reference on the 5×2×2 tissue slab | `crates/physis-reaction/tests/spatial3d_tau.rs` (`tissue_slab_tau_leap_matches_continuum_inside_5_percent_and_beats_exact_ssa`) |
| `tau_leap_speedup` | Exact-SSA wall clock divided by tau-leap wall clock on the same tissue slab, median of 3 repeats (skipped in debug builds) | `crates/physis-reaction/tests/spatial3d_tau.rs` (same test) |

The hot-sphere mass total is constant by construction in the closed tank, so the
energy drift is the meaningful conservation measurement there; the tissue case
carries the mass (oxygen) balance. The CPU accuracy and iteration metrics are
deterministic: they come from fixed grids, fixed seeds and fixed step counts, so
a re-run reproduces the same bits. Only the GPU throughput metrics and the
tau-leap speedup are timing-sensitive. The 3D cavity, 3D MMS, Rayleigh–Bénard and
natural-convection measurements are deterministic but release-only in practice:
their steady-state and growth-rate runs are slow enough that `bench --check` is
always run with `--release`.

`xtask` is an xtask-style workspace binary: it calls the library APIs directly
rather than parsing test output, and mirrors the fixture constants. If a
fixture's grid or seed changes, update `xtask/src/main.rs` in the same change.

## Current baseline

Taken on 2026-12-31 (Apple M4 Max GPU).

| Metric | Baseline | Band |
| --- | --- | --- |
| `advection_2d_order` | 1.9498 | ±0.2 absolute |
| `advection_3d_order` | 1.8821 | ±0.2 absolute |
| `hot_sphere_energy_drift` | 0 | ≤ max(10× baseline, 1e-12) |
| `tissue_oxygen_drift` | 2.768e-16 | ≤ max(10× baseline, 1e-12) |
| `mpm_wave_speed_error` | −1.373e-3 | ±0.01 absolute |
| `ssa_diffusion_length` | 3.0029 cells | ±10% of baseline |
| `gpu_f32_throughput` | 8.436e9 cells/s | ±30% of baseline |
| `coupled3d_gpu_throughput` | 5.050e7 cells/s | ±30% of baseline |
| `pressure_3d_warm_iterations` | 7.0 | ±3.0 iterations absolute |
| `cavity_2d_ghia_error` | 0.0355 | ±0.01 absolute |
| `cavity_3d_midplane_error` | 0.0511 | ±0.01 absolute |
| `conjugate_3d_temperature_error` | 3.701e-3 | ±20% of baseline |
| `mms_coupled_velocity_order` | 1.9074 | ±0.2 absolute |
| `mms_coupled3d_temperature_order` | 1.9108 | ±0.2 absolute |
| `rayleigh_benard3d_critical_ra` | 1677.1 | ±5% of baseline |
| `natural_convection3d_plume_peak` | 0.2585 m/s | ±20% of baseline |
| `tau_leap_accuracy` | 6.674e-4 | ±0.01 absolute |
| `tau_leap_speedup` | 4.22× | ±50% of baseline |

This refresh followed the solver fixes of 2026-12-31. `coupled3d_gpu_throughput`
measured 45–60% above the previous baseline in three consecutive runs and was
the only metric outside its band. The plume peak (0.2619 to 0.2585 m/s) and the
critical Rayleigh number moved with the fixes; `tau_leap_speedup` (6.28× to
4.22×) was already inside its wide band.

Bands in detail:

- **Orders** move by at most `0.2` in measured order of accuracy. A second-order
  scheme that degrades to first order is a breach. The coupled 2D MMS velocity
  order and the 3D thermal MMS temperature order are second order now that the
  advection operators use the TVD-limited reconstruction, so their bands assert
  second order on the smooth manufactured solutions and catch a fall back to
  first order in either direction.
- **Drifts** may grow to `10×` the baseline, with an absolute floor of `1e-12`.
  A round-off-level baseline would otherwise give a zero-width band and flag
  pure noise; the floor still catches the real regressions the acceptance tests
  care about (those bounds are `1e-9` and `1e-6`).
- **3D pressure iterations** are deterministic, so the band is a tight absolute
  ±3 warm CG iterations around the 32³ baseline. This is far tighter than the
  test's `< 64` assertion and catches a preconditioner that stops helping.
- **2D and 3D cavity errors**, **3D conjugate error** and **tau-leap accuracy**
  use bands that are tighter than the corresponding acceptance thresholds
  (0.07, 0.06, 1% and 5%) while leaving room for cross-platform floating-point
  variation.
- **Rayleigh–Bénard and natural-convection baselines** record the deterministic
  3D validation outputs: the interpolated critical Rayleigh number at the
  16×16×4 onset grid (±5%, matching the test's tolerance against the continuum
  value) and the `n = 12` plume peak velocity (±20%, leaving room for the
  resolution study while catching a stalled or unbounded plume).
- **Tau-leap speedup** compares exact SSA and tau-leaping on the same machine
  in the same process, so it is robust to absolute speed. The measurement takes
  the median of 3 repeats so a single scheduling hiccup cannot move the ratio.
  The ±50% relative band still catches a regression toward the test's 4× floor.
- **Masked GPU metrics**: when no adapter is available (headless CI, a VM), the
  throughput measurements are skipped and the check still passes. They are also
  skipped when `xtask` is a debug build (host dispatch overhead halves the
  measured rate) and when the adapter name differs from the baseline's:
  cells/second on a different GPU is not a comparison. The tau-leap speedup is
  likewise skipped in a debug build. Regenerate the baseline on the machine in
  question to record its throughput. Both `gpu_f32_throughput` and
  `coupled3d_gpu_throughput` use the same ±30% relative band; the 3D coupled
  step guards the 3D coupled device path and the `n = 32` fixture.
- **MPM wave speed** and **SSA diffusion length** have their own explicit bands
  (`±0.01` absolute and `±10%` relative), both tighter than the acceptance tests
  those fixtures guard (`5%` and `10%` relative to the analytic value).

## End-to-end GPU speedup

These are the `physis run` and library throughput wall clocks behind the GPU
claims (release build, Apple M4 Max / Metal, best of three, timing-dependent).
They are not part of `xtask bench` because they move with machine load and the
GPU model; only the 32³ 3D coupled step throughput is guarded as
`coupled3d_gpu_throughput`. Re-run them with `scripts/gpu-speedup.sh` and the
example commands below.

| Workload | CPU | GPU | Speed-up | Command |
| --- | --- | --- | --- | --- |
| 2D coupled, 256², 2 steps | 0.766 s | 0.124 s | **6.2×** | `cargo run --release -p physis-cli -- run examples/hot_sphere_2d.phys --grid 256 --steps 2 --backend cpu` and `--backend gpu` |
| 2D coupled, 512², 2 steps | 11.4 s | 0.193 s | **59×** | `cargo run --release -p physis-cli -- run examples/hot_sphere_2d.phys --grid 512 --steps 2 --backend cpu` and `--backend gpu` |
| 3D conduction, 96³, 2 steps | 0.301 s | 0.089 s | **3.4×** | `cargo run --release -p physis-cli -- run examples/hot_sphere_3d.phys --grid 96 --steps 2 --backend cpu` and `--backend gpu` |
| 3D conduction, 48³, 2 steps | 0.021 s | 0.038 s | **0.56×** | same command with `--grid 48` |
| 2D coupled thermal step, 512², 40 steps | 0.706 s | 0.0153 s | **46×** | `cargo run --release -p physis-gpu --example coupled_throughput -- --nx 512 --steps 40 --repeat 3` |
| 2D coupled thermal step, 1280², 20 steps | 2.26 s | 0.0283 s | **80×** | `cargo run --release -p physis-gpu --example coupled_throughput -- --nx 1280 --steps 20 --repeat 3` |
| 3D coupled thermal step, 32³, 20 steps | 0.0884 s | 0.0167 s | **5.3×** | `cargo run --release -p physis-gpu --example coupled_transport3d_throughput -- --sizes 32,64 --steps 20 --repeat 3` |
| 3D coupled thermal step, 64³, 20 steps | 0.681 s | 0.0506 s | **13.5×** | same command |

The 256² and 512² coupled GPU runs take the device momentum prediction and
pressure projection (`DEVICE_PROJECTION_MIN_CELLS` = 65,536). Forcing the mixed
path (device thermal step, host momentum prediction and projection) with
`PHYSIS_GPU_PROJECTION_MIN_CELLS=999999999` gives 0.978 s at 256² and 11.4 s at
512², so the device momentum path is 7.9× and 59× faster than the host path
there.

This refresh followed the 2D device momentum predictor and the coarse-grid
V-cycle, so the 2D ratios rose: the 2D coupled thermal step went from 35× to
46× at 512² (53× to 80× at 1280²). The 3D 96³ end-to-end GPU/CPU ratio is 3.4×
(0.089 s against 0.301 s), up from 3.2× in the previous refresh; at 48³
(110,592 cells) the step is still dispatch-bound and 1.8× slower on the GPU
(0.038 s against 0.021 s).

### Tiled and adaptive GPU paths

The tiled (`--tiles`) and adaptive (`--amr`) conduction drivers have their own
device paths (`DsTiledTransportSolver` / `DsTiledTransportSolver3D` and
`DsAmrTransport2D` / `DsAmrTransport3D`). On the device every brick advances
together: the tiled driver packs the bricks into one device field and gathers
halos on the device, while the adaptive driver keeps the tree and the
split/merge decisions on the host and steps each refinement level's dense view
on the device. Best-of-three release wall clocks on 2026-12-26 (Apple M4 Max /
Metal), from the CLI's reported `elapsed`:

| Workload | Dense CPU | Dense GPU | Tiled GPU | Adaptive GPU | Adaptive CPU |
| --- | --- | --- | --- | --- | --- |
| 2D conduction, 512², 3 steps | 0.066 s | 0.039 s | 0.040 s (`--tiles 4 4`) | 0.310 s | 0.375 s |
| 3D conduction, 80³, 2 steps | 0.166 s | 0.060 s | 0.061 s (`--tiles 2 2 2`) | 0.115 s | 0.055 s |

The commands (the 3D default grid is the conduction-only path; `--grid`
switches the 3D module to the coupled path, as in the rows above):

```sh
cargo run --release -p physis-cli -- run examples/conduction_2d.phys --grid 512 --steps 3 --backend cpu
cargo run --release -p physis-cli -- run examples/conduction_2d.phys --grid 512 --steps 3 --backend gpu
cargo run --release -p physis-cli -- run examples/conduction_2d.phys --grid 512 --steps 3 --tiles 4 4 --backend gpu
cargo run --release -p physis-cli -- run examples/conduction_2d.phys --grid 512 --steps 3 --amr --backend gpu
cargo run --release -p physis-cli -- run examples/hot_sphere_3d.phys --steps 2 --backend cpu
cargo run --release -p physis-cli -- run examples/hot_sphere_3d.phys --steps 2 --backend gpu
cargo run --release -p physis-cli -- run examples/hot_sphere_3d.phys --steps 2 --tiles 2 2 2 --backend gpu
cargo run --release -p physis-cli -- run examples/hot_sphere_3d.phys --steps 2 --amr --backend gpu
```

The tiled device path matches the dense device step: on the 2D 512² run
`--tiles 4 4` is 16 bricks of 128×128 cells and 6 dispatches per step (0.040 s
against 0.039 s dense), and on the 3D 80³ run `--tiles 2 2 2` is 8 bricks of
40×40×40 cells and 5 dispatches per step (0.061 s against 0.060 s dense). The
CPU tiled solver caps a brick side at 64 cells, so the 128-cell 2D brick is
accepted only by the device tiled path.

The adaptive path is a resolvability demonstration rather than a speedup. It
builds 4,156 bricks (20 splits) for 2D 512² and 1,056 bricks (8 splits) for 3D
80³, and the host splits/merges and per-interval readbacks dominate: adaptive
GPU is 0.310 s against 0.039 s dense GPU in 2D and 0.115 s against 0.060 s in
3D. In 2D the device stepping is 1.2× faster than adaptive CPU (0.310 s against
0.375 s); in 3D the adaptive CPU path is faster (0.055 s against 0.115 s)
because it skips unrefined bricks without the device readback.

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

## Local gates (no CI workflow in the tree)

Run locally before pushing (or via `scripts/fresh-build.sh`):

- `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`
  and `cargo test --workspace --locked`. GPU tests skip cleanly when no
  adapter is present (`device_or_skip` in `crates/physis-gpu/tests`).
- Evidence registry check:
  `python3 scripts/check-evidence.py --check --check-matrix --check-registry`
  (the freshness flag fails if `docs/evidence-registry.json` is missing or
  stale relative to the slices in `docs/evidence/`).
- Benchmark baseline: build `physis-cli` in release mode (the tissue
  fixture runs through it) and run
  `cargo run --release -p xtask -- bench --check`. GPU throughput metrics
  are masked/skipped unless measured on baseline-class hardware (not a
  shared/hosted runner), while the deterministic CPU metrics (plus
  `tau_leap_speedup` in release) are guarded. A drafted GitHub Actions
  workflow implementing this matrix was removed before push (the push
  token lacked the `workflow` scope); re-adding it requires such a token.
