# 0006: GPU compute model and Metal limitations

## Context

ADR 0002 chose `wgpu` as the first compute backend. This ADR records the
concrete kernel model exercised by `crates/physis-gpu` and, precisely, where it
falls short of the blueprint's Stage 3 (SpaceIR, section 6.3) and Stage 4
(hybrid surrogate and hardware backend, section 6.4).

The backend is pinned to `wgpu = "=31.0.1"`. Adapter selection tries a
Metal-only instance first, then every compiled-in backend, then a software
fallback. `Device::new` reports the chosen adapter name and backend, and the
tests skip (rather than fail) when no adapter exists so GPU-less CI stays
honest.

## Decision

Ship a dense, cell-centred 2D five-point stencil as the first kernel:

- Storage buffer layout is `(width + 2) * (height + 2)` `f32` values, one halo
  cell per side. Interior cell `(x, y)` lives at
  `(y + 1) * stride + (x + 1)`.
- Halo cells are never written, giving a zero (Dirichlet) boundary condition.
- The WGSL kernel (`src/kernel.wgsl`) computes
  `u + alpha * (left + right + up + down - 4u)` with `alpha = 0.1`, dispatched
  in 8x8 workgroups over the interior only.
- Two storage buffers are ping-ponged across repeated dispatches; the runner
  uploads once, dispatches `n` times, then copies the result into a mapped
  readback buffer.
- The CPU reference implements the identical stencil in `f64` from the same
  initial `f32` field. This is the precision oracle, not a fallback executor.

## Measured results

Machine: Apple M4 Max (40-core GPU), macOS, `wgpu` 31.0.1, Metal backend.

| Quantity | Value |
| --- | --- |
| Adapter / backend | `Apple M4 Max` / `Metal` |
| Benchmark grid | 512x512 cells (haloed), 100 iterations after 5 warm-up steps |
| Release-build wall time | 0.0095-0.0105 s for 100 iterations |
| Throughput | **2.6e9 cells/second** (four runs: 2.50, 2.57, 2.77, 2.77e9) |
| CPU vs GPU after 50 steps, 128x128 | max relative error 3.9e-7 |
| CPU vs GPU after 105 steps, 512x512 | max relative error 2.3e-6 |
| `max_storage_buffer_binding_size` | 4095 MiB |
| `max_buffer_size` | 4095 MiB |
| `max_compute_workgroups_per_dimension` | 65535 |
| Workgroup size | 8x8 (64 invocations) |
| Double-single throughput, 512x512 | 1.78-2.06e9 cells/s (1.30-1.56x the f32 cost) |
| Double-single error, 512x512, 500 steps | 1.26e-13 max relative |
| Double-single conserved-mass drift, 5000 steps | 2.81e-14 relative |
| Plain `f32` conserved-mass drift, 5000 steps | 4.36e-6 relative |

The throughput figures are measured end to end: command encoding, submission,
GPU execution and the host wait. The double-single rows are described in ADR
0009; both figures come from
`cargo run --release -p physis-gpu --example throughput`.

## Transport path: fused dispatches, batching and device timestamps

The thermal transport solver (`DsTransportSolver`, see ADR 0011 for its
semantics) used to issue nine dispatches per local step: `flux_x`, `flux_y`,
fine update, the same three again for the second fine stage, `average_update`,
`combine` and `balance`. Every step was its own submission and ended in a
device wait plus a 16-byte totals readback. Three changes were made:

1. **One fused stage kernel.** `transport_stage.wgsl` computes the nine x
   faces and nine y faces of an 8x8 tile into workgroup memory
   (`var<workgroup>`, 72 `vec2<f32>` per axis), then `workgroupBarrier()` and
   one update per cell from the staged pairs. A stage is now one dispatch
   instead of three, and the fluxes reach the update without a global
   round-trip. The staged pairs are the same `(hi, lo)` the old kernels wrote,
   so the update is bit-identical. When the coarse bucket is empty the coarse
   pass is skipped and the second stage writes the final state directly.
2. **Fused coarse update and combine.** `transport_coarse.wgsl` applies the
   time-averaged flux to coarse cells and copies the fine result for fine
   cells, instead of writing a coarse scratch plane and then combining it.
3. **Batched submission.** Up to 32 steps with the same coarse step are
   recorded into one command buffer. Each step gets a slot in a uniform ring
   (dynamic offsets) and in a boundary-totals ring. The host waits and reads
   the totals only at a census (`read_f64`, i.e. `run / 8` steps); the
   unbatched reference path is `set_batch_limit(1)`. Timestamp query sets are
   pooled (Metal caps live counter sample buffers), and the pooled timings are
   resolved only after the device has finished, which is the only ordering on
   this backend that returns every sample.

Per step: **9 dispatches before, 4 after** (3 when every cell is in the fine
bucket). A `--steps 200` run with the CLI's census interval goes from 200
submissions/1800 passes to 8 step submissions/800 passes.

When the adapter reports `TIMESTAMP_QUERY`, each step is bracketed by
timestamps around its cell-parallel passes. The 1-thread `balance` pass is
excluded from the bracket (it is O(nx + ny), a few microseconds). Timings are
reported per step next to the host wall clock, and the difference is the host
gap: command encoding, queue submission and the census readbacks.

### Measured before/after

Machine: Apple M4 Max (40-core GPU), macOS, `wgpu` 31.0.1, Metal,
`--release`. Same workload both sides: a hot disk (12.85k fine / 249.3k coarse
cells at 512²) advected at rest, census readback every `steps / 8`, best of
five runs. "Before" is `HEAD` before this change (nine dispatches, wait every
step), measured in a clean worktree.

| Quantity | Before | After |
| --- | --- | --- |
| Dispatches per local step | 9 | **4** (3 all-fine) |
| Host submissions, 200 steps / 25 censuses | 200 | **8** |
| 512x512, 200 steps, wall | 0.217 s, 2.41e8 cells/s | **0.0779 s, 6.73e8 cells/s** (2.8x) |
| 1280x1280, 60 steps, wall | 0.150 s, 6.54e8 cells/s | **0.0996 s, 9.87e8 cells/s** (1.5x) |
| 256x256, 5000 steps, census drift | 1.838e-12 | **1.838e-12** (identical) |
| GPU-only time per step, 512x512 | not available | 73.1 us |
| Host wall per step, 512x512 | 1085 us | 389 us |
| Host-device gap, 512x512 | — | **316 us/step** |
| GPU-only time per step, 1280x1280 | not available | 595 us |
| Host wall per step, 1280x1280 | 2507 us | 1661 us |
| Host-device gap, 1280x1280 | — | **1065 us/step** |
| 5000-step GPU-only time, 256x256 | not available | 30.0 us/step |

The 1280² gap is dominated by the eight census readbacks (8 x 13.2 MB), which
is the price of the conservation audit, not dispatch overhead: the GPU work
alone is 0.036 s of the 0.100 s wall. At 512² the fused path removes more
per-step host work, hence the larger speed-up.

### Conservation and agreement

| Check | Before | After |
| --- | --- | --- |
| Transport census drift, 256², 5000 steps, `run / 8` | 1.838e-12 | 1.838e-12 |
| Same run, unbatched (`set_batch_limit(1)`) reference | — | 1.838e-12 |
| Transport vs f64 CPU, 500-step smooth field, 48² | — | 1.49e-11 max relative |
| Transport vs f64 CPU, 200-step mixed bucket, 32² | — | 2.84e-9 max relative |
| DS stencil vs f64 CPU, 500 steps, 512² | 1.263e-13 | 1.263e-13 |
| DS stencil conserved-mass drift, 5000 steps, 256² | 2.813e-14 | 2.813e-14 |

The 5000-step transport drift is bit-identical between the batched and
unbatched paths, so batching does not move the audit. The CPU comparisons use
an `f64` transcription of the same flux-form step with the device's `f32`
parameters (spacing, velocity, step size); the residual is the double-single
rounding. The stencil rows are untouched by this change and reproduce the ADR
0009 numbers.

Commands:

```text
cargo run --release -p physis-gpu --example transport_throughput -- \
    --nx 512 --ny 512 --steps 200 --repeat 5
cargo run --release -p physis-gpu --example transport_throughput -- \
    --nx 1280 --ny 1280 --steps 60 --repeat 5
cargo run --release -p physis-gpu --example transport_throughput -- \
    --nx 256 --ny 256 --steps 5000 --census 625   # and --batch 1 for the reference
cargo test -p physis-gpu
cargo run --release -p physis-gpu --example throughput
cargo run -p xtask -- bench --check
```

`cargo run -p xtask -- bench --check` still passes; the measured
`gpu_f32_throughput` (8.80e9 cells/s) stays inside the +-30% band of the saved
7.42e9 baseline. That metric exercises the untouched `f32` stencil, so no
baseline was re-saved.

## Coupled thermal step: staggered velocity field

`DsTransportSolver::new_coupled` is the library half of the coupled
thermal–flow step. It takes a [`CoupledModel`]: a cell-centred temperature
plus the staggered `x`-face and `y`-face velocity fields in `f64`, piecewise
`capacity`/`diffusivity`, Neumann walls and an optional immersed body cell
mask. It reproduces `physis-discir`'s coupled thermal model
(`IncompressibleFlow::thermal_model`) rather than the uniform-velocity path:

- first-order upwind advection (`AdvectionScheme::Upwind`), with the face value
  and the advective capacity both taken from the upwind cell;
- harmonic face conductivity `k = capacity * diffusivity` of the two adjacent
  cells, so a body cell contributes its own conductivity across a fluid/solid
  face;
- Neumann walls by clamping every read into the interior;
- Heun (two-stage) time integration (`TimeScheme::Heun`): stage 1 computes the
  fluxes of the base state and writes `base - dt * div(F1) / capacity`; stage 2
  recomputes `F1`, computes `F2` at the predicted state, and applies the
  time-averaged flux `0.5 * (F1 + F2)` exactly as `Scalar2D::advance` does.

The body mask marks every face touching a body cell as penalized: its advective
speed is zeroed (no flux from the fluid side) and the face conductivity stays
the harmonic mean, which carries the body's own `capacity * diffusivity`. The
solver keeps three state planes so a stage never reads a plane another workgroup
writes; one step is two 8x8 tiled dispatches (`transport_coupled.wgsl`) plus
the shared boundary-balance pass, three dispatches in all. `update_velocity`
re-uploads the staggered velocity and refreshes the stability limit when the
momentum step produces a new field.

Spacing and step size are uploaded as double-single scalars (not `f32` uniforms)
so the step matches the `f64` CPU model to the double-single resolution. While
building it we found that the existing `ds_div` Newton correction discarded the
residual when its high parts cancelled exactly (`conductivity` harmonic means at
fluid/solid interfaces: `3.6e8 ± 9.3` raised `q1` to zero); the coupled kernel
sums the residual's high and low parts before the correction. The uniform
kernel is left untouched.

### Agreement and drift

`crates/physis-gpu/tests/coupled_transport.rs`, same data on both sides: a
32x32 grid, an immersed body disk (r = 0.14) with solid capacity/diffusivity
`4.5e6 / 1.0e-2` against fluid `4.0e6 / 1.0e-3`, a Taylor-Green staggered
velocity that vanishes on the walls and on the body faces, and a smooth
temperature bump. The CPU side calls
`IncompressibleFlow::thermal_model` and `Scalar2D::advance`.

| Check | Result |
| --- | --- |
| Stable `dt`, GPU vs `CflControl::stable_dt` | identical (`1.220703e-2 s`) |
| 50 steps, max relative difference | **4.66e-14** |
| 500-step audited energy drift, `run / 8` census | **5.73e-15** relative |

### Measured throughput

Machine: Apple M4 Max (40-core GPU), macOS, `wgpu` 31.0.1, Metal,
`--release`. Fixture as above (hot body, Taylor-Green velocity, one body mask),
40 steps at 512² and 20 steps at 1280², best of three. "GPU wall" includes the
state upload, both Heun passes, the balance pass and one readback; the
GPU-only column comes from timestamp queries around the two cell-parallel
passes. "CPU" is the same `physis-discir` coupled thermal model on the same
data and `dt`.

| Grid | CPU wall | GPU wall (best) | GPU-only | GPU throughput | Thermal-step speed-up |
| --- | --- | --- | --- | --- | --- |
| 512² (262k cells) | 1.039 s, **1.01e7 cells/s** | 0.0295 s | 5.49 ms | **3.55e8 cells/s** wall, 1.91e9 GPU-only | **35x** |
| 1280² (1.64M cells) | 2.553 s, **1.28e7 cells/s** | 0.0482 s | 13.1 ms | **6.80e8 cells/s** wall, 2.51e9 GPU-only | **53x** |

The coupled step costs roughly 2e9 cells/s on the GPU (two passes over the
faces per Heun stage, now with the TVD minmod limiter), below the uniform
transport solver's GPU-only rate (~3.6e9 cells/s at 512²) because the limiter
adds arithmetic, and the CPU reference stays flat at ~1.0-1.3e7 cells/s, so the
thermal-step speed-up grows with the grid. Both sides are slower than the
pre-TVD figures (41x at 512² and 68x at 1280²): the limiter costs more per cell
on the GPU, so the ratio went down. These figures are the thermal step alone,
measured at library level; they are not an end-to-end CLI speed-up.

Commands:

```text
cargo test -p physis-gpu --test coupled_transport -- --nocapture
cargo run --release -p physis-gpu --example coupled_throughput -- \
    --nx 512 --steps 40 --repeat 3
cargo run --release -p physis-gpu --example coupled_throughput -- \
    --nx 1280 --steps 20 --repeat 3
```

The CLI now wires this path. `physis-cli`'s `execute_coupled` builds a
`CoupledModel` from `flow.velocity()` (the staggered `FaceVector2D`), the
piecewise capacity/diffusivity and the `Region` mask, constructs
`DsTransportSolver::new_coupled`, and per step calls `update_velocity` with the
projected velocity before `step`, reading the field back at census intervals.
The momentum prediction and Brinkman penalization still run on the host and
dominate the wall clock below the projection threshold. The pressure projection
now runs on the device from 65,536 cells (see the next section); at 80×80 it
stays on the host and the run is about as fast as the CPU one. The 35–53×
figures above are the coupled thermal step alone, not an end-to-end CLI
speed-up.

## Coupled pressure projection: device from 65,536 cells

The coupled momentum step splits by cost. Momentum prediction and Brinkman
penalization stay on the host (`IncompressibleFlow::predict_velocity`); the
pressure projection runs on the device through `PressureProjection` when the
grid has at least **65,536 cells** (256×256) and stays on the host below that.
The rule is `DEVICE_PROJECTION_MIN_CELLS` in `crates/physis-cli/src/gpu.rs`
(overridable with `PHYSIS_GPU_PROJECTION_MIN_CELLS` for measurements), and
every coupled run prints the choice and the cell count in a `note:` line.

The threshold is a measured crossover. The device solve is a
V-cycle-preconditioned CG in double-single, while the host solve uses an
IC(0)-preconditioned CG warm-started from the previous potential. The device
pays a fixed dispatch and host-sync cost per step. At 80×80 (6,400 cells) the
grid is dispatch-bound and the device projection is **2.3× slower** than the
host solve, so the CLI keeps the host path there and says why. Measured end to
end in release (`--steps 2`, best of three), the GPU backend is **5.3× faster
than the CPU at 256²** (0.17 s against 0.90 s) and **45× faster at 512²**
(0.28 s against 12.8 s). Against the mixed path (device thermal step, host
projection) the device projection is **5.4× faster at 256²** (0.93 s) and
**47× faster at 512²** (13.3 s). The earlier 4.5×/25.8× predated the 2D
coarse-grid V-cycle; the TVD limiter costs both sides (see the thermal-step
table above), but the device projection wins more than that at both grids.

The 80×80 coupled report keeps its numbers (sphere 598.9964179535209 K, water
293.1517366517635 K, energy residual 1.9073486328125e-6 J, relative
3.8889967949484136e-16) and gains the note:

```text
note: the coupled run keeps the pressure projection on the host because 6400 cells is below the 65536 cell threshold where the device solve wins
```

A 256×256 run instead reports:

```text
note: the coupled pressure projection runs on the device (65536 cells, at or above the 65536 cell threshold)
```

Commands:

```text
cargo run --release -p physis-cli -- run examples/hot_sphere_2d.phys --backend cpu --grid 256 --steps 2
cargo run --release -p physis-cli -- run examples/hot_sphere_2d.phys --backend gpu --grid 256 --steps 2
cargo run --release -p physis-cli -- run examples/hot_sphere_2d.phys --backend cpu --grid 512 --steps 2
cargo run --release -p physis-cli -- run examples/hot_sphere_2d.phys --backend gpu --grid 512 --steps 2
PHYSIS_GPU_PROJECTION_MIN_CELLS=999999999 cargo run --release -p physis-cli -- run examples/hot_sphere_2d.phys --backend gpu --grid 512 --steps 2
cargo test -p physis-cli --test acceptance gpu_device_projection_matches_the_cpu_at_256
scripts/gpu-speedup.sh
```

## 3D transport path

The thermal solve had a 3D CPU reference (`AdvectionDiffusion3D`) but only a
2D GPU path. `physis-gpu` now owns the 3D twin:

- `Grid3D` is a haloed `(nx + 2) × (ny + 2) × (nz + 2)` cell-centred grid with
  the same layout as `physis-discir`'s `Scalar3D`.
- `TransportModel3D` carries the cell spacing, uniform velocity, haloed
  piecewise `capacity`/`diffusivity`, a `max_courant` and the CPU solver's
  scheme/time choices (`AdvectionScheme3D::{Upwind, SecondOrderUpwind}` and
  `TimeScheme3D::{Euler, Heun}`, defaulting to `SecondOrderUpwind`/`Heun`).
- `DsTransportSolver3D` uploads an `f64` haloed field, steps it in
  double-single, batches up to 32 steps into one submission, and reads the
  field back as `f64`; `ConservationAudit3D` sums the capacity-weighted energy
  with Kahan compensation at census readbacks and folds in the solver's
  cumulative boundary totals.
- `transport3d_stage.wgsl` is the 7-point flux kernel. It reproduces
  `face_fluxes3d` and `Scalar3D::advance` exactly: advective flux
  `capacity_upwind * u * phi` with the direction-consistent upwind
  reconstruction from commit 1618310, harmonically averaged conductivity
  `k = capacity * diffusivity`, Neumann walls by clamping every read into the
  interior, and the same `phi - dt * div(F) / capacity` update.
- `transport3d_balance.wgsl` reproduces `FaceFluxes3D::boundary_balance`: it
  sums the outward time-averaged wall flux (Euler: `F1`; Heun:
  `0.5 * (F1 + F2)`) in one 256-thread workgroup with a grid-stride loop over
  the six walls and a workgroup-memory reduction, so it scales as `O(nz^2)`.
- Spacing, velocity, step length and face areas are uploaded as double-single
  scalars, so the step matches the `f64` CPU model to the double-single
  resolution.

A Heun step is three dispatches (stage 1, boundary balance, stage 2) and an
Euler step is two (stage, boundary balance). The stage kernels use an
`8×8×4` workgroup (256 invocations) over the interior cells. Three double-single
state planes rotate through `predicted` and `half` so a stage never writes a
plane it reads; the balance pass runs before stage 2 overwrites the base state.

### Agreement and drift

`crates/physis-gpu/tests/transport3d.rs` compares the device against
`physis-discir`'s `AdvectionDiffusion3D` on the same data: a piecewise-capacity,
piecewise-diffusivity cube with Neumann walls. All tests skip cleanly without
an adapter.

| Check | Result |
| --- | --- |
| 50 steps, 24³ smooth field, velocity `(0.2, -0.1, 0.05)`, Heun/2nd-order, max relative difference | **1.347e-13** |
| 500 steps, 20³ hot sphere, diffusion only, census every 63 steps, max relative energy drift | **2.018e-14** |
| 20 steps, 16³, Euler/Upwind, Euler/2nd-order, Heun/Upwind, max relative difference | 3.687e-14, 3.841e-14, 5.755e-14 |
| 5 steps, 12³ driven flow, boundary `in`/`out` vs `FaceFluxes3D::boundary_balance` | 6.202930e7 / 6.349082e7 on both sides |
| One step, 12³ uniform field, worst change | 1.137e-13 |

The default agreement fixture is the same piecewise capacity (`4.0e6` fluid /
`4.5e6` solid) and diffusivity (`1.0e-3` / `1.0e-2`) the 2D coupled tests use,
so the material-interface treatment is exercised on every run.

### Measured throughput

Machine: Apple M4 Max (40-core GPU), macOS, `wgpu` 31.0.1, Metal, `--release`.
Fixture: a 400 K steel sphere (radius 0.15) in 300 K water with the piecewise
capacity and diffusivity above, conduction only, Heun/2nd-order, 20 steps,
best of five runs at each size. The CPU column is
`AdvectionDiffusion3D::advance` on the identical field and `dt`; the GPU wall
column covers the state upload, all steps and the final census readback, and
the GPU-only column comes from timestamp queries around the two stage passes.

| Grid | Cells | CPU wall | CPU throughput | GPU wall (best) | GPU throughput | GPU-only | Speed-up |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64³ | 262,144 | 0.6598 s | 7.95e6 cells/s | 0.009147 s | **5.73e8 cells/s** | 6.79e8 cells/s | **72x** |
| 128³ | 2,097,152 | 5.2066 s | 8.06e6 cells/s | 0.026053 s | **1.61e9 cells/s** | 1.98e9 cells/s | **200x** |

The host-device gap is 0.071 ms/step at 64³ and 0.245 ms/step at 128³, mostly
the final readback; the stage arithmetic dominates. Agreement against the CPU
after the timed 20 steps was 5.08e-14 (64³) and 8.83e-14 (128³); the audited
energy drift was zero to the printed precision for both (the 500-step fixture
above is the drift check).

Commands:

```text
cargo test -p physis-gpu
cargo test -p physis-gpu --test transport3d -- --nocapture
cargo run --release -p physis-gpu --example transport3d_throughput -- \
    --sizes 64,128 --steps 20 --repeat 5
cargo run --release -p xtask -- bench --check
```

`cargo run --release -p xtask -- bench --check` passes with
`gpu_f32_throughput` = 8.07e9 cells/s, inside the ±30% band of the saved
7.42e9 baseline (the untouched `f32` stencil), so no baseline was re-saved.

At the CLI level the 3D conduction step reaches the device from 65,536 cells.
On the hot-sphere example (`--steps 2`, best of three), 96³ (884,736 cells)
takes **0.089 s on the GPU against 0.301 s on the CPU (3.4×)**; at 48³
(110,592 cells) the dispatch and sync cost still dominates and the GPU run is
1.8× slower (0.038 s against 0.021 s). Run with:

```text
cargo run --release -p physis-cli -- run examples/hot_sphere_3d.phys --grid 96 --steps 2 --backend cpu
cargo run --release -p physis-cli -- run examples/hot_sphere_3d.phys --grid 96 --steps 2 --backend gpu
```

### What the CLI needs

The GPU crate exposes everything the 3D thermal lane needs but does not wire
it: `physis-cli` can build a `TransportModel3D` from `AdvectionDiffusion3D`'s
fields (copying the haloed `Scalar3D` capacity and diffusivity and scaling the
velocity to the uniform face value), clamp `dt` with `CflControl3D`, call
`DsTransportSolver3D::step`, read back at the `run / 8` census intervals, and
close a `ConservationAudit3D` with the solver's `boundary_totals()`. That is a
`physis-cli` change and is left outside this worktree's scope.

## 3D coupled thermal step: staggered velocity field

The uniform-velocity 3D transport solver above could not drive a 3D coupled
flow, which needs a cell-centred temperature advected by a staggered velocity
that changes every step. `physis-gpu` now owns the 3D twin of the 2D coupled
step:

- `CoupledModel3D` carries the cell spacing, piecewise haloed
  `capacity`/`diffusivity`, `max_courant`, and the three flat, halo-free
  staggered face velocities in `f64`, matching the layout `PressureProjection3D`
  already uses: `velocity_x[i + (nx + 1) * (j + ny * k)]`,
  `velocity_y[i + nx * (j + (ny + 1) * k)]`, `velocity_z[i + nx * (j + ny * k)]`.
  It keeps the same `AdvectionScheme3D` / `TimeScheme3D` choices as the uniform
  model, defaulting to `SecondOrderUpwind` / `Heun`.
- `DsTransportSolver3D::new_coupled` compiles the staggered kernels; the
  existing `new` path is untouched. `update_velocity` re-uploads the projected
  faces before the next step and refreshes the stability limit; queued steps
  are flushed first so they keep the velocity they were recorded with.
- `transport3d_coupled_stage.wgsl` reproduces `face_fluxes3d` with a staggered
  `FaceVector3D`: per-face direction-consistent second-order upwind (the
  `(i - 1, i - 2)` / `(i, i + 1)` convention from commit 1618310), capacity from
  the upwind cell, harmonic face conductivity `k = capacity * diffusivity`,
  Neumann walls by clamping every read into the interior, and the Heun
  predictor/averaged-flux update.
- `transport3d_coupled_balance.wgsl` sums the six wall faces of the
  time-averaged flux (Euler: `F1`; Heun: `0.5 * (F1 + F2)`) using the same
  staggered face speeds, so the host ledger matches `FaceFluxes3D::boundary_balance`.

A coupled Heun step is three dispatches (stage 1, balance, stage 2), as in the
uniform 3D path. Because a coupled flow changes velocity every step,
`update_velocity` ends the current batch; the step still runs asynchronously
until the next velocity upload or the census readback orders against it.

### Agreement and drift

`crates/physis-gpu/tests/coupled_transport3d.rs` compares the device with
`physis-discir`'s `AdvectionDiffusion3D` (`SecondOrderUpwind`, `Heun`,
harmonic conductivity, piecewise capacity, Neumann walls) on the same field,
driven by a time-varying analytic incompressible velocity:
`u = 0.05 + A(t) sin(πx) cos(πy) cos(πz)`,
`v = -A(t) cos(πx) sin(πy) cos(πz)`, `w = 0`, with
`A(t) = 0.15 (0.5 + 0.5 cos(2π t / 1.5))`. The constant base flow crosses the
`x` walls so the boundary ledger is exercised; the swirl vanishes on the
`y`/`z` walls.

| Check | Result |
| --- | --- |
| Stable `dt`, GPU vs `CflControl3D::stable_dt` | identical to `1e-12` relative |
| 50 steps, 16³, time-varying velocity, max relative difference | **1.928e-13** |
| 20 steps, 12³, Euler/Upwind, time-varying velocity, max relative difference | 4.324e-14 |
| 500 steps, 20³, time-varying velocity, census every 63 steps, max relative energy drift | **2.397e-15** |

The 500-step audit folds in `boundary_totals()` (`in`/`out` ≈ `4.80e8`/`4.84e8`
in the conservative units), so an error in the staggered wall flux would show
up in the drift rather than cancel.

### Measured throughput

Machine: Apple M4 Max (40-core GPU), macOS, `wgpu` 31.0.1, Metal,
`--release`. Fixture as above: a piecewise-capacity/diffusivity cube with a
solid sphere (`r = 0.3`), a smooth temperature field and the same time-varying
velocity re-uploaded before every step. 20 steps, best of three. "GPU wall"
covers the state upload, the per-step velocity re-upload, both Heun stages,
the balance pass and the final readback; "GPU only" comes from timestamp
queries around the two cell-parallel stages. The CPU column is
`AdvectionDiffusion3D::advance` with the same velocity sequence and `dt`.

| Grid | Cells | CPU wall | CPU throughput | GPU wall (best) | GPU throughput | GPU-only | Speed-up |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32³ | 32,768 | 0.0895 s | 7.32e6 cells/s | 0.01684 s | **3.89e7 cells/s** | 1.66e8 cells/s | **5.3x** |
| 64³ | 262,144 | 0.6905 s | 7.59e6 cells/s | 0.04964 s | **1.06e8 cells/s** | 2.69e8 cells/s | **13.9x** |

Agreement against the CPU after the timed 20 steps was 1.41e-13 (32³) and
4.77e-13 (64³); the audited relative drift was 8.6e-17 and 1.9e-16. These are
slower than the pre-TVD 6.6x/14.5x on both sides because the coupled 3D
advection now runs the limited second-order flux: the GPU speed-up fell to
5.3x/13.9x. The host-device gap is larger than the uniform 3D path's because
each step re-uploads the three face arrays from the host (at 64³ that is about
6.4 MB per step); a CLI path that keeps the projected velocity on the device
would remove that upload.

Commands:

```text
cargo test -p physis-gpu --test coupled_transport3d -- --nocapture
cargo run --release -p physis-gpu --example coupled_transport3d_throughput -- \
    --sizes 32,64 --steps 20 --repeat 3
```

### What the CLI needs

`physis-cli` can build a `CoupledModel3D` from the 3D flow's projected
`FaceVector3D` — flattening `x`, `y` and `z` into the three face arrays above
and copying the haloed `Scalar3D` capacity/diffusivity — then per step call
`update_velocity` with the new faces and `step`, reading back at the
`run / 8` census intervals and closing a `ConservationAudit3D` with the
solver's `boundary_totals()`. `IncompressibleFlow3D::thermal_model` currently
selects `AdvectionScheme::Upwind`; the device coupled solver supports both
upwind and second-order upwind, so the CLI should pass the same scheme it
passes to the CPU reference. That wiring is a `physis-cli` change outside this
worktree's scope.

## 2D pressure projection: coarse-grid V-cycle

The 2D projection's Jacobi-PCG iterations grew roughly linearly with the grid
(256 cold iterations at 64², 1280 at 256², and the 512² solve did not reach
`1e-11` in 25,000 iterations). `PressureProjection` now wraps the same masked
five-point operator in the geometric V-cycle the 3D projection uses:

- On each visit to a level, `smooth_x` applies four damped-Jacobi sweeps
  (`ω = 0.8`) before and after the coarse correction, with the same Kahan
  compensation as the CG iterate.
- `restrict_residual` averages the residual `b - A x` over each coarse cell's
  four children and writes the coarse right-hand side. Both the fine and
  coarse levels use the masked five-point Laplacian; a coarse cell is fluid
  when any child is fluid, and its spacing is `2h`.
- The coarsest level (2 cells side when the dimensions are even) is solved
  with the existing Jacobi-PCG kernels: `rhs_sum_partial`, `mean_finalize`,
  `center_rhs_partial`, `bnorm_finalize`, `restart_*`, `apply_*`, `update_*`,
  `direction` and `gauge_*`.
- `prolongate_add` adds the piecewise-constant coarse correction back and
  `clear_x` resets coarse corrections between cycles.
- The outer loop checks the exact fine residual `b - A x` against the unchanged
  `1e-11` relative tolerance (two V-cycles per host sync). A residual plateau
  is treated as the double-single precision floor: the exact residual of the
  iterate matches an `f64` recomputation, and the floor scales with the grid
  the way the 3D V-cycle's does. `ProjectionConfig::with_coarse_correction(false)`
  runs the Jacobi-PCG recurrence alone for comparison; grids without a coarse
  hierarchy also fall back to it.

`iterations` in `PressureSolution` / `ProjectionOutcome` now counts V-cycles
when the correction is enabled and Jacobi-PCG iterations otherwise.

### Agreement

`crates/physis-gpu/tests/projection_coarse.rs` compares coarse-on and
coarse-off solves of the same 48² body-in-fluid problem (cold solve,
`dt = 1e-3`, tolerance `1e-11`):

| Check | Result |
| --- | --- |
| Iterations, coarse vs Jacobi-only | **22 vs 256** |
| Pressure max relative difference | **1.60e-12** |
| Velocity max relative difference | **7.40e-11** |
| Post-projection `max abs(div u)` | **1.18e-11 1/s** |

The existing `projection` agreement tests pass unchanged at 64² body-in-fluid
(20 V-cycles vs the CPU IC(0)'s 152 iterations; pressure / velocity /
divergence `1.89e-12 / 9.65e-11 / 2.09e-11`), warm-started 64² (16 vs 134
iterations) and periodic 32² (6 vs 43 iterations).

### Measured before/after

Machine: Apple M4 Max (40-core GPU), macOS, `wgpu` 31.0.1, Metal,
`--release`. Same body-in-fluid fixture as the 48² test (disk `r = 0.14`,
`dt = 1e-3`, tolerance `1e-11`), cold solve, best of three; the CPU column is
`physis-discir`'s IC(0) `project_velocity` on the same predictor. The 256² and
512² V-cycle stops on its precision plateau (residual `~3e-11` / `~1e-10`)
just as the 3D V-cycle does; the Jacobi-only 512² solve did not converge to
`1e-11` within the 25,000-iteration budget.

| Grid | Solver | Iterations | Wall clock |
| --- | --- | --- | --- |
| 256² | Jacobi-only | 1280 | 0.22 s |
| 256² | V-cycle | **26–36** | **0.10–0.12 s** |
| 256² | CPU IC(0) | 848 | — |
| 512² | Jacobi-only | 25000 (budget) | 4.2–4.7 s |
| 512² | V-cycle | **34–48** | **0.13–0.19 s** |
| 512² | CPU IC(0) | 3587 | — |

At 256² the 1280 → ~30-cycle cut is only a ~2× wall-clock win because each
V-cycle is dispatch-bound on the coarse levels; at 512² the Jacobi-only solve
does not converge in budget, so the V-cycle is 25× faster and cuts iterations
by over 500×.

Commands:

```text
cargo test -p physis-gpu --test projection_coarse -- --nocapture
cargo test -p physis-gpu --test projection -- --nocapture
cargo test -p physis-gpu
cargo clippy --workspace --all-targets -- -D warnings
cargo run -p xtask -- bench --check
```

## 3D pressure projection

`physis-discir`'s 3D flow (`crates/physis-discir/src/flow3d.rs`) projected on
the host with Jacobi-PCG. `physis-gpu` now owns the device twin of that
projection:

- `PressureProjection3D` solves the masked seven-point Poisson equation
  `-L φ = -(1/dt) div u*` in double-single over a `Grid3D` cell mask, with the
  same Jacobi-preconditioned conjugate-gradient recurrence, the same `1e-11`
  relative-residual tolerance, on-device convergence flag, exact-residual
  checkpoints and zero-mean gauge as the 2D `PressureProjection`.
- `projection3d.wgsl` is the 3D lift of `projection.wgsl`: the seven-point
  difference stencil with periodic wraparound and fluid-mask links, the RHS
  divergence, the two-dot reduction, the Kahan-compensated pressure iterate and
  the gauge pass, plus one dispatch per face family updating
  `u ← u* − dt ∇φ` and preserving the body-face and wall/periodic conditions.
- `ProjectionConfig3D` / `ProjectionBounds3D` carry `dx, dy, dz`, the six
  sides (no-slip walls or periodic pairs), the tolerance and iteration budget;
  the staggered face arrays are flat (`i + (nx + 1) * (j + ny * k)` for `x`,
  `i + nx * (j + (ny + 1) * k)` for `y`, `i + nx * (j + ny * k)` for `z`).
- The iteration budget is `4000` by default, as in 2D, with a `64`-iteration
  checkpoint; a solve needs more iterations than the CPU's IC(0) and can be
  given a larger budget (the throughput run uses 25,000).

### Agreement

`crates/physis-gpu/tests/projection3d.rs` drives the device projection and
`flow3d`'s CPU projection on the same predictor: a 32³ cube with a sphere body
(`r = 0.16`) and a divergence-rich face field that vanishes on the walls and on
every face touching the body. The predictor is scaled to `1e-10` so the CPU
step's explicit momentum increment (`~ dt u²`) rounds away in `f64`, leaving
the projection alone; the pressure still saturates the solve because the RHS
divides by the same `dt = 1e-10`. Both sides use tolerance `1e-11`.

| Check | Result |
| --- | --- |
| Pressure, max relative difference (zero-mean) | **5.94e-14** |
| Velocity, max relative difference | **1.62e-11** |
| Post-projection `max abs(div u)` over fluid | **3.11e-21 1/s** |
| Cold-solve iterations, GPU (Jacobi) / CPU (IC(0)) | **256 / 211** |
| Periodic 24³, pressure / velocity / divergence | 3.08e-14 / 5.75e-14 / 2.08e-21 |
| Periodic 24³, GPU / CPU iterations | 128 / 72 |

The periodic case exercises the wrap links in the stencil and the opposite-face
tie in the velocity update.

### Throughput

`crates/physis-gpu/examples/projection3d_throughput.rs` measures a coupled
step on the device: the warm-started 3D projection followed by the existing
`DsTransportSolver3D` thermal step, on the same body-in-fluid cube (sphere
`r = 0.16`, `dt = 1e-10`, tolerance `1e-11`). The predictor is scaled by
`1 + 1e-4 (step + 1)` each step so the warm start has work to do. Best of three
runs, `--steps 5`, `--release`, Apple M4 Max / Metal:

| Grid | Cells | Coupled step (5 steps) | Coupled throughput | Projection | Thermal | Mean warm iterations / syncs |
| --- | --- | --- | --- | --- | --- | --- |
| 32³ | 32,768 | 0.161 s | **1.02e6 cells/s** | 0.160 s | 0.00012 s | 204.8 / 8.2 |
| 64³ | 262,144 | 0.397 s | **3.30e6 cells/s** | 0.394 s | 0.00014 s | 460.8 / 13.2 |

The projection dominates: each Jacobi CG iteration is five dispatches
(`apply_partial`, `apply_finalize`, `update_partial`, `update_finalize`,
`direction`) plus a checkpoint verify every 64 iterations, and at 32³ the
dispatch and host-sync overhead is comparable to the arithmetic. The cold
solve iteration counts at these sizes are GPU 256 / CPU 211 at 32³ and GPU
512 / CPU 563 at 64³ (the 64³ CPU solve pays for its IC(0) preconditioner and
`RESTART_INTERVAL` restarts).

Commands:

```text
cargo test -p physis-gpu --test projection3d -- --nocapture
cargo run --release -p physis-gpu --example projection3d_throughput -- \
    --sizes 32,64 --steps 5 --repeat 3
cargo run -p xtask -- bench --check
```

### What the CLI needs

This gap is now wired. `physis_gpu::MomentumPredictor3D` runs advection,
viscosity, Boussinesq buoyancy and Brinkman penalization on the three staggered
face families in double-single, and
`IncompressibleFlow3D::predict_velocity` is the host reference the CLI and the
`physis-gpu` tests compare against. `execute_coupled_3d` hands the device
prediction to `IncompressibleFlow3D::step_from_prediction` (and
`Flow3DBody::step_with_prediction` for a released body) before the device
projection, so the momentum half no longer runs on the host above the device
threshold. On a 20³ body-in-fluid fixture the predicted faces agree with the
host to 5.9e-14 relative, with drag at 1.2e-13 and torque at 5.5e-14
(`cargo test -p physis-gpu --test momentum3d -- --nocapture`). The 3D coupled
gate remains the measured `DEVICE_PROJECTION3D_MIN_CELLS` = 32,768 cells.

## 3D coupled step: device-resident velocity

The 3D coupled step still paid a host round trip for its velocity: the
projection read the corrected staggered faces back and the coupled transport
re-uploaded them on every step. `physis-gpu` now exposes a shared device
handle so the same buffers flow from the projection to the transport:

- `StaggeredVelocity3D` is a cheaply cloned handle over the three
  double-single face buffers (`wgpu::Buffer` is reference-counted). It owns
  the allocations, not a solver: dropping either solver keeps the buffers alive
  while any handle or bind group survives.
- `PressureProjection3D` allocates its velocity buffers as one
  `StaggeredVelocity3D` and exposes them with `velocity()`. `project_resident`
  runs the same solve and velocity update as `project` but skips the three
  face readbacks, returning only the pressure solution (for the caller's warm
  start). `project` is unchanged and still reads the corrected faces back.
- `DsTransportSolver3D::new_coupled_with_velocity(device, grid, model, handle)`
  binds the shared buffers into the coupled stage and balance kernels instead
  of allocating and uploading its own. The model's velocity fields are not
  uploaded; they only seed the initial CFL rate. `new_coupled` and
  `update_velocity` keep working for callers that still upload from the host;
  on a shared solver `update_velocity` writes through to the shared buffers.
- `DsTransportSolver3D::flush_steps` submits recorded steps without waiting.
  Because the next projection overwrites the shared buffers, the caller must
  flush the queued thermal step before projecting again:
  `transport.flush_steps()?; projection.project_resident(..)?; transport.step(dt)?;`.

### Agreement

`crates/physis-gpu/tests/projection3d_resident.rs` drives the same 16³
body-in-fluid cube through both paths for 3 coupled steps (the projection
fixture, tolerance `1e-11`, coupled Heun transport) and compares the final
corrected velocity and temperature. The throughput example reproduces the
comparison at 32³ and 64³ after 5 steps.

| Check | Result |
| --- | --- |
| Corrected velocity, resident vs host upload | **bit-identical** (`0.0` max relative) |
| Temperature after 3 coupled steps, 16³ | **bit-identical** (`0.0` max relative) |
| Temperature after 5 coupled steps, 32³ / 64³ | **bit-identical** (`0.0` max relative) |

### Measured before/after

Machine: Apple M4 Max (40-core GPU), macOS, `wgpu` 31.0.1, Metal,
`--release`. Same body-in-fluid cube and fixtures as the projection throughput
run (sphere `r = 0.16`, `dt = 1e-10`, tolerance `1e-11`, coupled Heun
transport at `dt = 1e-2`, 5 steps, best of five). "Before" is the host-upload
path (`project` + `update_velocity`); "after" is `project_resident` with the
transport bound to the shared handle.

| Grid | Before | After | Speed-up | Saved |
| --- | --- | --- | --- | --- |
| 32³ | 0.1670 s, **9.81e5 cells/s** | 0.1594 s, **1.03e6 cells/s** | 1.047x | 1.51 ms/step |
| 64³ | 0.4102 s, **3.20e6 cells/s** | 0.3916 s, **3.35e6 cells/s** | 1.048x | 3.73 ms/step |

The saving is small (about 5%) because the Jacobi CG projection dominates the
coupled step: at 64³ the projection takes 0.389 s of the 0.392 s total (460.8
warm iterations per step), while the eliminated transfer is 10.5 ms over five
steps. The resident path also drops two device syncs per step (8.2 → 6.2 at
32³, 13.2 → 11.2 at 64³) because the three velocity readbacks are gone. If the
projection gets faster, this fixed per-step transfer becomes proportionally
larger; the handle keeps it off the host entirely.

Commands:

```text
cargo test -p physis-gpu --test projection3d_resident -- --nocapture
cargo run --release -p physis-gpu --example projection3d_resident_throughput -- \
    --sizes 32,64 --steps 5 --repeat 5
cargo test -p physis-gpu
cargo clippy --workspace --all-targets -- -D warnings
cargo run -p xtask -- bench --check
```

### What the CLI needs

The previous section's CLI list becomes simpler for the velocity handoff:
`physis-cli` builds the projection, takes
`PressureProjection3D::velocity()`, passes it to
`DsTransportSolver3D::new_coupled_with_velocity`, and per step calls
`flush_steps` → `project_resident` → `step`. Writing the corrected faces back
into `IncompressibleFlow3D` is only needed if the host flow itself must see
them; the device thermal step reads the shared handle directly. The predictor
entry point, warm-start pressure and cell-count gate are unchanged.

## 3D transport: Dirichlet and periodic boundaries

The 3D transport kernels previously implemented Neumann walls only: every
state read clamped into the interior, and only the advective wall flux was
summed by the balance pass. The kernels now resolve a per-side boundary
condition for the transported state, matching
`physis_discir::grid3d::Bounds3D`:

- `TransportBc3D::Neumann` mirrors the adjacent interior cell;
- `TransportBc3D::Dirichlet(wall)` puts the wall on the boundary face, so a
  cell ghost is `2 * wall - interior` and the diffusive wall flux is included
  in the balance ledger;
- `TransportBc3D::Periodic` wraps to the opposite side, including the
  second-order upwind far cell and the two opposite wall faces.

`TransportBounds3D` holds the six sides independently and defaults to
Neumann, so existing solvers and tests are unchanged.
`TransportModel3D::with_bounds` and `CoupledModel3D::with_bounds` select the
boundary conditions; the stage and balance kernels carry them in their
uniform blocks as codes plus double-single wall values. Capacity and
conductivity still clamp into the interior, matching `capacity_at` and
`conductivity_at` in `physis-discir`; only the state obeys the configured
boundaries, exactly as `Scalar3D::advance` documents. The staggered velocity
faces are read directly from their flat arrays, as on the CPU.

The balance pass already evaluates the full face flux from `state_at`, so
Dirichlet diffusive flux and the periodic seam are accounted for without a
new dispatch: for a periodic pair the low and high wall faces have equal and
opposite outward flux and the net ledger contribution cancels to round-off.

### Agreement and conservation

`crates/physis-gpu/tests/transport3d.rs` and
`crates/physis-gpu/tests/coupled_transport3d.rs` compare against
`AdvectionDiffusion3D` with the same per-side bounds on both sides. The
Dirichlet fixture uses different wall temperatures on each side
(`280`–`330 K`) and a piecewise-capacity cube; the periodic fixture uses
`Bounds3D::periodic()` with the same driven flow.

| Check | Result |
| --- | --- |
| Scalar Dirichlet, 16³, 50 steps, max relative difference | **5.473e-14** |
| Scalar Dirichlet, boundary in/out vs `FaceFluxes3D::boundary_balance` | matches to `< 1e-9` relative |
| Scalar periodic, 16³, 50 steps, max relative difference | **6.991e-14** |
| Scalar periodic, 16³, 200 steps, max relative energy drift | **7.669e-16** |
| Coupled Dirichlet, 12³, 20 steps, max relative difference | **6.632e-14** |
| Coupled Dirichlet, boundary in/out vs CPU ledger | matches to `< 1e-9` relative |
| Coupled periodic, 12³, 20 steps, max relative difference | **7.301e-14** |
| Coupled periodic, 16³, 200 steps, max relative energy drift | **7.309e-16** |

The periodic energy drift uses `ConservationAudit3D`, folding in the solver's
boundary totals; the in/out totals are equal (`1.649e9` scalar, `2.947e8`
coupled) so the net seam flux is zero to double-single round-off. The
existing Neumann tests are unchanged and still pass at their previous
numbers.

The 2D transport kernels were **not** extended: `transport_stage.wgsl`,
`transport_coarse.wgsl` and `transport_coupled.wgsl` use a two-level
fine/coarse schedule with tiled workgroup staging, so matching Dirichlet
semantics there means threading ghost handling through the fine stage, the
coarse update and the coupled body-mask path. That is a separate change; the
2D path remains Neumann-only.

### What the CLI needs

`physis-cli` should map the flow configuration's `Bounds3D` to
`TransportBounds3D` and call `.with_bounds(...)` on the `TransportModel3D` or
`CoupledModel3D` it already builds. Periodic flow configurations should pass
`TransportBounds3D::periodic()`; a fixed-temperature wall maps to
`TransportBc3D::Dirichlet(wall)` per side. The solver returns the same
`boundary_totals()` as before, so the existing `ConservationAudit3D` wiring is
unchanged.

Commands:

```text
cargo test -p physis-gpu --test transport3d -- --nocapture
cargo test -p physis-gpu --test coupled_transport3d -- --nocapture
cargo test -p physis-gpu
```

## 3D pressure projection: coarse-grid V-cycle

The 3D projection's Jacobi-PCG iterations grew roughly linearly with the grid
(256 cold iterations at 32³, 512 at 64³). `PressureProjection3D` now wraps the
same operator in a geometric V-cycle:

- On each visit to a level, `smooth_x` applies four damped-Jacobi sweeps
  (`ω = 0.8`) before and after the coarse correction, with the same Kahan
  compensation as the CG iterate.
- `restrict_residual` averages the residual `b - A x` over each coarse cell's
  eight children and writes the coarse right-hand side. Both the fine and
  coarse levels use the masked seven-point Laplacian; a coarse cell is fluid
  when any child is fluid, and its spacing is `2h`.
- The coarsest level (at least 4 cells side when the dimensions are even) is
  solved with the existing Jacobi-PCG kernels: `rhs_sum_partial`,
  `mean_finalize`, `center_rhs_partial`, `bnorm_finalize`, `restart_*`,
  `apply_*`, `update_*`, `direction` and `gauge_*`. Two Jacobi-PCG iterations
  per visit are enough for a correction on the dispatch-bound 4³ grid.
- `prolongate_add` adds the piecewise-constant coarse correction back and
  `clear_x` resets coarse corrections between cycles.
- The outer loop checks the exact fine residual `b - A x` against the unchanged
  `1e-11` relative tolerance (two V-cycles per host sync) and runs until it
  passes. `ProjectionConfig3D::with_coarse_correction(false)` runs the
  Jacobi-PCG recurrence alone for comparison; grids without a coarse hierarchy
  also fall back to it.

`iterations` in `PressureSolution3D` / `ProjectionOutcome3D` now counts
V-cycles when the correction is enabled and Jacobi-PCG iterations otherwise.

### Agreement

`crates/physis-gpu/tests/projection3d_coarse.rs` compares coarse-on and
coarse-off solves of the same 24³ body-in-fluid problem:

| Check | Result |
| --- | --- |
| Iterations, coarse vs Jacobi-only | **16 vs 192** |
| Pressure max relative difference | **1.32e-12** |
| Velocity max relative difference | **1.18e-10** |
| Post-projection `max abs(div u)` | **1.28e-21 1/s** |

The existing `projection3d` agreement tests still pass unchanged: 32³ body in
fluid pressure/velocity/divergence `1.27e-12 / 5.25e-11 / 1.48e-21`, periodic
24³ `1.82e-12 / 1.59e-12 / 5.86e-23`; the periodic solve drops from 128 to 12
iterations.

### Measured before/after

Machine: Apple M4 Max (40-core GPU), macOS, `wgpu` 31.0.1, Metal,
`--release`. Same body-in-fluid fixture as the projection throughput run
(sphere `r = 0.16`, `dt = 1e-10`, tolerance `1e-11`), 5 warm coupled steps,
best of five; cold solve is one `project` with no warm start.

| Grid | Metric | Jacobi-only | V-cycle | Ratio |
| --- | --- | --- | --- | --- |
| 32³ | cold iterations | 256 | **16** | 16x fewer |
| 32³ | cold solve wall | 68.5 ms | **49.1 ms** | 1.39x |
| 32³ | warm iterations / coupled step | 204.8 | **11.2** | 18x fewer |
| 32³ | projection, 5 steps | 0.1664 s | **0.1243 s** | 1.34x |
| 64³ | cold iterations | 512 | **16** | 32x fewer |
| 64³ | cold solve wall | 101.6 ms | **63.4 ms** | 1.60x |
| 64³ | warm iterations / coupled step | 460.8 | **11.2** | 41x fewer |
| 64³ | projection, 5 steps | 0.4064 s | **0.1707 s** | 2.38x |

The iteration cut is much larger than the wall-clock cut: each V-cycle is
roughly 60 device passes (eight smooths and the transfers on each level plus
the coarsest Jacobi-PCG), and the coarse levels are dispatch-bound on Metal, so
the fixed per-dispatch cost dominates at 32³. At 64³ the saved arithmetic
shows through at 2.4x. This is not a two-level solve with a tight coarse PCG;
that variant spent more time in the coarse PCG than it saved and was rejected.

Commands:

```text
cargo test -p physis-gpu --test projection3d_coarse -- --nocapture
cargo test -p physis-gpu --test projection3d -- --nocapture
cargo run --release -p physis-gpu --example projection3d_throughput -- \
    --sizes 32,64 --steps 5 --repeat 5 --jacobi
cargo run --release -p physis-gpu --example projection3d_throughput -- \
    --sizes 32,64 --steps 5 --repeat 5
cargo test -p physis-gpu
cargo clippy --workspace --all-targets -- -D warnings
cargo run -p xtask -- bench --check
```

### CPU path

`physis-discir`'s `flow3d` now also solves with a multigrid-preconditioned CG
(a symmetric V-cycle: two Gauss-Seidel sweeps per level, trilinear restriction
and prolongation, and a coarse solve two coarsenings down). It reaches 16 cold
iterations at 64³ instead of the previous 563 Jacobi-PCG iterations. The 3D
sections above that quote the CPU's old iteration counts predate that change;
the refreshed numbers are in the `flow3d_pressure` test.

## What this Metal path cannot do

### Precision: no `f64` in shaders

WGSL has no `f64` scalar, and Apple GPUs do not expose double precision through
MSL either. The GPU kernel is therefore `f32`; only the host reference is
`f64`. Any mixed-precision scheme must be built inside the shader.

**Implemented: a split-kernel (multi-pass) double-single scheme, not Kahan.**
Each field value is carried as a compensated pair of `f32`s (high and low
parts). Pass one computes the stencil over the high plane and writes the pair's
high part plus the residual of that evaluation; pass two adds the low-plane
contribution and renormalises, in a separate dispatch because WGSL has no
device-wide barrier. A host-side `f64` audit sums the conserved quantity at
configurable bucket boundaries. Measured on this machine: **1.26e-13** max
relative error after 500 steps at 512x512 (plain `f32` is 6.03e-6), **2.81e-14**
conserved-mass drift over 5000 steps on a reflective domain (`f32` drifts
4.36e-6), at **1.30-1.56x** the `f32` throughput. API, kernels and the rejected
alternatives are in ADR 0009.

**Compiler caveat discovered while building it.** wgpu never calls
`MTLCompileOptions::setFastMathEnabled`, so Metal compiles every WGSL module
with fast math on and reassociates floating-point expressions. Textbook
error-free transforms are therefore unreliable: a plain
`(a - s) + b` two-sum residual comes back as exactly zero for 321 of 512 random
pairs, and Dekker's split product loses its compensation. The working form
expresses each subtraction as `fma(x, one, -y)` with a *runtime* `one = 1.0`,
which is bit-identical to `x - y` but opaque to the reassociation pass. Any
future kernel that wants compensated arithmetic must do the same, and
`tests/ds_precision.rs` checks it on every run.

### SpaceIR: sparse adaptive structures are absent

The backend has no hierarchical sparse memory (NanoVDB/SPGrid-style), no
Morton Z-order layout, no adaptive refinement, no local time-stepping buckets
(`dt`, `2dt`, `4dt`, `8dt`), and no analytical sleep/wake of equilibrium
blocks. Every kernel is a dense haloed grid advanced by global dispatches.
Blueprint 6.3 is therefore unimplemented.

### Execution model limits

- No device-wide or cross-workgroup barriers: coupled multi-pass algorithms must
  be separate dispatches. Workgroup-local staging (`var<workgroup>` plus
  `workgroupBarrier()`) is used inside the transport stage kernel to fuse the
  face fluxes and the update; a halo exchange across tiles still needs ordered
  dispatches.
- Workgroup size is fixed at 8x8 for the 2D stencil kernels (8x8x4 for the 3D
  transport stage); the adapter allows up to 1024 invocations per workgroup,
  but larger tiles need a different kernel.
- 65535 workgroups per axis caps one dispatch at about 524,280 cells per axis
  with 8x8 groups; larger domains need multiple dispatches.
- No multi-GPU halo exchange (MPI/NVLink schedules from 6.4) and no
  FNO/PINO surrogate fusion; the kernel is hand-written WGSL, not generated
  from DiscIR yet.

### Memory limits

Both `max_storage_buffer_binding_size` and `max_buffer_size` are 4095 MiB on
this Metal adapter. At 4 bytes per cell that is about 1.07 billion cells per
buffer, and the ping-pong pair consumes two such buffers. Larger fields must be
tiled across dispatches or moved to a sparse representation.

## Consequences

- The `f32` dense path is fast enough to prove the backend: billions of cell
  updates per second on this machine, with agreement to the `f64` reference far
  inside the 1e-5 relative target.
- Precision-sensitive Physis programs should use the double-single path
  (`DsStencilSolver`, ADR 0009): it is 1.3-1.6x slower at 512x512 and roughly
  1e-13 accurate, instead of 1e-6.
- Stage 3 features and multi-GPU/surrogate fusion remain open work; the
  `Device`/`StencilSolver` interface stays backend-agnostic so Vulkan, D3D12 or
  a future CUDA/ROCm path can replace it.

## Alternatives rejected

- **Emulate `f64` with Kahan summation only**: cheap, but does not deliver the
  accuracy or range the type system promises.
- **CUDA-first implementation**: no NVIDIA hardware on the development machine
  and untestable in CI (see ADR 0002).
- **Sparse tree in the first kernel**: premature; it would obscure whether
  adapter selection, dispatch and readback work at all.
