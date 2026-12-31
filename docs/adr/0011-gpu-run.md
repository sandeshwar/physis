# 0011: `physis run --backend gpu` on Metal

## Context

ADR 0006 and ADR 0009 built a Metal compute path for one kernel family: a
dense five-point stencil with a double-single `(hi, lo)` field and a host-side
conservation audit. `physis run` still executed only the `physis-discir` CPU
reference solver, and the example's `target: gpu_auto(...)` hint was reported
as ignored.

The last Stage 1 item is the thermal step of `examples/hot_sphere_2d.phys` on
the actual hardware being used for the run, with the same conservation report
the CPU path prints. The GPU must not silently become the CPU, and the
report must say which backend produced it.

The CPU step is more than a stencil. `AdvectionDiffusion` / `face_fluxes` /
`Scalar2D::advance_local` in `physis-discir`:

- assemble a conservative face flux `F = capacity * u * phi - k * grad(phi)`,
  with second-order upwind advection, capacity from the upwind cell and
  conductivity `k = capacity * diffusivity` harmonically averaged across the
  face;
- advance with two-level local time stepping: cells whose local CFL is at or
  above the threshold take two half steps, the other
  cells take one coarse step with the time-averaged flux, and any face shared
  by a fine and a coarse cell carries the average of the two fine-stage fluxes,
  so energy at the fine/coarse interface cancels exactly. A moving fluid is not
  split: every cell takes one Heun step, because Euler half steps amplify
  second-order upwind advection;
- use Neumann (adiabatic) walls on the domain boundary, realised as a mirror
  ghost cell.

The GPU path had to reproduce those conventions, not a five-point
approximation of them.

## Decision

### 1. Delegated to the kernel (`crates/physis-gpu/src/transport*.wgsl`)

Five compute kernels, all double-single, all over the haloed
`(width + 2) * (height + 2)` layout of ADR 0006:

| Kernel | Work per invocation | Buffers |
| --- | --- | --- |
| `flux_x` / `flux_y` | one face: upwind `phi`, capacity, harmonic conductivity, `-k dphi/dn`, `u phi` | state, capacity, conductivity, flux out |
| `update` | one cell: `phi - dt * div(F) / capacity` for the fine bucket, copy otherwise | state, flux x/y, 1/capacity, mask, out |
| `average_update` | one coarse cell: same, with `0.5 * (F1 + F2)` | state, F1 x/y, F2 x/y, 1/capacity, out |
| `combine` | one cell: fine-bucket result or coarse-bucket result | mask, fine, coarse, out |
| `balance` | one thread: sums the outward averaged flux through the four walls | F1/F2, totals |

Neumann walls are the clamp of every cell read into the interior — the exact
value `physis-discir` stores in the mirrored ghost cell — so the wall gradient
and therefore the diffusive wall flux vanish identically. Any advective flux a
driven velocity would push through a wall is summed by `balance` into two
double-single totals; for the hot-sphere case (velocity `0`) both are zero.

A local step is nine dispatches: flux (x, y), fine update, flux (x, y), fine
update, coarse update, combine, balance. Dispatches are separate compute passes,
so the queue orders the writes each pass reads. All persistent state is nine
double-single planes (two state ping-pong, three scratch, four flux) plus three
coefficient planes, a mask and 16 bytes of boundary totals.

### 2. What stays on the host

- **Lowering and setup.** The dispatch on `domain`/`adaptive`, the piecewise
  capacity (`rho cp`) and diffusivity (`k / (rho cp)`) from the steel disk and
  the water, the initial field and the horizon are still computed by
  `physis-cli` in `f64` and uploaded as split double-single pairs.
- **CFL control.** `stable_dt` and the fine/coarse bucket membership are
  computed once, on the host, from the same local-CFL formula as
  `CflControl::local_cfl`, so the bucket boundaries match the CPU bit for bit
  in the comparison. Each step then clamps the requested duration to
  `stable_dt` exactly like `CflControl::clamp_dt`.
- **Conservation ledger.** At census intervals (`ceil(steps / 8)`, at least one
  step) the solver reads the state planes back, recombines `hi + lo` into
  `f64`, and accumulates `sum(capacity * T * volume)` with Kahan compensation,
  plus the sphere and water means. The total `drift = (final - initial) - (in -
  out)` and the relative value use the same `ConservationReport` fields as the
  CPU path; the 16-byte boundary totals are read once per step.

### 3. Backend selection

`physis run <file> --backend auto|cpu|gpu [--grid N]`:

- `auto` (the default) acquires an adapter; on success it runs on the GPU, on
  failure it runs on the CPU and prints
  `note: no GPU adapter is available (...); falling back to the CPU backend`.
- `gpu` never falls back. Without an adapter it prints
  `error: --backend gpu was requested but no usable GPU adapter is available (...)`
  and exits **3**, before any stepping.
- `cpu` never touches the graphics stack.

The report prints `backend: cpu` or `backend: gpu (metal)` directly under the
grid line, and the JSON report carries the same string in `"backend"`.

`--grid N` overrides the grid the `adaptive` range would choose (it keeps the
domain box), which is how the larger runs below were made.

## Measured results

Machine: Apple M4 Max, macOS, `wgpu` 31.0.1, Metal backend. `cargo build
--release`, three runs each; wall clock is the report's `elapsed` line, which
covers parse, check, lowering, adapter acquisition (GPU only) and stepping.

### Coupled example: original thermal-only record

At the time of this ADR the GPU path covered the pure thermal step only
(uniform velocity), so the coupled thermal–flow solve in
`examples/hot_sphere_2d.phys` continued on the CPU backend. That run printed:

```text
note: the GPU backend covers the pure thermal step only (uniform velocity); the coupled thermal–flow solve continues on the CPU backend
grid: 80 x 80 cells (0.025 m per cell)
backend: cpu
steps: 51
simulated seconds: 5.0
max CFL: 0.015210195539119353
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 598.9964179614548 K
water mean temperature: 293.15173665174956 K
```

The CFL and mean temperatures above are re-pinned for the standard-gravity
migration (`g = 9.81` -> `9.80665`), verified with the release CPU binary;
the rest of this ADR's measurement tables are the original record. The
2026-12-29 accuracy review later added acceleration/temperature-aware CFL and
post-step Courant reporting, so the current CPU run reports `max CFL:
0.015790723687658725`; the block above remains the dated historical record.

The coupled path has since moved to the device: `physis run
examples/hot_sphere_2d.phys --backend gpu` now reports `backend: gpu (metal)`,
and from 256×256 (65,536 cells) the coupled pressure projection also runs on
the device while smaller grids keep it on the host with a note (ADR 0006,
"Coupled pressure projection: device from 65,536 cells"). The earlier
measurement in this ADR — 160x160, 0.0125 m cells, three steps,
`backend: gpu (metal)`, sphere 598.1600052808176 K and water
293.1534499002043 K — was the conduction-only copy with momentum removed. The
default example now includes `FluidMomentum`, which is why the grid, step
count, backend and means moved. The comparison and scaling tables below are
retained as the record of that pure-thermal GPU measurement.

The conduction-only 160x160 CPU/GPU comparison:

| Quantity | CPU | GPU | Difference |
| --- | --- | --- | --- |
| Sphere mean | 598.1600054702662 K | 598.1600052808176 K | 3.2e-10 relative |
| Water mean | 293.15344989984897 K | 293.1534499002043 K | 1.2e-12 relative |
| Energy drift, relative | 0.0 | **1.94e-16** | — |
| Wall clock | 0.0070-0.0151 s | 0.0309-0.0369 s | GPU 2-5x slower |

The drift target was < 1e-6 relative; the GPU lands at 1.9e-16, i.e. at the
double-single resolution of the energy sum itself. The absolute drift
(9.5e-7 J on ~2.3e9 J) is the recombined `hi + lo` rounding of the census sum,
not a flux imbalance: the discrete flux is conservative and the walls carry
zero flux.

**The GPU does not win at 160x160.** On the conduction-only copy, three steps
of 25 600 cells are below the cost of adapter acquisition and the census
readbacks, and the CPU reference is already 7-15 ms.

### Where the GPU wins

Same conduction-only example and horizon, finer `--grid`:

| Grid | Steps | Cells | CPU | GPU | Speed-up |
| --- | --- | --- | --- | --- | --- |
| 320 | 12 | 102k | 0.100-0.106 s | 0.040-0.044 s | 2.3x |
| 640 | 48 | 410k | 1.59-1.64 s | 0.113-0.116 s | ~14x |
| 1280 | 192 | 1.64M | 25.9 s | 0.93-0.99 s | ~27x |

At 640 the means still agree to 9e-10 (sphere) and 3e-12 (water) relative, and
the energy drift stays at 1.94e-16 relative; at 1280 it is 5.8e-16 relative.

### Readback cost

Each census reads one double-single plane pair, 8 bytes per haloed cell:

| Grid | Plane pair | Census readbacks | State bytes | Boundary totals |
| --- | --- | --- | --- | --- |
| 160 | 175 KB | 3 | 0.53 MB | 48 B |
| 640 | 3.3 MB | 8 | 26 MB | 0.8 KB |
| 1280 | 13.2 MB | 8 | 105 MB | 3 KB |

At 1280 the ~105 MB of census readback is roughly a tenth of the 0.93 s run;
the per-step 16-byte balance read is noise. The readback rate is
`ceil(steps / 8)` rather than every step precisely so the audit stays cheap as
the step count grows, while still bracketing the drift over time.

## What this path still cannot do

- The GPU delegates the 2D thermal step and, from 65,536 cells, the coupled
  momentum prediction, Brinkman penalization and pressure projection (and from
  32,768 cells in 3D); body motion and interface traction are separate features,
  not part of the thermal step.
- For the conduction-only path, the velocity is the uniform initial face
  velocity; the kernels read it from the uniform block rather than a velocity
  field. The coupled path passes its staggered velocity field instead.
- Walls are Neumann only. A Dirichlet wall would need the ghost value to carry
  a prescribed temperature instead of the mirror.
- Everything above is measured with the report's end-to-end clock; timestamp
  queries are not enabled, so there are no GPU-only timings yet.
