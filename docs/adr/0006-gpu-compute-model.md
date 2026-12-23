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
GPU execution and the host wait. They are not GPU-only timestamp-query numbers,
and timestamp queries are not enabled yet. The double-single rows are described
in ADR 0009; both figures come from
`cargo run --release -p physis-gpu --example throughput`.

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
  be separate dispatches; there is no fused halo exchange inside one kernel.
- Workgroup size is fixed at 8x8 here; the adapter allows up to 1024
  invocations per workgroup, but larger tiles need a different kernel.
- 65535 workgroups per axis caps one dispatch at about 524,280 cells per axis
  with 8x8 groups; larger domains need multiple dispatches or 3D tiling.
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
