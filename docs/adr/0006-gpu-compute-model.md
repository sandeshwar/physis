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

The throughput figure is measured end to end: command encoding, submission,
GPU execution and the host wait. It is not a GPU-only timestamp-query number,
and timestamp queries are not enabled yet.

## What this Metal path cannot do

### Precision: no `f64` in shaders

WGSL has no `f64` scalar, and Apple GPUs do not expose double precision through
MSL either. The GPU kernel is therefore `f32`; only the host reference is
`f64`. Any mixed-precision scheme must be built inside the shader.

**Recommended workaround: a split-kernel (multi-pass) scheme, not Kahan.**
Represent each field value as a compensated pair of `f32`s (high and low
parts, double-single arithmetic). Pass one computes the stencil high part; pass
two evaluates the residual in `f32` and corrects the low part, with separate
dispatches because WGSL has no device-wide barrier. A final host-side `f64`
pass can audit conservation at bucket boundaries. Plain Kahan summation is not
sufficient here: it compensates accumulation rounding but does not recover the
precision of the operands or the dynamic range of `f64`, and stencil error is
not a pure sum. The cost is roughly 2-4x memory traffic and extra dispatches.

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
- Precision-sensitive Physis programs cannot use this path without the
  split-kernel scheme above.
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
