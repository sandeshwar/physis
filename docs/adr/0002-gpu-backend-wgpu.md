# 0002: Use wgpu as the GPU backend

## Context

The simulation backend must emit compute kernels that run on the hardware the
team actually has. Development happens on an Apple Silicon machine with Metal
and no NVIDIA hardware; CI runs on stock GitHub runners. Any CUDA-first plan
would be untestable locally and would lock the project to one vendor.

## Decision

Target WebGPU through `wgpu` as the first compute backend. Kernel code is
generated in WGSL and dispatched through wgpu; vendor-specific backends can be
added behind the same interface later.

## Consequences

- The same backend runs Metal on macOS, Vulkan on Linux and D3D12 on Windows.
- No CUDA toolkit or NVIDIA driver is required to build or test.
- WGSL constrains some kernel patterns (no device-wide barriers, limited
  subgroup operations); multi-pass kernels are expressed as separate dispatches.
- CUDA and ROCm remain open as later backends for users who need them.

## Alternatives rejected

- **CUDA**: no NVIDIA hardware on the development machine, and it would make
  the primary backend untestable in CI.
- **OpenCL**: aging toolchain, poor Apple support.
- **Vulkan directly**: works on macOS only through MoltenVK and duplicates what
  wgpu already abstracts.
