# 0001: Implement the Physis toolchain in Rust

## Context

Physis needs a compiler front end, an IR, a discretization stage and a GPU
runtime that stay fast on large solver workloads and safe enough for
long-running simulations. The team wants one language across all of them.

## Decision

Write the compiler and runtime in Rust, pinned by `rust-toolchain.toml` to a
single stable version.

## Consequences

- Memory safety without a garbage collector, which matters for a runtime that
  sits next to simulation data.
- One ecosystem provides parsing, diagnostics, GPU bindings through wgpu, and
  numerical crates.
- The compiler is a native binary distributed alongside user simulations.
- Contributors need Rust 1.95.0 or newer; `rustup` installs it from the toolchain file.

## Alternatives rejected

- **Python**: fastest to prototype, but the compiler and kernels are
  performance-critical and Python would put the runtime on the wrong side of
  the boundary.
- **C++**: the control it offers is not worth manual memory management in a
  compiler that must never corrupt a simulation.
- **OCaml/Haskell**: strong for compilers, but a smaller ecosystem for GPU and
  numerical work, and fewer contributors available.
