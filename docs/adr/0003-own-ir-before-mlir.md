# 0003: Build our own physics IR before lowering to MLIR

## Context

The blueprint targets MLIR for hardware code generation. The first stage,
however, is symbolic: dimensions, topological forms, frames and conservation
laws must be checked and simplified before any discretization exists. MLIR has
no vocabulary for a PDE, a reaction network or a domain intersection.

## Decision

Keep a Physis-owned IR (`physis-physir`) as the first-class representation and
lower to MLIR only at the end of the pipeline, once discretized kernels are
ordinary arithmetic. The symbolic stage ships without an MLIR dependency.

## Consequences

- The checker and symbolic passes can use concepts (laws, forms, conservation)
  that map poorly onto MLIR dialects.
- MLIR churn and its C++ build do not block front-end work.
- A lowering layer from PhysIR/DiscIR to MLIR dialects must be written and kept
  in sync as MLIR evolves.
- Any alternative backend can consume the owned IR without an MLIR detour.

## Alternatives rejected

- **Start directly in MLIR dialects**: premature, forces physics concepts into
  generic tensor abstractions, and makes early iterations depend on the hardest
  dependency in the stack.
- **LLVM IR directly**: loses structure long before it is the right level.
- **No IR at all**: every backend would reimplement checking and discretization.
