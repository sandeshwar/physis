# 0004: Crate layout

## Context

The pipeline has four distinct stages (syntax, symbolic PhysIR,
discretization, code generation) plus shared value types and a driver. Stages
have different dependencies and different rates of change: syntax work must not
wait on a GPU stack, and the dimension library must stay usable from anywhere.

## Decision

One crate per stage, with a strict dependency direction and a thin driver:

| Crate | Depends on |
| --- | --- |
| `physis-core` | nothing |
| `physis-syntax` | nothing |
| `physis-physir` | `physis-core`, `physis-syntax` |
| `physis-discir` | — (will take `physis-physir`) |
| `physis-gpu` | — (will take `physis-discir`) |
| `physis-cli` | `clap` (will take the libraries) |

`physis-cli` produces the `physis` binary. The workspace pins one Rust version,
forbids `unsafe_code` workspace-wide, and keeps third-party dependencies to the
minimum each stage needs.

## Consequences

- Compile times and dependency trees stay small per stage.
- Crate boundaries are the module boundaries of the pipeline; a lower stage can
  be tested without its successors existing.
- Shared types live in `physis-core` and must not grow stage-specific logic.
- Cross-crate API changes are visible as versioned path dependencies.

## Alternatives rejected

- **Single crate with modules**: simpler manifests, but every stage would pull
  in every dependency and the dependency graph would be implicit.
- **Workspace with many tiny crates** (one per AST node family): worse for
  navigation and API stability at this size.
