# 0015: Shared runtime crate and checkpoint format

**Status:** Accepted.

## Context

Phase 1 of the [scientific roadmap](../scientific-roadmap.md#phase-1--unified-simulation-runtime)
calls for a unified simulation runtime: a shared solver lifecycle covering
initialization, trial advancement, acceptance, rollback and state
serialization, with checkpoints that preserve solver history, random
streams and pending events, and explicit rejection of incompatible restarts.
Its acceptance criteria include that interrupted and uninterrupted runs
agree, and that a rejected step leaves the previous accepted state usable.

No such shared lifecycle exists today. Lowering and execution live in the
`physis-cli` binary crate (`lower.rs`, `simulate.rs`), and `physis-ffi`
compiles those CLI modules by path (`#[path = "..."]` in
`crates/physis-ffi/src/lib.rs`) so the embedded report matches the CLI
report exactly. That arrangement is documented there as intentional, but it
means clocks, step counts, randomness and restart handling are each
solver's or driver's private affair: there is no common session, no common
rollback, and no portable checkpoint format (the
[capability matrix](../capability-matrix.md) lists a common session and
portable restart format as planned).

Two constraints shape the format. The workspace currently has no serde (or
any JSON library) dependency — reports are written as hand-built JSON — and
ADR 0004 commits the workspace to keeping third-party dependencies to the
minimum each stage needs. A checkpoint schema, however, is small and fixed:
a version, a solver identity, a clock and step count, named fields (each a
`Vec<f64>`), one RNG state and a pending-event list.

## Decision

A new `physis-runtime` crate owns the shared lifecycle and the checkpoint
format; solvers keep their state and their physics.

- `Session<S>` wraps one solver state and owns the runtime-side run state:
  clock (`time`), accepted step count (`step`), pending events, the RNG
  stream (`SimpleRng`, xorshift64* with a serializable single-`u64` state),
  and checkpoint/restore.
- Solvers participate through the `Stepper` trait: `stable_dt` reports a
  stable step for the current state, `advance` performs one trial step, and
  `solver_id` gives the stable identity recorded in checkpoints and checked
  on restore. `session.step(&stepper, dt)` clones the accepted state into a
  candidate (the accepted state is never mutated in place), snapshots the
  RNG state, and calls `advance` on the candidate. Only on success does it
  commit the candidate, advancing step count and clock; on error it drops
  the candidate and restores the RNG snapshot, leaving accepted state,
  step count, time and pending events exactly as they were — so a rejected
  step leaves the session usable for a retry (typically at a smaller `dt`),
  observing the same RNG stream as if the failed attempt never happened.
- `Checkpoint` carries `format_version`, `solver_id`, `step`, `time`, the
  solver's declared named `fields` (each a `Vec<f64>`), `rng_state`, and
  `pending_events`. The current format version is `FORMAT_VERSION = 1`.
  Checkpoints encode to and decode from JSON deterministically (the same
  value always encodes to the same text), using a hand-written encoder and
  decoder for this schema — no new dependency.
- Restore goes through `Session::restore(&stepper, &cp, rebuild)`: the
  caller's rebuild step maps the named fields back onto a fresh solver
  state, and the runtime restores clock, step count, RNG state and pending
  events from the checkpoint. Incompatible restarts are rejected
  explicitly and before any state is rebuilt: an unsupported
  `format_version` yields `UnsupportedVersion`, and a `solver_id` that does
  not match the restoring solver yields `SolverMismatch`. There is no
  silent migration and no best-effort decode.

## Alternatives rejected

- **Add serde for the checkpoint format.** A general JSON library is more
  machinery than this fixed schema needs, and the workspace deliberately
  carries no JSON dependency today (ADR 0004). If a future format outgrows
  a hand-written codec, `FORMAT_VERSION` is where that decision is revisited.
- **A binary checkpoint format.** Rejected for version 1: checkpoints hold
  a small set of named scalars plus runtime bookkeeping, and deterministic
  JSON is inspectable and diffable like the reports the CLI already emits.
  Large-state or distributed checkpoints (roadmap Phase 8) may need a binary
  format; that would be a new format version, not a reinterpretation of 1.
- **Per-solver lifecycle and restart code in each crate.** That duplicates
  clock, RNG-snapshot, rollback and pending-event handling exactly where it
  must stay consistent, and lets each solver drift — the same failure mode
  the FFI by-path inclusion works around today.
- **Best-effort restore with defaults or migration.** A checkpoint that
  restarts quietly with invented values produces wrong physics with no
  symptom. Explicit rejection (`UnsupportedVersion` / `SolverMismatch`) is
  the honest failure, and matches the roadmap requirement to reject
  incompatible restarts explicitly.
- **The runtime serializing solver state generically.** The runtime cannot
  know a solver's internal arrays or caches. The solver declares its
  checkpointed state as named `Vec<f64>` fields and supplies the rebuild step;
  only those declared fields are portable across a restart.

## Consequences

- A rejected step no longer costs the run: the accepted state, RNG stream,
  pending events, clock and step count are exactly as they were, and the
  caller may retry — typically with a smaller `stable_dt`. Interrupted and
  uninterrupted runs agree from a checkpoint onward, including the RNG
  sequence, provided the solver's declared fields genuinely reconstruct its
  state; that reconstruction is the solver's side of the contract, and the
  runtime does not pretend otherwise.
- Restarts are versioned and solver-bound. Bumping `FORMAT_VERSION` later
  rejects older checkpoints explicitly rather than migrating them silently;
  any future migration would be a separate, deliberate converter.
- This is a library, not a user-visible change. CLI commands are unchanged
  (there is no `physis resume`), and `physis-ffi` still compiles the CLI's
  `lower.rs`/`simulate.rs` by `#[path]`; extracting `lower.rs` into the
  runtime and replacing those direct source imports with runtime calls is
  future Phase 1 work, per the roadmap. The by-path arrangement and its
  documented rationale in `physis-ffi` are untouched by this decision.
- Checkpoint portability is bounded by declaration: clock, step, RNG,
  pending events and named fields cross a restart; nothing else does. There
  is no cross-solver state beyond what a solver itself declares.
- The hand-written JSON codec is scoped to this one schema. It is not a
  general JSON library and must stay strict: malformed or incompatible
  input is an explicit rejection, not a partial decode.
- Deferred: multi-participant rollback when a coupled exchange fails
  (roadmap Phase 6), a binary or distributed checkpoint format for
  large/cluster state (Phase 8), and any CLI surface for checkpoint/resume.

See the [runtime guide](../runtime.md) for the contract, format and a usage
sketch.
