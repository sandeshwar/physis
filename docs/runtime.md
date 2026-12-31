# Runtime: sessions, stepping and checkpoints

The `physis-runtime` crate is the shared simulation lifecycle for Physis: it
owns the clock, the step count, pending events and the random stream for a
run, advances a solver one step at a time under a commit/rollback contract,
and writes and restores checkpoints. It does not advance any physics itself.
Advancing the state belongs to the solver, behind the `Stepper` trait; the
runtime decides when a trial step becomes part of the accepted history and
when it is discarded. This page documents that contract and the checkpoint
format. The decision record is [ADR 0015](adr/0015-runtime-checkpoint.md);
the [architecture guide](architecture.md) describes where the runtime sits
in the pipeline, and the [scientific roadmap](scientific-roadmap.md#phase-1--unified-simulation-runtime)
records Phase 1, of which this crate is the first shared piece.

## What the runtime owns

A `Session<S>` wraps one solver state `S` and everything about the run that
is not solver-specific:

| Owned by the runtime | Meaning |
| --- | --- |
| Clock (`time`) | Simulation time of the last accepted step. Advanced by `dt` only when a step commits. |
| Step count (`step`) | Number of accepted steps. A rejected trial does not increment it. |
| Pending events | Events the caller schedules with `schedule()` and drains with `take_due_events()` once due. Stepping never touches the queue, so a rejected trial leaves it exactly as it was; checkpoints carry it across a restart. |
| RNG stream (`SimpleRng`) | A xorshift64* generator with a single-`u64` serializable state. Snapshot before a trial step, restored on rollback and on checkpoint restore, so a restarted run draws the same sequence as the uninterrupted run from that point. |
| Checkpoint / restore | Writing the accepted state out in the checkpoint format below, and rebuilding a session from it. |

The solver state `S` itself stays with the caller. The runtime never
inspects it; a solver exposes the `Stepper` operations below and, at
checkpoint time, declares which named fields — each a `Vec<f64>` — carry
its state (see below).

## The step and rollback contract

A solver participates through the `Stepper` trait, with three operations:

- `solver_id` is the solver's stable identifier. It is recorded in
  checkpoints and checked against the restoring stepper on restore, so a
  checkpoint is never resumed by a different solver than produced it.
- `stable_dt` reports the solver's stable step size for the current state.
  It is an estimate the caller can use to choose `dt`; the runtime does not
  enforce it.
- `advance` performs one trial advancement of the state by `dt`, drawing
  randomness from the session's `SimpleRng`. It succeeds or returns a
  `StepError` (`Rejected` or `NonFiniteState`); enforcement of the stable
  step belongs here, since `step` takes an explicit `dt`.

`session.step(&stepper, dt)` then runs the contract:

1. Clone the accepted state into a candidate and snapshot the RNG state.
   The accepted state is never mutated in place; the pending-event queue is
   not touched by stepping at all.
2. Call `advance` on the candidate for one trial step of length `dt`.
3. On success, commit: the candidate becomes the accepted state, and the
   step count and clock advance by one step and `dt` respectively.
4. On error, roll back: drop the candidate, restore the RNG snapshot
   (even if the trial consumed random numbers before failing), and return
   the error. Accepted state, step count, time and pending events are
   exactly as they were before the call.

A rejected step therefore leaves the previous accepted state usable: the
caller can retry the same step, typically with a smaller `dt`, without
restarting the run, observing the same RNG stream as if the failed attempt
had never happened. That is the Phase 1 acceptance property — a rejected
step leaves the previous accepted state usable
([roadmap](scientific-roadmap.md#phase-1--unified-simulation-runtime)).

## Checkpoints

A `Checkpoint` records one accepted state:

| Field | Contents |
| --- | --- |
| `format_version` | Checkpoint format version. The current value is `FORMAT_VERSION = 1`. |
| `solver_id` | Identifier of the solver that produced the checkpoint. |
| `step` | Accepted step count at the checkpoint. |
| `time` | Simulation time at the checkpoint. |
| `fields` | Named fields declared by the solver as its checkpointed state, each a `Vec<f64>`. |
| `rng_state` | Serialized `SimpleRng` state at the checkpoint. |
| `pending_events` | Events pending at the checkpoint, carried into the restored session. |

Checkpoints encode to and decode from JSON deterministically: the same
checkpoint value always encodes to the same JSON text, so a checkpoint file
can be diffed and inspected like any other report. The encoding is
hand-written for this fixed schema (the workspace has no JSON library
dependency; see ADR 0015). A checkpoint at step 42 looks like:

```json
{
  "format_version": 1,
  "solver_id": "example-solver",
  "step": 42,
  "time": 0.42,
  "fields": [["mean_value", [301.15]], ["total_mass", [2.5]]],
  "rng_state": 88172645463325252,
  "pending_events": []
}
```

Only the declared `fields` cross a restart. Whatever else a solver keeps
internally (arrays, caches, auxiliary objects) is its own responsibility to
reduce to named fields at checkpoint time and rebuild from them at restore
time.

## Compatibility rules

Restart compatibility is checked explicitly, and incompatible restarts are
rejected rather than repaired:

- A checkpoint whose `format_version` is not the supported `FORMAT_VERSION`
  (currently 1) is rejected with `UnsupportedVersion`. There is no silent
  migration to a newer format.
- A checkpoint whose `solver_id` does not match the restoring stepper's
  `solver_id()` is rejected with `SolverMismatch` — checked before the
  rebuild step is called — even if its field names happen to coincide.
  A checkpoint written by one solver does not restart another.
- Restore rebuilds the solver state through a caller-supplied rebuild step
  that maps the named `fields` back onto a fresh `S`. The runtime then sets
  the clock, step count, RNG state and pending events from the checkpoint.
  If the rebuild cannot reconstruct the state from the declared fields, the
  restore fails instead of starting from a partially invented state.

Within those rules, an interrupted run and an uninterrupted run agree from
the checkpoint onward: same step count, same clock, same pending events,
same RNG sequence — provided the named fields genuinely reconstruct the
solver state, which is the solver's side of the contract.

## Usage sketch

The solver type below is illustrative; the session calls are the runtime API.
`Session<S>` requires `S: Clone`, because stepping advances a clone of the
accepted state and commits it only on success:

```rust
use physis_runtime::Session;

let stepper = ExampleStepper::new();
let mut session = Session::new(ExampleState::initial(), 42);

// Advance under the commit/rollback contract. A failed step returns the
// stepper's error and leaves the accepted state, RNG and clock untouched,
// so the caller can retry — typically with a smaller dt from stable_dt.
let dt = 0.01;
session.step(&stepper, dt)?;

// Checkpoint the accepted state: identity, clock/step, RNG, pending
// events, and the named fields the solver declares as its state.
let fields = vec![("mean_value".to_owned(), vec![session.state().mean_value()])];
let cp = session.checkpoint("example-solver", fields);
// Persist cp as deterministic JSON here.

// Restore into a fresh session of the same solver. The rebuild closure
// maps the checkpointed fields back onto the solver state; the runtime
// restores clock, step count, RNG state and pending events. A version or
// solver mismatch is rejected explicitly (UnsupportedVersion /
// SolverMismatch) before rebuild is called. The closure receives the
// &Checkpoint and returns the rebuilt state (or a CheckpointError).
let rebuild = |cp| ExampleState::from_fields(cp);
let mut session = Session::restore(&stepper, &cp, rebuild)?;
session.step(&stepper, dt)?;
```

## Session-driven equation execution

The CPU equation path (`physis_runtime::simulate::equations::execute`,
and the continuation helper `execute_from_state` behind
`resume --model`) now advances eligible programs through a runtime
`Session`: an `EquationStepper` performs exactly one internal equations
step per committed session step (`run_with_initial_at(.., Some(1))`),
so a rejected step leaves the accepted state, step count, clock and RNG
stream untouched under the commit/rollback contract above, and the
failure is reported with the accepted-step count. Chunking re-runs the
equations runtime's initialisation per step, so `EquationState` carries
a replica of the direct run's compensated clock (the same rounding
recurrence, plus the leg's end-snap threshold and ceiling cache) and the
driver reconciles the session clock with `sync_clock` after every
committed step; the deterministic stepper consumes no randomness, so
the session RNG stream is preserved by construction (session
checkpoints carry `rng_state` 0, matching what `run --checkpoint-out`
has always written).

**Bitwise equivalence (bounded).** For eligible programs the
session-driven outcome is identical to a direct uninterrupted
`physis_equations::run`: same step count, simulated time and maximum
Courant, and bitwise-equal final field values — with one tolerance-level
exception, pointwise-DAE programs (see eligibility below). The tests in
`crates/physis-runtime/tests/session_loop.rs` cover a fixed-step
oscillator, a stability-limited 3D heat run (tightened Courant target,
small grid, many internal steps), a stiff exchange run under automatic
integrator selection, and a global-Newton program; each also asserts
the attached session checkpoint (`solver_id` `physis-equations`,
step/time matching the outcome, fields equal to the report's checkpoint
fields). A split run (3-step leg, checkpoint, resumed leg through the
same driver) matches the uninterrupted run to `< 1e-12` drift on the
tested oscillator.

**Eligibility (extended).** The eligible set now covers every category
below; per-category equivalence with the direct uninterrupted run is:

- ordinary fixed-step / stability-limited / stiff / global-Newton
  programs — bitwise identical (the cases tested when the session loop
  first landed);
- time-dependent terms (`Scalar::Time` in an initial expression, source,
  diffusion scale/coefficient, or advection scale/velocity) — bitwise
  identical via the seeded compensated clock: each chunk's runtime clock
  is seeded with the carried clock error and end-snap threshold, so
  internal step sizes and stage times (including second stages reading
  `Scalar::Time`) match the direct run bit-for-bit;
- automatic integrator selection with a non-constant self-diffusion
  scale/coefficient — bitwise identical via integrator pinning: `auto`
  selection runs once at leg initialisation and every later chunk forces
  that recorded choice, so a state-dependent diffusion bound cannot
  switch methods mid-run;
- isotropic-, thermoelasticity- and **anisotropic-elasticity tensor programs — bitwise identical** via the stepper's `tensor::Elasticity2d` branch (anisotropic stiffness seeded from the packed Voigt `c=[C11,C22,C12,C66,C16,C26]`; isotropic-C reproduces the plain isotropic dispatch bitwise — depth round 3);
- isotropic- and thermoelasticity tensor programs — bitwise identical
  via the stepper's `tensor::Elasticity2d` branch, which steps directly
  through the tensor library seeded from the carried state (bypassing the
  runtime's initial-override rejection) and reproduces the direct
  dispatch's plain elapsed-sum clock chunk-by-chunk;
- pointwise-algebraic (DAE) programs — eligible at tolerance level, not
  bitwise: the accepted state already lies on the algebraic manifold, so
  the per-chunk Newton re-projection converges on its first residual
  check, but the direct run's persistent stage workspace guesses each
  stage solve from the previous accepted state while a fresh chunk
  guesses from the current one, and the scaled Newton termination
  (`1e-12`) lets converged iterates differ at that level. Equivalence
  claimed: `< 1e-12` drift (measured `1.9e-13`) with steps, time and
  Courant exact, asserted in `tests/session_loop.rs`.

Two explicit fallbacks remain outside the session path (direct
single-call outcome, no session checkpoint attached): `TensorLaw`
programs (`TensorClassification::TensorLaw`), whose direct path reports
the equations runtime's explicit not-executed error verbatim, and any
program whose runtime probe rejects a full-field override chunk. Tensor
programs are nevertheless reachable through the CLI: runtime lowering
routes tensor-classified `.phys` sources to the equations path (the
dispatch displacement field is the default output), so isotropic and
thermoelastic programs run to completion via `physis run` (exit 0) and
`TensorLaw` programs surface the explicit error (exit 2) instead of a
lowering panic (`crates/physis-cli/tests/classification_cli.rs`).

**Checkpoint-out from the session.** When a run is session-driven,
`run --checkpoint-out` writes the `Session` checkpoint itself
(`Report::session_checkpoint`): solver id `physis-equations`, the
accepted step count and clock, RNG state 0, and the same per-field list
the direct path writes. `resume --model` is unchanged: it still seeds
the continuation from the checkpoint's per-field values at the
checkpoint time (fixed-timestep exactness caveat below), now through
`execute_from_state`, which is session-driven for eligible programs and
direct otherwise.

## Coupling graph: Jacobi exchange with all-or-nothing rollback

`physis_runtime::coupling` generalises the single-session contract to
several participants. A participant is any solver that can advance its
own state by a small step, consume exchange fields produced by other
participants, offer new exchange fields, and snapshot/restore its full
state through named fields (`checkpoint_fields` / `restore_fields` —
the same representation as this crate's checkpoints).

`run_exchange` performs Jacobi-style exchange rounds: in each round
every participant subcycles against the exchange fields collected at
the end of the previous round (empty in the first round), so the
exchange slice seen by every step in a round is frozen for the whole
round. Outputs produced during a round are collected (filtered to the
requested exchange fields, latest value per name) and become the next
round's inputs. Exchange fields form one flat namespace shared by all
participants, so participants should namespace their field names
(e.g. `a.temp`, `b.temp`). A one-dimensional conservative remapping
helper moves a field between two participants' grids while preserving
the total. The two sides of a grid exchange each
advance a copy of the other, so they take the same substeps, set by the
smaller limit of the two, and go on from that copy within a round: the heat
one side gives is the heat the other receives. A participant without a limit
reports an infinite `stable_dt`.

Rollback is all-or-nothing per round: at the start of every round all
participants are snapshotted; if any participant step fails during the
round, every participant is restored from its pre-round snapshot and
the failure is returned. Earlier successful rounds stay committed; a
failed round leaves no trace in any participant whose snapshot/restore
round-trips its full continuation state. If a restore itself fails,
all remaining restores are still attempted and the extra failures are
appended to the returned message.

Scope limits: the driver does not schedule work in parallel, perform
implicit (simultaneous) coupling solves, or remap fields in higher
dimensions. This is a library-level graph: most scenario couplings in
`physis-sim` are still bespoke code per scenario (see
[domains](domains.md)), with the grid-exchange adoption and two migrated scenarios proved (next paragraphs).

**Adoption: overlapping-grid heat exchange.** The
`GridExchangeParticipant` adapters in this module reproduce the legacy
overlapping-grid heat exchange of `physis_equations::coupling`
(`HeatExchange::overlap`, the exact exponential pair generator in
`crates/physis-equations/src/coupling/overlap.rs`) when driven through
`run_exchange` (`crates/physis-runtime/tests/coupling_adoption.rs`): on
the documented uniform-field scenario (12x12 and 19x19 grids, capacities
1000/2000, conductance 1000, 20 frames over 1 s from 320 K / 290 K) the
adapter finals match the legacy plan to `< 1e-9` K (asserted; measured
differences at the `5.7e-14` K level), hit the analytic uniform-field
means, conserve the capacity-weighted energy to `< 1e-12` relative, and
roll back bitwise: an injected mid-round participant failure restores
both adapters to their exact pre-round temperatures. Dimension
translation, stated honestly: the legacy programs are 2D and the adapter
is 1D (cell edges), and the legacy intra-program diffusion is an
RK-integrated periodic discretisation while the adapter diffusion is one
explicit finite-volume step — the test therefore isolates the exchange
operator with spatially uniform fields (diffusion flux identically zero
in both paths, exchange preserves uniformity under this scenario's full
coverage), so every cell value is directly comparable. The reference
numbers come from the real legacy public API, not a transcribed copy.

**Scenario adoption (depth round 3).** Two `physis-sim` scenarios now execute internally through the same `run_exchange` driver with **zero measured deviation**: `coastal_flooding` (**bitwise** — reproduces the pre-migration numbers bit-for-bit) and `ocean_ecosystem` (**exact totals**), plus a rollback test proving a mid-round failure restores the migrated participants (see the `scenarios.rs` migration tests). The other six scenarios remain bespoke code. Rationale for retaining the exact-exponential pair generator in the grid-exchange adoption: the legacy overlap exchange is defined by the exact exponential of the two-box ODE (analytic closed form), so the adapter is validated against that closed form — and the migrated scenarios keep their analytic generators — rather than a discretised approximation; an exact generator is the only reference that can certify bitwise/exact adoption.

## Domain extension registry (in-process only)

`physis_runtime::registry` is the in-process domain-extension
interface. A contributor adds a domain without touching core dispatch
by (1) implementing `DomainExtension` (`domain_id`, `describe`,
`check_source`, `run_source`) for a new type, (2) boxing it and
registering it in a `DomainRegistry`, and (3) letting callers dispatch
by domain id via `DomainRegistry::check` / `run`.

There is **no dynamic plugin loading**: no `dlopen`, no plugin ABI, no
runtime code loading anywhere in this workspace. An extension is
ordinary Rust code linked into the same binary. Registration conflicts
are `RegistryError::DuplicateDomain`; dispatch to an unregistered id is
`RegistryError::UnknownDomain`; domain-level failures should be
reported as `RegistryError::ExtensionFailed` (via `RegistryError::failed`
so the domain id is filled in) and pass through dispatch unchanged.

## Python and FFI entry points

The simulation driver (`simulate`, with its `equations` reporting
submodule) now lives in `physis-runtime`; both the CLI and `physis-ffi`
depend on it normally (see Scope below). `physis-ffi` re-exports
`physis_runtime::lower` and `physis_runtime::simulate` at its crate
root. The C ABI gained source-string entry points alongside
`physis_run_file`:

- `physis_run_source(source, …)` runs source text through `physis check`
  and the shared lowering, emitting the same JSON report as the CLI.
- `physis_run_source_with_duration(source, duration_seconds, …)` runs
  with the solve horizon overridden (a NaN/infinite duration is
  rejected); duration `0` or negative means the model's own horizon.

The Python binding (`bindings/python/physis`) exposes this as
`check(source)`, `run_file(path)`, `run_source(source, duration=None)`,
`checkpoint_info(path)`, and a small object layer:
`load(source_or_path)` / `Model(source)` with `Model.check()`,
`Plan(model).run(duration=…)` returning a `Result` with `.json`,
`.conservation` (the report's `*_drift` fields, or `None`), and
`.validation_status`. `Result.export(path)` writes JSON only;
`.h5`/`.hdf5`/`.nc` paths raise `ValueError` honestly (no HDF5/NetCDF
backend is linked — see [visualization](visualization.md)). The
duration override rewrites the model's solve horizon before lowering;
it is not a second integration mode.

## `resume --model` continuation semantics

Bare `physis resume <checkpoint>` validates and reports a checkpoint
only; it does not continue a run (see Scope). With `--model <file.phys>`
it continues an equation run:

- The checkpoint must carry `solver_id` `physis-equations` and per-field
  values beyond the synthetic `values` entry; anything else is rejected
  (exit 2).
- The model is compiled fresh at its default grid. The checkpoint `time`
  is compared with the model's duration: at the horizon it reports already
  complete and exits 0 without running; past it is an error (exit 2). The
  step number is not used, because a stability-limited program takes more
  steps than its nominal count.
- The per-field checkpoint values seed a continuation at the
  checkpoint time and run to the model horizon,
  through the equations program's initial values. The continuation
  leg (`execute_from_state`) is session-driven for eligible programs
  and direct otherwise (see Session-driven equation execution above);
  bare `resume` still only validates and reports.
- **Exactness:** a resumed run always reaches the horizon. A split run
  reproduces an uninterrupted one (drift 0 on the tested oscillator) for
  fixed-timestep programs; with a stability-limited step it agrees to
  rounding when the coefficients do not change in time.
- `--json` prints the same JSON report as `run --json` for the
  continuation leg and requires `--model`.

## Scope: what this does not change yet

This crate is deliberately only the shared lifecycle. Three limitations are
part of the current design, not oversights:

- **Simulation extraction is complete; no cross-crate by-path sharing
  remains.** `lower`/`constitutive` moved in Wave 2, and `simulate`
  (with its `equations` reporting submodule) has since moved into
  `physis-runtime` as well: `physis-ffi` re-exports
  `physis_runtime::simulate` and `physis-cli` does the same, so neither
  compiles the other's source by path. Inside `physis-runtime`,
  `simulate.rs` still pulls in its sibling `equations.rs` with one
  `#[path = "equations.rs"]` submodule attribute — module organisation
  inside one crate, not cross-crate source sharing (the unrelated
  pre-existing `#[path]` in `physis-discir`'s `flow3d` is likewise
  intra-crate). The former remaining Phase 1 item, drive, has landed:
  for eligible programs the runtime `Session` stepper now drives the
  CLI `run` loop (see Session-driven equation execution above;
  [roadmap](scientific-roadmap.md#phase-1--unified-simulation-runtime)).
- **CLI checkpoint-out/resume have landed; the Session drives the
  eligible-program CLI loop.** `physis run --checkpoint-out <path>` writes a
  v1 checkpoint after a successful run (equation programs only; other
  run kinds are rejected) — for session-driven runs it is the session's
  own checkpoint, otherwise it is built from the completed run's
  outcome — and Python `checkpoint_info(path)` inspects the same format
  (stdlib `json`, no FFI call). Bare `physis resume <path>` validates and
  reports a checkpoint only — it does not continue a simulation; with
  `--model` it continues an equation run from the checkpoint fields
  (see `resume --model` continuation semantics above), through the
  equations program's initial values, session-driven when eligible.
  Solver-specific continuation without a model uses the library
  `Session`/`Checkpoint` API (`Checkpoint::from_json` plus a session).
- **No portable cross-solver state.** A checkpoint carries the clock, step
  count, pending events, RNG state and the solver's declared named fields
  (each a `Vec<f64>`) — nothing else. There is no claim that one solver's checkpoint can
  restart a different solver, a different discretization, or a future
  format version.

## See also

- [Architecture](architecture.md) — the full pipeline and crate table.
- [ADR 0015: shared runtime crate and checkpoint format](adr/0015-runtime-checkpoint.md).
- [Scientific roadmap](scientific-roadmap.md#phase-1--unified-simulation-runtime) — Phase 1 acceptance for the unified runtime.
- [Reproducibility](reproducibility.md) — deterministic builds and runs from a clean checkout.
