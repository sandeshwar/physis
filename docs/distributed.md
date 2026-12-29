# Distributed execution: halo exchange, process and MPI transports, scaling metrics

`physis-distributed` is the transport-agnostic domain layer underneath
any concrete parallel backend: structured domain decomposition with
halo (ghost-cell) exchange, pure scaling-efficiency formulas, and
execution-backend adapters, plus two real distributed transports — an
OS-process pipe transport in the default build and an OpenMPI
transport behind the optional `mpi` feature. The default build has no
dependencies beyond `std` and links no MPI library. This page documents
those transports and their measured limits honestly. See
[parallel](parallel.md) for the existing CPU-thread and
launched-process execution in `physis-discir` and `physis-gpu`.

## Halo exchange design

A `Decomposition1d` splits a 1D structured array into contiguous rank
chunks. The parallel periodic stencil runner (`halo::run_parallel_stencil`)
runs one scoped-`std`-thread worker per rank; each step, workers
exchange one-cell halos through an `mpsc` ring, then apply the caller's
stencil closure to their chunk using the received halo values. Because
every worker applies exactly the serial stencil to exactly the serial
neighbour values, the parallel result reproduces the serial result
**bitwise** — the tests assert byte-for-byte equality with the serial
runner, not merely closeness. The exchange is synchronous per step:
no worker advances past an exchange until its neighbours' halos are
in hand, so there is no multi-step halo lag to reason about.

```rust
use physis_distributed::halo::run_parallel_stencil;

let out = run_parallel_stencil(vec![0.0, 1.0, 2.0, 3.0], 2, 1, |l, c, r| {
    0.25 * (l + r) + 0.5 * c
}).unwrap();
assert_eq!(out.len(), 4);
```

The current slice is 1D, periodic, one-cell halos, shared-memory
threads. Rank counts above the cell count and zero ranks are rejected
explicitly (`InvalidInput`); a worker that fails to produce its chunk
is reported as `WorkerFailed`, never silently substituted.

## Scaling metrics

`scaling` provides pure weak- and strong-scaling efficiency formulas
(speedup and efficiency relative to the single-rank reference) plus
harness-agnostic weak-scaling measurement helpers that record
per-rank-count runtimes. The formulas are definitions and bookkeeping,
not measurements: **no cluster scaling claim is made**. The Phase 8
metric table in the [roadmap](scientific-roadmap.md) remains a target,
unmet across backends. One measured data point exists, honestly
scoped: `measure_weak_scaling_process` times real spawned worker
processes on localhost pipes (spawn and pipe round-trip overhead
included, no efficiency threshold asserted on a shared machine), and
the measured weak efficiencies on the landing machine were **0.26 to
0.62** across the tested rank counts — i.e. localhost pipe overhead
dominates at these small sizes. Quoting an efficiency number requires
measuring the named operator on the named hardware (see
[parallel](parallel.md) for the same discipline applied to the
`physis-discir` workers).

## Process transport (default build, OS pipes — not MPI)

`process::run_parallel_stencil_process` spawns one
`physis-distributed-worker` child process per rank and drives it over
its stdin/stdout pipes (line protocol, flushed per message, values
formatted `{:.17e}` so every finite `f64` round-trips exactly). This is
a *process* transport, honestly named: no MPI library is linked, there
is no `MPI_Comm`, message tags or collective operations — only real OS
process isolation with the same 1D periodic one-cell halo stencil as
the thread runner, fixed in the worker (closures cannot be serialised
to another process). Results reproduce the serial stencil **bitwise**
at ranks 1, 2 and 4 in the tests. `steps == 0` returns the input
unchanged without spawning; ranks == 1 still spawns one worker so
scaling measurements stay honest. The worker binary is located via
`PHYSI_DIST_WORKER` (alias `PHYSIS_DIST_WORKER`), a sibling of the
current executable, its Cargo-layout relatives, then a compile-time
`target/debug` fallback; the unit tests build the worker on demand
because `cargo test` alone does not place a spawnable binary. Weak
scaling measured through this transport is reported in the scaling
section above (0.26–0.62 on localhost pipes — overhead-dominated, not
a cluster claim).

## MPI transport (optional `mpi` feature)

With `--features mpi`, `mpi.rs` provides a minimal hand-written FFI
over the system OpenMPI (`libmpi`, located by `build.rs` from
`/opt/homebrew` or `$MPI_HOME`): `MPI_Init`/`MPI_Finalize`,
`MPI_Comm_size`/`MPI_Comm_rank` on `MPI_COMM_WORLD`, and `MPI_Sendrecv`
for `f64` buffers — exactly what the 1D halo exchange needs, with no
extra crates. `adapter::mpi_transport()` returns this transport under
the feature; **without the feature it reports
`DistributedError::BackendUnavailable`** naming the feature and
pointing at the thread/process transports, so a default build never
pretends MPI exists. Lifecycle is single-init/single-threaded MPI
calls (`MPI_THREAD_SINGLE`): initialize once, exchange, shut down,
exit; re-initialisation after finalization is an error.

The halo exchange (`MpiContext::halo_exchange_1d`) uses distinct
send/receive tags per direction **and odd/even ordering** (even ranks:
to-previous first; odd ranks: to-next first). Both are load-bearing:
with one shared tag the two directions of the ring can cross-match,
and if every rank ran to-previous first the ring deadlocks under
blocking `Sendrecv`. Measured evidence (`tests/mpi_halo.rs`): under a
real `mpirun -n 3`, 10 periodic diffusion steps over 30 cells split
across 3 ranks reproduce an independently coded serial loop
**bitwise** (the parent test also cross-checks by recompute; without
`mpirun` the parent test skips gracefully and plain `cargo test` —
with or without the feature — passes without launching MPI). This
remains a localhost, single-node measurement: no multi-node cluster,
distributed sparse matrices or cluster checkpoint claim follows.

## Backends that remain unavailable

Multi-GPU execution still reports `DistributedError::BackendUnavailable`
(no multi-GPU path in the wgpu adapter layer), as do CUDA and ROCm
adapters, which do not exist. The errors are explicit rather than
silent fallbacks so callers never mistake a stub for a working
transport.

## Relation to the `physis-discir` process workers

`physis-discir` obtains parallelism from launched worker *processes*
(local rank commands and launched hosts; see [parallel](parallel.md));
this crate obtains it from scoped threads, spawned pipe processes, or
(with the `mpi` feature) a real MPI runtime. The thread and process
transports require no external MPI runtime; the MPI transport does
(linking is the feature's build script). None of the three is a
multi-node execution claim: measurements are localhost. The
decomposition, halo ring and scaling formulas remain the shared domain
layer the transports sit under. Bounded E2 (EX-15) for the bitwise
process/MPI agreements as scoped; scaling numbers are measurements,
not efficiencies claimed for any cluster.

## Reproduce

```sh
cargo test --locked -p physis-distributed
cargo test --locked --features mpi -p physis-distributed
```
