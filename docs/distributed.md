# Distributed execution: halo exchange, scaling metrics and unavailable backends

`physis-distributed` is the transport-agnostic domain layer underneath
any concrete parallel backend: structured domain decomposition with
halo (ghost-cell) exchange, pure scaling-efficiency formulas, and
execution-backend adapters. It has no dependencies beyond `std`. This
page documents the halo-exchange design, the scaling metrics, and what
is explicitly unavailable. See [parallel](parallel.md) for the existing
CPU-thread and launched-process execution in `physis-discir` and
`physis-gpu`.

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
(speedup and efficiency relative to the single-rank reference) plus a
harness-agnostic weak-scaling measurement helper that records
per-rank-count runtimes for a caller-supplied workload. These are
definitions and bookkeeping, not measurements: **no cluster scaling
claim is made**. The Phase 8 metric table in the
[roadmap](scientific-roadmap.md) remains a target, unmet across
backends; quoting an efficiency number requires measuring the named
operator on the named hardware (see [parallel](parallel.md) for the
same discipline applied to the `physis-discir` workers).

## Backends that are honestly unavailable

`adapter::ThreadTransport` is the working backend (scoped `std`
threads, as above). The MPI and multi-GPU entry points report
`DistributedError::BackendUnavailable { backend, reason }` instead of
pretending to work: no MPI library is linked in this workspace, and
there is no multi-GPU execution path. The error is explicit rather
than a silent fallback so callers never mistake a stub for a working
transport. CUDA and ROCm adapters likewise do not exist.

## Relation to the `physis-discir` process workers

`physis-discir` obtains parallelism from launched worker *processes*
(local rank commands and launched hosts; see [parallel](parallel.md));
this crate obtains it from scoped threads inside one process.
Neither requires an external MPI runtime, and neither is a
distributed-memory (multi-node) execution claim. `physis-distributed`
is deliberately transport-agnostic: the decomposition, halo ring and
scaling formulas are the reusable domain layer a future MPI or
multi-GPU transport would sit under, when such a backend exists.

## Reproduce

```sh
cargo test --locked -p physis-distributed
```
