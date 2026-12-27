# 0007: Sparse space IR

## Context

The blueprint (§6.3) puts a *Sparse Adaptive Spatial IR* between the
discretization IR and code generation: continuous domains backed by sparse,
GPU-resident trees in Morton Z-order, asynchronous local time-stepping in
power-of-two buckets, and an analytical sleep/wake runtime for quiescent
regions. §7.2 grounds this in renormalisation and scale separation: only
regions that actually change need work, and the aggregate flux of a fine
region must feed back to its coarse neighbour exactly.

The first slice must be correct and measurable on the CPU before any GPU
binding: a sparse cell store, a *two*-level schedule (the smallest
instantiation that exercises subcycling), and sleep/wake. `physis-discir`
has no code yet, so `physis-space` starts its own conservative scalar
advection to prove the conservation rule rather than depending on a scheme
that does not exist.

Per ADR 0004 the stage gets its own crate with no third-party dependencies.
Only `cargo` standard library types are used; `unsafe` stays forbidden by the
workspace lints.

## Decision

`crates/physis-space` has three modules and one solver:

| Module | Responsibility |
| --- | --- |
| `key` | `Cell`, `Key`, Morton encode/decode |
| `space` | `Space` brick store, halo queries, memory report |
| `schedule` | two-level bucketing, sleep/wake state, counters |
| `advect` | shared flux buffer, conservative upwind step, run loop |

### Storage hierarchy

- A brick at level `l` is a dense `8 << l` square of finest-resolution cells.
  Level 0 is `8x8` cells, level 1 `16x16`, level 2 `32x32`; three levels are
  the default because they cover `64x64` cells with four roots while keeping
  the key space small. `Space::new` rejects more than four levels.
- Bricks are non-overlapping. `alloc` checks AABB intersection against every
  existing brick and returns `SpaceError::TileOverlap` instead of silently
  aliasing cells. This invariant is what lets `get` resolve a cell by walking
  levels finest-first and stopping at the first hit.
- The key is `level + Morton index of the tile coordinates within that level`.
  Interleaving bits makes neighbouring bricks share key prefixes; a
  `BTreeMap<Key, Tile>` therefore iterates level-major and then in Z-order
  (`iter_active_tiles`, `for_each_active_tile`). Cross-level traversal is not
  a single Z-curve, so the order is documented as level-major rather than
  claimed to be globally space-filling.
- Cell coordinates ↔ keys: `Space::key_of(level, cell)` and
  `Space::local(level, cell)` are the only conversion points, so a brick at
  any level is addressable from a finest-grid coordinate. `Tile::cells`
  yields global coordinates; halos are resolved across brick boundaries and
  across levels because lookup is level-agnostic.
- Cells are uniform: a coarse brick stores *more* finest-resolution cells, not
  coarser cells. Brick level is a storage/grouping choice, not a resolution
  choice; spatial adaptivity (different cell sizes) is deferred.
- `memory()` reports `tiles`, `cells` and `bytes` where `bytes` is the sum of
  per-brick key and header sizes plus `8 * cells`. The accounting is exact for
  the values vector; allocator padding for the `BTreeMap` nodes is excluded
  and documented as such.

### Two-level schedule

- `Schedule::plan_interval` is called once per coarse interval. It evaluates a
  caller-supplied activity function (default `schedule::max_gradient`) per
  brick. A coarse step costs twice the base activity, so only bricks with
  activity at or below half of `fine_activity` enter the coarse bucket. The partition is recomputed
  every interval, so bricks may change bucket freely.
- Fine bricks advance with `dt` twice per interval; coarse bricks advance once
  with `2dt` at the flush.
- One `FluxBuffer` is built per substep and holds the mass flux of *every*
  cell face touched by the built bricks. Both cells of a face read the same
  entry, so exchange is antisymmetric by construction. This is the
  conservation rule: the coarse brick's accumulated flux over both substeps,
  divided by two and multiplied by `2dt`, is identically the sum of the two
  fine transfers `dt * balance_A + dt * balance_B`.
- The coarse flush consumes the accumulated per-cell flux balance produced by
  the fine substeps rather than re-evaluating fluxes from its frozen state.
- Walls (no stored neighbour) carry zero flux: the domain is closed, so total
  mass is conserved exactly rather than approximately.

Measured on a `64x64` level-0 domain, 40 intervals, velocity `(1, 0.2)`,
`dt = 0.2`, mixed buckets: relative mass drift `5.3e-15`; with all-fine, all-
coarse and three intermediate thresholds the drift stays below `1e-12`.
Two runs of the same cells with different brick layouts (random 3-level
quadtree vs all level-0) are bitwise identical (`0.0` max difference), because
the solver is cell-local and the flux buffer is layout-independent.

### Sleep and wake

- `BrickState` tracks consecutive quiet intervals. A brick whose activity is
  below `sleep_activity` for `sleep_after` intervals becomes inert: it leaves
  both buckets, is frozen, and each skipped brick-substep increments
  `ScheduleStats::skipped_tile_steps`.
- Waking is part of the substep, not a separate pass: after the flux buffer is
  built, every sleeping brick whose *border* face carries a non-zero flux (the
  default `wake_flux` is `0.0`) is woken, and the buffer is rebuilt so the
  woken brick's interior faces participate. The loop repeats until no further
  brick wakes, which handles a front crossing a chain of sleeping bricks.
  Waking before the update is what keeps mass exact: the woken brick consumes
  the same flux as its neighbour. With a positive `wake_flux`, faces touching
  a brick that remains asleep carry zero flux on both sides for that substep.
- On a `64x8` domain with a 4x4 unit-mass block advected into a quiescent
  half, 188 intervals record 172 skipped brick-substeps, 108 sleeps and 108
  wakes, and the total mass is `16.000000000000007` against an initial `16`
  (relative drift `4.4e-16`).

## Consequences

- Conservation does not depend on bucketing or animation of the schedule, so
  the FVM worker can move bricks between buckets freely (CFL-driven or
  activity-driven) without a refluxing pass.
- The solver only needs `Space::get`; a GPU backend can implement the same
  flux-buffer contract per brick and reuse the key layout.
- The store is a `BTreeMap` and lookups walk levels, which is adequate for
  correctness tests but not for production-scale throughput; the key layout,
  not the container, is the interface.
- Memory is dominated by stored cells plus one header per brick; coarse
  bricks amortise the header, which the accounting shows (10 tiles / 33 KB
  hierarchical vs 64 tiles / 37 KB flat for the same `64x64` domain).

## Alternatives rejected

- **Dense AMR.** A pointer tree with per-level dense leaves is simpler to
  traverse but defeats the sparse premise: the far field of a large domain
  would allocate anyway, and the schedule would have no way to skip work
  without a separate mask.
- **NanoVDB binding.** The blueprint names NanoVDB/SPGrid as the model, but a
  C++ binding adds a build dependency, `unsafe` FFI and a GPU-centric data
  layout before the IR is settled. The Morton-keyed brick store reproduces the
  parts that matter (Z-order, on-demand allocation, per-brick halos) with a
  pure-Rust interface that a NanoVDB backend can later implement.
- **One global `dt`.** A single step size is the simplest scheduler but
  contradicts §6.3 local time-stepping and forces the smallest CFL everywhere.
  The two-level split is the cheapest construction that still proves the
  subcycling/flush rule.
- **Coarse cells inside coarse bricks (true variable resolution).** It needs
  fine/coarse refluxing at brick interfaces to stay conservative. Deferred
  until the FVM worker supplies real stencils; the schedule's flux-buffer
  contract is the hook for it.

## Deferred

- **GPU residency.** No `wgpu`/device buffers; the `FluxBuffer` and brick
  iteration are the intended mapping points.
- **Multi-node halo exchange.** Halo queries are intra-process; an MPI/NVLink
  layer needs a distributed key-to-rank map and ghost brick protocol.
- **More time buckets** (`4dt`, `8dt`) and rate-based timestep selection from
  a CFL estimate rather than activity thresholds.
- **Brick merging/splitting and derefinement**, brick-level persistence, and
  vector fields with per-face (rather than scalar) flux.
