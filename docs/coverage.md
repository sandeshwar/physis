# Test coverage audit

Snapshot: `physis-cover2` worktree (2026-12-26), base `de8f218` (counts
refreshed from the original `physis-coverage` audit at `15e02cc`).

## Method

`cargo-llvm-cov` is not installed in this workspace, so this audit uses a
listing-based measurement instead of line/branch coverage:

- per crate: source lines, public functions (`pub fn` in `src/`), and the
  number of `#[test]` functions (inline unit tests plus `tests/` integration
  tests);
- **untested\***: public functions whose name never appears inside a test body
  (either an inline `#[test]` or an integration test file).

This is a lower bound on coverage, not a line-coverage number. Public
accessors, FFI entry points and CLI plumbing can be exercised indirectly, and
a function can be "mentioned" in a test without every branch being hit. For
example `flow::project_velocity` has no direct test name reference but is
executed through the flow integration tests and compared against the GPU
projection. Use the table to find areas for inspection, not as a percentage.

Reproduce with:

```sh
cargo test --workspace
cargo fmt --all --check
```

## Per-crate inventory

| Crate | Src lines | Public fns | Tests | Tests / pub fn | Untested\* |
| --- | ---: | ---: | ---: | ---: | ---: |
| physis-surrogate | 5,032 | 230 | 56 | 0.24 | 23 |
| physis-space | 5,340 | 256 | 57 | 0.22 | 42 |
| physis-scale | 6,499 | 170 | 50 | 0.29 | 24 |
| physis-mpm | 7,644 | 279 | 84 | 0.30 | 31 |
| physis-gpu | 16,041 | 244 | 72 | 0.30 | 37 |
| physis-discir | 19,004 | 551 | 200 | 0.36 | 95 |
| physis-reaction | 7,854 | 216 | 83 | 0.38 | 40 |
| physis-io | 1,979 | 42 | 25 | 0.60 | 4 |
| physis-core | 2,306 | 56 | 53 | 0.95 | 7 |
| physis-physir | 9,944 | 63 | 233 | 3.70 | 18 |
| physis-cli | 20,510 | 57 | 145 | 2.54 | 42 |
| physis-syntax | 3,781 | 11 | 33 | 3.00 | 1 |
| physis-ffi | 545 | 0 | 10 | — | 0 |

Totals (excluding `xtask`): 105,934 source lines, 2,175 public functions,
1,091 tests, 364 public functions not named in any test body.

## Findings

- **Strongest areas.** `physis-core` unit/dimensional analysis, `physis-syntax`
  parsing, `physis-physir` checking/calculus, and the `physis-io` exporters
  each have tests for essentially every public behaviour, including explicit
  negative cases. High-level numerical behaviour in `physis-discir`,
  `physis-mpm` and `physis-reaction` is covered by large integration suites
  (stability, conservation, convergence, wall/regime rejection).
- **Weakest areas.** The three dimensional "twins" (`physis-space`
  `space3d`/`schedule3d`, `physis-scale` `zoom3d`/`tensor3d`, and
  `physis-surrogate`'s Fourier/regime 3D paths) have far fewer tests per
  public entry point than their 2D counterparts, even where the 3D API is
  larger. `physis-space` now has the lowest ratio (0.22), closely followed by
  `physis-surrogate` (0.24) and `physis-scale` (0.29); `physis-surrogate`'s
  remaining untested names are mostly accessors and `runtime`/`data` glue.
- **Untested control primitives.** A few small functions with real branch
  logic had no test that names them: the Morton bit interleaving in
  `physis-space::key`, the local sub-stepping threshold in
  `physis-discir::timestep::CflControl`, and the Arrhenius order selector in
  `physis-reaction::rate`.
- **Indirect-only coverage.** Large modules such as `physis-discir::amr3d`
  and `physis-discir::flow3d` have no inline tests but are driven by
  integration tests (`amr3d_front`, `flow3d_*`). Their low "test name" counts
  do not mean the physics is untested; however, internal helper paths
  (`amr3d::restrict`, register traffic, `replace_registers`) remain candidates
  for focused tests if a line-coverage tool is added.

## Gaps filled

Three small, deterministic tests were added for the weakest uncovered
behaviours found above:

- `crates/physis-space/src/key.rs::morton_encoding_round_trips_and_interleaves_bits`
  and `morton_order_keeps_hierarchy_levels_separate` — pins the bit
  interleaving of `encode`/`decode`, round-trips full 32-bit tile coordinates
  (`u32::MAX`, mask boundaries), and checks that level-major ordering keeps
  coarse and fine keys distinct.
- `crates/physis-discir/src/timestep.rs::substep_threshold_is_clamped_and_switches_the_local_bucket`
  — checks the threshold is clamped to `(0, max_courant]` and falls back to
  half the Courant budget for non-finite/non-positive values, then verifies
  the threshold actually decides whether every cell in a uniform flow takes
  the coarse or the two-step fine bucket.
- `crates/physis-reaction/src/rate.rs::arrhenius_order_selects_the_reacting_substrates`
  — checks that `Arrhenius::with_order` multiplies exactly the first `order`
  substrate concentrations, ignores the rest, and that `validate` reports
  order `0` and order greater than the substrate count.

A second round targeted the weakest areas named in "Next steps" above:

- `crates/physis-surrogate/tests/basis_helpers.rs` (4 tests) — the 2D/3D
  Fourier index algebra: all 81/125 retained modes collapse onto exactly the
  41/63 independent conjugate pairs, `independent_mode`/`independent_index`
  round-trip, signed modes and `slot` fold negative frequencies, `is_canonical`
  boundaries, malformed-lattice rejections (`Empty`, `NotPowerOfTwo`,
  `OddLength`, `BandTooWide`, with `k_band = n/2 - 1` accepted), and
  `tail_fraction` at zero energy (`0`, not NaN) and for a zero-mean Nyquist
  checkerboard (`1`).
- `crates/physis-surrogate/tests/regime_helpers.rs` (8 tests) — `matches`
  requires both lattice and band, accessor bounds, the inclusive velocity
  limit and non-finite speeds, error precedence (grid > non-finite > amplitude
  > smoothness) in 2D and 3D, and constructor preconditions.
- `crates/physis-space/tests/bucket_edges.rs` (5 tests) — the shared CFL
  bucket rule at exact halving boundaries and with NaN/negative/infinite
  activity and non-positive `fine_activity`; sleeping 3D bricks counted
  without entering a bucket and empty out-of-range buckets; the deviation
  activity measure (offset-invariant, uniform brick is quiet) in 2D/3D;
  zero and saturating `WorkReport` counters; and the 63-bit 3D Morton limit
  (coordinates above `MAX_COORD` masked).
- `crates/physis-scale/tests/tensor_bounds3d.rs` (6 tests) — `eigenvalues3`
  (sorted, both Jacobi rotation signs, trace/Frobenius invariants),
  `symmetrise3`/`mul_vec3`/`max_abs3`/`max_abs_diff3`, `Bounds3::check` at
  and just outside the relative bounds (including an anisotropic tensor whose
  diagonal is inside the band while its eigenvalues are not), `Bounds3::of`,
  `level_for3` and the `Model3::zoom` ratio/config/range rejections.

## Next steps

- Install `cargo-llvm-cov` (with the `llvm-tools` component) and run it
  locally (there is no CI workflow in the tree) to replace this
  listing-based snapshot with line/branch numbers.
- Remaining thin spots are `physis-mpm` / `physis-gpu` at 0.30; in
  `physis-surrogate` and `physis-space` the untested names left are mostly
  accessors and internal helpers that are better judged by line coverage.

## Verification

`cargo test -p physis-surrogate -p physis-space -p physis-scale` passes,
including the tests above; `cargo fmt --all --check` and
`cargo clippy --workspace --all-targets -- -D warnings` pass.
