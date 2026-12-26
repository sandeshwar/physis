# Test coverage audit

Snapshot: `physis-coverage` worktree (2026-12-25), base `15e02cc`.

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
| physis-surrogate | 4,528 | 215 | 40 | 0.19 | 36 |
| physis-space | 5,303 | 246 | 52 | 0.21 | 39 |
| physis-scale | 6,499 | 170 | 44 | 0.26 | 39 |
| physis-mpm | 7,606 | 277 | 83 | 0.30 | 30 |
| physis-gpu | 15,215 | 237 | 70 | 0.30 | 35 |
| physis-discir | 18,832 | 546 | 195 | 0.36 | 92 |
| physis-reaction | 7,854 | 216 | 83 | 0.38 | 42 |
| physis-io | 1,979 | 42 | 25 | 0.60 | 4 |
| physis-core | 2,306 | 51 | 53 | 1.04 | 7 |
| physis-physir | 9,936 | 62 | 228 | 3.68 | 17 |
| physis-cli | 19,887 | 55 | 136 | 2.47 | 41 |
| physis-syntax | 3,781 | 11 | 33 | 3.00 | 1 |
| physis-ffi | 545 | 0 | 10 | — | 0 |

Totals (excluding `xtask`): 104,271 source lines, 2,128 public functions,
1,052 tests, 383 public functions not named in any test body.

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
  larger. `physis-surrogate` has the lowest ratio (0.19) and the most
  untested accessors/helpers (`regime`, `fourier`, `runtime`, `data`).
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

## Next steps

- Install `cargo-llvm-cov` (with the `llvm-tools` component) and run it in CI
  to replace this listing-based snapshot with line/branch numbers.
- Prioritise direct tests for `physis-surrogate` `regime`/`fourier` helpers and
  the 3D paths in `physis-space` and `physis-scale`, where the test-to-API
  ratio is lowest.

## Verification

`cargo fmt --all --check` passes. The focused tests for the three gaps above
pass, as do the `physis-io`, `physis-scale` and `physis-surrogate` doctests on
re-run.

The full `cargo test --workspace` run on this worktree has three pre-existing
failures in `crates/physis-cli/tests/acceptance.rs`
(`a_small_3d_thermal_run_stays_on_the_host_with_a_note`,
`gpu_3d_thermal_matches_the_cpu`,
`gpu_backend_runs_the_example_and_agrees_with_the_cpu`). All three fail with
`FluidSolid: unknown identifier 'traction'` while compiling the generated 3D
thermal case, which is unrelated to the test-only additions in this audit.
