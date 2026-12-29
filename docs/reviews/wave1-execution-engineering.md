# Wave 1 independent review: execution + engineering slices and CI

Reviewer: rev-execution-ci (task-3), 2026-12-29, at HEAD `d48b05e` working tree.
Scope edited: `docs/evidence/execution.json`, `docs/evidence/engineering.json`,
`.github/workflows/ci.yml`, and this file. The merged registry
`docs/evidence-registry.json` was deliberately not touched (see Residual).

## Cheap gates run (only gates run; full tests/clippy excluded per task scope)

| Gate | Command | Result |
| --- | --- | --- |
| Evidence registry + matrix | `python3 scripts/check-evidence.py --check --check-matrix` | PASS (before and after edits): `OK: 27 entries, 8 constants across 5 slices, 20 matrix areas checked`, exit 0 |
| Format | `cargo fmt --all --check` | PASS (before and after edits), exit 0 |
| Clippy, workspace tests, `bench --check`, `fresh-build.sh`, `check-claims.sh` | not run | Out of scope for this review (too slow); EN-02/EN-03 wording updated so clippy cleanliness is not implied fresh |

JSON validity of both edited slices and YAML validity of `ci.yml` were checked
(`python3 -m json.tool`, `yaml.safe_load`): OK.

## Execution slice (`docs/evidence/execution.json`): verdicts and fixes

### EX-01 Parallel execution — E2 (bounded): FIXED (scope overstated for headless/remote)

- Verified: `crates/physis-discir/tests/parallel.rs` does assert slab matching
  (`uneven_slabs_match_reference_and_exchange_every_stage`, 1e-13), second-order
  heat accuracy (`heat_equation_decays_with_second_order_spatial_accuracy`,
  ratio in 3.8..4.2), and local launcher behaviour. `docs/parallel.md` states
  the backend covers uniform diffusion only and that its measurements used no
  remote hosts.
- Overstatement found: three of the four tests in
  `crates/physis-gpu/tests/diffusion.rs` (`batched_diffusion_matches_a_discrete_mode_and_forcing`,
  `component_bank_*`, `resident_region_*`) return early on `GpuError::NoAdapter`.
  On a headless machine they pass while verifying no GPU numerics; only
  `diffusion_stages_validate_without_an_adapter` (WGSL validation) runs.
  The old limitations said only "No MPI, multi-GPU or physis-distributed claim",
  which hid both the adapter condition and the local-only launcher evidence.
- Fix applied: `level_scope` now conditions the GPU half on an adapter being
  present; `limitations` now state the early-return behaviour per test and that
  the Launched backend is exercised only with local rank commands (no
  remote-host/MPI/multi-GPU claim). E2 (bounded) retained: with an adapter and
  locally, the asserted discrete-mode/forcing and slab/second-order checks are
  real numerical checks.

### EX-02 Interfaces and inspection — E1: FIXED (formulation doc covers only part)

- Verified: `crates/physis-cli/tests/export.rs` (VTI/PNG/PVD round-trip, finite
  values, extent checks, conflict rejection) and `crates/physis-ffi/tests/c_abi.rs`
  (version, diagnostics line-for-line vs CLI, JSON run reports, error statuses)
  support E1 functional claims and no numerical-accuracy claim. E1 retained.
- Gap found: `formulation_doc` is `docs/reference/json.md`, which documents JSON
  reports only. It does not document the VTI/PNG/PVD export formats or the C ABI
  surface (`bindings/include/physis.h` does the latter). A reader following only
  the formulation doc would miss two thirds of the entry.
- Fix applied: limitations now say the JSON page covers JSON reports only and
  that export formats/C ABI are evidenced by the listed tests plus
  `bindings/include/physis.h`. Also noted: the `cc`/`python3` host sub-tests in
  `c_abi.rs` skip cleanly when those tools are absent (lines 480-481, 546-547),
  so they verify nothing on such a machine.

### EX-03 Surrogate models — E1: FIXED (wrong `error_bound` claim; unlisted evidence)

- Verified: `crates/physis-surrogate/tests/conservation.rs` asserts exact-sum
  ledger and zero-drift over 200 steps, supporting the E1 conservation scope.
  The four regimes, lattice/state/smoothness/diffusivity/step/velocity
  conditions in the old limitations match `docs/reference/surrogate.md`
  (Regimes and Shared acceptance conditions tables) accurately.
- Wrong claim found: "error_bound does not tune or reject the operator".
  `docs/reference/surrogate.md` says error_bound "does not tune or reject the
  operator" only in the narrow sense that regime acceptance is fixed; but
  `crates/physis-cli/src/simulate.rs` compares every surrogate step against the
  FVM reference and, if the relative L2 error exceeds `error_bound`, discards
  the surrogate run and falls back before export (unit tests
  `a_violated_error_bound_falls_back_before_export` and the 3D analogue).
  As written, EX-03 told a user that setting `error_bound: 1e-12` does nothing.
- Unlisted evidence found: the regime/fallback claims were evidenced by tests
  not in `tests[]` (`regime.rs`, `acceptance.rs`, `three_d.rs` in physis-surrogate;
  `surrogate_*` tests in `crates/physis-cli/tests/acceptance.rs`, including
  outside-regime fallback to FVM numbers for 2D/3D/Taylor-Green).
- Fix applied: those four files added to `tests[]`; `reproduce` extended with
  the corresponding locked commands (surrogate crate per-file, CLI acceptance
  filtered to `surrogate`); limitations rewritten for `error_bound` as above.
  E1 retained (no E2/E3 surrogate accuracy claim added).

## Engineering slice (`docs/evidence/engineering.json`): verdicts and fixes

All EN entries are E1 process gates. That level is correct throughout: none of
them is numerical verification at HEAD, and `scripts/check-evidence.py` itself
states it validates schema/paths/consistency only and "does not prove accuracy".

### EN-01 Locked clean builds and toolchain pin — E1: KEPT (accurate as written)

- Verified against the tree: `rust-toolchain.toml` pins channel `1.95.0` with
  `rustfmt`+`clippy`; `Cargo.toml` sets `rust-version 1.95`, edition 2024,
  resolver 2, members `crates/*` plus `xtask`; `Cargo.lock` is tracked
  (`git ls-files`). `scripts/fresh-build.sh` copies tracked plus
  untracked-not-ignored files (no `.git/`, no `target/`), sets
  `CARGO_TARGET_DIR` + `CARGO_INCREMENTAL=0`, and stages
  `cargo build --workspace --locked` then `cargo test --workspace --locked`.
- The limitations correctly label the 2026-12-25 `64bc4f2` measured run
  (348 files, 805 passed, 1222.55 s, 28 stages, M4 Max in
  `docs/reproducibility.md`) as historical and not re-run. No change needed
  beyond the slice-level `audit_note` update below.

### EN-02 fmt/clippy strict gates — E1: FIXED (freshness wording)

- Verified: `scripts/fresh-build.sh` stages `cargo clippy --workspace --all-targets -- -D warnings`
  and `cargo fmt --all --check`; `Cargo.toml` `workspace.lints.rust` forbids
  `unsafe_code`. Note the documented clippy/fmt commands (README Development
  checks, reproducibility stage table, fresh-build) carry no `--locked`; only
  build/test do. EN-02's reproduce matches the documented form, so it was kept.
- Fix applied: this review re-ran `cargo fmt --all --check` (passed), but clippy
  was excluded by review scope. `level_scope`/`limitations` now say exactly
  that, instead of the blanket "not re-run in this audit"; clippy cleanliness
  at HEAD remains reused recorded evidence (reproducibility measured run,
  claims-audit R19), not fresh evidence.

### EN-03 Test-suite enumeration — E1: KEPT (honest; no full-pass claim)

- Verified: claims-audit R18/A01 record 1777 tests by `--list` (1733 + 44
  doctests, one ignored) and a full `--no-fail-fast` run cut short after
  79 binaries (498 passed, 1 failed on the known README GPU pin, 1 ignored).
  EN-03 reproduces via `--list` only and explicitly disclaims a HEAD pass.
  Correct; left unchanged.

### EN-04 Benchmark baselines (`xtask bench --check`) — E1: KEPT

- Verified: `docs/benchmarks.json` schema 1, commit `15e02cc...`,
  `measured_at_unix 1798221548`, adapter Apple M4 Max, 18 metrics.
  `xtask/src/main.rs` defines `ORDER_BAND 0.2`, `DRIFT_FACTOR` with
  `DRIFT_FLOOR 1e-12`, `THROUGHPUT_BAND 0.30`, and mandatory `--reason` on
  `--save`, as EN-04 states. `scripts/fresh-build.sh` (lines 404-405) runs the
  debug `cargo run -p xtask -- bench --check`, in which the GPU/tau-leap-speedup
  metrics are skipped (release-only), also masked on a different adapter.
  EN-04 correctly warns the end-to-end GPU speedup tables are not guarded
  except `coupled3d_gpu_throughput`. No change needed.

### EN-05 Claims audit / check-claims.sh — E1: KEPT

- Verified: claims-audit totals 278 verified / 0 stale / 17 unguarded /
  32 excluded / 327 total; the 17 unguarded IDs in EN-05 match the audit list
  exactly. `grep -c '^check_sed' scripts/check-claims.sh` = 174, matching
  EN-05. The script reads expectations from the audit's Documented-value
  column, so it guards doc-vs-tree drift, not independent truth. EN-05 says
  all of this. No change needed.

### EN-06 CI matrix — E1: FIXED (reproduce omitted a step; two scope caveats unstated)

- Verified: at `d48b05e` no `.github/` existed (`git ls-files`), despite CI
  claims in `docs/benchmarks.md`, `docs/reproducibility.md` and `README.md`.
  The Wave-1 workflow file now exists in the working tree (untracked).
- Gaps fixed: (1) EN-06 `reproduce` omitted the evidence-registry step that the
  workflow runs; it now lists every step per job, including the explicit
  release `physis-cli` build. (2) Limitations now state that `macos-latest` on
  GitHub is not the Apple M4 Max baseline machine, so both GPU throughput
  metrics are masked/skipped in CI per `docs/benchmarks.md` (Masked GPU
  metrics) and the bench job guards deterministic CPU metrics plus
  `tau_leap_speedup` — the README phrase "where the GPU timing is meaningful"
  does not hold for GitHub-hosted runners. (3) Limitations now state that
  neither `fresh-build.sh` nor `check-claims.sh` is a CI step (local-only;
  no document claims otherwise) and that the evidence step is documented in
  `docs/capability-matrix.md`/`docs/scientific-roadmap.md`, not in the CI
  sections of `docs/benchmarks.md`/`docs/reproducibility.md`.
- E1 retained: a workflow definition is not a green run. First-push proof is
  still the next_work item.

### EN-07 docs_snippets guard — E1: FIXED (reproduce now --locked)

- Verified: `crates/physis-cli/tests/docs_snippets.rs` pins the documented
  reports for README/quickstart/architecture/examples (including
  `surrogate_reference_reports_match_cli`); its four GPU variants skip without
  an adapter (`Device::new()` early return with a printed skip). EN-07 states
  this and the 17-unguarded-rows gap correctly.
- Fix applied: `reproduce` gained `--locked` for consistency with the locked
  test commands used elsewhere in both slices. Not re-run in this review.

### Slice-level `audit_note` — FIXED (stale blanket "not run")

The note claimed fmt was not run. It now records that this Wave-1 review
re-ran only `check-evidence.py --check --check-matrix` and `cargo fmt --all --check`
(both pass) and that clippy/full tests/bench/fresh-build remain un-run.

## CI audit: `.github/workflows/ci.yml` vs documented gates

Documented sources: `docs/benchmarks.md` (CI section), `docs/reproducibility.md`
(release-bench line; stage table), `README.md` (Development checks), plus
`docs/capability-matrix.md` for the evidence check.

| Documented gate | In workflow? | Notes |
| --- | --- | --- |
| `cargo fmt --all --check` on macOS/Ubuntu/Windows | Yes (check job, all 3 OS) | Repeated per-OS as documented |
| `cargo clippy --workspace --all-targets -- -D warnings` on macOS/Ubuntu/Windows | Yes (check job, all 3 OS) | No `--locked`, matching README/repro/fresh-build documented form |
| `cargo test --workspace --locked` on macOS/Ubuntu/Windows | Yes (check job, all 3 OS) | `fail-fast: false`, 180-min timeout |
| Evidence check `python3 scripts/check-evidence.py --check --check-matrix` | Yes (Ubuntu only) | Documented in capability-matrix + scientific-roadmap, NOT in benchmarks/repro CI sections (vice-versa gap in those docs; outside this slice's edit scope). Single-OS by design |
| Release bench on macOS: build `physis-cli` release + `cargo run --release -p xtask -- bench --check` | Yes, after fix (bench job) | Previously relied on xtask's internal CLI build; explicit step added to match benchmarks.md wording |
| Pinned toolchain 1.95.0 + rustfmt + clippy (`rust-toolchain.toml`) | Yes | Both jobs install `1.95.0 --profile minimal --component rustfmt --component clippy` and print versions; matches channel+components exactly |

Vice versa (workflow steps with no documented gate): only the Ubuntu evidence
step (documented outside the two audited pages, above) and the pre-existing
per-OS repetition of fmt/clippy (documented as running "on macOS, Ubuntu and
Windows"). No undocumented heavyweight step was found. `scripts/check-claims.sh`
and `scripts/fresh-build.sh` are correctly absent from CI: no document claims
they run there, and CI replicates fresh-build's core stages (build is subsumed
by clippy/test; bench --check debug stage is superseded by the release bench job).

Fixes applied to `ci.yml`:

1. Explicit `cargo build --release -p physis-cli` step in the bench job
   (benchmarks.md: "builds physis-cli in release mode (the tissue fixture runs
   through it)"). xtask would have built it internally, but the documented
   step is now literal and fails independently.
2. Top-level `permissions: contents: read` (least-privilege token; all jobs
   only check out the tree).
3. Comments mapping each job/step to its documenting page and recording why
   the evidence step is Ubuntu-only and why GPU metrics are masked on
   `macos-latest`. No gate was added or removed.

Residual CI risks (cannot be resolved locally): the workflow has never run on
GitHub runners; `actions/checkout@v4` is a floating major tag; Windows/macOS
runner behaviour for the FFI host tests (cc/python3 sub-tests skip if absent)
is unproven until the first run. EN-06 next_work already requires recording
that first green run.

## What was NOT changed / residual work for the lead

- `docs/evidence-registry.json` (merged registry) is now stale relative to the
  edited slices. Per task scope it was not touched. Regenerate with
  `python3 scripts/check-evidence.py --write-registry` after integrating the
  slices (the `--check` gate above does not verify registry freshness).
- Doc gaps outside editable scope: add the evidence step to the CI lists in
  `docs/benchmarks.md` and `docs/reproducibility.md`, and qualify the
  "GPU timing is meaningful" CI sentences (README, benchmarks.md) for
  GitHub-hosted `macos-latest` (no M4 Max adapter; GPU metrics masked).
- Still unproven at HEAD: clippy cleanliness, any full workspace test pass
  (EN-03), a fresh-build run (EN-01), a release bench pass (EN-04), and any
  GitHub Actions run (EN-06). All remain E1/reused-evidence as recorded.

## Summary

EX-01/EX-02/EX-03, EN-02, EN-06, EN-07 and the engineering `audit_note` were
fixed; EN-01/EN-03/EN-04/EN-05 were verified accurate and kept. CI now
literally implements every documented gate (plus the capability-matrix
evidence step, now commented as such), with the pinned 1.95.0 toolchain
matching `rust-toolchain.toml`. Both cheap gates pass after the edits.
Nothing in either slice claims E4/E5, and no entry was upgraded: every
change either narrowed an overstated scope or corrected a wrong/missing
field, which is the direction an evidence registry should err in.