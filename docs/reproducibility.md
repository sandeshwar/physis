# Reproducibility: building from a clean checkout

Physis claims that a checkout is self-contained: the library crates, the CLI,
the FFI hosts, the documentation and the benchmark baseline are all built and
checked from the same tree. This page records the clean-build verification and
its measured cost, so a regression that silently depends on a previous build or
an ignored file shows up as a failure instead of a link-time surprise.

## The stale-artifact problem

A build directory can hide a broken tree. An incremental build links whatever
artifact happens to be in `target/`; a host binary can load a library built
from a different revision; a test can pass because a generated file was left
behind. Those failures disappear on a fresh machine and are hard to attribute
when they do appear.

`scripts/fresh-build.sh` removes that hiding place. It copies only the files a
fresh clone would contain, gives cargo an empty target directory, and runs the
documented commands against the result. If the copy is missing a file, or a
step needs state that is not committed, the run fails with the command and its
output.

## What "fresh" means here

The script is run from the repository root and does the following.

1. Copies every tracked file plus every untracked-but-not-ignored file from the
   working tree into a new temporary directory. `.git/` and `target/` are not
   copied. On a clean branch this is exactly what `git archive HEAD` produces;
   on a dirty tree it also exercises the current contents of the edits.
2. Sets `CARGO_TARGET_DIR` to the temporary tree's `target/` and
   `CARGO_INCREMENTAL=0`, so no artifact from a previous build can be linked.
3. Runs the build with `--locked`, so cargo uses the committed `Cargo.lock`
   rather than resolving versions from the registry.
4. Runs the rest of the checks and documented commands with that same target
   directory and a working directory inside the copy.
5. Records a wall clock, samples the disk use of the copy and target directory
   while it runs, scans the stage logs for warnings, and lists any optional
   stage that was skipped.

The cargo registry cache in `CARGO_HOME` is reused. A brand-new machine needs
network access once to download the pinned crates; after that the run is
offline-capable. This exercises the repository, not the network.

## Running it

```sh
scripts/fresh-build.sh
```

Each stage prints `[ok] name <seconds>` on success. On failure the script exits
with status `1`, prints the failing command, the working directory, the full
stage log, and keeps the temporary tree for inspection. `KEEP_TEMP=1` keeps the
tree and logs after a successful run as well.

The script needs `git`, `tar`, `awk`, `sed`, `du`, and either `perl` (for
sub-second stage timings; `date` is the fallback) besides the Rust toolchain.

## Measured run

This run was made on 2026-12-25 from commit `64bc4f2` (`Merge refnum: 2D
reference numbers after TVD advection`), the first tree after the TVD
second-order advection merge in which the 2D reference numbers, the documented
report blocks and the benchmark baselines agree with the binary.

| Item | Value |
| --- | --- |
| Host | Apple M4 Max, Darwin 27.3.0 arm64 (macOS) |
| Toolchain | `rustc 1.95.0 (59807616e 2026-04-14)`, `cargo 1.95.0 (f2d3ce0bd 2026-03-21)` |
| Copied tree | 348 files, 5392 KiB |
| Wall clock | **1222.55 s** (20 min 23 s) |
| Peak disk | **1951 MiB** (copy plus cold target directory) |
| Final disk | 1951 MiB |
| Stages | 28 |
| Warnings | none |
| Skipped optional stages | none on this machine |
| Tests | 805 passed (771 library/integration + 34 doctests), 0 failed, 0 ignored |

The test stage dominates the wall clock; the copies, checks, and host examples
are seconds each. The cold compile itself is 12.11 s on this machine, so the
run is a real from-scratch build rather than an incremental one.

The test command is the documented `cargo test --workspace --locked` at
libtest's default parallelism; the script does not set `RUST_TEST_THREADS`. The
two FFI host tests in `crates/physis-ffi/tests/c_abi.rs` each rebuild the shared
library so they cannot validate an older revision, and each rebuild takes a
cross-process lock and resolves the artifact only after the build succeeds and
the file exists. The race that once forced the serial workaround, and its fix,
are described below.

### Stage timings

| Stage | Seconds |
| --- | ---: |
| copy worktree (no `.git`, no `target`) | 0.24 |
| `cargo build --workspace --locked` | 12.11 |
| `cargo clippy --workspace --all-targets -- -D warnings` | 8.84 |
| `cargo fmt --all --check` | 0.52 |
| `cargo test --workspace --locked` (default parallelism) | 1027.38 |
| README: `cargo run -p physis-cli -- check` (hot sphere) | 0.71 |
| quickstart: `cargo build -p physis-cli` | 0.07 |
| quickstart: `physis check hot_sphere_2d.phys` | 0.29 |
| quickstart: `physis check tissue_oxygen_2d.phys` | 0.01 |
| quickstart: `physis check capillary_o2.phys` | 0.01 |
| README: `physis fmt hot_sphere_2d.phys` | 0.01 |
| quickstart: check the formatted module | 0.01 |
| quickstart: hot-sphere CPU run | 9.14 |
| examples: reaction CPU run (`cargo run`) | 5.37 |
| quickstart: reaction `--backend gpu` small-grid host note | 5.04 |
| quickstart: hot-sphere `--steps 1` | 0.05 |
| quickstart: hot-sphere `--grid 48` | 1.79 |
| quickstart: hot-sphere `--json --steps 1` | 0.05 |
| quickstart: check `minimal.phys` | 0.01 |
| quickstart: `fmt minimal.phys` | 0.01 |
| examples: `capillary_o2.phys` is not lowered (exit 2) | 0.01 |
| quickstart: hot-sphere `--backend gpu` (adapter present) | 0.17 |
| quickstart: 3D hot-sphere `--backend gpu` (adapter present) | 0.66 |
| examples/embed: `cargo build -p physis-ffi` | 0.05 |
| examples/embed: `cc check.c` | 0.10 |
| examples/embed: run the C host | 0.32 |
| bindings: `python3 -m physis` hot sphere | 18.30 |
| `cargo run -p xtask -- bench --check` | 130.79 |

The previous measured run, on `b639db4`, took 531.39 s with 27 stages; the
difference is almost entirely the test stage (370.76 s then versus 1027.38 s
now) as the suite grew to cover the 3D coupled, MPM, cavity and
natural-convection paths. The GPU commands are short because the script passes
`--steps 1`; the 2D stage checks the adapter and the coupled-run fallback note,
and the 3D stage checks that the thermal step runs on the device. The full
thermal CPU run is the 9.14 s documented one.

The reaction GPU route is measured separately at 256² in release, since the
stage table only exercises the 31×31 host path. With `--grid 256` the device
run takes 8.81 s against 977.45 s for the CPU reference (196,864 and 196,738
warm-up steps plus 11,651 accounting steps, release), ≈111× faster; the CPU
run shared the machine with other worktree jobs, and against the earlier clean
654.57 s CPU timing the speedup is ≈74×. Mean tissue O₂, penetration depth and
consumed O₂ agree to `2.6e-8` relative. That pair is not a fresh-build stage.

### Output checked by the run

- All three example checks print their documented counts: `ok: 12 items`,
  `ok: 12 items`, `ok: 9 items`, `ok: 9 items`.
- The hot-sphere CPU run matches every deterministic line of the quickstart
  report block, including all `note:` lines and the drift/temperature values.
  Only `elapsed:` is exempt.
- The reaction run matches the stable lines in `examples/README.md`.
- `--steps 1`, `--grid 48`, `--json`, `--grid` on the reaction path, and an
  explicit `--backend gpu` on the small reaction module (which keeps diffusion
  on the host and says why) behave as the quickstart says.
- The reader's `minimal.phys` checks as `ok: 4 items` and formats cleanly.
- `physis run examples/capillary_o2.phys` exits `2` with the documented
  `SoftVolume3D` error.
- The C host prints `ok: no diagnostics (physis 0.2.1)`.
- The Python host prints the same grid and drift numbers as the CLI.
- `xtask bench --check` reports every CPU metric inside its band.

In this debug build `xtask` deliberately skips `gpu_f32_throughput` and
`tau_leap_speedup` because they need an optimised build; the other ten metrics
are checked. Run the same check locally from a release build, where the
throughput metrics are measured too — except that GPU throughput needs
baseline-class hardware (Apple M4 Max in `docs/benchmarks.json`), so on
other machines those metrics are masked/skipped (see
`docs/benchmarks.md`, Masked GPU metrics) and the deterministic CPU
metrics are the guard.

There is no CI workflow in the tree. The gates to run locally before
pushing are:

- `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`
  and `cargo test --workspace --locked`.
- `python3 scripts/check-evidence.py --check --check-matrix --check-registry`
  (fails if the merged `docs/evidence-registry.json` is missing or stale
  relative to the slices in `docs/evidence/`).
- Benchmark baseline: an explicit release build,
  `cargo build --release -p physis-cli` (the tissue fixture runs through it),
  then `cargo run --release -p xtask -- bench --check`.

`scripts/fresh-build.sh` bundles the fmt/clippy stages locally, and
`scripts/check-claims.sh` re-runs the deterministic, printed subset of the
claims audit (181 of the 281 verified rows at the 2026-12-29 review; it is
not full coverage of the audit). A drafted GitHub
Actions workflow implementing this matrix was removed before push (the
push token lacked the `workflow` scope); re-adding it requires such a
token.

## Requirements

### Required on every machine

- Rust **1.95.0**, pinned by `rust-toolchain.toml`, with `rustfmt` and `clippy`.
  `rustup` installs the pinned toolchain the first time cargo runs in the
  checkout.
- `git`, `tar`, `awk`, `sed`, `du`, and `perl` (or `date`) for the driver
  script.
- `cc` is required only for the C embedding example; `python3` only for the
  Python binding stage.
- The locked crate sources in the cargo registry, or network access to fetch
  them on the first run.

### A compatible GPU adapter

The thermal path uses wgpu. The reference run used Metal on an Apple M4
Max. The clean-build script probes the selected adapter and checks the
backend in both GPU reports against it. Vulkan can also run these checks.
Without an adapter:

- The GPU tests in `physis-gpu` and the CLI GPU acceptance test print
  `skipping …: no usable GPU adapter` and return successfully. They verify
  nothing on that machine, and the test totals above are lower.
- `physis run … --backend gpu` exits `3` with `no usable GPU adapter`. The
  script records that as a skipped stage with the reason, not a failure.
- The CPU thermal, reaction, spatial, MPM, and scale tests are unaffected.

### Python 3 and `cc`

- The Python bindings are pure `ctypes` and need only `python3`; no third-party
  package is installed. The script points `PHYSIS_LIB` at the freshly built
  shared library and `PYTHONPATH` at `bindings/python`. Without `python3`, the
  stage is skipped and the C ABI test `python_demo_prints_drift_numbers` prints
  `skipping: python3 is not available`. After `cargo build -p physis-ffi`,
  run `python3 -m unittest discover -s bindings/python` to check report
  resizing, path handling, and the nonthermal demo output.
- The C example needs a C11 compiler and the static library built by
  `cargo build -p physis-ffi`. Without `cc`, the stage and the
  `c_example_compiles_and_runs` test skip; on Linux the link adds
  `-lpthread -ldl -lm` as the embedding README says.

## What these runs found

- **The host-test race, fixed in the harness rather than by serialising
  libtest.** A cold run once failed in `crates/physis-ffi/tests/c_abi.rs` with

  ```text
  shared library not built at …/target/debug/libphysis_ffi.dylib;
  run `cargo build -p physis-ffi`
  ```

  `c_example_compiles_and_runs` and `python_demo_prints_drift_numbers` both call
  `ensure_ffi_library()`, which runs `cargo build -p physis-ffi` on every call,
  because a library left from an older checkout would answer with that
  revision's physics. Under a cold target the two nested builds could overlap:
  while one replaced the shared library, the other's `is_file()` check saw the
  path briefly absent, even though the library existed before and after the
  check. A later cold run was worse than a clean error — a process resolved the
  dylib, then blocked in `dlopen` for 19 minutes while another rebuild relinked
  the file underneath it. The interim workaround set `RUST_TEST_THREADS=1`, so
  no two test binaries could overlap; that hid the race but ran every suite one
  at a time. The fix is in the test harness: each rebuild takes a `BuildLock` in
  the system temp directory keyed by a hash of the canonical target directory,
  which coordinates separate test binary processes as well as threads of one
  binary, and the artifact path is returned only after the build succeeds and
  the file exists. Cargo's own lock serialises the compilation but not the
  final replacement of `target/<profile>/lib*`, which was the window the test
  could observe. With the lock in place `scripts/fresh-build.sh` no longer sets
  `RUST_TEST_THREADS`, and this run's test stage took 370.76 s against 552.22 s
  under the serial workaround.
- **No missing local-state dependency.** Every documented command, example and
  host path passed from the copied tree with an empty target directory. No file
  outside version control was needed, and the frozen report blocks matched the
  fresh artifacts.
- **No cold-build warnings.** The build, clippy and test logs contained no
  `warning:` lines; an incremental build would not have changed that here.
- **Test counts reconciled for this historical run.** The README once said
  `cargo test --workspace` passes 407 tests. The first clean run measured
  **530** on `7961e19` (506 library/integration plus 24 doctests). This clean
  run at `64bc4f2` measured **805** (771 library/integration plus 34 doctests,
  0 failed, 0 ignored). That figure is historical: on 2027-01-01 the workspace
  lists 2994 tests (2936 library/integration plus 58 doctests, two ignored),
  and README, `docs/architecture.md`, the dashboard and `docs/claims-audit.md`
  have been refreshed to that count. A fresh `fresh-build.sh` run is still
  needed to record a current clean-checkout full pass.
- **A target-path assumption.** The quickstart shows `./target/debug/physis`.
  That is correct for the default target directory but not when
  `CARGO_TARGET_DIR` is relocated, as this script does; the script therefore
  invokes `$CARGO_TARGET_DIR/debug/physis`. This is a documentation convenience,
  not stale build output.

## Interpreting a failure

A failure means the clean copy could not reproduce the documented result. The
script prints the stage name, its command, the exit status, the working
directory, and the tail of the stage log (`$TMPROOT/logs/<stage>.log`). The
common causes are:

- a required file is ignored and therefore absent from the copy;
- a command needs a generated file that a previous build created;
- a documented output block assumed a stale report;
- an optional tool is installed but incompatible (for example, a Python
  interpreter that cannot load the new shared library), which is a real failure
  rather than a skip.

Re-run with `KEEP_TEMP=1` to inspect the copied tree and every stage log.
