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

This run was made on 2026-12-23 from commit `b639db4` (`physis-reprodoc`), the
merge that serialises the FFI host rebuilds.

| Item | Value |
| --- | --- |
| Host | Apple M4 Max, Darwin 27.3.0 arm64 (macOS) |
| Toolchain | `rustc 1.95.0 (59807616e 2026-04-14)`, `cargo 1.95.0 (f2d3ce0bd 2026-03-21)` |
| Copied tree | 232 files, 2836 KiB |
| Wall clock | **531.39 s** (8 min 51 s) |
| Peak disk | **1240 MiB** (copy plus cold target directory) |
| Final disk | 1240 MiB |
| Stages | 27 |
| Warnings | none |
| Skipped optional stages | none on this machine |
| Tests | 538 passed (514 library/integration + 24 doctests), 0 failed, 0 ignored |

The test stage dominates the wall clock; the copies, checks, and host examples
are seconds each. The cold compile itself is 10.64 s on this machine, so the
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
| copy worktree (no `.git`, no `target`) | 0.11 |
| `cargo build --workspace --locked` | 10.64 |
| `cargo clippy --workspace --all-targets -- -D warnings` | 8.29 |
| `cargo fmt --all --check` | 0.30 |
| `cargo test --workspace --locked` (default parallelism) | 370.76 |
| README: `cargo run -p physis-cli -- check` (hot sphere) | 0.55 |
| quickstart: `cargo build -p physis-cli` | 0.07 |
| quickstart: `physis check hot_sphere_2d.phys` | 0.25 |
| quickstart: `physis check tissue_oxygen_2d.phys` | 0.01 |
| quickstart: `physis check capillary_o2.phys` | 0.01 |
| README: `physis fmt hot_sphere_2d.phys` | 0.01 |
| quickstart: check the formatted module | 0.01 |
| quickstart: hot-sphere CPU run | 8.24 |
| examples: reaction CPU run (`cargo run`) | 4.10 |
| quickstart: reaction `--backend gpu` small-grid host note | 3.96 |
| quickstart: hot-sphere `--steps 1` | 0.05 |
| quickstart: hot-sphere `--grid 48` | 1.67 |
| quickstart: hot-sphere `--json --steps 1` | 0.05 |
| quickstart: check `minimal.phys` | 0.01 |
| quickstart: `fmt minimal.phys` | 0.01 |
| examples: `capillary_o2.phys` is not lowered (exit 2) | 0.01 |
| quickstart: hot-sphere `--backend gpu` (adapter present) | 0.08 |
| examples/embed: `cargo build -p physis-ffi` | 0.05 |
| examples/embed: `cc check.c` | 0.09 |
| examples/embed: run the C host | 0.08 |
| bindings: `python3 -m physis` hot sphere | 17.63 |
| `cargo run -p xtask -- bench --check` | 103.69 |

The previous measured run, on `7961e19`, took 713.83 s with the same stage
list; the difference is almost entirely the test stage (552.22 s serial versus
370.76 s parallel). The GPU command is short because the script passes
`--steps 1`; the adapter check and the coupled-run fallback note are what it
verifies. The full thermal CPU run is the 8.24 s documented one.

The reaction GPU route is measured separately at 256² in release, since the
stage table only exercises the 31×31 host path. With `--grid 256` the device
run takes 494.97 s against 654.57 s for the CPU reference (196,738 warm-up +
11,651 steps each), 1.32× faster; penetration depth, supplied and consumed O₂
agree to `1.5e-8` relative. That pair is not a fresh-build stage.

### Output checked by the run

- All three example checks print their documented counts: `ok: 12 items`,
  `ok: 9 items`, `ok: 8 items`.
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
- The C host prints `ok: no diagnostics (physis 0.2.0)`.
- The Python host prints the same grid and drift numbers as the CLI.
- `xtask bench --check` reports every CPU metric inside its band.

In this debug build `xtask` deliberately skips `gpu_f32_throughput` with
"timing needs an optimised build"; the other six metrics are checked. CI runs
the same check from a release build, where the GPU metric is measured too.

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

### A GPU (Metal on macOS)

The thermal GPU path needs a Metal-capable adapter. On this machine it is the
Apple M4 Max, so all GPU tests and the documented `--backend gpu` command run.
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
  `skipping: python3 is not available`.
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
- **Test counts reconciled.** The README once said `cargo test --workspace`
  passes 407 tests. The first clean run measured **530** on `7961e19` (506
  library/integration plus 24 doctests); the tree has since gained eight
  `physis-gpu` transport tests. The current figure is **538** (514
  library/integration plus 24 doctests, 0 failed, 0 ignored), which this run
  reproduces from the clean copy and which the README now pins. The 530 figure
  is historical, not the current count.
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
