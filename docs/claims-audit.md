# Claims audit: documented numbers against the tree

> **Review update (2026-12-29):** Rows A15 and A16 are `stale`; P06 and
> M11 are `unguarded`. R18 and A01 were re-pinned from 2534 to 2630 listed
> tests after the review fixes, and to 2878 on 2026-12-31. B16 is current again. The review also added
> DOM01–DOM08 (the astro and reacting-flow claims in `docs/domains.md`) and
> [Assertion strength and C4 bounds](#assertion-strength-and-c4-bounds), and the
> evidence registry labels 27 of its 92 entries `independent` and 65
> `provisional` (see `docs/evidence/README.md`). Most other rows are still the
> dated 2026-12-25 audit (not every row was re-run). See
> [accuracy and realism review](reviews/accuracy-realism-2026-12-29.md).

This page is the truth table for every quantitative measurement claim in
`README.md`, `docs/benchmarks.md`, `docs/architecture.md`, sixteen ADRs
(coverage of ADRs 0015–0016 is not yet complete),
`docs/language-reference.md` and the reviewed astro/reacting-flow subset of
`docs/domains.md` (DOM01–DOM08). Each row records the claim, the value the
document states, the test or command that reproduces it, and the result of
running that reproduction on this worktree (2026-12-25, Apple M4 Max, Metal,
with the 2026-12-29 reclassification and DOM rows noted where refreshed).

Coverage is not complete. Quantitative claims in `docs/domains.md` outside
the astro and reacting-flow rows, and most claims in `docs/numerics.md`,
`docs/fluids.md` and `docs/validation.md`, do not yet have rows here. A
`verified` row means the quoted value reproduces (printed or asserted); it
does not mean the test asserts those exact digits — see [Assertion strength
and C4 bounds](#assertion-strength-and-c4-bounds).

Status vocabulary:

- **verified** — re-running the listed test or command reproduces the stated
  value (within the documented band). Rows whose test asserts a bound rather
  than printing the exact digits say so in the reproduction column.
- **stale** — the tree now produces a different number. Both the documented
  and current values are recorded; no source number was edited to make a check
  pass.
- **unguarded** — no test or command in the tree reproduces the quoted value.
- **excluded** — non-deterministic or hardware-dependent (wall-clock times,
  GPU throughput, driver-adapter limits). These are listed with the reason and
  are not checked by `scripts/check-claims.sh`.

`scripts/check-claims.sh` covers **181 of the 281 `verified` rows**: the
subset with a cheap, deterministic, printed reproduction wired into the script
(see [Checking the claims guard](#checking-the-claims-guard)). The other 100
verified rows are asserted in tests or pinned by `docs_snippets`/acceptance
tests that the script does not run, or are not yet wired. Stale claims are
deliberately not in the script until the docs owner corrects the source text;
the script fails preflight if a guard names a row whose status is not
`verified`. `docs/language-reference.md` has no separate rows: its 3D GPU
figures mirror the README and architecture claims pinned by the docs-snippet
tests.

## Totals

| Verified | Stale | Unguarded | Excluded | Total |
| --- | --- | --- | --- | --- |
| 281 | 3 | 19 | 32 | 335 |

The 19 unguarded rows (G13, G14, G16, G17, G23, D02, D06, D07, D18, P19, H05,
H07, H08, Q21, A06, A07, A19, P06, M11) are retained as audit history, not deleted. At
the next audit each unguarded row needs a fixture or reproduction, or it
should be deleted; do not carry unguarded rows forward as if verified.

## README.md

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| R01 | `physis check` hot_sphere_2d reports ok items | `12` | `cargo test -p physis-cli --test docs_snippets -- --nocapture` (`documented_check_commands_match_cli`) | verified |
| R02 | `physis check` tissue_oxygen_2d reports ok items | `9` | same test (`documented_check_commands_match_cli`) | verified |
| R03 | `physis check` capillary_o2 reports ok items | `9` | same test (`documented_check_commands_match_cli`) | verified |
| R04 | `physis check` hot_sphere_3d reports ok items | `12` | same test (`documented_check_commands_match_cli`) | verified |
| R05 | Coupled hot-sphere grid | `80` | CLI run and `crates/physis-cli/tests/acceptance.rs::the_2d_examples_keep_their_reference_numbers` | verified |
| R06 | Coupled hot-sphere simulated seconds and steps | `51` | same test and `docs_snippets.rs::architecture_outputs_match_cli` | verified |
| R07 | Coupled hot-sphere relative mass and energy drift | `0.0` | `docs_snippets.rs::architecture_outputs_match_cli` prints `0.0` for both | verified |
| R08 | Coupled hot-sphere final sphere mean | `598.9964179614548` | `physis run examples/hot_sphere_2d.phys --backend cpu`; asserted in `the_2d_examples_keep_their_reference_numbers` | verified |
| R09 | Coupled hot-sphere final water mean | `293.15173665174956` | same run and test | verified |
| R10 | Plume peak upward velocity | `0.0007924005598230721` | same run; `acceptance.rs::the_hot_sphere_run_integrates_buoyant_flow` prints it | verified |
| R11 | Tissue grid, steps, horizon and warm-up | `31` | `physis run examples/tissue_oxygen_2d.phys --backend cpu`; `the_2d_examples_keep_their_reference_numbers` | verified |
| R12 | Oxygen supplied through the capillary wall (mol) | `1.4942020171648122e-9` | `physis run examples/tissue_oxygen_2d.phys --backend cpu`; `docs_snippets.rs::architecture_outputs_match_cli` (reaction block) | verified |
| R13 | Oxygen consumed by respiration (mol) | `1.4942019373283121e-9` | same run and test | verified |
| R14 | 3D conduction grid and step count | `80` | `docs_snippets.rs::architecture_outputs_match_cli` (3D block) | verified |
| R15 | 3D final sphere and water means, zero drift | `598.3089873403553` | same test (`598.3089873403553` and `293.15009736380546`, drift `0.0`) | verified |
| R16 | Metal stencil throughput | `2.6e9` | `cargo run --release -p physis-gpu --example throughput`; timing-dependent, current run `2.773e9` | excluded |
| R17 | Double-single cost multiplier | `1.30-1.56` | `throughput` example; current run `1.25x`, timing-dependent | excluded |
| R18 | `cargo test --workspace` total (library+integration plus doctests) | `2878` | `cargo test --workspace -- --list` lists 2878 tests (2823 library/integration + 55 doctests; two ignored cylinder refinements → 2876 non-ignored); full-suite pass on 2026-12-31 | verified |
| R19 | fmt, clippy and `xtask bench --check` are clean | `0` | `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `xtask bench` | verified |
| R20 | `physis check` conduction_2d reports ok items | `10` | `physis check examples/conduction_2d.phys`; `docs_snippets.rs::example_programs_check_clean` | verified |
| R21 | Tiled conduction example bricks | `16` | `physis run examples/conduction_2d.phys --tiles 4 4 --backend cpu`; `docs_snippets.rs::tiled_conduction_run_matches_cli` | verified |
| R22 | Tiled conduction example skipped brick-steps | `30` | same run and test | verified |
| R23 | Tiled conduction example energy drift | `0.0` | same run and test | verified |
| R24 | `physis check` soft_block_2d reports ok items | `4` | `physis check examples/soft_block_2d.phys`; `docs_snippets.rs::documented_check_commands_match_cli` | verified |
| R25 | MPM soft-block particles | `64` | `physis run examples/soft_block_2d.phys`; `docs_snippets.rs::mpm_soft_block_run_matches_docs` | verified |
| R26 | MPM soft-block final centre-of-mass height | `0.24987722237812182` | same run and test | verified |
| R27 | MPM soft-block centre-of-mass vertical velocity | `-0.0490595760974307` | same run and test | verified |
| R28 | MPM soft-block relative mass drift | `1.1314374773249987e-15` | same run and test | verified |
| R29 | Reaction diffusion device threshold and small-grid host note | `961` | `physis run examples/tissue_oxygen_2d.phys --backend gpu` prints the host note at 961 cells; `DEVICE_DIFFUSION_MIN_CELLS` is 65,536; `docs_snippets.rs::documented_run_flags_match_cli` | verified |
| R30 | Reaction GPU vs CPU at 256²: ≈111× faster in this run (8.8 s against 977 s, release; CPU under concurrent load, earlier clean 655 s baseline ≈74×) | `111` | `physis run examples/tissue_oxygen_2d.phys --grid 256 --backend cpu/gpu` (release); timing-dependent | excluded |
| R31 | Reaction GPU agreement with CPU at 256² (mean O₂, depth, supplied, consumed) | `2.6e-8` | same `--grid 256` runs in `--json`: mean O₂ 1.56e-8, depth 7.24e-9, consumed 2.61e-8, supplied 4.34e-9; `acceptance.rs::gpu_reaction_diffusion_matches_the_cpu` bounds the forced-device example at 1e-6 | verified |
| R32 | 3D conduction GPU path: `backend: gpu (metal)`, sphere 598.3089873403551 K, water 293.15009736380557 K, energy drift 3.814697265625e-6 J (relative 3.8952375049298194e-16), 4.8e-15 relative agreement at sphere mean | `598.3089873403551` | `physis run examples/hot_sphere_3d.phys --backend gpu` prints these lines; pinned in `docs_snippets.rs::gpu_3d_thermal_run_outputs_match_cli` (skips without an adapter) | verified |
| R33 | 3D GPU speed at 96³: 0.089 s GPU against 0.301 s CPU (3.4×); 48³ is dispatch-bound at 0.038 s GPU against 0.021 s CPU | `0.089` | `physis run examples/hot_sphere_3d.phys --grid 96/48 --backend gpu/cpu` (release); timing-dependent | excluded |
| R34 | `physis check` tissue_oxygen_3d reports ok items | `9` | `physis check examples/tissue_oxygen_3d.phys`; `docs_snippets.rs::documented_check_commands_match_cli` | verified |
| R35 | 3D tissue grid | `16` | `physis run examples/tissue_oxygen_3d.phys --backend cpu` prints `grid: 16 x 8 x 8 cells`; pinned in `docs_snippets.rs::quickstart_3d_run_report_matches_cli` | verified |
| R36 | 3D tissue steps | `605` | same run; same test | verified |
| R37 | 3D tissue steady-state warm-up steps | `4079` | same run; same test | verified |
| R38 | 3D tissue O2 molecules before | `32705054912` | same run; same test | verified |
| R39 | 3D tissue O2 inflow through wall | `19931239680` | same run; same test | verified |
| R40 | 3D tissue O2 consumed by respiration | `19931116416` | same run; same test | verified |
| R41 | 3D tissue O2 molecules after | `32705178176` | same run; same test | verified |
| R42 | 3D tissue diffusion length (m) | `0.00012926306828486194` | same run; same test | verified |
| R43 | 3D coupled run at `--grid 32`: sphere mean temperature | `599.5167872880277` | `physis run examples/hot_sphere_3d.phys --grid 32 --backend cpu`; pinned in `docs_snippets.rs::quickstart_3d_run_report_matches_cli` | verified |
| R44 | 3D coupled run at `--grid 32`: steps | `32` | same run; same test | verified |
| R45 | 3D coupled run at `--grid 32`: max CFL | `0.0020964446116519203` | same run; same test | verified |
| R46 | `physis check` soft_bar_yield_3d reports ok items | `4` | `physis check examples/soft_bar_yield_3d.phys`; `docs_snippets.rs::documented_check_commands_match_cli` | verified |
| R47 | MPM soft-bar particles | `90` | `physis run examples/soft_bar_yield_3d.phys`; `docs_snippets.rs::mpm_soft_bar_run_matches_docs` | verified |
| R48 | MPM soft-bar peak mean von Mises stress (Pa) | `1000.9836892719228` | same run and test | verified |
| R49 | MPM soft-bar relative mass drift | `4.625929269271482e-16` | same run and test | verified |
| R50 | `physis check` soft_block_fluid_3d reports ok items | `5` | `physis check examples/soft_block_fluid_3d.phys`; `docs_snippets.rs::documented_check_commands_match_cli` | verified |
| R51 | MPM fluid-coupled soft-block particles | `64` | `physis run examples/soft_block_fluid_3d.phys`; `docs_snippets.rs::mpm_soft_block_fluid_run_matches_docs` | verified |
| R52 | MPM fluid-coupled soft-block steps | `33` | same run and test | verified |
| R53 | MPM fluid-coupled soft-block terminal velocity (m/s) | `0.0043237826568003936` | same run and test | verified |
| R54 | MPM fluid-coupled soft-block Schiller–Naumann error (%) | `0.08438762003685638` | same run and test | verified |
| R55 | MPM fluid-coupled soft-block relative mass drift | `1.6176895428196529e-15` | same run and test | verified |
| R56 | `physis check` thermal_phases_2d reports ok items | `12` | `physis check examples/thermal_phases_2d.phys`; `docs_snippets.rs::documented_check_commands_match_cli` | verified |
| R57 | language-feature conduction steps | `3` | `physis run examples/thermal_phases_2d.phys --backend cpu`; `docs_snippets.rs::phases_conduction_run_matches_docs` | verified |
| R58 | language-feature conduction final sphere mean (K) | `598.1600054702662` | same run and test | verified |
| R59 | language-feature conduction final water mean (K) | `293.15539664715544` | same run and test | verified |
| R60 | `physis check` thermal_phases_3d reports ok items | `12` | `physis check examples/thermal_phases_3d.phys`; `docs_snippets.rs::documented_check_commands_match_cli` | verified |
| R61 | 3D language-feature conduction steps | `2` | `physis run examples/thermal_phases_3d.phys --backend cpu`; `docs_snippets.rs::phases_conduction_3d_run_matches_docs` | verified |
| R62 | 3D language-feature conduction final sphere mean (K) | `598.3089873403553` | same run and test | verified |
| R63 | 3D language-feature conduction final water mean (K) | `293.1622655395616` | same run and test | verified |

## docs/benchmarks.md

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| B01 | `advection_2d_order` baseline | `1.9498` | `cargo run -p xtask -- bench` (and `physis-discir` `advection` test prints 1.950) | verified |
| B02 | `advection_3d_order` baseline | `1.8821` | `cargo run -p xtask -- bench` | verified |
| B03 | `hot_sphere_energy_drift` baseline | `0.0` | `xtask bench` and `physis-discir` `hot_sphere` test | verified |
| B04 | `tissue_oxygen_drift` baseline | `2.764e-16` | `xtask bench`; current `2.76395857387148e-16` | verified |
| B05 | `mpm_wave_speed_error` baseline | `-1.373e-3` | `xtask bench` and `physis-mpm` `wave_speed` test | verified |
| B06 | `ssa_diffusion_length` baseline | `3.0029` | `xtask bench` (3.002936) and `physis-reaction` `spatial` test (3.003) | verified |
| B07 | `gpu_f32_throughput` baseline | `8.436e9` | `xtask bench --release`; debug bench skips; current release example measures 2.77e9 | excluded |
| B08 | Order band ±0.2 absolute | `0.2` | `xtask/src/main.rs` `ORDER_BAND`; `xtask bench --check` | verified |
| B09 | Drift band 10× baseline with floor 1e-12 | `1e-12` | `xtask/src/main.rs` `DRIFT_FACTOR`, `DRIFT_FLOOR` | verified |
| B10 | GPU throughput band ±30% | `0.30` | `xtask/src/main.rs` `THROUGHPUT_BAND` | verified |
| B11 | MPM wave-speed band ±0.01 absolute | `0.01` | `xtask/src/main.rs` `MPM_ERROR_BAND` | verified |
| B12 | SSA diffusion-length band ±10% | `0.10` | `xtask/src/main.rs` `SSA_LENGTH_BAND` | verified |
| B13 | Acceptance drift bounds 1e-9 / 1e-6 | `1e-9` | `physis-cli` acceptance and `physis-gpu` tests assert these | verified |
| B14 | MPM/SSA acceptance bands 5% / 10% | `5` | `physis-mpm` `wave_speed` and `physis-reaction` `spatial` tests | verified |
| B15 | GPU benchmark protocol 512×512, 100 iterations, 5 warm-up | `512` | `throughput` example and `crates/physis-gpu/examples/throughput.rs` constants | verified |
| B16 | Baseline commit and date | `3021334` | `docs/benchmarks.json` records commit `3021334088ebc56abb086fe30010be30c3dffaa2` (and `docs/dashboard.md` shows it), measured 2026-12-31 on the changes that followed it | verified |
| B17 | `pressure_3d_warm_iterations` baseline | `7.0` | `cargo run -p xtask -- bench`; `physis-discir` `flow3d_pressure` test | verified |
| B18 | `cavity_2d_ghia_error` baseline | `0.0355` | `cargo run -p xtask -- bench`; `physis-discir` `flow3d_cavity` test | verified |
| B19 | `conjugate_3d_temperature_error` baseline | `3.701e-3` | `cargo run -p xtask -- bench`; `physis-discir` `conjugate3d` test | verified |
| B20 | `mms_coupled_velocity_order` baseline | `1.9074` | `cargo run -p xtask -- bench`; `physis-discir` `mms_coupled` test | verified |
| B21 | `tau_leap_accuracy` baseline | `6.674e-4` | `cargo run -p xtask -- bench`; `physis-reaction` `spatial3d_tau` test | verified |
| B22 | `tau_leap_speedup` baseline 4.22× | `4.22` | `xtask bench --release`; skipped in debug builds, timing-dependent | excluded |
| B23 | `coupled3d_gpu_throughput` baseline 32³ | `5.050e7` | `xtask bench --release`; skipped in debug builds, timing-dependent | excluded |
| B24 | 3D coupled throughput band ±30% | `0.30` | `xtask/src/main.rs` `THROUGHPUT_BAND`; `xtask bench --check` | verified |
| B25 | 2D tiled and adaptive GPU wall clocks at 512²: dense CPU 0.066 s, dense GPU 0.039 s, tiled GPU 0.040 s, adaptive GPU 0.310 s, adaptive CPU 0.375 s | `0.066` | timing-dependent measurement (`physis run examples/conduction_2d.phys --grid 512 --steps 3 ...`, release, best of three); the guard `docs_snippets.rs::gpu_tiled_and_adaptive_benchmark_layouts_match_cli` pins the 16-brick/6-dispatch tiled and 4156-brick/20-split adaptive layouts | excluded |
| B26 | 3D tiled and adaptive GPU wall clocks at 80³: dense CPU 0.166 s, dense GPU 0.060 s, tiled GPU 0.061 s, adaptive GPU 0.115 s, adaptive CPU 0.055 s | `0.166` | same timing-dependent measurement (`physis run examples/hot_sphere_3d.phys --steps 2 ...`, release, best of three); the guard pins the 8-brick/5-dispatch tiled and 1056-brick/8-split adaptive layouts | excluded |

## ADR 0006: GPU compute model

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| G01 | Pinned wgpu version | `31.0.1` | `Cargo.toml` (`wgpu = "=31.0.1"`) | verified |
| G02 | Benchmark grid and protocol: 512×512, 100 iterations after 5 warm-up | `512` | `throughput` example output | verified |
| G03 | Release wall time for 100 iterations (s) | `0.0095-0.0105` | `throughput` example; current `0.009454` on this run | excluded |
| G04 | Plain f32 throughput (cells/s) and four-run spread | `2.6e9` | `throughput` example; current `2.773e9` | excluded |
| G05 | CPU vs GPU after 50 steps, 128×128, max relative error | `3.9e-7` | `cargo test -p physis-gpu --test metal_stencil -- --nocapture` (prints 3.940e-7) | verified |
| G06 | CPU vs GPU after 105 steps, 512×512, max relative error | `2.3e-6` | `throughput` example (prints 2.341e-6) | verified |
| G07 | Adapter limits 4095 MiB and 65535 workgroups per axis | `4095` | `throughput` example output | verified |
| G08 | Workgroup size 8×8 (64 invocations) | `64` | WGSL source `src/kernel.wgsl`; `xtask` GPU fixture | verified |
| G09 | Double-single throughput range and relative cost | `1.30-1.56` | `throughput` example; current `2.215e9`, `1.25x` | excluded |
| G10 | Double-single error, 512×512, 500 steps | `1.26e-13` | `throughput` example (prints 1.263e-13) | verified |
| G11 | Double-single conserved-mass drift, 5000 steps | `2.81e-14` | `throughput` example (2.813e-14) | verified |
| G12 | Plain f32 conserved-mass drift, 5000 steps | `4.36e-6` | `throughput` example (4.358e-6) | verified |
| G13 | Dispatches per local step before and after batching | `9` | source `transport.rs` / `transport_stage.wgsl`; no test counts dispatches | unguarded |
| G14 | Host submissions and passes for 200 steps before/after | `200` | benchmark narrative; no automated fixture | unguarded |
| G15 | Before/after wall-time table (0.217→0.0779 s etc.) | `0.0779` | `transport_throughput` example, timing dependent | excluded |
| G16 | Hot-disk cell split 12.85k fine / 249.3k coarse at 512² | `12.85k` | benchmark narrative; no fixture asserts the counts | unguarded |
| G17 | Transport census drift, 256², 5000 steps | `1.838e-12` | no test runs that 256²/5000-step census fixture | unguarded |
| G18 | Transport vs f64 CPU, 500 steps, 48² | `1.537e-14` | `physis-gpu` `transport` test prints 1.537e-14 | verified |
| G19 | Transport vs f64 CPU, 200 steps, mixed bucket, 32² | `2.211e-14` | `physis-gpu` `transport` test prints 2.211e-14 | verified |
| G20 | DS stencil vs f64 CPU, 500 steps, 512² | `1.263e-13` | `throughput` example (prints 1.263e-13) | verified |
| G21 | DS stencil drift, 5000 steps, 256² | `2.813e-14` | `throughput` example (prints 2.813e-14) | verified |
| G22 | `xtask bench` measured GPU throughput vs saved baseline | `8.80e9` | hardware dependent; release `throughput` example | excluded |
| G23 | Knuth `two_sum` residual is zero for 321 of 512 pairs | `321` | `ds_precision` test asserts exactness but does not print the pair count | unguarded |
| G24 | Compensated primitives exact for 512 of 512 pairs | `512` | `cargo test -p physis-gpu --test ds_precision -- --nocapture` (`wgsl_double_single_primitives_are_exact`) | verified |
| G25 | Dispatch cap ~524,280 cells per axis and ~1.07B cells per buffer | `524280` | arithmetic from verified limits (65535×8; 4095 MiB / 4 B) | verified |
| G26 | Double-single is 1.3–1.6× slower at 512² | `1.3` | `throughput` example; current `1.25x` | excluded |
| G27 | Census readback is 8×13.2 MB at 1280² | `13.2` | derived from 1280² haloed f32 pair and `CENSUS_BUCKETS = 8` | verified |
| G28 | Coupled thermal-step throughput 46× / 80× at 512² / 1280² | `46` | `cargo run --release -p physis-gpu --example coupled_throughput`; thermal step alone, library-level, not an end-to-end CLI speed-up | excluded |
| G29 | Device pressure projection threshold: device at ≥ 65,536 cells (256×256), host below | `65536` | `DEVICE_PROJECTION_MIN_CELLS` in `crates/physis-cli/src/gpu.rs`; a 256² run prints `note: the coupled pressure projection runs on the device (65536 cells, at or above the 65536 cell threshold)` and the 80² run prints the host note; `acceptance.rs::gpu_device_projection_matches_the_cpu_at_256` | verified |
| G30 | Device momentum path end-to-end speed-up vs mixed path (release, `--steps 2`): 7.9× at 256², 59× at 512²; CPU vs GPU 6.2× / 59× | `7.9` | timing-dependent measurement against the device-thermal/host-prediction-and-projection path and the CPU backend | excluded |
| G31 | Device momentum path at 80² is dispatch-bound and 1.8× slower than the host path | `1.8` | timing-dependent measurement | excluded |
| G32 | 3D CPU pressure multigrid cuts the 64³ cold iteration count to 16 (from 563) | `16` | `cargo test -p physis-discir --test flow3d_pressure -- --nocapture` prints `cold 16` | verified |
| G33 | 3D GPU V-cycle: 24³ takes 16 V-cycles against 192 Jacobi-only iterations | `16` | `cargo test -p physis-gpu --test projection3d_coarse -- --nocapture` | verified |
| G34 | 3D GPU V-cycle at 64³: 16 cold vs 512 Jacobi-only (32× fewer) | `32` | ADR 0006 measured table; iteration counts deterministic on the fixture | verified |

## ADR 0007: Sparse space IR

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| S01 | Brick sizes 8×8, 16×16, 32×32; default 3 levels cover 64×64 with 4 roots | `8` | `physis-space` `hierarchy` tests and `Space::new` | verified |
| S02 | Mixed-bucket relative mass drift, 64×64, 40 intervals | `2.955e-15` | `cargo test -p physis-space --test conservation -- --nocapture` prints `mixed-bucket relative mass drift: 2.955e-15` | verified |
| S03 | Drift below 1e-12 for all-fine, all-coarse and three intermediate thresholds | `1e-12` | `conservation_is_independent_of_bucketing` asserts it | verified |
| S04 | Random 3-level vs all-level-0 layouts bitwise identical | `0.0` | `mixed_hierarchy_matches_a_level_zero_only_run` asserts exact equality | verified |
| S05 | Sleep/wake 64×8 run: 188 intervals, 225 skipped, 95 sleeps, 95 wakes | `188` | `cargo test -p physis-space --test sleep_wake -- --nocapture` prints `sleep/wake run: 188 intervals, 225 skipped, 95 sleeps, 95 wakes`; pinned in `scripts/check-claims.sh` | verified |
| S06 | Sleep/wake final mass against 16, relative drift 2.220e-16 | `2.220e-16` | same test prints relative drift `2.220e-16`; pinned in `scripts/check-claims.sh` | verified |
| S07 | Memory accounting 10 tiles / 33 KB hierarchical vs 64 tiles / 37 KB flat | `10` | `cargo test -p physis-space --test hierarchy -- --nocapture` prints `memory accounting: 10 tiles / 33 KB hierarchical vs 64 tiles / 37 KB flat` | verified |
| S08 | 3D octree refine run: 18 splits, 9 merges, relative drift 1.453e-15, error gain 1.37× | `18` | `cargo test -p physis-space --test refine3d -- --nocapture` prints the split/merge and error lines | verified |

## ADR 0008: Reaction kinetics

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| K01 | First-order decay relative error, 74 accepted steps, 0 rejected | `1.04e-12` | `cargo test -p physis-reaction --lib` (`first_order_decay_matches_exp_inside_1e_6_relative`); bound 1e-6 | verified |
| K02 | Reversible equilibrium `B/A = 4`, relative error 0, 328 steps | `4` | `reversible_system_reaches_k1_over_k2_inside_1e_3`; bound 1e-3 | verified |
| K03 | Michaelis–Menten at 100·Km: rate 1.188118811881, relative error 9.901e-3 | `9.901e-3` | `michaelis_menten_saturates_within_1_percent_at_100km_and_km`; bound 1% | verified |
| K04 | Michaelis–Menten at Km: rate 0.6, relative error 0 | `0.6` | same test; bound 1% | verified |
| K05 | SSA stationary mean 28.039421 vs 28; deviation 0.0394 vs 3 SE 0.282; 33,572 events | `28.039421` | `ssa_reversible_stationary_mean_within_3_se_and_variance_within_10_percent`; bound 3 SE | verified |
| K06 | SSA stationary variance 8.4851 vs 8.4, relative error 1.01% | `8.4851` | same test; bound 10% | verified |
| K07 | Tau-leap vs SSA mean 316.24 vs 316.68, relative difference 1.39e-3, analytic 316.74 | `316.24` | `tau_leap_and_ssa_agree_on_mean_within_5_percent`; bound 5% | verified |
| K08 | Hybrid bridge count 10520 → 10520 across a region switch (19 steps, 242 events) | `10520` | `bridge_conserves_total_molecules_exactly_across_region_switch` asserts exact conservation | verified |
| K09 | SSA/ensemble/hybrid costs 5 ms, 11.5 ms, 1 ms | `5 ms` | timing only; no deterministic fixture | excluded |
| K10 | Hybrid stochastic-cell threshold defaults to 64 | `64` | `bridge.rs` default and tests | verified |
| K11 | Gas constant 8.31446261815324 J/(mol K) | `8.31446261815324` | `rate.rs` constant used by Arrhenius tests | verified |
| K12 | RNG golden vectors pin the first eight outputs | `8` | `physis-reaction` `rng` golden-vector test | verified |
| K13 | Diffusion CFL dt ≤ dx²/(2D); wall limit dt ≤ dx/(2p) | `2` | `bridge` CFL tests (`sealed_diffusion_conserves_total_and_cfl_is_enforced`) | verified |
| K14 | 3D tissue slab tau-leap mean O2 188.27 vs exact SSA 188.05 and continuum 188.40 (0.07% / 0.19%) | `188.27` | `cargo test -p physis-reaction --test spatial3d_tau -- --nocapture` | verified |

## ADR 0009: Double-single precision

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| D01 | Plain f32 error, 512×512, 105 steps | `2.34e-6` | `throughput` example prints 2.341e-6 | verified |
| D02 | Plain f32 error, 512×512, 500 steps | `6.03e-6` | no 512² 500-step plain-f32 fixture in the tree | unguarded |
| D03 | Plain f32 drift, 5000 steps | `4.36e-6` | `throughput` example prints 4.358e-6 | verified |
| D04 | Acceptance target drift 1e-9 and throughput within 4× | `1e-9` | `ds_precision` tests assert <1e-9; `throughput` example measures 1.25× | verified |
| D05 | Double-single primitives match the table (Dekker residual 8.1e-9, 512/512 exact) | `512` | `phantom` note; `ds_precision` asserts exactness for the 512 pairs | verified |
| D06 | Double-single carries 45–48 bits of mantissa | `45` | documentation claim; no test measures the mantissa width | unguarded |
| D07 | Without renormalisation 500-step error ~1.2e-11 instead of ~1.3e-13 | `1.2e-11` | not exposed as a test or example switch | unguarded |
| D08 | Throughput 2.64–2.94e9 (f32) and 1.78–2.06e9 (DS) | `2.64e9` | `throughput` example; current 2.773e9 / 2.215e9 | excluded |
| D09 | Double-single relative cost 1.30–1.56× | `1.30` | `throughput` example; current 1.25× | excluded |
| D10 | Max relative error, 512×512, 500 steps | `1.26e-13` | `throughput` example prints 1.263e-13 | verified |
| D11 | Max relative error, 128×128, 500 steps | `1.42e-14` | `cargo test -p physis-gpu --test ds_precision -- --nocapture` prints 1.419e-14 | verified |
| D12 | Conserved-mass drift, 256×256, 5000 steps, buckets of 500 | `2.81e-14` | `throughput` example prints 2.813e-14 | verified |
| D13 | State per cell 4 B (f32) vs 8 B (double-single) | `4` | field types and `throughput` protocol (no numeric assertion) | verified |
| D14 | Dispatches per step 1 (f32) vs 2 (DS) | `1` | source and `throughput` example | verified |
| D15 | 1.26e-13 is 7,900× inside the 1e-9 target | `7900` | arithmetic: 1e-9 / 1.26e-13 | verified |
| D16 | 2.81e-14 is 35,000× inside the 1e-9 target | `35000` | arithmetic: 1e-9 / 2.81e-14 | verified |
| D17 | Acceptance error after 500 steps measured 1.26e-13 | `1.26e-13` | `throughput` example | verified |
| D18 | Plain `(a - s) + b` residual is zero for 321 of 512 random pairs | `321` | `ds_precision` does not print the failing-pair count | unguarded |
| D19 | Fused fma form exact for 512 of 512 pairs | `512` | `ds_precision` `wgsl_double_single_primitives_are_exact` | verified |

## ADR 0010: Renormalisation

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| P01 | Cell problem solved to relative residual 1e-14 | `1e-14` | `physis-scale` CG tolerance constant and tests | verified |
| P02 | Parallel laminate Kxx equals arithmetic mean | `0` | `parallel_layers_reproduce_the_arithmetic_mean_exactly`; bound 1e-10 | verified |
| P03 | Parallel laminate Kyy error vs harmonic mean | `1.11e-15` | `cargo test -p physis-scale --test upscale -- --nocapture` prints `parallel laminate Kyy vs harmonic mean: 1.110e-15` | verified |
| P04 | Series laminate Kxx error vs harmonic mean | `1.25e-15` | `cargo test -p physis-scale --test upscale -- --nocapture` prints `series laminate Kxx vs harmonic mean: 1.249e-15` | verified |
| P05 | Series laminate Kyy equals arithmetic mean | `0` | same test, bound 1e-10 | verified |
| P06 | Lognormal fields: margin 8.0e-2, asymmetry ≤7.3e-16, flux residual ≤3.7e-16 | `8.0e-2` | `lognormal_effective_values_stay_inside_the_bounds` asserts bounds, not these figures | unguarded |
| P07 | Uniform medium coarse solve pointwise <1e-9, L2 <1e-10 | `1e-9` | `coarse_solve_is_exact_for_a_uniform_medium` | verified |
| P08 | L2 vs fine solution, H/l = 4 | `3.015e-2` | `physis-scale` `coarse` test prints 3.0151e-2 | verified |
| P09 | L2 vs fine solution, H/l = 16 | `1.236e-2` | same test prints 1.2360e-2 | verified |
| P10 | Coarse mesh ratio 4→16 error 6.79e-3 → 4.86e-2 | `6.79e-3` | `grid_ratio_trade_off_is_measured_not_hidden` prints both | verified |
| P11 | Zoom 64 cells, ratio 8, 43 rounds, 2752 patch solves, continuity 4.665e-14 | `2752` | `physis-scale` `zoom` test prints 43 rounds, 2752 steps, continuity 4.665e-14 | verified |
| P12 | Zoom ratio 16, 768 steps, 3.44% difference, L2 1.223e-1 → 1.016e-1 | `768` | `zoom_changes_the_answer_by_more_than_one_percent` prints all three (relative difference 3.440e-2) | verified |
| P13 | Zoom ratio 16 continuity 3.668e-14 | `3.668e-14` | `cargo test -p physis-scale --test zoom -- --nocapture` prints ratio-16 continuity `3.668e-14`; pinned in `scripts/check-claims.sh` | verified |
| P14 | Uniform block retires in 1 step with zero sub-grid gradient | `1` | `smooth_cells_retire_to_their_effective_coefficient` prints step 1, subgrid 0.00e0 | verified |
| P15 | Channel block stays zoomed after 35 steps | `35` | `cargo test -p physis-scale --test zoom -- --nocapture` prints `cell (2, 1): retired false, steps 35` | verified |
| P16 | Flux mismatch mean 3.016e-1, worst 6.247e-1 at ratio 8 | `3.016e-1` | `zoom_exchange_is_flux_continuous_and_counted` prints 3.016e-1 / 6.247e-1 | verified |
| P17 | Upscaled tensor reproduces mean fine flux: worst `abs(K e_i - F_i) / abs(K)` residual 1.831e-15 | `1.831e-15` | `upscale` lognormal test prints `upscaled tensor worst flux residual: 1.831e-15` | verified |
| P18 | Zoom exchange residual flux change 4.665e-14 | `4.665e-14` | `zoom_exchange_is_flux_continuous_and_counted` prints ratio-8 continuity `4.665e-14` | verified |
| P19 | Global homogenised tensor 25× worse: 1.70e-1 vs 6.8e-3 at ratio 4 | `1.70e-1` | rejection note; no test reproduces the global-tensor comparison | unguarded |
| P20 | Zoom relaxation 0.5, tolerance 1e-12 | `0.5` | `zoom::ZoomConfig` defaults and tests | verified |
| P21 | 3D layered upscale reproduces the harmonic mean on the series axis to 2.359e-15 | `2.359e-15` | `cargo test -p physis-scale --test upscale3d -- --nocapture` | verified |
| P22 | 3D zoom: 8 cells, 42 rounds, 336 steps, continuity 4.348e-15 | `4.348e-15` | `cargo test -p physis-scale --test zoom3d -- --nocapture` | verified |

## ADR 0011: GPU run

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| H01 | `physis run examples/hot_sphere_2d.phys --backend gpu`: coupled run reports the GPU backend | `598.9964179614581` | `physis run examples/hot_sphere_2d.phys --backend gpu` prints 80×80, 51 steps, `backend: gpu (metal)`, the note that 6400 cells is below the 65536-cell threshold so the pressure projection stays on the host, sphere 598.9964179614581 K / water 293.1517366517497 K, energy drift 1.9073486328125e-6 J (relative 3.8889967949484136e-16), plume peak 0.000792400559819552 m/s; pinned in `docs_snippets.rs::gpu_coupled_run_outputs_match_cli` (skips without an adapter) | verified |
| H02 | GPU vs CPU relative difference, sphere and water (80², both host projection) | `2.1e-14` | `physis run examples/hot_sphere_2d.phys --backend gpu` vs `--backend cpu` gives 2.11e-14 (sphere) and 3.88e-16 (water); `acceptance.rs` bounds both at 1e-6; both runs use the host projection at 80² | verified |
| H03 | GPU energy drift relative (coupled 80×80 run) | `3.8889967949484136e-16` | `cargo test -p physis-cli --test acceptance gpu_backend_runs_the_example_and_agrees_with_the_cpu -- --nocapture` prints `GPU energy drift relative: 3.889e-16` | verified |
| H04 | Wall clocks CPU 0.0070–0.0151 s, GPU 0.0309–0.0369 s | `0.0070-0.0151` | timing dependent | excluded |
| H05 | Grid scaling table: 320/12, 640/48, 1280/192 steps and 102k/410k/1.64M cells | `320` | requires the old conduction-only copy, not a repo fixture | unguarded |
| H06 | GPU speed-ups 2.3×, ~14×, ~27× | `2.3` | timing dependent, old fixture | excluded |
| H07 | Agreement 9e-10 / 3e-12 and drift 1.94e-16 / 5.8e-16 at 640/1280 | `9e-10` | no fixture | unguarded |
| H08 | Readback table: 175 KB/3/0.53 MB/48 B; 3.3 MB/8/26 MB/0.8 KB; 13.2 MB/8/105 MB/3 KB | `175` | arithmetic from grid and `CENSUS_BUCKETS = 8`; no fixture | unguarded |
| H09 | Explicit GPU without an adapter exits 3 | `3` | `acceptance.rs::auto_falls_back_to_the_cpu_and_explicit_gpu_requires_an_adapter` (skips when an adapter exists) | verified |

## ADR 0012: Field export

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| I01 | `hotspot.vti` (64×64 Float64) size | `33282` | `cargo test -p physis-io --test export -- --nocapture` | verified |
| I02 | `hotspot-64.png` size | `16516` | same test | verified |
| I03 | `hotspot-512.png` size | `1049236` | same test | verified |
| I04 | `frame-64³.vti` size | `2097683` | same test | verified |
| I05 | `series.pvd` (10 frames) size | `839` | same test | verified |
| I06 | 10-frame series total size | `20977669` | same test | verified |
| I07 | `velocity-64³.vti` size | `8389290` | same test | verified |
| I08 | Stored-deflate block overhead 0.008% | `0.008` | arithmetic: 5 bytes per 65535-byte block | verified |

## ADR 0013: Material point method

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| M01 | Free fall relative error vs analytic parabola, 50 steps | `2.3e-12` | `cargo test -p physis-mpm --test free_fall -- --nocapture` prints 2.261e-12 | verified |
| M02 | Free-fall distance travelled | `1.94e-2` | same test prints 1.943563e-2 m | verified |
| M03 | Bar wave-speed relative error (fraction) | `-0.0014` | `cargo test -p physis-mpm --test wave_speed -- --nocapture` prints -0.0014 | verified |
| M04 | Mass transfer bit-identical (40 steps, 400 particles; 20 steps with walls) | `0` | `cargo test -p physis-mpm --test mass -- --nocapture` prints worst node gap 0.000e0 | verified |
| M05 | Undamped vibration energy drift, 200 steps (leapfrog shadow energy) | `0.579` | `cargo test -p physis-mpm --test energy -- --nocapture` prints `drift 0.579%` | verified |
| M06 | Half step drift 0.414% (0.165 pp gain) | `0.414` | same test prints `half dt: 0.414%` | verified |
| M07 | Halving dx drift 0.095% (0.484 pp gain) | `0.095` | same test prints `double cells: 0.095%` | verified |
| M08 | PIC energy drift over the same 200 steps | `64.0` | same test prints `PIC drift 64.059%` | verified |
| M09 | Free-fall deformation stays within 1e-9 of identity | `1e-9` | `free_fall` test asserts this | verified |
| M10 | Dilatational speed 12.67 m/s, 26.7% away | `12.67` | `wave_speed` test prints 12.6686 and 26.7% | verified |
| M11 | Particle count (2 vs 4 per cell) leaves drift essentially unchanged: 0.885% vs 0.884% | `0.885` | older measurement under the previous instantaneous-energy convention; not retested under the shadow-energy convention (no test varies particle count) | unguarded |
| M12 | Cubic B-spline would cost ~2.4× the stencil work | `2.4` | `cargo test -p physis-mpm --test mass -- --nocapture` prints `cubic B-spline stencil work: 2.370x the quadratic stencil (64 vs 27 nodes)` | verified |
| M13 | 3D z-bar J2 yield stress | `1000.001` | `cargo test -p physis-mpm --test material_3d -- --nocapture` prints `first yield at τ_zz 1000.001 Pa` | verified |
| M14 | 3D z-bar damage dissipated energy vs fracture budget | `6.1309e-3` | same test prints `dissipation 6.1309e-3 J vs G_c*A 5.7600e-3 J` | verified |

## ADR 0014: Learned surrogates

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| Q01 | Training loss first→last: 3.469e-6 → 8.835e-10 | `3.469e-6` | `cargo test -p physis-surrogate --test acceptance -- --nocapture` | verified |
| Q02 | Last gradient norm | `1.9e-6` | same test prints 1.91e-6 | verified |
| Q03 | Training iterations and learning rate: 15,000 at 20 | `15000` | same test prints 15000; config source | verified |
| Q04 | Parameters 49 and band k ≤ 6 | `49` | `SpectralOperator` and acceptance test | verified |
| Q05 | Max gap vs analytic symbol | `1.29e-2` | acceptance test prints 1.289e-2 | verified |
| Q06 | Held-out per-step relative L2 mean | `3.0e-5` | acceptance test prints 3.012e-5 | verified |
| Q07 | Held-out per-step relative L2 worst | `3.6e-5` | acceptance test prints 3.576e-5 | verified |
| Q08 | Worst relative to step size | `1.6e-2` | acceptance test prints 1.595e-2 | verified |
| Q09 | Identity baseline worst | `2.2e-3` | acceptance test prints 2.242e-3 | verified |
| Q10 | Trained operator is 60× better than identity | `60` | arithmetic: 2.242e-3 / 3.576e-5 ≈ 63 | verified |
| Q11 | Envelope: modes 2/4/6/7/8/10/12 give 9.4e-7, 9.4e-7, 2.3e-5, 1.1e-2, 1.2e-2, 1.4e-2, 1.1e-2 | `9.4e-7` | acceptance test prints all seven | verified |
| Q12 | Initial conservation defect on the first step | `-9.8e-4` | `cargo test -p physis-surrogate --test acceptance -- --nocapture` prints `first-step conservation defect: -9.766e-4` | verified |
| Q13 | 200-step max ratio 0.9965; final 1.168 vs initial 1.374 | `0.9965` | acceptance test prints 0.996495, 1.168185, 1.373562 | verified |
| Q14 | Worst correction magnitude | `2.2e-4` | acceptance test prints 2.189e-4% | verified |
| Q15 | Worst field re-sum residue | `6.3e-14` | acceptance test prints 6.273e-14 | verified |
| Q16 | 200-step trajectory vs solver relative L2 | `3.6e-11` | acceptance test prints 3.628e-11 | verified |
| Q17 | Training cost 1.32 s debug / 91 ms release | `1.32` | acceptance test prints 1.33 s debug; timing dependent | excluded |
| Q18 | Surrogate vs FVM debug 1.99 vs 1.39 ms (1.44×), release 73.5 vs 80.5 µs | `1.99` | acceptance test prints 1.934 vs 1.389 ms (1.392×) | excluded |
| Q19 | Analytic gradient matches central differences to 2e-4 relative | `2e-4` | `physis-surrogate` `operator` test asserts 2e-4 | verified |
| Q20 | Multipliers clipped to ±(1 - 2^-20); tail energy ≤1%; amplitude [0.5, 1.5] | `1` | `operator` and `regime` tests | verified |
| Q21 | Rejected DFT alternative: 2.6% / 2.0% mean, 3.95% worst | `2.6` | rejection note; no test | unguarded |
| Q22 | 3D periodic surrogate worst held-out relative error over the velocity sweep | `2.054e-8` | `cargo test -p physis-surrogate --test three_d -- --nocapture` prints `worst 3D held-out error over the sweep: 2.054e-8` | verified |

## docs/architecture.md

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| A01 | Workspace tests listed by `--list` | `2878` | `--list` counts 2878 tests (2823 library/integration + 55 doctests; two ignored → 2876 non-ignored); refreshed after the review fixes | verified |
| A02 | Coupled hot-sphere grid 80×80 with 0.025 m cells | `80` | `docs_snippets.rs::architecture_outputs_match_cli` | verified |
| A03 | Coupled result: 598.9964179614548 / 293.15173665174956 K, 51 steps, max CFL 0.015790723687658725, zero drift | `598.9964179614548` | same test prints the full block | verified |
| A04 | Plume peak 0.0007924005598230721 at 0.75 R; column mean 0.00015403032286222552 over 48 cells; edge -0.00011259876702626804 | `0.0007924005598230721` | same test and `acceptance` prints | verified |
| A05 | Pressure CG mean 133.1764705882353, max 146; max div 1.7252231544404029e-15 | `133.1764705882353` | `architecture_outputs_match_cli` | verified |
| A06 | Conduction-only grid 160×160 with 0.0125 m cells | `160` | requires the momentum-free copy, not a repo fixture | unguarded |
| A07 | Conduction-only GPU residual 9.5367431640625e-7 J, relative 1.9442298694112165e-16 after 2 steps | `9.5367431640625e-7` | no repo fixture runs that copy | unguarded |
| A08 | 3D grid 80×80×80 with 0.025 m cells | `80` | `architecture_outputs_match_cli` (3D block) | verified |
| A09 | 3D result 598.3089873403553 / 293.15009736380546 K, 2 steps, max CFL 0.5, zero drift | `598.3089873403553` | same test | verified |
| A10 | Tissue run 31×31, 171 steps, 3942 warm-up, supplied 1.4942020171648122e-9, consumed 1.4942019373283121e-9, wall flux 7.47101008582406e-8 mol/(m² s) | `31` | `architecture_outputs_match_cli` (reaction block) | verified |
| A11 | Penetration depth 2.6406140421257493e-4 m vs analytic 2.5819888974716116e-4 m | `2.6406140421257493e-4` | same test | verified |
| A12 | Metal stencil throughput 2.6e9 at 512², 100 iterations | `2.6e9` | ADR 0006 measurement; hardware dependent | excluded |
| A13 | Double-single overhead 1.30–1.56× at about 1e-13 | `1e-13` | accuracy verified (1.263e-13); ratio hardware dependent | excluded |
| A14 | Census buckets: 8 readbacks per run | `8` | `crates/physis-cli/src/gpu.rs` `CENSUS_BUCKETS` | verified |
| A15 | Fourteen crates: 12 libraries + CLI + xtask | `14` | `Cargo.toml` has 21 crate directories under `crates/` plus `xtask` = 22 workspace members (README.md Crates section); 14 is stale | stale |
| A16 | Three libraries never execute on `physis run` | `3` | architecture table lists six libraries off the run path: `physis-ffi`, `physis-mesh`, `physis-materials`, `physis-blocks`, `physis-validation`, `physis-distributed`; 3 is stale | stale |
| A17 | Body cells across: 4 (flow), 8 (conduction 2D), 4 (3D) | `4` | `lower.rs` constants and resulting grids | verified |
| A18 | Pressure CG relative residual 1e-12 | `1e-12` | `simulate.rs` solver tolerance | verified |
| A19 | First 3D step 4.4519675925925934 s | `4.4519675925925934` | not in the docs-snippet block; no test prints it | unguarded |
| A20 | O2 wall flux through the capillary wall | `7.47101008582406e-8` | `physis run examples/tissue_oxygen_2d.phys --backend cpu` prints `O2 wall flux: 7.47101008582406e-8 mol/(m² s)`; pinned in `docs_snippets.rs::architecture_outputs_match_cli` (reaction block) | verified |
| A21 | Tiled conduction run: 128×128, 3 steps, 16 bricks, 30 skipped brick-steps, zero energy drift | `16` | `physis run examples/conduction_2d.phys --tiles 4 4 --backend cpu`; pinned in `docs_snippets.rs::tiled_conduction_run_matches_cli` | verified |
| A22 | Reaction diffusion threshold: device at ≥ 65,536 cells, host note at 961 cells | `65536` | `physis run examples/tissue_oxygen_2d.phys --backend gpu` prints the host note, `--grid 256 --backend gpu` prints the device note; `docs_snippets.rs::documented_run_flags_match_cli` | verified |
| A23 | Reaction GPU 256² result: 196,864 warm-up + 11,651 steps, 8.8 s vs 977 s (≈111×; earlier clean 655 s baseline ≈74×), agreement 2.6e-8 | `8.8` | `physis run examples/tissue_oxygen_2d.phys --grid 256 --backend cpu/gpu` (release); timing-dependent | excluded |
| A24 | 3D conduction GPU result: `backend: gpu (metal)`, 598.3089873403551 K sphere, 293.15009736380557 K water, energy drift 3.814697265625e-6 J (relative 3.8952375049298194e-16) | `598.3089873403551` | `physis run examples/hot_sphere_3d.phys --backend gpu`; pinned in `docs_snippets.rs::gpu_3d_thermal_run_outputs_match_cli` (skips without an adapter) | verified |
| A25 | 3D GPU speed at 96³: 0.089 s GPU against 0.301 s CPU (3.4×); 48³ is dispatch-bound at 0.038 s GPU against 0.021 s CPU | `0.089` | `physis run examples/hot_sphere_3d.phys --grid 96/48 --backend gpu/cpu` (release); timing-dependent | excluded |
| A26 | 3D coupled result at `--grid 32`: 32 steps, 599.5167872880277 K sphere, 293.15005434316697 K water, zero drift | `599.5167872880277` | `physis run examples/hot_sphere_3d.phys --grid 32 --backend cpu`; `docs_snippets.rs::quickstart_3d_run_report_matches_cli` | verified |
| A27 | 3D coupled GPU result at `--grid 32`: energy drift 3.814697265625e-6 (relative 3.895032077081651e-16) | `3.895032077081651e-16` | `physis run examples/hot_sphere_3d.phys --grid 32 --backend gpu`; `docs_snippets.rs::gpu_3d_thermal_run_outputs_match_cli` (skips without an adapter) | verified |
| A28 | 3D CPU pressure multigrid: 64³ cold 16 iterations, warm mean 11.0 | `16` | `physis-discir` `flow3d_pressure` prints `3D pressure n=64^3: cold 16, warm mean 11.0` | verified |
| A29 | 3D GPU V-cycle: 24³ takes 16 V-cycles against 192 Jacobi-only iterations | `16` | `cargo test -p physis-gpu --test projection3d_coarse -- --nocapture` | verified |
| A30 | Lid-driven cavity Re = 100: max u-profile error 0.00410 on 32×32 | `0.00410` | `cargo test -p physis-discir --test flow_cavity -- --nocapture` | verified |
| A31 | Lid-driven cavity Re = 100: 1924 steps to steady state on 32×32 | `1924` | same run | verified |
| A32 | 3D tissue O2 wall flux | `1.042542967594135e-7` | `physis run examples/tissue_oxygen_3d.phys --backend cpu`; `docs_snippets.rs::quickstart_3d_run_report_matches_cli` | verified |
| A33 | Adaptive conduction bricks | `268` | `physis run examples/conduction_2d.phys --amr --backend cpu`; `docs_snippets.rs::quickstart_3d_run_report_matches_cli` | verified |
| A34 | Adaptive conduction splits | `4` | same run and test | verified |
| A35 | Adaptive conduction relative energy drift | `0.0` | same run and test | verified |
| A36 | 2D 512² tiled GPU layout: 16 bricks (4×4 of 128×128), 6 dispatches per step | `16` | `physis run examples/conduction_2d.phys --grid 512 --steps 3 --tiles 4 4 --backend gpu`; pinned in `docs_snippets.rs::gpu_tiled_and_adaptive_benchmark_layouts_match_cli` (skips without an adapter) | verified |
| A37 | 2D 512² adaptive GPU layout: 4156 bricks (64×64 base, up to level 1), 20 splits, 0 merges, cells [260864, 5120] | `4156` | `physis run examples/conduction_2d.phys --grid 512 --steps 3 --amr --backend gpu`; same test | verified |
| A38 | 3D 80³ tiled GPU layout: 8 bricks (2×2×2 of 40×40×40), 5 dispatches per step | `8` | `physis run examples/hot_sphere_3d.phys --steps 2 --tiles 2 2 2 --backend gpu`; same test | verified |
| A39 | 3D 80³ adaptive GPU layout: 1056 bricks (10×10×10 base, up to level 1), 8 splits, 0 merges, cells [507904, 32768] | `1056` | `physis run examples/hot_sphere_3d.phys --steps 2 --amr --backend gpu`; same test | verified |
| A40 | 2D and 3D tiled/adaptive GPU wall clocks (the benchmarks table's timings) | `0.066` | timing-dependent measurement; see B25/B26 | excluded |

## TVD advection, the validation wave and `--spatial-tau`

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| T01 | 2D coupled manufactured solution mean velocity L2 order | `1.907` | `cargo test -p physis-discir --test mms_coupled -- --nocapture` prints `mean orders: velocity 1.907, temperature 1.972` | verified |
| T02 | 2D coupled manufactured solution mean temperature L2 order | `1.972` | same test | verified |
| T03 | 3D thermal manufactured solution mean temperature L2 order | `1.911` | `cargo test -p physis-discir --test mms_coupled3d -- --nocapture` prints `3D mean temperature order 1.911` | verified |
| T04 | 3D Rayleigh–Bénard interpolated critical Rayleigh number vs continuum 1707.762 | `1677.0` | `cargo test -p physis-discir --test rayleigh_benard3d -- --nocapture`; growth -1.39 at Ra=1500, +0.97 at Ra=1800 | verified |
| T05 | 3D lid-driven cavity 16³ mid-plane vs 2D max absolute Δu | `0.05109` | `cargo test -p physis-discir --test flow3d_cavity -- --nocapture` | verified |
| T06 | 3D lid-driven cavity 16³ 2D vs Ghia max absolute Δu | `0.03546` | same test | verified |
| T07 | 3D lid-driven cavity 16³ 3D vs Ghia max absolute Δu | `0.05406` | same test | verified |
| T08 | High-Re cavity Re = 400 steps on 32² | `3162` | `cargo test -p physis-discir --test flow_cavity_high_re -- --nocapture` | verified |
| T09 | High-Re cavity Re = 1000 steps on 32² | `4205` | same test | verified |
| T10 | High-Re cavity Re = 1000 max absolute Δu vs Ghia | `0.10615` | same test | verified |
| T11 | 3D natural convection 20³ steady Nusselt estimate (Churchill 6.21); 4.71 is printed, the test asserts only >2 and within 30% of Churchill | `4.71` | `cargo test -p physis-discir --test natural_convection3d -- --nocapture`; loose bound, see [C4 bounds](#assertion-strength-and-c4-bounds) | verified |
| T12 | 3D natural convection 20³ plume peak upward velocity; printed, only peak > mean and mean > 1e-2 are asserted | `0.3541` | same test prints `3.5409e-1`; mean 0.1882; loose bound, see [C4 bounds](#assertion-strength-and-c4-bounds) | verified |
| T13 | 3D MPM coupling settling sphere terminal velocity | `4.326728e-3` | `cargo test -p physis-mpm --test coupling3d -- --nocapture`; Stokes 4.360000e-3, Schiller–Naumann 4.320076e-3 | verified |
| T14 | 3D MPM coupling Schiller–Naumann sphere error | `0.15` | same test | verified |
| T15 | GPU coupled limiter: 50-step GPU vs CPU max relative difference | `1.588e-14` | `cargo test -p physis-gpu --test coupled_transport -- --nocapture` | verified |
| T16 | GPU coupled limiter: smooth-field 50-step max relative difference | `1.008e-14` | same test | verified |
| T17 | GPU coupled limiter: 500-step coupled energy drift | `7.641e-16` | same test | verified |
| T18 | `--spatial-tau` 3D tissue diffusion length (m) | `1.2933308728009722e-4` | `physis run examples/tissue_oxygen_3d.phys --spatial-tau --backend cpu`; pinned in `docs_snippets.rs` | verified |
| T19 | `--spatial-tau` 3D tissue diffusion-length error (%) | `2.65` | same run and test | verified |
| T20 | `--spatial-tau` 3D tissue O2 molecules before | `32623103845` | same run and test | verified |
| T21 | `--spatial-tau` 3D tissue O2 inflow through wall | `48864679926` | same run and test | verified |
| T22 | `--spatial-tau` 3D tissue O2 outflow through wall | `28980243113` | same run and test | verified |
| T23 | `--spatial-tau` 3D tissue O2 consumed by respiration | `19889825550` | same run and test | verified |
| T24 | `--spatial-tau` 3D tissue O2 molecules after | `32617715108` | same run and test | verified |

## Newest validation wave

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| V01 | 2D inflow/outflow Poiseuille mid-channel L2 error (%) | `0.0827` | `cargo test -p physis-discir --test inflow_outflow_channel -- --nocapture` prints `0.0827%` | verified |
| V02 | 2D channel outlet/inlet flux mismatch | `1.080e-13` | same test prints `relative mismatch=1.080e-13` | verified |
| V03 | 2D uniform inlet outlet profile error (%) | `0.160` | same test prints `x = 1.938: L2 error vs Poiseuille = 0.160%` | verified |
| V04 | Cylinder Re = 100 on 6 cells/D: peak Cd and St (test asserts the peak within 10% of the published 3.23 and St 0.20–0.31, not these digits) | `3.3937` | `cargo test -p physis-discir --test cylinder_drag -- --nocapture`; St `0.2797`; loose bound, see [C4 bounds](#assertion-strength-and-c4-bounds) | verified |
| V05 | Cylinder Re = 100 refined (12 cells/D): peak Cd and St (test is `#[ignore]`d by default; asserts the peak within 10% of the published 3.23 and St 0.28–0.32) | `3.51` | `cargo test --release -p physis-discir --test cylinder_drag -- --ignored --nocapture`; St `0.290` against the published peak `3.22`–`3.24` and `0.295`–`0.305`; not in the default suite/guard | verified |
| V25 | Cylinder Re = 100 converged (24 cells/D, half channel): peak Cd and St (test is `#[ignore]`d by default; asserts the peak within 2% of the published 3.23 and St 0.295–0.305) | `3.26` | same command; St `0.302`; not in the default suite/guard | verified |
| V06 | Cylinder Re = 200 on 6 cells/D: Cd and St (printed; test asserts bands Cd 1.5–3.5 / St 0.20–0.32) | `3.0640` | `cargo test -p physis-discir --test cylinder_drag -- --nocapture`; St `0.2926`; loose bound, see [C4 bounds](#assertion-strength-and-c4-bounds) | verified |
| V07 | Rayleigh–Bénard Ra = 5000 Nu vs Clever & Busse 2.112 (+1.3%) | `2.1393` | `cargo test -p physis-discir --test rayleigh_benard_finite_amplitude -- --nocapture` | verified |
| V08 | Rayleigh–Bénard Ra = 3000 Nu and rise to Ra = 5000 | `1.6772` | same test prints `+27.6%` | verified |
| V09 | 3D Taylor–Green mean order on 32×4×32, 64×4×64 and 128×4×128 grids with Δt proportional to Δx² | `1.885` | `cargo test -p physis-discir --test taylor_green3d_order -- --nocapture` | verified |
| V10 | 3D multigrid Poisson mean observed order | `2.001` | `cargo test -p physis-discir --test poisson3d_order -- --nocapture` | verified |
| V11 | de Vahl Davis cavity Ra = 1e3 Nu (benchmark 1.118) | `1.12012` | `cargo test -p physis-discir --test natural_convection_cavity -- --nocapture` | verified |
| V12 | de Vahl Davis cavity Ra = 1e4 Nu (benchmark 2.243) | `2.26813` | same test | verified |
| V13 | Conjugate convection Ra_D and 64² solid temperature drop | `1382` | `cargo test -p physis-discir --test conjugate_convection -- --nocapture`; drop `0.2838` | verified |
| V14 | 3D MPM resampling: particle axis 0.0298 → 0.0250 m and 54 splits | `0.0298` | `cargo test -p physis-mpm --test resample3d -- --nocapture` | verified |
| V15 | Coupled temporal order (velocity) | `1.101` | `cargo test -p physis-discir --test mms_temporal -- --nocapture`; temperature `1.042`/`1.081` | verified |
| V16 | Thermal Heun sub-step alone temporal order | `1.947` | same test prints orders `1.947` and `1.968` | verified |
| V17 | 3D square duct fine L2 error (%) and convergence ratio | `0.8920` | `cargo test -p physis-discir --test flow3d_duct -- --nocapture`; ratio `3.89` | verified |
| V18 | 3D inflow/outflow channel mid-channel L2 error (%) and flux mismatch | `0.4366` | `cargo test -p physis-discir --test flow3d_inflow -- --nocapture`; mismatch `1.55e-14` | verified |
| V19 | 3D SSA threshold sweep spread across 1/100/1000 (%) | `0.06` | `cargo test -p physis-reaction --test spatial3d_threshold -- --nocapture`; resolved continuum `0.79%` from pure SSA | verified |
| V20 | 3D GPU speed at 96³ (release) | `3.4` | `physis run examples/hot_sphere_3d.phys --grid 96 --backend gpu/cpu`; timing-dependent | excluded |
| V21 | 2D GPU speed-ups at 256² / 512² (release) | `5.3` | `physis run examples/hot_sphere_2d.phys --grid 256/512 --steps 2 --backend cpu/gpu`; timing-dependent | excluded |
| V22 | 3D unit-cube heat mode observed order and fine L2 error (only two grids, 16→32; asserted order 1.8–2.2) | `2.011` | `cargo test -p physis-discir --test heat3d_mode -- --nocapture`; fine error `5.961e-5`; bounded, see [C4 bounds](#assertion-strength-and-c4-bounds) | verified |
| V23 | Coupled 3D temporal order (velocity) | `1.047` | `cargo test -p physis-discir --test mms_temporal3d -- --nocapture`; temperature `1.035`/`1.077` | verified |
| V24 | 3D thermal Heun sub-step alone temporal order | `2.039` | same test prints orders `2.039` and `2.044` | verified |

## docs/domains.md: astrophysics and reacting flow (reviewed subset)

Added at the 2026-12-29 review for C4: these are the astro and reacting-flow
claims in `docs/domains.md` whose tests now assert the quoted precision
(Lane–Emden zeros/profile, heat-proxy drift) or a tight band around the
quoted agreement (Schwarzschild precession within 0.5%; flame ratio
0.75–0.90), rather than a loose band. Other quantitative claims in
`docs/domains.md` remain outside this audit (see the coverage note at the
top of this page).

| ID | Claim | Documented value | Reproduction | Status |
| --- | --- | --- | --- | --- |
| DOM01 | Lane–Emden n=1 first zero | `3.141592730427` | `cargo test -p physis-sim --lib astro -- --nocapture` prints `lane-emden n=1 first zero 3.141592730427`; test asserts relative error vs pi `< 1e-6` (measured 2.4e-8) | verified |
| DOM02 | Lane–Emden n=1 profile max relative error at xi=3 | `1.3157935817966024e-12` | same test prints `lane-emden n=1 at xi 3.000000 ... rel 1.3157935817966024e-12`; asserts `< 1e-9` at xi=1,2,3 | verified |
| DOM03 | Lane–Emden n=3 first zero | `6.8968486380` | same test prints `lane-emden n=3 first zero 6.8968486380`; asserts relative error vs 6.89684862 `< 1e-6` (measured 2.6e-9) | verified |
| DOM04 | Schwarzschild precession measured (rad/orbit) | `0.0104004288` | same test prints `schwarzschild precession measured 0.0104004288 rad/orbit expected 0.0103568989`; asserts relative error `< 0.005` | verified |
| DOM05 | Schwarzschild relative error vs first-order formula | `0.004203` | same test prints `rel_err 0.004203`; asserts `< 0.005` (0.42% measured) | verified |
| DOM06 | Reacting-flow inert heat-proxy drift over 100 steps | `1.455e-11` | `cargo test -p physis-sim --lib reacting_flow -- --nocapture` prints `1.4551915228366852e-11`; asserts `<= 1e-10` | verified |
| DOM07 | Reacting-flow flame speed (m/s) | `0.02768` | same test prints `measured flame speed 0.02768244543055232 m/s` against estimate `0.033396828616524224 m/s`; ratio asserted in 0.75–0.90 | verified |
| DOM08 | Reacting-flow flame speed / thermal-theory estimate ratio | `0.829` | same test prints `ratio 0.8288944363075086`; asserts `0.75..=0.90` | verified |

## Assertion strength and C4 bounds

The 2026-12-29 review found that several quoted numbers were much tighter than
the assertions guarding them. Rows below record what the test actually
asserts; where the digits are only printed, the row says so instead of
implying the precision is pinned. Rows DOM01–DOM08 were fixed in this review
by tightening the assertions to the quoted precision or a tight band around
the quoted agreement (see the table above and `docs/domains.md`). The
flow-test rows below were not edited in this review
(outside its write scope); they need a test owner to pin the quoted values.

| Row | Quoted value | What the test actually asserts | Label |
| --- | --- | --- | --- |
| T11 / architecture 3D natural convection | Nu 4.71 vs Churchill 6.21 | printed; `nusselt_steady > 2.0` and within 30% of Churchill 6.21 | **loose bound**; exact Nu is not asserted |
| T12 plume peak upward velocity | 0.3541 m/s | printed; only peak > mean and mean > 1e-2 | **loose bound**; numeric value not asserted |
| V04 Re=100 6 cells/D | peak Cd 3.3937, St 0.2797 | peak Cd within 10% of 3.23; mean > unconfined; St in 0.20–0.31 | **bounded** against the published peak; digits not asserted |
| V05 Re=100 12 cells/D | peak Cd 3.51, St 0.290 | peak Cd within 10% of 3.23; St in 0.28–0.32; test `#[ignore]`d by default | **bounded**; not in the default suite or guard |
| V25 Re=100 24 cells/D | peak Cd 3.26, St 0.302 | peak Cd within 2% of 3.23; St in 0.295–0.305; test `#[ignore]`d by default | **bounded**; not in the default suite or guard |
| V06 Re=200 6 cells/D | Cd 3.0640, St 0.2926 | Cd in 1.5–3.5 and >1.2× unconfined; St in 0.20–0.32 | **broad bands**; digits not asserted |
| V22 heat3d_mode | order 2.011 | order in 1.8–2.2; only grids 16→32 (two levels) | **bounded**; E2 policy asks three levels |
| EQ-05 / capability matrix | Ghia max\|Δu\| 0.00410; de Vahl Davis +0.19%/+1.12% | Ghia asserted <0.03; de Vahl Davis asserted <2% | asserted bounds documented in the matrix; quoted measurements are not separately pinned |

The wave-1 review separately records that the cylinder and Clever & Busse
subclaims in EQ-05 are not E3; the matrix row states those caveats
(`docs/capability-matrix.md`, Continuum flow and heat). Rows still needing a
test-owner refresh after code fixes in this review: T11/T12
(`natural_convection3d`), V06 (`cylinder_drag` at Re = 200, which has no
published confined value to hold it to), and V22 (`heat3d_mode` third grid for the
E2 convergence policy).

## Excluded (non-deterministic or hardware-dependent)

All timing rows above are excluded from `scripts/check-claims.sh`. Summarised:

- Wall-clock times for the GPU stencil and transport benchmarks (ADR 0006,
  ADR 0011, architecture).
- GPU throughput and double-single cost multipliers (README R16/R17,
  benchmarks B07/B23, ADR 0006 G03/G04/G09/G15/G22/G26, ADR 0009 D08/D09,
  architecture A12/A13).
- GPU speed-ups (ADR 0011 H04/H06; ADR 0006 G28 and G30/G31, where the 46–80×
  range is the coupled thermal step alone and G30/G31 compare the device
  momentum path against the mixed path and the CPU end to end), the 96³ 3D
  GPU/CPU wall times (R33, A25, V20), the 2D GPU speed-ups (V21), the
  tau-leaping baseline speed-up (B22), and the tiled/adaptive GPU wall clocks
  (B25/B26, A40).
- Training and per-step surrogate timings (ADR 0014 Q17/Q18), reaction solver
  costs (ADR 0008 K09), and the 256² reaction CPU/GPU wall times (R30, A23).

Adapter-reported limits (ADR 0006 G07) are verified, not excluded.

Non-deterministic by nature: the release GPU throughput is timing-sensitive by
more than the ±30% band; curve timers on a shared machine vary between runs.

## Reproducing the audit

```sh
# Deterministic CPU metrics and baseline bands
cargo run -p xtask -- bench
cargo test --workspace

# CLI reports pinned by docs_snippets and acceptance
cargo test -p physis-cli --test docs_snippets -- --nocapture
cargo test -p physis-cli --test acceptance -- --nocapture

# Per-crate measured fixtures
cargo test -p physis-discir --test advection --test hot_sphere -- --nocapture
cargo test -p physis-discir --test flow_cavity --test flow3d_pressure -- --nocapture
cargo test -p physis-discir --test mms_coupled --test mms_coupled3d --test flux_direction --test flux_direction_3d -- --nocapture
cargo test -p physis-discir --test rayleigh_benard3d --test flow3d_cavity --test flow_cavity_high_re --test natural_convection3d -- --nocapture
cargo test -p physis-discir --test inflow_outflow_channel --test flow3d_inflow --test flow3d_duct -- --nocapture
cargo test -p physis-discir --test poisson3d_order --test natural_convection_cavity --test mms_temporal -- --nocapture
cargo test -p physis-discir --test cylinder_drag --test rayleigh_benard_finite_amplitude --test conjugate_convection --test taylor_green3d_order -- --nocapture
cargo test -p physis-mpm --test free_fall --test wave_speed --test energy --test mass --test material_3d --test coupling3d --test resample3d -- --nocapture
cargo test -p physis-reaction --test spatial3d_threshold -- --nocapture
cargo test -p physis-reaction -- --nocapture
cargo test -p physis-space -- --nocapture
cargo test -p physis-scale -- --nocapture
cargo test -p physis-surrogate --test acceptance --test three_d -- --nocapture
cargo test -p physis-io --test export -- --nocapture
cargo test -p physis-gpu --test ds_precision --test metal_stencil --test transport --test projection3d_coarse -- --nocapture

# Hardware-dependent measurements (excluded from the script)
cargo run --release -p physis-gpu --example throughput
```

## Checking the claims guard

`scripts/check-claims.sh` parses the documented value of each checkable row
from this page, re-runs the relevant test or CLI command, and fails if the
measured value falls outside the documented tolerance. It checks **181 of the
281 verified rows** (not all verified rows — see the coverage note above), and
exits 0 on a tree whose printed values match
(`check-claims: all 181 checked claims match docs/claims-audit.md`; it also
prints the coverage line). It refuses in preflight if a guard names a row that
is not `verified`. The 8 guards added for the reviewed `docs/domains.md`
subset cover DOM01–DOM08 (Lane–Emden zeros/profile, Schwarzschild precession
and ratio, reacting-flow heat-proxy drift and flame speed/ratio). The 26
guards from the 3D wave cover the seventh
example and its spatial 3D ledger, the 3D coupled run and device threshold,
adaptive conduction, the 3D pressure multigrid and V-cycle, the cavity
benchmark, 3D refinement, tau-leaping, upscaling, the 3D surrogate regime and
the z-bar MPM validation. The 29 guards added for the TVD and validation wave
cover the 2D and 3D manufactured-solution orders, the 3D Rayleigh–Bénard
critical-Rayleigh bracket, the 3D and high-Re cavities, 3D natural convection,
3D MPM coupling, the GPU coupled limiter, `--spatial-tau`, and the new
benchmark baselines. The 12 guards added for the newest validation wave cover
the 2D and 3D inflow/outflow channels, the 3D square duct, the 3D multigrid
Poisson order, the de Vahl Davis cavity, the coupled and Heun temporal orders,
3D MPM resampling and the 3D SSA threshold sweep. The 4 guards added for the
`thermal_phases_2d` feature tour cover its check summary and 3-step conduction
run (R56–R59). To demonstrate the guard,
R08 was temporarily changed from `598.9964179614548` to `600.0`; the script
exited 1 with `STALE R08: documented 600.0, tree produces 598.9964179614548`,
and exit 0 was restored after reverting the value. Unguarded and excluded
claims are not in the checked subset, and the remaining 100 verified rows are
asserted in tests/`docs_snippets` or not yet wired (not full coverage).
