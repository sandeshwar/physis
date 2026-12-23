# Physis

Physis is a declarative, physics-native language for describing domains,
materials, fields, conservation laws, reactions, multiphysics couplings, and
solver strategy in math-aligned syntax. The long-term goal is a compiler that
checks dimensions, topological form, frame, and conservation before generating
numerical code; the blueprint in
[the specification](Physis_%20Blueprint%20for%20a%20Physics-Native%20Programming%20Language%20%26%20Reality%20Simulation%20Architecture.md)
describes that target.

The repository now runs a vertical slice end to end: `physis check` parses and
semantically checks a module, and `physis run` lowers two 2D examples onto
finite-volume solvers. The thermal path runs on the CPU or, with `--backend
gpu`, on Metal for the thermal step. The reaction–diffusion path runs on the
CPU. The 3D `capillary_o2.phys` example checks but is not lowered.

## Status

- `physis check` accepts all three reference examples:
  `examples/hot_sphere_2d.phys` (`ok: 12 items`),
  `examples/tissue_oxygen_2d.phys` (`ok: 9 items`) and
  `examples/capillary_o2.phys` (`ok: 8 items`). It checks names, units,
  dimensions, topological forms, frames, `conserves` claims, stoichiometry, and
  the `couple`/`solve` interfaces.
- `physis run examples/hot_sphere_2d.phys --backend cpu` advances a 160×160
  advection–diffusion grid over 5.0 simulated seconds in 3 local-CFL steps,
  reports zero relative energy and mass drift, and ends at 598.1600054702662 K
  in the sphere and 293.15344989984897 K in the water. The same run with
  `--backend gpu` dispatches the thermal step to Metal.
- `physis run examples/tissue_oxygen_2d.phys` runs the reaction–diffusion path
  on the CPU: a 31×31 grid, 171 steps over 20.0 simulated seconds after 3942
  steady-state warm-up steps, with `1.4963694108381566e-9 mol` of O₂ supplied
  through the capillary wall and `1.496369331101071e-9 mol` consumed by
  respiration.
- `capillary_o2.phys` checks but is outside the current run subset: it is a 3D
  `SoftVolume3D` module, and `physis run` lowers only 2D `Volume2D` domains.
- The Metal backend in `physis-gpu` measures **2.6e9 cell updates/s** on an
  Apple M4 Max (40-core GPU), 512×512, 100 iterations after warm-up
  ([ADR 0006](docs/adr/0006-gpu-compute-model.md)). Its double-single path costs
  1.30–1.56× the plain `f32` throughput for roughly `1e-13` accuracy.
- `physis-reaction` implements mass-action, Michaelis–Menten and Arrhenius rate
  laws, RK4 and stochastic solvers, and a 1D continuum bridge with a capillary
  wall. `physis run` uses its Michaelis–Menten network for the 2D tissue
  example.
- `cargo test --workspace` passes **407 tests**. `cargo fmt --all --check` and
  `cargo clippy --workspace --all-targets -- -D warnings` are clean.

See the [quickstart](docs/quickstart.md) for the five-minute path from a
checkout to a checked module and a running simulation.

## 30-second check

```sh
cargo run --quiet -p physis-cli -- check examples/hot_sphere_2d.phys
```

```text
ok: 12 items
```

To run the same program and see the report, follow the
[quickstart](docs/quickstart.md#4-run-the-hot-sphere-example). To reformat
instead, use `cargo run --quiet -p physis-cli -- fmt <file>`.

## What this is not yet

`physis run` is not a general physics engine. It has two lowered paths:

- a 2D conjugate-heat path with one `Volume2D` domain, one circular rigid body,
  fluid and solid thermal laws, and a temperature-continuity interface;
- a 2D reaction–diffusion path with one `Volume2D` tissue domain, one
  Michaelis–Menten reaction consuming one substrate, a reservoir field, and a
  permeable-wall couple.

Momentum and body motion stay fixed in the thermal run, `refine`/`sleep`/`target`
are advisory notes, and the GPU covers the thermal step only. Reaction runs are
CPU-only: `--backend gpu` on a reaction module prints a note and keeps the CPU
solver. 3D and tiled execution are implemented in the library crates but are
not reachable from the CLI, and extra bodies, populations, unsupported
interfaces and the 3D model are rejected with status `2`. The precise list,
with the commands used to verify it, is in
[Runtime limits](docs/language-reference.md#runtime-limits). Semantic
diagnostics also name a declaration rather than a source span because the AST
does not retain spans.

## Documentation

- [Quickstart](docs/quickstart.md): toolchain, all three checks, a real thermal
  run report, the reaction example, and a minimal checking module.
- [Language reference](docs/language-reference.md): declarations, expressions,
  the dimensional type system, enforced topological and frame rules, runtime
  scope, and what is still missing.
- [Grammar](docs/grammar.md): EBNF for the grammar `parser.rs` accepts.
- [Examples](examples/README.md): the three reference programs and the C
  embedding example.

Every ` ```phys ` block in the reference, quickstart, and example documentation,
all three example programs, and the documented check/run output are exercised by
`crates/physis-cli/tests/docs_snippets.rs`, so the documentation cannot drift
from the parser, checker or CLI without a test failure.

## Crates

Eleven library crates plus the CLI:

| Crate | Role |
| --- | --- |
| `physis-core` | Exact rational dimensions, units, and quantities; no dependencies |
| `physis-syntax` | Lexer, AST, parser, and formatter for `.phys` source |
| `physis-physir` | Dimensional, topological, frame, conservation, stoichiometry and interface checks |
| `physis-discir` | CPU finite-volume advection–diffusion (2D, 3D and tiled) with compensated conservation accounting |
| `physis-gpu` | `wgpu`/Metal dense stencil and double-single transport step; supplies the thermal step for `physis run --backend gpu` |
| `physis-space` | Sparse Morton-ordered bricks, local time schedule, sleep/wake |
| `physis-reaction` | Rate laws, RK4 and stochastic solvers, 1D reaction–diffusion bridge; supplies the tissue network for `physis run` |
| `physis-scale` | Cell upscaling, effective-tensor bounds, and on-demand zoom |
| `physis-io` | VTK `.vti` and PNG field export |
| `physis-ffi` | C ABI and Python host embedding; check-and-run entry points |
| `physis-mpm` | 3D material point method for large-deformation soft bodies |
| `physis-cli` | The `physis` driver (`check`, `fmt`, `run`) |

## Development checks

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
```

The toolchain is pinned in `rust-toolchain.toml` (Rust 1.95.0 with rustfmt and
clippy), and CI runs the format, clippy, and test commands on macOS and Ubuntu.
