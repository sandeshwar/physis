# Physis

Physis is a declarative, physics-native language for describing domains,
materials, fields, conservation laws, reactions, multiphysics couplings, and
solver strategy in math-aligned syntax. The long-term goal is a compiler that
checks dimensions, topological form, frame, and conservation before generating
numerical code; the blueprint in
[the specification](Physis_%20Blueprint%20for%20a%20Physics-Native%20Programming%20Language%20%26%20Reality%20Simulation%20Architecture.md)
describes that target.

The repository now runs a vertical slice end to end: `physis check` parses and
semantically checks a module, and `physis run` lowers the hot-sphere example
onto a CPU finite-volume solver and prints a conservation report. The Metal
stencil backend and the reaction bridge are implemented and tested as standalone
crates, not yet through `physis run`.

## Status

- `physis check` accepts both reference examples:
  `examples/hot_sphere_2d.phys` (`ok: 12 items`) and
  `examples/capillary_o2.phys` (`ok: 8 items`). It checks names, units,
  dimensions, topological forms, frames, `conserves` claims, stoichiometry, and
  the `couple`/`solve` interfaces.
- `physis run examples/hot_sphere_2d.phys` advances a 160×160 advection–diffusion
  grid over 5.0 simulated seconds in 3 local-CFL steps, reports zero relative
  energy and mass drift, and ends at 598.1600054702662 K in the sphere and
  293.15344989984897 K in the water. `capillary_o2.phys` checks but is outside
  the current run subset, so it is not a second runnable example yet.
- The Metal backend in `physis-gpu` measures **2.6e9 cell updates/s** on an
  Apple M4 Max (40-core GPU), 512×512, 100 iterations after warm-up
  ([ADR 0006](docs/adr/0006-gpu-compute-model.md)). Its double-single path costs
  1.30–1.56× the plain `f32` throughput for roughly `1e-13` accuracy.
- `physis-reaction` implements mass-action, Michaelis–Menten and Arrhenius rate
  laws, RK4 and stochastic solvers, and a 1D continuum bridge with a capillary
  wall. It is not connected to the CLI.
- `cargo test --workspace` passes **269 tests**. `cargo fmt --all --check` and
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

`physis run` is not a general physics engine. It handles one two-dimensional
domain, one circular rigid body, fluid and solid thermal laws, and a
temperature-continuity interface. Momentum, body motion, interface traction,
adaptive refinement, sleep/wake, reactions, species, populations, multiple
domains, and the GPU and reaction backends are outside the run path; most of
them appear as advisory `note:` lines. Semantic diagnostics also name a
declaration rather than a source span because the AST does not retain spans.
The full remaining list is in
[Not yet implemented](docs/language-reference.md#not-yet-implemented).

## Documentation

- [Quickstart](docs/quickstart.md): toolchain, both checks, a real run report,
  and a minimal checking module.
- [Language reference](docs/language-reference.md): declarations, expressions,
  the dimensional type system, enforced topological and frame rules, runtime
  scope, and what is still missing.
- [Grammar](docs/grammar.md): EBNF for the grammar `parser.rs` accepts.
- [Examples](examples/README.md): the two reference programs.

Every ` ```phys ` block in the reference and quickstart, both example programs,
and the quickstart's expected run report are checked by
`crates/physis-cli/tests/docs_snippets.rs`, so the documentation cannot drift
from the parser, checker or CLI without a test failure.

## Crates

| Crate | Role |
| --- | --- |
| `physis-core` | Exact rational dimensions, units, and quantities; no dependencies |
| `physis-syntax` | Lexer, AST, parser, and formatter for `.phys` source |
| `physis-physir` | Dimensional, topological, frame, conservation, stoichiometry and interface checks |
| `physis-discir` | CPU finite-volume advection–diffusion and compensated conservation accounting |
| `physis-gpu` | `wgpu`/Metal dense stencil, `f32` and double-single paths; not wired into `physis run` |
| `physis-space` | Sparse Morton-ordered bricks, local time schedule, sleep/wake |
| `physis-reaction` | Rate laws, RK4 and stochastic solvers, 1D reaction–diffusion bridge |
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
