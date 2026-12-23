# Physis

Physis is a declarative, physics-native language for describing domains,
materials, fields, conservation laws, reactions, multiphysics couplings, and
solver strategy in math-aligned syntax. The long-term goal is a compiler that
checks dimensions, topological form, frame, and conservation before generating
numerical code; the blueprint in
[the specification](Physis_%20Blueprint%20for%20a%20Physics-Native%20Programming%20Language%20%26%20Reality%20Simulation%20Architecture.md)
describes that target.

What exists in this tree is the front end: a lexer, parser, AST, and formatter
for `.phys` modules, plus an exact dimensional type system in `physis-core`.
`physis check` currently parses only. It does not check units, dimensions,
topological forms, frames, or `conserves` clauses yet, and `physis run` is not
implemented.

## 30-second check

```sh
cargo run -p physis-cli -- check examples/hot_sphere_2d.phys
```

```text
ok: 12 items
```

The program is the blueprint's hot steel sphere in water, reduced to two
dimensions. To reformat instead, use `cargo run -p physis-cli -- fmt <file>`.

## Status

`cargo test --workspace` passes 67 tests: 49 `physis-core` unit tests, 10
`physis-syntax` parser integration tests, 2 `physis-cli` documentation and
example snippet tests, and 6 doctests. `cargo fmt --all --check` and
`cargo clippy --workspace --all-targets -- -D warnings` are clean.

The 14 ` ```phys ` blocks in [the language reference](docs/language-reference.md)
and both `.phys` files in [`examples/`](examples/) are parsed by
`crates/physis-cli/tests/docs_snippets.rs`, so the documentation cannot drift
from the parser without a test failure.

## Documentation

- [Language reference](docs/language-reference.md): declarations, expressions,
  the dimensional type system, exact unit syntax, topological and frame status,
  and what is not implemented.
- [Grammar](docs/grammar.md): EBNF for the grammar `parser.rs` accepts.
- [Examples](examples/README.md): the two reference programs.

## Crates

| Crate | Role |
| --- | --- |
| `physis-core` | Exact rational dimensions, units, and quantities; no dependencies |
| `physis-syntax` | Lexer, AST, parser, and formatter for `.phys` source |
| `physis-physir` | Dimensional, topological, and frame checking; currently a stub |
| `physis-discir` | Discretization and conservation IR; currently a stub |
| `physis-gpu` | GPU backend; currently a stub |
| `physis-cli` | The `physis` driver (`check`, `fmt`, and a stub `run`) |

## Development checks

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
```

The toolchain is pinned in `rust-toolchain.toml` (Rust 1.95.0 with rustfmt and
clippy), and CI runs the format, clippy, and test commands on macOS and Ubuntu.
