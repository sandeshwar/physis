# Physis

Physis is a physics-native programming language for describing matter, fields
and living systems declaratively. Authors write domains, materials, governing
laws, reactions and multiphysics couplings in math-aligned syntax, and the
compiler checks dimensions, conservation invariants and frame consistency
before it emits anything numeric. The full rationale and specification live in
[the blueprint](Physis_%20Blueprint%20for%20a%20Physics-Native%20Programming%20Language%20%26%20Reality%20Simulation%20Architecture.md).

The compiler is a staged pipeline. `physis-syntax` turns source into an AST,
`physis-physir` type-checks and symbolically simplifies it, `physis-discir`
selects discretization schemes and synthesizes interface stencils, and
`physis-gpu` emits kernels for the target hardware. `physis-core` holds the
dimensionally typed value types every stage shares, and `physis-cli` is the
`physis` driver binary. Only interface contracts exist so far; the stages are
filled in over the roadmap in section 7 of the blueprint.

## Crate map

| Crate | Role |
| --- | --- |
| `physis-core` | Dimensions, rational exponents, units and quantities; no dependencies |
| `physis-syntax` | Lexer, AST, parser and formatter for `.physis` source |
| `physis-physir` | Dimensional and topological checker plus symbolic physics IR |
| `physis-discir` | Discretization and conservation IR |
| `physis-gpu` | GPU backend (wgpu/WebGPU) |
| `physis-cli` | The `physis` command-line driver |

## Build and test

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
```

The toolchain is pinned in `rust-toolchain.toml` (Rust 1.95.0 with rustfmt and
clippy). CI runs the same three checks on macOS and Ubuntu.

## Stage 1 status

Stage 1 is the symbolic physics IR. This commit is the scaffold: the workspace
builds, units and dimensions are real, and every remaining stage is an
`unimplemented!()` stub with a `TODO(stage1)` note. Dimensional checking,
unit parsing, the parser and the formatter are the next work items; see
[docs/language-reference.md](docs/language-reference.md) for the target surface.
