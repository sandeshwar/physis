# Physis examples

Three complete `.phys` programs adapted from the blueprint, plus a C embedding
example. Two programs run end to end through `physis run`; the 3D program and
the embedding example only check.

| File | Blueprint | `physis run` | Demonstrates |
| --- | --- | --- | --- |
| `hot_sphere_2d.phys` | Example A, reduced to 2D | thermal path (CPU or GPU thermal step) | domains, materials, fields, a rigid body, three laws, a fluid-solid couple, and a solve block |
| `tissue_oxygen_2d.phys` | Example B, reduced to 2D | reaction path (CPU) | species, a Michaelis–Menten reaction, a reservoir field, a permeable-wall couple, and a solve block |
| `capillary_o2.phys` | Example B, 3D | not lowered | a 3D tube network, a stoichiometric reaction, a membrane couple, and a surrogate solve clause |
| `embed/check.c` | — | — | a C host that links `physis-ffi` and checks a module in memory |

## Check every program

<!-- examples-check-output: docs_snippets.rs compares these ok lines -->

```text
$ cargo run --quiet -p physis-cli -- check examples/hot_sphere_2d.phys
ok: 12 items
$ cargo run --quiet -p physis-cli -- check examples/tissue_oxygen_2d.phys
ok: 9 items
$ cargo run --quiet -p physis-cli -- check examples/capillary_o2.phys
ok: 8 items
```

`ok` means the parser and the dimensional, topological, frame, conservation,
stoichiometry and interface checker all accepted the file. It does not imply
that `physis run` can lower it.

## Run the two supported 2D programs

The hot-sphere thermal run:

```sh
cargo run --quiet -p physis-cli -- run examples/hot_sphere_2d.phys --backend cpu
```

The stable report lines are:

<!-- examples-thermal-run-output: docs_snippets.rs checks these lines -->

```text
grid: 160 x 160 cells (0.0125 m per cell)
backend: cpu
steps: 3
simulated seconds: 5.0
max CFL: 0.5
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
```

The reaction–diffusion run:

```sh
cargo run --quiet -p physis-cli -- run examples/tissue_oxygen_2d.phys --backend cpu
```

Its stable lines are:

<!-- examples-reaction-run-output: docs_snippets.rs checks these lines -->

```text
grid: 31 x 31 cells (3.2258064516129034e-5 m per cell)
steps: 171
simulated seconds: 20.0
max CFL: 0.9
```

The reaction report has no `backend:` line; the run is on the CPU, and a
`--backend gpu` request adds a note saying the reaction solve stays there.

The `elapsed` line is wall-clock time and changes between runs and machines.
The full thermal report, with all advisory notes, is in the
[quickstart](../docs/quickstart.md#4-run-the-hot-sphere-example).

The 3D capillary program checks but does not lower:

```text
$ cargo run --quiet -p physis-cli -- run examples/capillary_o2.phys
error: Tissue: domain type `SoftVolume3D` is not supported yet (only `Volume2D`)
exit: 2
```

The limits behind this split — momentum and body motion fixed in the thermal
run, GPU for the thermal step only, reaction runs on the CPU, and no 3D or
tiled execution from the CLI — are listed in
[Runtime limits](../docs/language-reference.md#runtime-limits).

## Embedding example

[`embed/check.c`](embed/check.c) links `libphysis_ffi` and checks a module in
memory without going through the CLI. The build and expected output are in
[`embed/README.md`](embed/README.md).
