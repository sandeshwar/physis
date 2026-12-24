# Physis examples

Four complete `.phys` programs adapted from the blueprint, plus a C embedding
example. Three programs run end to end through `physis run`; the 3D
`SoftVolume3D` program and the embedding example only check.

| File | Blueprint | `physis run` | Demonstrates |
| --- | --- | --- | --- |
| `hot_sphere_2d.phys` | Example A, reduced to 2D | coupled flow + thermal path (GPU/CPU) | domains, materials, fields, a rigid body, three laws, a fluid-solid couple, and a solve block |
| `tissue_oxygen_2d.phys` | Example B, reduced to 2D | reaction path (CPU) | species, a Michaelis–Menten reaction, a reservoir field, a permeable-wall couple, and a solve block |
| `capillary_o2.phys` | Example B, 3D | not lowered | a 3D tube network, a stoichiometric reaction, a membrane couple, and a surrogate solve clause |
| `hot_sphere_3d.phys` | Example A, in 3D | 3D conduction path (CPU) | a `Volume3D` box, `Sphere3D` body, the same three laws, and a `Vector<m/s> @Edge` velocity field |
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
$ cargo run --quiet -p physis-cli -- check examples/hot_sphere_3d.phys
ok: 12 items
```

`ok` means the parser and the dimensional, topological, frame, conservation,
stoichiometry and interface checker all accepted the file. It does not imply
that `physis run` can lower it.

## Run the supported programs

The hot-sphere coupled run:

```sh
cargo run --quiet -p physis-cli -- run examples/hot_sphere_2d.phys --backend cpu
```

The stable report lines are:

<!-- examples-thermal-run-output: docs_snippets.rs checks these lines -->

```text
grid: 80 x 80 cells (0.025 m per cell)
backend: cpu
steps: 51
simulated seconds: 5.0
max CFL: 0.01520894252047898
operator split: momentum prediction (advection, viscosity, buoyancy) -> Brinkman penalization -> pressure projection -> energy advection-diffusion with the projected velocity
max velocity: 0.001975237404356006 m/s
mean upward velocity above sphere: 0.00015520229269625665 m/s (48 cells; column mean over |x - x_c| < 2R, y_c + R .. y_c + 4R, so it also averages the return flow)
peak upward velocity above sphere: 0.0008047103805385288 m/s (0.75 R off the axis)
return flow at the column edge: -0.00011271585893369998 m/s (mean over |x - x_c| >= 1.5R at the peak's height)
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 598.9964007489493 K
water mean temperature: 293.151736681535 K
```

The same coupled run with `--backend gpu` puts the thermal step on the Metal
device. At 80×80 the grid is below the 65,536-cell threshold, so momentum
prediction and the pressure projection stay on the host and the run prints a
note; from 256×256 the pressure projection moves to the device. Its stable GPU
lines are:

<!-- examples-gpu-run-output: docs_snippets.rs checks these lines and skips without an adapter -->

```text
note: the coupled run keeps the pressure projection on the host because 6400 cells is below the 65536 cell threshold where the device solve wins
grid: 80 x 80 cells (0.025 m per cell)
backend: gpu (metal)
steps: 51
simulated seconds: 5.0
max CFL: 0.015208942520422849
energy drift: 9.5367431640625e-7 (relative 1.9444983974742068e-16)
sphere mean temperature: 598.9964007489531 K
water mean temperature: 293.1517366815351 K
```

The 80×80 example stays on the host projection, where the device solve is
dispatch-bound and 2.3× slower. Measured end to end in release against the
mixed path (device thermal step, host projection), the device projection is
4.5× faster at 256² and 25.8× faster at 512².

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

The 3D conduction run:

```sh
cargo run --quiet -p physis-cli -- run examples/hot_sphere_3d.phys --backend cpu
```

<!-- examples-3d-run-output: docs_snippets.rs checks these lines -->

```text
grid: 80 x 80 x 80 cells (0.025 m per cell)
backend: cpu
steps: 2
simulated seconds: 5.0
max CFL: 0.5
mass drift: 0.0 (relative 0.0)
energy drift: 0.0 (relative 0.0)
sphere mean temperature: 598.3089873403553 K
water mean temperature: 293.15009736380546 K
```

The 3D path is conduction only: momentum, buoyancy and advection are notes,
the body stays at its initial position, and there is no 3D GPU path — a
`--backend gpu` request prints `note: there is no 3D GPU path; the 3D thermal
solve runs on the CPU backend` and reports `backend: cpu`.

The reaction report has no `backend:` line; the run is on the CPU, and a
`--backend gpu` request adds a note saying the reaction solve stays there.

The `elapsed` line is wall-clock time and the pressure CG iteration counts depend
on the solver's convergence, so both are excluded from this list; the run as a
whole is pinned in the quickstart. The full thermal report, with the grid notes,
the CG counts and every advisory note, is in the
[quickstart](../docs/quickstart.md#4-run-the-hot-sphere-example).

The 3D capillary program, `SoftVolume3D` tissue with a surrogate solve clause,
checks but does not lower:

<!-- examples-3d-capillary-run-output: docs_snippets.rs checks this error line -->

```text
$ cargo run --quiet -p physis-cli -- run examples/capillary_o2.phys
error: Tissue: domain type `SoftVolume3D` is not supported yet (only `Volume2D`)
exit: 2
```

The limits behind this split — body motion released only by a declared body
`gravity`, 3D conduction without momentum, the GPU running the 2D thermal step
(and, at ≥ 65,536 cells, the coupled pressure projection; reaction and 3D stay
on the CPU), and no tiled or MPM execution from the CLI — are listed in
[Runtime limits](../docs/language-reference.md#runtime-limits).

## Embedding example

[`embed/check.c`](embed/check.c) links `libphysis_ffi` and checks a module in
memory without going through the CLI. The build and expected output are in
[`embed/README.md`](embed/README.md).
