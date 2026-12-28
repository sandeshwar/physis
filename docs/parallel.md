# Parallel diffusion on CPU

`physis_discir::parallel::Diffusion` advances a uniform scalar heat or
concentration field on a 2D rectangular grid. Supply a cell-centred
`Scalar2D`, a diffusivity in m²/s, a fixed time step in seconds, and either
Euler or two-stage Heun integration. Both walls of an axis must be insulated
or both periodic. The two axes can differ.

```rust
use physis_discir::{
    Bounds, Grid2D, Location, Scalar2D, TimeScheme,
    parallel::{Backend, Diffusion},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let grid = Grid2D::square(1.0, 512)?;
    let mut u = Scalar2D::from_fn(grid.clone(), Location::Cell,
        |x, y| if (x - 0.5).hypot(y - 0.5) < 0.2 { 1.0 } else { 0.0 });
    u.set_bounds(Bounds::neumann());
    let heat = Diffusion {
        diffusivity: 1e-3,
        dt: 0.2 * grid.dx().powi(2) / 1e-3,
        time: TimeScheme::Heun,
    };
    let end = heat.run(&u, 100, 4, Backend::Threads)?;
    assert!((end.volume_integral() - u.volume_integral()).abs() < 1e-12);
    Ok(())
}
```

For local processes, build `cargo build --release -p physis-discir --bin physis-diffusion`
and pass `Backend::Processes(std::path::Path::new("target/release/physis-diffusion"))`
in place of `Backend::Threads` when running from the workspace root. Supply a
trusted executable from the same build. There are no network listeners or
third-party runtime dependencies.

## Optional placement across hosts

`Backend::Launched` takes a trusted function that returns the command for
each zero-based worker rank. It can mix local workers and remote launchers.
The default backends stay local. No Physis server or listening port is
needed. The following optional example assumes the same worker version
is installed on both hosts and the SSH aliases and authentication are
already configured by the operator.

```rust
use std::{process::Command, time::Duration};

let hosts = ["compute-a", "compute-b"];
let launch = |rank: usize| {
    let mut cmd = Command::new("ssh");
    cmd.args(["-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
              hosts[rank], "/opt/physis/bin/physis-diffusion"]);
    cmd
};
let placement = Backend::Launched {
    command: &launch,
    timeout: Duration::from_secs(120),
};
let end = heat.run(&u, 100, hosts.len(), placement)?;
```

The callback constructs a command and must return promptly. Use a fixed,
trusted executable and destinations. Physis appends the worker mode and
numeric slab configuration. Standard input and output must carry only the
binary protocol. Disable PTYs and login banners. Standard error inherits
from the coordinator for diagnostics. A version greeting rejects extra
output before the field data. The deadline covers the whole launched run.
On timeout the coordinator kills and reaps its direct child processes.
Choose launchers that close the connection and worker when terminated.
A custom wrapper should `exec` its transport, since a detached grandchild
retaining the pipes could delay cleanup.

The coordinator relays halo traffic, so every stage includes a round trip.
This suits large subdomains on low-latency links. The tests exercise
rank-specific commands, stderr, malformed greetings, early exits and stalled
workers locally. The measurements below used no remote hosts.

## Decomposition and exchange

The runtime assigns consecutive rows to workers, with the row counts
differing by at most one. Each worker retains its field and scratch array
for all steps. A finite-volume stencil computes diffusive fluxes from
neighbour differences. The runtime checks the explicit stability bound
α Δt (1/Δx² + 1/Δy²) ≤ 1/2 before launching workers.

* Each stage exchanges the lowest and highest rows of the current slab.
  Heun exchanges the predicted rows again before its second stage.
  An insulated outside face mirrors the adjacent row. Periodic boundaries
  connect opposite sides. One worker performs this exchange locally.
* Threads exchange owned row buffers directly through two rings of
  bounded channels. No field-wide mutex is involved.
* Processes exchange little-endian binary64 rows over launcher pipes. The
  coordinator sends each slab once, forwards neighbour rows each stage,
  and gathers the final slabs. Separate read and write rounds allow a
  row to exceed the pipe buffer. Failed jobs reap all child processes.
* Communication is proportional to width × workers × stages. Work per rank
  is proportional to owned cells × stages. Small slabs can cost more to
  exchange than to compute. Compare the timings on your target hardware.

Use from 1 to min(256, height) workers. The process implementation allows
up to 2²² columns and 2²⁶ cells per slab. This backend covers uniform
diffusion. Other transport models, nonuniform coefficients and GPU
computation use separate code paths or remain outside this backend.

## Reproduce the accuracy and scaling checks

```sh
cargo test -p physis-discir --test parallel
cargo run --release -p physis-discir --bin physis-diffusion -- 1024 200 4 3
```

Arguments are the side length in cells, step count, maximum workers, and
repeats per setting. The binary emits CSV. The unit periodic square starts
at 1 + cos(2πx) cos(2πy). With diffusivity 1 m²/s the exact cosine amplitude
is exp(−8π²t). The benchmark checks the maximum absolute error against that
solution and reports absolute integral drift. Timings include starting
workers, packing the domain, advancing the solution, and gathering it.
Throughput counts both Heun stages together as one completed cell step.

The regression suite compares the numerical result with the existing
`Scalar2D::advance` solver within 1e−13 and compares thread and process
outputs exactly. It also checks spatial convergence, single-row ranks,
uneven partitions, periodic wrapping, rows wider than a pipe, and failure
after a worker has started.

### Example measurement

On the shared Xeon Platinum 8370C cloud machine with a four-core quota, the
1024² × 200 command above gave the following median wall times over three
runs. The same host was handling other work, so use these as an illustration
of overhead and measure again before choosing a worker count.

| Execution | Workers | Seconds | Speed vs one thread |
| --- | ---: | ---: | ---: |
| Threads | 1 | 0.5264 | 1.00× |
| Threads | 2 | 0.4162 | 1.26× |
| Threads | 4 | 0.3025 | 1.74× |
| Processes | 1 | 0.7850 | 0.67× |
| Processes | 2 | 0.4652 | 1.13× |
| Processes | 4 | 0.5105 | 1.03× |

All six configurations reported a maximum error of 9.42e−9 and zero
measurable integral drift. Four threads were fastest here. Four processes
were slower than two because process coordination has a cost.

## Validating a deployment

The optional multi-host check requires a trusted installation of
`physis-diffusion` from the same build on each host's non-interactive PATH.
Use two or more distinct SSH aliases for machines you administer. Confirm
the aliases resolve to separate machines and their host keys are known.
No connection is attempted unless you explicitly request this mode.

```sh
cargo build --release --locked -p physis-discir --bin physis-diffusion
target/release/physis-diffusion --hosts compute-a,compute-b
```

The command requests batch-mode SSH, strict host key checks and no port
forwarding. It advances 32 periodic Heun steps over a 257 × 257 domain
and compares every cell with a serial reference. It fails on a worker
error, a 120 s timeout, integral drift or maximum absolute difference
above 1e−12. The measured time includes startup and exchange. Hostnames are
operator-supplied. Distinct aliases alone cannot establish physical placement.
Local tests use a replacement transport and exercise three worker processes.

Use the following command on a machine with a GPU to check the 3D diffusion
kernel against a known discrete Fourier mode over 128 steps.

```sh
cargo run --release --locked -p physis-gpu --example validate_device
```

By default the check rejects adapters other than discrete and integrated
GPUs. Append `-- --allow-software` to permit a software or virtual device
for functional testing. Output includes the reported device type, wall
time including final readback, maximum error and mean drift. The acceptance
limits are 1e−9 and 1e−10 respectively. The test exercises one kernel and
does not establish performance for other models.
