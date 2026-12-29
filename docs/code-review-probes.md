# Reproducing the Physis review

These probes accompany the [review of 69d08e918a6b](code-review.md).
Run each block independently in Bash from the repository root with Rust 1.95.
The first block also needs Python 3. It uses the local debug build and the
Python binding. The second builds a temporary Rust client using local crates. The third measures Linux CPU time and peak virtual memory.
The probes print observations so the same commands can be compared before
and after a fix. The review gives the expected behavior for each case.
All generated modules, exports and client sources go in temporary directories.
The commands leave the examples unchanged.

## CLI, exports and bindings

The GPU comparison requires an adapter. Exit 3 skips that comparison.
The VTI reader here is specific to the single, uncompressed, little-endian
Float64 array written by this revision. The 2D energy calculation assumes
one metre of out-of-plane depth.

```bash
cargo build --locked -p physis-cli -p physis-ffi &&
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=bindings/python python3 - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import json, math, os, struct, subprocess, sys

exe = Path(os.getenv("CARGO_TARGET_DIR", "target")) / "debug" / "physis"
library = "libphysis_ffi.dylib" if sys.platform == "darwin" else "libphysis_ffi.so"
os.environ["PHYSIS_LIB"] = str(exe.parent.resolve() / library)
import physis

tmp = TemporaryDirectory()
root = Path(tmp.name)

def invoke(*args):
    return subprocess.run([exe, *args], capture_output=True, text=True)

def module(name, text):
    path = root / (name + ".phys")
    path.write_text(text, encoding="utf8")
    return path

def run(path, *args, backend="cpu"):
    proc = invoke("run", path, "--backend", backend, "--json", *args)
    if backend == "gpu" and proc.returncode == 3:
        print("GPU unavailable", proc.stderr.splitlines()[-1])
        return None
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    result = json.loads(proc.stdout)
    result.pop("elapsed_seconds")
    return result

def example(name):
    return Path("examples", name + ".phys").read_text(encoding="utf8")

hot = example("hot_sphere_2d")
moving = hot.replace("    field T_s", "    gravity: (0, -9.81)<m/s^2>,\n    field T_s")
sphere = module("moving", moving)

def snapshot(steps, backend):
    vti = root / f"{backend}-{steps}.vti"
    r = run(sphere, "--grid", "40", "--steps", str(steps), "--vti", vti, backend=backend)
    if r is None:
        return
    raw = vti.read_bytes().split(b'<AppendedData encoding="raw">', 1)[1].lstrip()
    assert raw[0] == ord("_") and struct.unpack_from("<Q", raw, 1)[0] == 1600 * 8
    t = struct.unpack_from("<1600d", raw, 9)
    x, y = r["body_position"]
    solid = [math.hypot((i % 40 + 0.5)*0.05 - x, (i // 40 + 0.5)*0.05 - y) <= 0.05
             for i in range(1600)]
    # The updated solver preserves each phase's volume when the mask
    # changes size. Reconstruct the weights from the initial four solid cells.
    ns = sum(solid)
    sw, fw = (4/ns, 1596/(1600-ns)) if "solid_volume_weight" in r else (1., 1.)
    assert (sw, fw) == (r.get("solid_volume_weight", 1.), r.get("fluid_volume_weight", 1.))
    energy = 0.05**2 * math.fsum(v * (7850*490*sw if s else 998*4184*fw)
                                 for v, s in zip(t, solid))
    print("F01/F02", r["backend"], steps, "solid cells", sum(solid), "J", energy,
          "reported drift", r["energy_drift"], "solid mean", r["sphere_mean_temperature"],
          "minimum", min(t))
    return energy

initial = snapshot(0, "cpu")
print("F01 closed-tank change in J", snapshot(3, "cpu") - initial)
snapshot(1, "cpu")
snapshot(1, "gpu")
snapshot(3, "gpu")

rest = moving.replace("(0, -0.5)", "(0, 0)").replace("600.0<K>", "293.15<K>")
floor = rest.replace("(1.0, 1.0)", "(1.0, 0.05)").replace("for 5.0<s>", "for 0.01<s>")
for label, text in [("F03", rest), ("F15", floor)]:
    r = run(module(label, text), "--grid", "40", "--steps", "1")
    print(label, "seconds", r["simulated_seconds"], "travel in cells",
          r["body_distance_travelled"]/0.05, "momentum residual", r["momentum_residual"])

tissue = example("tissue_oxygen_2d")
empty = tissue.replace("field O2_blood", "field Glucose : Scalar<mol/m³> @Cell over Tissue"
                       " = 0.0<mol/m³>\nfield O2_blood")
r = run(module("empty", empty), "--grid", "8", "--steps", "1")
print("F05", r["o2_consumed"], r["species_totals"], r["elements"])
tracer = tissue.replace("species O2_blood", "species Tracer in Tissue { formula: Na,"
                        " D: 2.0e-9<m²/s> }\nspecies O2_blood")
fixed = "\n".join(line for line in tracer.splitlines() if "let permeability" not in line)
for text in [tracer, fixed]:
    r = run(module("tracer", text), "--grid", "4", "--steps", "1")
    print("F06 tracer mol", r["species_totals"]["Tracer"])
for text in [tissue, tissue.replace("6 O2_tissue", "1 O2_tissue + 5 O2_tissue")]:
    r = run(module("stoich", text), "--grid", "4", "--steps", "1")
    print("F16", r["analytic_lambda"], r["species_totals"]["O2_tissue"])

disk = example("conduction_2d")
for density in ["rho0: 998.0", "rho: 10.0<kg/m³>, rho0: 998.0", "rho0: 10.0"]:
    r = run(module("rho", disk.replace("rho0: 998.0", density)), "--grid", "32", "--steps", "2")
    print("F11", density, r["water_mean_temperature"])
rhs = "Sphere.vel + Sphere.omega × (x - Sphere.pos)"
for replacement in [rhs, "(3, 1)<m/s>", "(3, 1)<m/s> + 1<K>"]:
    path = module("motion", hot.replace(rhs, replacement))
    check = invoke("check", path).returncode
    result = invoke("run", path, "--backend", "cpu", "--grid", "40", "--steps", "2", "--json")
    if result.returncode:
        print("F12", replacement, "check", check, "run", result.returncode, result.stderr.strip())
        continue
    r = json.loads(result.stdout)
    r.pop("elapsed_seconds")
    if replacement == rhs:
        reference = r
    print("F12", replacement, "check", check, "same", r == reference)

for text in [
    "field r : Scalar<kg/m³>\nlaw L conserves mass { ∂r/∂x == 0<kg/(m³*s)> }",
    "field r : Scalar<kg/m³>\nlaw L { ∂r/∂x == 0<kg/m^4> }",
    "field initial : Scalar<K> = 5<Pa>",
    "domain D : Volume2D<m>\nreaction Wrong over Forgotten { O2 -> O2 }",
    "reaction Wrong { Missing -> 0.5 O2 }",
]:
    p = invoke("check", module("checker", text))
    print("F13/F20", text, p.returncode, p.stderr.strip())
for text in ["field f : Scalar<K>\nlaw L { f == 1<K>; -f == -1<K> }",
             "field f : Scalar<K>\nlaw L { grad(-f) == -grad(f) }",
             "law L { let v : Vector<m/s> = (1,)<m/s> }"]:
    src = module("original", text)
    formatted = module("formatted", invoke("fmt", src).stdout)
    print("F19 check before and after", invoke("check", src).returncode,
          invoke("check", formatted).returncode)

fixture = Path("crates/physis-cli/tests/acceptance.rs").read_text(encoding="utf8")
src = fixture.split('const SURROGATE_CONDUCTION: &str = r#"', 1)[1].split('"#;', 1)[0]
src = src.replace("1mm..1m", "0.03125m..0.03125m").replace("39.0625<s>", "0.1953125<s>")
path = module("learned", src.replace("over self = 1.0<K>", "over self = 1.0001<K>"))
for r in [run(path), physis.run_file(path)]:
    print("F14", r.get("solver"), "audit", "surrogate_audit" in r, r["sphere_mean_temperature"])

p = invoke("run", "examples/conduction_2d.phys", "--backend", "cpu",
           "--grid", "32", "--upscale", "32")
print("F21", p.returncode, p.stderr.splitlines()[-3:])
rect = tissue.replace(", 0..1), adaptive", ", 0..0.5), adaptive")
vti = root / "rect.vti"
r = run(module("rect", rect), "--grid", "8", "--steps", "1", "--vti", vti)
print("F23", r["grid"], vti.read_bytes().split(b'Spacing="')[1].split(b'"')[0])
tmp.cleanup()
PY
```

## Library behavior

This separate client uses the repository crates as path dependencies. The last
case catches the constructor panic so all the preceding results remain visible.
Rust's panic hook may still print the assertion.

```bash
(
set -eu
client=$(mktemp -d)
mkdir "$client/src"
cat > "$client/Cargo.toml" <<'TOML'
[package]
name = "physis-review"
version = "0.0.0"
edition = "2024"

[dependencies]
TOML
for name in discir reaction mpm space surrogate; do
    printf 'physis-%s = { path = "%s/crates/physis-%s" }\n' "$name" "$PWD" "$name" >> "$client/Cargo.toml"
done
cat > "$client/src/main.rs" <<'RS'
use physis_discir::Grid3D;
use physis_mpm::{Mpm, MpmConfig, NeoHookean, Particle};
use physis_reaction::{*, spatial3d::{SpatialGrid3, SpatialSsa3, WallSide3}};
use physis_space::{Cell, Cell3, Space, advect::{Advection, run}, schedule::{Schedule, ScheduleConfig}};
use physis_surrogate::SpectralBasis;

fn main() {
    for x in [0.01, 0.25] {
        let mut p = Particle::at_rest([x, 0.5, 0.5], 1., 0.001);
        p.velocity = [0., 1., 0.];
        let grid = Grid3D::new(0., 0., 0., 1., 1., 1., 8, 8, 8).unwrap();
        let material = NeoHookean::from_youngs(2e5, 0.3, 1000.).unwrap();
        let mut body = Mpm::new(grid, material, vec![p], MpmConfig::new(0.0001));
        for step in 1..=3 {
            body.step().unwrap();
            println!("F04 x={x} step={step} vy={}", body.particles()[0].velocity[1]);
        }
    }

    for (threshold, seed) in [(64, 9), (0, 0)] {
        let mut s = HybridBridge::new(ReactionNetwork::new(["A"]).unwrap(),
            Grid1D::new(3, 1., 1., 1.).unwrap(), &[vec![0], vec![1], vec![0]], threshold, seed).unwrap();
        for _ in 0..2 {
            let r = s.step(0.5).unwrap();
            println!("F07 threshold={threshold} {:?} total={}", s.counts(), r.total_after);
        }
    }

    let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
    net.add_reaction(ReactionSpec::new("dimer", [("A", 2.)], [("B", 1.)])).unwrap();
    for n in [1, 2] {
        println!("F08 n={n} {:?} {:?}", net.propensities(&[n, 0], 1.),
            gillespie_direct(&net, &[n, 0], 1., 100., 10, &mut Rng::from_seed(1)));
    }

    for (last, x, value, buckets) in [(0, 1, 1e-4, 4), (1, 6, 1., 3)] {
        let mut a = Space::new(3).unwrap();
        a.alloc_rect(0, [0, 0], [last, 0]).unwrap();
        a.set(Cell::new(x, 0), value);
        let mut config = ScheduleConfig::default();
        if last == 1 { config.sleep_after = 1; }
        let mut s = Schedule::with_buckets(config, buckets);
        let r = run(&mut a, &mut s, &Advection::new([1., 0.], 1.), 1);
        let row: Vec<_> = (x..x+5).map(|i| a.get(Cell::new(i, 0)).unwrap()).collect();
        println!("F09/F10 buckets={buckets} row={row:?} mass={}", r.mass_end);
    }

    for (start, reservoir, dt) in [(None, 100., 1.), (Some(0), 100., 1.), (Some(1), 0., 10.)] {
        let mut s = SpatialSsa3::new(ReactionNetwork::new(["A"]).unwrap(),
            SpatialGrid3::uniform(1, 1, 1, 1., 0.).unwrap(), 1).unwrap();
        if let Some(n) = start { s.seed_all(&[n]).unwrap(); }
        s.set_wall(WallSide3::Left, Wall::permeable(1, reservoir, 1.)).unwrap();
        let r = s.step(dt).unwrap();
        println!("F17/F18 start={start:?} in={:?} out={:?} mean={:?}",
            r.wall_inflow, r.wall_outflow, s.mean_counts(Cell3::new(0, 0, 0)));
    }
    println!("F18 expected {}", exponential(&mut Rng::from_seed(1), 1.) / 10.);
    let basis = std::panic::catch_unwind(|| SpectralBasis::new(6, 8, 1));
    println!("F22 panicked={} error={:?}", basis.is_err(), basis.ok().and_then(Result::err));
}
RS
cargo run --quiet --manifest-path "$client/Cargo.toml"
)
```

## Linux performance probe

Run this block on each revision. The first two numbers give microseconds of
CPU time per APIC scatter and accepted cosine prediction. The next two groups
each show microseconds per adaptive step, cells at each level, final energy
and register residual, first for the flat grid and then for local refinement.
The timer reads the calling thread’s scheduled CPU time from Linux procfs.
The first invocation of each kernel warms up the data before timing.
Compare medians across runs. The final two processes measure peak virtual
and resident memory before and after computing gradients. On the original
revision the level-three process needs roughly 2.5 GiB of virtual address
space.

```bash
(
set -eu
client=$(mktemp -d)
mkdir -p "$client/src/bin"
cat > "$client/Cargo.toml" <<'TOML'
[package]
name = "physis-cost-probe"
version = "0.0.0"
edition = "2024"

[dependencies]
TOML
for name in discir mpm surrogate; do
    printf 'physis-%s = { path = "%s/crates/physis-%s" }\n' "$name" "$PWD" "$name" >> "$client/Cargo.toml"
done
cat > "$client/src/bin/cpu.rs" <<'RS'
use physis_discir::{
    Grid3D,
    amr3d::{AmrConfig3D, AmrDomain3D},
};
use physis_mpm::*;
use physis_surrogate::{Field, Regime, SpectralBasis, SpectralOperator, Surrogate};
use std::hint::black_box;
fn cpu_ns() -> u64 {
    std::fs::read_to_string("/proc/self/schedstat")
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}
fn time(n: usize, mut f: impl FnMut()) {
    f();
    let start = cpu_ns();
    for _ in 0..n {
        f();
    }
    print!(" {:.1}", (cpu_ns() - start) as f64 / 1e3 / n as f64);
}
fn main() {
    let grid = Grid3D::new(0., 0., 0., 1., 1., 1., 40, 40, 40).unwrap();
    let mut grid = NodeGrid::new(grid);
    let mat = NeoHookean::from_youngs(2e5, 0.3, 1000.).unwrap();
    let particles: Vec<_> = (0..2000)
        .map(|i| {
            Particle::at_rest(
                [
                    0.01 + 0.047 * (i % 20) as f64,
                    0.01 + 0.047 * ((i / 20) % 20) as f64,
                    0.1 + 0.15 * (i / 400) as f64,
                ],
                0.0123,
                0.0000123,
            )
        })
        .collect();
    time(110, || {
        let audit = black_box(scatter(&particles, &mut grid, &mat, TransferScheme::Apic).unwrap());
        assert!(audit.mass_is_exact());
    });
    let b = SpectralBasis::new(32, 32, 6).unwrap();
    let op = SpectralOperator::new(b, Regime::standard(32, 32, 6));
    let f = Field::from_values(
        32,
        32,
        (0..1024)
            .map(|i| 1. + 0.01 * (std::f64::consts::PI * ((i % 32) as f64 + 0.5) / 32.).cos())
            .collect(),
    )
    .unwrap();
    time(3100, || {
        black_box(op.step(black_box(&f)).unwrap());
    });
    for split in [false, true] {
        let mut amr = AmrDomain3D::adaptive(
            AmrConfig3D {
                bricks: [3; 3],
                max_level: 2,
                dt: 0.05,
                velocity: [0.1, 0., 0.],
                diffusivity: 0.01,
                ..Default::default()
            },
            |x, y, z| {
                if split && x < 4.0 && y < 4.0 && z < 4.0 {
                    1.
                } else {
                    0.
                }
            },
        )
        .unwrap();
        amr.adapt();
        time(60, || {
            amr.advance();
        });
        let r = amr.run(0);
        print!(
            " {:?} {:.14} {:.2}",
            r.cells_per_level, r.energy_end, r.register_residual
        );
    }
    println!();
}
RS
cat > "$client/src/bin/memory.rs" <<'RS'
use physis_discir::amr3d::Patch3D;
fn report() {
    for line in std::fs::read_to_string("/proc/self/status").unwrap().lines(){
        if line.starts_with("VmPeak:") || line.starts_with("VmHWM:") {print!("{line} ");}
    }
    println!();
}
fn main(){
    let level: u8 = std::env::args().nth(1).unwrap().parse().unwrap();
    let patch = Patch3D::new(level, [10; 3]).unwrap();
    println!("max_level = {level}, used = {}",patch.used_max_level());
    report();
    let gradients = patch.gradients();
    assert!(gradients.values().all(|v| *v == 0.));
    report();
}
RS
cargo build --release --quiet --manifest-path "$client/Cargo.toml" --bin cpu
for sample in {1..7}; do
    cargo run --release --quiet --manifest-path "$client/Cargo.toml" --bin cpu
done
for level in 0 3; do
    cargo run --quiet --manifest-path "$client/Cargo.toml" --bin memory -- "$level"
done
)
```
