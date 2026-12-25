//! Agreement tests for the tiled 3D double-single transport solver.
//!
//! The tiled solver runs the dense 3D stage kernel over a packed brick layout
//! with a device-side halo gather and a tiled boundary-balance pass. These
//! tests check the two references the decomposition has to preserve:
//!
//! * the dense GPU 3D solver, bit for bit, on an advection–diffusion fixture
//!   (the halo gather must reproduce the dense Neumann clamp exactly);
//! * `physis_discir::AdvectionDiffusion3D`, on the same fixture after 20 steps.
//!
//! Every test skips cleanly when no GPU adapter is available.

use physis_discir::{
    AdvectionDiffusion3D, AdvectionScheme, Bounds3D, CflControl3D, FaceVector3D,
    Grid3D as CpuGrid3D, Location3D, Scalar3D, TimeScheme,
};
use physis_gpu::{
    AdvectionScheme3D, Device, DsTiledTransportSolver3D, DsTransportSolver3D, Grid3D, TimeScheme3D,
    TransportBounds3D, TransportModel3D,
};

const FLUID_CAPACITY: f64 = 4.0e6;
const FLUID_DIFFUSIVITY: f64 = 1.0e-3;
const SOLID_CAPACITY: f64 = 4.5e6;
const SOLID_DIFFUSIVITY: f64 = 1.0e-2;
const VELOCITY: [f64; 3] = [0.2, -0.1, 0.05];
const MAX_COURANT: f64 = 0.5;

/// One GPU test at a time: the Metal driver drops map callbacks when several
/// command streams wait on it at once.
fn device_or_skip(test: &str) -> Option<(Device, std::sync::MutexGuard<'static, ()>)> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match Device::new() {
        Ok(device) => Some((device, guard)),
        Err(err) => {
            eprintln!("skipping {test}: no usable GPU adapter ({err})");
            None
        }
    }
}

struct Fixture {
    gpu_grid: Grid3D,
    cpu_grid: CpuGrid3D,
    dx: f64,
    gpu_capacity: Vec<f64>,
    gpu_diffusivity: Vec<f64>,
    cpu_capacity: Scalar3D,
    cpu_diffusivity: Scalar3D,
    gpu_field: Vec<f64>,
    cpu_field: Scalar3D,
}

fn smooth(x: f64, y: f64, z: f64) -> f64 {
    let pi = std::f64::consts::PI;
    300.0 + 20.0 * (pi * x).sin() * (pi * y).cos() + 10.0 * (pi * z).sin()
}

fn fixture(n: u32) -> Fixture {
    let cpu_grid = CpuGrid3D::cube(1.0, n as usize).expect("cpu grid");
    let gpu_grid = Grid3D::cube(n).expect("gpu grid");
    let dx = cpu_grid.dx();
    let nx = n as usize;

    let mut cpu_capacity = Scalar3D::constant(cpu_grid.clone(), Location3D::Cell, FLUID_CAPACITY);
    let mut cpu_diffusivity =
        Scalar3D::constant(cpu_grid.clone(), Location3D::Cell, FLUID_DIFFUSIVITY);
    let mut gpu_capacity = vec![0.0; gpu_grid.len()];
    let mut gpu_diffusivity = vec![0.0; gpu_grid.len()];
    let mut gpu_field = vec![0.0; gpu_grid.len()];
    let centre = 0.5;
    let radius = 0.3;
    for z in 0..nx {
        for y in 0..nx {
            for x in 0..nx {
                let [cx, cy, cz] = cpu_grid.cell_center(x, y, z);
                let inside = ((cx - centre) * (cx - centre)
                    + (cy - centre) * (cy - centre)
                    + (cz - centre) * (cz - centre))
                    .sqrt()
                    <= radius;
                let (capacity, diffusivity) = if inside {
                    (SOLID_CAPACITY, SOLID_DIFFUSIVITY)
                } else {
                    (FLUID_CAPACITY, FLUID_DIFFUSIVITY)
                };
                let index = gpu_grid.index(x as u32, y as u32, z as u32);
                gpu_capacity[index] = capacity;
                gpu_diffusivity[index] = diffusivity;
                cpu_capacity.set_value(x, y, z, capacity);
                cpu_diffusivity.set_value(x, y, z, diffusivity);
            }
        }
    }
    let cpu_field = Scalar3D::from_fn(cpu_grid.clone(), Location3D::Cell, |x, y, z| {
        smooth(x, y, z)
    });
    for z in 0..nx {
        for y in 0..nx {
            for x in 0..nx {
                let index = gpu_grid.index(x as u32, y as u32, z as u32);
                gpu_field[index] = cpu_field.value(x as isize, y as isize, z as isize);
            }
        }
    }
    cpu_capacity.set_bounds(Bounds3D::neumann());
    cpu_diffusivity.set_bounds(Bounds3D::neumann());
    Fixture {
        gpu_grid,
        cpu_grid,
        dx,
        gpu_capacity,
        gpu_diffusivity,
        cpu_capacity,
        cpu_diffusivity,
        gpu_field,
        cpu_field,
    }
}

fn gpu_model(fixture: &Fixture) -> TransportModel3D {
    TransportModel3D::new(
        fixture.dx,
        fixture.dx,
        fixture.dx,
        VELOCITY,
        fixture.gpu_capacity.clone(),
        fixture.gpu_diffusivity.clone(),
        MAX_COURANT,
    )
    .with_scheme(AdvectionScheme3D::SecondOrderUpwind)
    .with_time(TimeScheme3D::Heun)
}

#[test]
fn tiled_3d_gpu_matches_dense_gpu_bit_for_bit() {
    let Some((device, _guard)) = device_or_skip("tiled_3d_gpu_matches_dense_gpu_bit_for_bit")
    else {
        return;
    };
    let fixture = fixture(16);
    let model = gpu_model(&fixture);
    let mut dense =
        DsTransportSolver3D::new(&device, fixture.gpu_grid, model.clone()).expect("dense solver");
    let dt = dense.stable_dt();
    dense.upload_state(&fixture.gpu_field).expect("upload");
    for _ in 0..10 {
        dense.step(dt).expect("dense step");
    }
    let reference = dense.read_f64().expect("dense read");
    let (dense_in, dense_out) = dense.boundary_totals();

    for bricks in [[1, 1, 1], [2, 2, 2], [2, 1, 2], [2, 2, 4]] {
        let mut tiled =
            DsTiledTransportSolver3D::new(&device, fixture.gpu_grid, bricks, model.clone())
                .expect("tiled solver");
        assert_eq!(
            tiled.stable_dt().to_bits(),
            dt.to_bits(),
            "tiled stable_dt differs from dense for {bricks:?}"
        );
        tiled.upload_state(&fixture.gpu_field).expect("upload");
        for _ in 0..10 {
            tiled.step(dt).expect("tiled step");
        }
        let result = tiled.read_f64().expect("tiled read");
        let mut differing = 0usize;
        let mut largest = 0.0_f64;
        for z in 0..fixture.gpu_grid.nz() {
            for y in 0..fixture.gpu_grid.ny() {
                for x in 0..fixture.gpu_grid.nx() {
                    let index = fixture.gpu_grid.index(x, y, z);
                    let expected = reference[index];
                    let actual = result[index];
                    if actual.to_bits() != expected.to_bits() {
                        differing += 1;
                        largest = largest.max((actual - expected).abs());
                    }
                }
            }
        }
        println!("bricks {bricks:?}: {differing} differing cells vs dense, largest {largest:e}");
        assert_eq!(
            differing, 0,
            "the halo gather changed the dense arithmetic for bricks {bricks:?}"
        );
        let (tiled_in, tiled_out) = tiled.boundary_totals();
        assert_eq!(
            tiled_in.to_bits(),
            dense_in.to_bits(),
            "inflow differs for {bricks:?}"
        );
        assert_eq!(
            tiled_out.to_bits(),
            dense_out.to_bits(),
            "outflow differs for {bricks:?}"
        );
    }
}

#[test]
fn tiled_3d_gpu_matches_the_dense_cpu_solver() {
    let Some((device, _guard)) = device_or_skip("tiled_3d_gpu_matches_the_dense_cpu_solver") else {
        return;
    };
    let fixture = fixture(16);
    let mut velocity = FaceVector3D::uniform(&fixture.cpu_grid, VELOCITY);
    velocity.set_bounds(Bounds3D::neumann());
    let cpu_model = AdvectionDiffusion3D::from_fields(velocity, fixture.cpu_diffusivity.clone())
        .with_capacity(fixture.cpu_capacity.clone())
        .with_scheme(AdvectionScheme::SecondOrderUpwind)
        .with_time(TimeScheme::Heun)
        .with_bounds(Bounds3D::neumann());
    let cpu_dt = CflControl3D::new(MAX_COURANT)
        .stable_dt(&cpu_model)
        .expect("the driven domain has a CFL limit");

    let mut tiled =
        DsTiledTransportSolver3D::new(&device, fixture.gpu_grid, [2, 2, 2], gpu_model(&fixture))
            .expect("tiled solver");
    let dt = tiled.stable_dt();
    assert!(
        (dt - cpu_dt).abs() <= 1.0e-12 * cpu_dt,
        "tiled stable_dt {dt:e} differs from CflControl3D {cpu_dt:e}"
    );
    tiled.upload_state(&fixture.gpu_field).expect("upload");
    let mut reference = fixture.cpu_field.clone();
    for _ in 0..20 {
        tiled.step(dt).expect("tiled step");
        reference = reference.advance(&cpu_model, dt).expect("cpu step").state;
    }
    let out = tiled.read_f64().expect("read");
    let mut worst = 0.0_f64;
    for z in 0..fixture.gpu_grid.nz() {
        for y in 0..fixture.gpu_grid.ny() {
            for x in 0..fixture.gpu_grid.nx() {
                let index = fixture.gpu_grid.index(x, y, z);
                let expected = reference.value(x as isize, y as isize, z as isize);
                let scale = expected.abs().max(1.0);
                worst = worst.max((out[index] - expected).abs() / scale);
            }
        }
    }
    println!("tiled 3D GPU vs CPU f64 after 20 steps: {worst:.3e}");
    assert!(worst < 1.0e-9, "tiled 3D drifted to {worst:.3e}");
}

#[test]
fn tiled_3d_rejects_a_decomposition_that_does_not_fit() {
    let Some((device, _guard)) =
        device_or_skip("tiled_3d_rejects_a_decomposition_that_does_not_fit")
    else {
        return;
    };
    let fixture = fixture(16);
    let model = gpu_model(&fixture);
    assert!(
        DsTiledTransportSolver3D::new(&device, fixture.gpu_grid, [3, 3, 3], model.clone()).is_err()
    );
    assert!(
        DsTiledTransportSolver3D::new(&device, fixture.gpu_grid, [4, 4, 2], model.clone()).is_err()
    );
    assert!(DsTiledTransportSolver3D::new(&device, fixture.gpu_grid, [0, 1, 1], model).is_err());

    let periodic = gpu_model(&fixture).with_bounds(TransportBounds3D::periodic());
    assert!(DsTiledTransportSolver3D::new(&device, fixture.gpu_grid, [2, 2, 2], periodic).is_err());
}
