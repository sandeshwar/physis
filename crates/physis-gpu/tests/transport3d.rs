//! Agreement and conservation tests for the 3D double-single transport kernel.
//!
//! The GPU step is compared directly with `physis-discir`'s
//! `AdvectionDiffusion3D` (second-order upwind, Heun, harmonic conductivity,
//! piecewise capacity, Neumann walls) on the same data. Every test skips
//! cleanly when no GPU adapter is available.

use physis_discir::{
    AdvectionDiffusion3D, AdvectionScheme, Bc, Bounds3D, CflControl3D, FaceVector3D,
    Grid3D as CpuGrid3D, Location3D, Scalar3D, TimeScheme,
};
use physis_gpu::{
    AdvectionScheme3D, ConservationAudit3D, Device, DsTransportSolver3D, Grid3D, TimeScheme3D,
    TransportBc3D, TransportBounds3D, TransportModel3D,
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
    velocity: [f64; 3],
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

fn fixture(n: u32, velocity: [f64; 3], hot: bool) -> Fixture {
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
                if hot {
                    gpu_field[index] = if inside { 600.0 } else { 293.15 };
                }
                cpu_capacity.set_value(x, y, z, capacity);
                cpu_diffusivity.set_value(x, y, z, diffusivity);
            }
        }
    }
    let cpu_field = if hot {
        let mut field = Scalar3D::constant(cpu_grid.clone(), Location3D::Cell, 293.15);
        for z in 0..nx {
            for y in 0..nx {
                for x in 0..nx {
                    let [cx, cy, cz] = cpu_grid.cell_center(x, y, z);
                    let inside = ((cx - centre) * (cx - centre)
                        + (cy - centre) * (cy - centre)
                        + (cz - centre) * (cz - centre))
                        .sqrt()
                        <= radius;
                    if inside {
                        field.set_value(x, y, z, 600.0);
                    }
                }
            }
        }
        field
    } else {
        let field = Scalar3D::from_fn(cpu_grid.clone(), Location3D::Cell, |x, y, z| {
            smooth(x, y, z)
        });
        for z in 0..nx {
            for y in 0..nx {
                for x in 0..nx {
                    let index = gpu_grid.index(x as u32, y as u32, z as u32);
                    gpu_field[index] = field.value(x as isize, y as isize, z as isize);
                }
            }
        }
        field
    };
    cpu_capacity.set_bounds(Bounds3D::neumann());
    cpu_diffusivity.set_bounds(Bounds3D::neumann());
    Fixture {
        gpu_grid,
        cpu_grid,
        dx,
        velocity,
        gpu_capacity,
        gpu_diffusivity,
        cpu_capacity,
        cpu_diffusivity,
        gpu_field,
        cpu_field,
    }
}

fn cpu_model(fixture: &Fixture, scheme: AdvectionScheme, time: TimeScheme) -> AdvectionDiffusion3D {
    let mut velocity = FaceVector3D::uniform(&fixture.cpu_grid, fixture.velocity);
    velocity.set_bounds(Bounds3D::neumann());
    AdvectionDiffusion3D::from_fields(velocity, fixture.cpu_diffusivity.clone())
        .with_capacity(fixture.cpu_capacity.clone())
        .with_scheme(scheme)
        .with_time(time)
        .with_bounds(Bounds3D::neumann())
}

fn gpu_model(fixture: &Fixture, scheme: AdvectionScheme3D, time: TimeScheme3D) -> TransportModel3D {
    TransportModel3D::new(
        fixture.dx,
        fixture.dx,
        fixture.dx,
        fixture.velocity,
        fixture.gpu_capacity.clone(),
        fixture.gpu_diffusivity.clone(),
        MAX_COURANT,
    )
    .with_scheme(scheme)
    .with_time(time)
}

fn max_relative(gpu: &[f64], cpu: &Scalar3D, fixture: &Fixture) -> f64 {
    let mut worst = 0.0_f64;
    for z in 0..fixture.gpu_grid.nz() {
        for y in 0..fixture.gpu_grid.ny() {
            for x in 0..fixture.gpu_grid.nx() {
                let index = fixture.gpu_grid.index(x, y, z);
                let expected = cpu.value(x as isize, y as isize, z as isize);
                let scale = expected.abs().max(1.0);
                worst = worst.max((gpu[index] - expected).abs() / scale);
            }
        }
    }
    worst
}

#[test]
fn device_matches_the_f64_reference_after_50_steps() {
    let Some((device, _guard)) = device_or_skip("device_matches_the_f64_reference_after_50_steps")
    else {
        return;
    };
    let fixture = fixture(24, VELOCITY, false);
    let cpu_model = cpu_model(
        &fixture,
        AdvectionScheme::SecondOrderUpwind,
        TimeScheme::Heun,
    );
    let mut solver = DsTransportSolver3D::new(
        &device,
        fixture.gpu_grid,
        gpu_model(
            &fixture,
            AdvectionScheme3D::SecondOrderUpwind,
            TimeScheme3D::Heun,
        ),
    )
    .expect("solver");
    let dt = solver.stable_dt();
    let cpu_dt = CflControl3D::new(MAX_COURANT)
        .stable_dt(&cpu_model)
        .expect("the driven domain has a CFL limit");
    assert!(
        (dt - cpu_dt).abs() <= 1.0e-12 * cpu_dt,
        "solver stable_dt {dt:e} differs from CflControl3D {cpu_dt:e}"
    );
    solver.upload_state(&fixture.gpu_field).expect("upload");

    let mut reference = fixture.cpu_field.clone();
    for _ in 0..50 {
        solver.step(dt).expect("step");
        reference = reference.advance(&cpu_model, dt).expect("cpu step").state;
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, &fixture);
    println!("50-step 3D double-single vs CPU f64: {error:.3e}");
    assert!(error < 1.0e-9, "3D double-single drifted to {error:.3e}");
}

#[test]
fn euler_and_upwind_match_the_cpu_reference() {
    let Some((device, _guard)) = device_or_skip("euler_and_upwind_match_the_cpu_reference") else {
        return;
    };
    for (scheme3d, scheme_cpu, time3d, time_cpu) in [
        (
            AdvectionScheme3D::Upwind,
            AdvectionScheme::Upwind,
            TimeScheme3D::Euler,
            TimeScheme::Euler,
        ),
        (
            AdvectionScheme3D::SecondOrderUpwind,
            AdvectionScheme::SecondOrderUpwind,
            TimeScheme3D::Euler,
            TimeScheme::Euler,
        ),
        (
            AdvectionScheme3D::Upwind,
            AdvectionScheme::Upwind,
            TimeScheme3D::Heun,
            TimeScheme::Heun,
        ),
        (
            AdvectionScheme3D::LimitedSecondOrderUpwind,
            AdvectionScheme::LimitedSecondOrderUpwind,
            TimeScheme3D::Heun,
            TimeScheme::Heun,
        ),
    ] {
        let fixture = fixture(16, VELOCITY, false);
        let cpu_model = cpu_model(&fixture, scheme_cpu, time_cpu);
        let mut solver = DsTransportSolver3D::new(
            &device,
            fixture.gpu_grid,
            gpu_model(&fixture, scheme3d, time3d),
        )
        .expect("solver");
        let dt = solver.stable_dt();
        solver.upload_state(&fixture.gpu_field).expect("upload");
        let mut reference = fixture.cpu_field.clone();
        for _ in 0..20 {
            solver.step(dt).expect("step");
            reference = reference.advance(&cpu_model, dt).expect("cpu step").state;
        }
        let out = solver.read_f64().expect("read");
        let error = max_relative(&out, &reference, &fixture);
        println!("{scheme3d:?}/{time3d:?} 20-step max relative difference: {error:.3e}");
        // The minmod branch is discontinuous at a local extremum: when both
        // one-sided differences are round-off near zero, double-single and
        // f64 can pick opposite branches and shift a face value by ~1e-9
        // relative, which then diffuses away.
        let tolerance = if scheme3d == AdvectionScheme3D::LimitedSecondOrderUpwind {
            1.0e-8
        } else {
            1.0e-9
        };
        assert!(
            error < tolerance,
            "{scheme3d:?}/{time3d:?} drifted to {error:.3e}"
        );
    }
}

#[test]
fn closed_domain_keeps_energy_drift_under_1e12_over_500_steps() {
    let Some((device, _guard)) =
        device_or_skip("closed_domain_keeps_energy_drift_under_1e12_over_500_steps")
    else {
        return;
    };
    let fixture = fixture(20, [0.0, 0.0, 0.0], true);
    let mut solver = DsTransportSolver3D::new(
        &device,
        fixture.gpu_grid,
        gpu_model(
            &fixture,
            AdvectionScheme3D::SecondOrderUpwind,
            TimeScheme3D::Heun,
        ),
    )
    .expect("solver");
    let dt = solver.stable_dt();
    solver.upload_state(&fixture.gpu_field).expect("upload");
    let volume = solver.cell_volume();
    let initial = solver.read_f64().expect("read");
    let mut audit =
        ConservationAudit3D::new(fixture.gpu_grid, volume, &fixture.gpu_capacity, &initial);

    let steps = 500_u32;
    let census = steps.div_ceil(8).max(1);
    let mut done = 0;
    while done < steps {
        let chunk = census.min(steps - done);
        for _ in 0..chunk {
            solver.step(dt).expect("step");
        }
        done += chunk;
        let out = solver.read_f64().expect("read");
        let (inflow, outflow) = solver.boundary_totals();
        audit.record(&out, inflow, outflow);
    }
    let drift = audit.max_relative_drift();
    println!(
        "500-step 3D energy drift: {drift:.3e} ({} census buckets, boundary in/out {:.3e}/{:.3e})",
        audit.buckets(),
        solver.boundary_totals().0,
        solver.boundary_totals().1
    );
    assert!(drift < 1.0e-12, "3D energy drifted by {drift:.3e}");
}

#[test]
fn boundary_totals_match_the_cpu_ledger() {
    let Some((device, _guard)) = device_or_skip("boundary_totals_match_the_cpu_ledger") else {
        return;
    };
    let fixture = fixture(12, VELOCITY, false);
    let cpu_model = cpu_model(
        &fixture,
        AdvectionScheme::SecondOrderUpwind,
        TimeScheme::Heun,
    );
    let mut solver = DsTransportSolver3D::new(
        &device,
        fixture.gpu_grid,
        gpu_model(
            &fixture,
            AdvectionScheme3D::SecondOrderUpwind,
            TimeScheme3D::Heun,
        ),
    )
    .expect("solver");
    let dt = solver.stable_dt();
    solver.upload_state(&fixture.gpu_field).expect("upload");

    let mut reference = fixture.cpu_field.clone();
    let (mut cpu_in, mut cpu_out) = (0.0_f64, 0.0_f64);
    for _ in 0..5 {
        solver.step(dt).expect("step");
        let step = reference.advance(&cpu_model, dt).expect("cpu step");
        let balance = step.fluxes.boundary_balance(&fixture.cpu_grid, dt);
        cpu_in += balance.inflow;
        cpu_out += balance.outflow;
        reference = step.state;
    }
    solver.read_f64().expect("read");
    let (gpu_in, gpu_out) = solver.boundary_totals();
    let scale = cpu_in.abs().max(cpu_out.abs()).max(1.0);
    println!(
        "boundary totals: GPU in/out {gpu_in:.6e}/{gpu_out:.6e}, CPU {cpu_in:.6e}/{cpu_out:.6e}"
    );
    assert!((gpu_in - cpu_in).abs() / scale < 1.0e-9, "inflow differs");
    assert!(
        (gpu_out - cpu_out).abs() / scale < 1.0e-9,
        "outflow differs"
    );
}

#[test]
fn dirichlet_walls_match_the_cpu_reference() {
    let Some((device, _guard)) = device_or_skip("dirichlet_walls_match_the_cpu_reference") else {
        return;
    };
    let mut fixture = fixture(16, VELOCITY, false);
    let cpu_bounds = Bounds3D {
        left: Bc::Dirichlet(310.0),
        right: Bc::Dirichlet(280.0),
        bottom: Bc::Dirichlet(300.0),
        top: Bc::Dirichlet(330.0),
        back: Bc::Dirichlet(290.0),
        front: Bc::Dirichlet(315.0),
    };
    let gpu_bounds = TransportBounds3D {
        left: TransportBc3D::Dirichlet(310.0),
        right: TransportBc3D::Dirichlet(280.0),
        bottom: TransportBc3D::Dirichlet(300.0),
        top: TransportBc3D::Dirichlet(330.0),
        back: TransportBc3D::Dirichlet(290.0),
        front: TransportBc3D::Dirichlet(315.0),
    };
    fixture.cpu_field.set_bounds(cpu_bounds);
    let cpu_model = cpu_model(
        &fixture,
        AdvectionScheme::SecondOrderUpwind,
        TimeScheme::Heun,
    );
    let mut solver = DsTransportSolver3D::new(
        &device,
        fixture.gpu_grid,
        gpu_model(
            &fixture,
            AdvectionScheme3D::SecondOrderUpwind,
            TimeScheme3D::Heun,
        )
        .with_bounds(gpu_bounds),
    )
    .expect("solver");
    let dt = solver.stable_dt();
    solver.upload_state(&fixture.gpu_field).expect("upload");

    let mut reference = fixture.cpu_field.clone();
    let (mut cpu_in, mut cpu_out) = (0.0_f64, 0.0_f64);
    for _ in 0..50 {
        solver.step(dt).expect("step");
        let step = reference.advance(&cpu_model, dt).expect("cpu step");
        let balance = step.fluxes.boundary_balance(&fixture.cpu_grid, dt);
        cpu_in += balance.inflow;
        cpu_out += balance.outflow;
        reference = step.state;
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, &fixture);
    let (gpu_in, gpu_out) = solver.boundary_totals();
    let scale = cpu_in.abs().max(cpu_out.abs()).max(1.0);
    let ledger_error = (gpu_in - cpu_in).abs().max((gpu_out - cpu_out).abs()) / scale;
    println!(
        "Dirichlet 50-step max relative difference: {error:.3e}; boundary in/out GPU {gpu_in:.6e}/{gpu_out:.6e}, CPU {cpu_in:.6e}/{cpu_out:.6e}"
    );
    assert!(error < 1.0e-9, "Dirichlet walls drifted to {error:.3e}");
    assert!(
        ledger_error < 1.0e-9,
        "Dirichlet boundary ledger differs by {ledger_error:.3e}"
    );
}

#[test]
fn periodic_box_matches_the_cpu_reference() {
    let Some((device, _guard)) = device_or_skip("periodic_box_matches_the_cpu_reference") else {
        return;
    };
    let mut fixture = fixture(16, VELOCITY, false);
    fixture.cpu_field.set_bounds(Bounds3D::periodic());
    let cpu_model = cpu_model(
        &fixture,
        AdvectionScheme::SecondOrderUpwind,
        TimeScheme::Heun,
    );
    let mut solver = DsTransportSolver3D::new(
        &device,
        fixture.gpu_grid,
        gpu_model(
            &fixture,
            AdvectionScheme3D::SecondOrderUpwind,
            TimeScheme3D::Heun,
        )
        .with_bounds(TransportBounds3D::periodic()),
    )
    .expect("solver");
    let dt = solver.stable_dt();
    solver.upload_state(&fixture.gpu_field).expect("upload");

    let mut reference = fixture.cpu_field.clone();
    for _ in 0..50 {
        solver.step(dt).expect("step");
        reference = reference.advance(&cpu_model, dt).expect("cpu step").state;
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, &fixture);
    println!("Periodic 50-step max relative difference: {error:.3e}");
    assert!(error < 1.0e-9, "Periodic box drifted to {error:.3e}");
}

#[test]
fn periodic_box_conserves_energy() {
    let Some((device, _guard)) = device_or_skip("periodic_box_conserves_energy") else {
        return;
    };
    let fixture = fixture(16, VELOCITY, false);
    let mut solver = DsTransportSolver3D::new(
        &device,
        fixture.gpu_grid,
        gpu_model(
            &fixture,
            AdvectionScheme3D::SecondOrderUpwind,
            TimeScheme3D::Heun,
        )
        .with_bounds(TransportBounds3D::periodic()),
    )
    .expect("solver");
    let dt = solver.stable_dt();
    solver.upload_state(&fixture.gpu_field).expect("upload");
    let volume = solver.cell_volume();
    let initial = solver.read_f64().expect("read");
    let mut audit =
        ConservationAudit3D::new(fixture.gpu_grid, volume, &fixture.gpu_capacity, &initial);

    let steps = 200_u32;
    let census = steps / 8;
    for _ in 0..8 {
        for _ in 0..census {
            solver.step(dt).expect("step");
        }
        let out = solver.read_f64().expect("read");
        let (inflow, outflow) = solver.boundary_totals();
        audit.record(&out, inflow, outflow);
    }
    let drift = audit.max_relative_drift();
    let (inflow, outflow) = solver.boundary_totals();
    println!(
        "Periodic 200-step energy drift: {drift:.3e} (boundary in/out {inflow:.3e}/{outflow:.3e})"
    );
    assert!(
        drift < 1.0e-12,
        "periodic box energy drifted by {drift:.3e}"
    );
}

#[test]
fn a_uniform_field_is_untouched() {
    let Some((device, _guard)) = device_or_skip("a_uniform_field_is_untouched") else {
        return;
    };
    let grid = Grid3D::cube(12).expect("grid");
    let mut field = vec![0.0; grid.len()];
    for z in 0..grid.nz() {
        for y in 0..grid.ny() {
            for x in 0..grid.nx() {
                field[grid.index(x, y, z)] = 293.15;
            }
        }
    }
    let capacity = vec![1.0; grid.len()];
    let diffusivity = vec![1.0e-2; grid.len()];
    let mut solver = DsTransportSolver3D::new(
        &device,
        grid,
        TransportModel3D::new(
            1.0 / 12.0,
            1.0 / 12.0,
            1.0 / 12.0,
            [0.0; 3],
            capacity,
            diffusivity,
            0.5,
        ),
    )
    .expect("solver");
    solver.upload_state(&field).expect("upload");
    solver.step(0.005).expect("step");
    let out = solver.read_f64().expect("read");
    let worst = (0..grid.nz())
        .flat_map(|z| (0..grid.ny()).flat_map(move |y| (0..grid.nx()).map(move |x| (x, y, z))))
        .map(|(x, y, z)| (out[grid.index(x, y, z)] - 293.15).abs())
        .fold(0.0_f64, f64::max);
    println!("worst uniform-field change: {worst:.3e}");
    assert!(worst < 1.0e-10, "a uniform field moved by {worst:.3e}");
}

#[test]
fn periodic_material_seams_transfer_the_same_heat_on_both_sides() {
    use physis_gpu::CoupledModel3D;
    let Some((device, _guard)) = device_or_skip("periodic material seams") else {
        return;
    };
    let grid = Grid3D::cube(4).unwrap();
    let mut capacity = vec![1.0; grid.len()];
    let mut field = vec![0.0; grid.len()];
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                if [x, y, z].contains(&3) {
                    capacity[grid.index(x, y, z)] = 2.0;
                    field[grid.index(x, y, z)] = 1.0;
                }
            }
        }
    }
    let diffusivity = vec![1.0; grid.len()];
    let uniform = TransportModel3D::new(
        1.0,
        1.0,
        1.0,
        [0.5; 3],
        capacity.clone(),
        diffusivity.clone(),
        0.5,
    )
    .with_scheme(AdvectionScheme3D::Upwind)
    .with_time(TimeScheme3D::Euler)
    .with_bounds(TransportBounds3D::periodic());
    let faces = vec![0.5; 5 * 4 * 4];
    let coupled = CoupledModel3D::new(
        1.0,
        1.0,
        1.0,
        faces.clone(),
        faces.clone(),
        faces,
        capacity,
        diffusivity,
        0.5,
    )
    .with_scheme(AdvectionScheme3D::Upwind)
    .with_time(TimeScheme3D::Euler)
    .with_bounds(TransportBounds3D::periodic());
    for mut solver in [
        DsTransportSolver3D::new(&device, grid, uniform).unwrap(),
        DsTransportSolver3D::new_coupled(&device, grid, coupled).unwrap(),
    ] {
        solver.upload_state(&field).unwrap();
        let dt = 1.0 / 32.0;
        solver.step(dt).unwrap();
        let updated = solver.read_f64().unwrap();
        // Each low face receives advection 0.5 * 2 plus conduction
        // harmonic(1, 2) = 4/3. The three other faces are cold.
        let corner = updated[grid.index(0, 0, 0)];
        assert!((corner - 7.0 * dt).abs() < 1e-12, "corner = {corner}");
        let (inflow, outflow) = solver.boundary_totals();
        assert!(
            inflow > 0.0 && (inflow - outflow).abs() < 1e-12,
            "flux = {inflow}, {outflow}"
        );
    }
}
