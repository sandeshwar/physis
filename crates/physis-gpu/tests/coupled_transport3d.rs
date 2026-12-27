//! Agreement and conservation tests for the 3D coupled (staggered-velocity)
//! transport kernel.
//!
//! The device step is compared directly with `physis-discir`'s
//! `AdvectionDiffusion3D` driven by a time-varying analytic incompressible
//! velocity field (direction-consistent TVD-limited second-order upwind,
//! harmonic conductivity, piecewise capacity, Neumann walls, Heun). Every test
//! skips cleanly when no GPU adapter is available.

use std::f64::consts::PI;

use physis_discir::{
    AdvectionDiffusion3D, AdvectionScheme, Bc, Bounds3D, CflControl3D, FaceVector3D,
    Grid3D as CpuGrid3D, Location3D, Scalar3D, TimeScheme,
};
use physis_gpu::{
    AdvectionScheme3D, ConservationAudit3D, CoupledModel3D, Device, DsTransportSolver3D, Grid3D,
    TimeScheme3D, TransportBc3D, TransportBounds3D,
};

const FLUID_CAPACITY: f64 = 4.0e6;
const FLUID_DIFFUSIVITY: f64 = 1.0e-3;
const SOLID_CAPACITY: f64 = 4.5e6;
const SOLID_DIFFUSIVITY: f64 = 1.0e-2;
const BASE_SPEED: f64 = 0.05;
const SWIRL_SPEED: f64 = 0.15;
const PERIOD: f64 = 1.5;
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

/// Amplitude of the time-varying Taylor-Green part.
fn swirl(t: f64) -> f64 {
    SWIRL_SPEED * (0.5 + 0.5 * (2.0 * PI * t / PERIOD).cos())
}

/// An analytic incompressible velocity field:
/// `u = BASE + A(t) sin(pi x) cos(pi y) cos(pi z)`,
/// `v = -A(t) cos(pi x) sin(pi y) cos(pi z)`, `w = 0`.
///
/// It is divergence-free for every `t`; the normal component vanishes on the
/// `y` and `z` walls, while the constant base flow crosses the `x` walls so
/// the boundary ledger is exercised.
fn analytic_velocity(x: f64, y: f64, z: f64, t: f64) -> [f64; 3] {
    let amplitude = swirl(t);
    let u = BASE_SPEED + amplitude * (PI * x).sin() * (PI * y).cos() * (PI * z).cos();
    let v = -amplitude * (PI * x).cos() * (PI * y).sin() * (PI * z).cos();
    [u, v, 0.0]
}

struct VelocityFields {
    cpu: FaceVector3D,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

fn velocity_fields(cpu_grid: &CpuGrid3D, t: f64) -> VelocityFields {
    let n = cpu_grid.nx();
    let dx = cpu_grid.dx();
    let dy = cpu_grid.dy();
    let dz = cpu_grid.dz();
    let mut ux = Scalar3D::x_face(cpu_grid.clone());
    let mut vy = Scalar3D::y_face(cpu_grid.clone());
    let mut wz = Scalar3D::z_face(cpu_grid.clone());
    let mut x = vec![0.0; (n + 1) * n * n];
    let mut y = vec![0.0; n * (n + 1) * n];
    let mut z = vec![0.0; n * n * (n + 1)];

    for k in 0..n {
        for j in 0..n {
            for i in 0..=n {
                let value = analytic_velocity(
                    i as f64 * dx,
                    (j as f64 + 0.5) * dy,
                    (k as f64 + 0.5) * dz,
                    t,
                )[0];
                ux.set_value(i, j, k, value);
                x[i + (n + 1) * (j + n * k)] = value;
            }
        }
    }
    for k in 0..n {
        for j in 0..=n {
            for i in 0..n {
                let value = analytic_velocity(
                    (i as f64 + 0.5) * dx,
                    j as f64 * dy,
                    (k as f64 + 0.5) * dz,
                    t,
                )[1];
                vy.set_value(i, j, k, value);
                y[i + n * (j + (n + 1) * k)] = value;
            }
        }
    }
    for k in 0..=n {
        for j in 0..n {
            for i in 0..n {
                let value = analytic_velocity(
                    (i as f64 + 0.5) * dx,
                    (j as f64 + 0.5) * dy,
                    k as f64 * dz,
                    t,
                )[2];
                wz.set_value(i, j, k, value);
                z[i + n * (j + n * k)] = value;
            }
        }
    }
    let mut cpu = FaceVector3D {
        x: ux,
        y: vy,
        z: wz,
    };
    cpu.set_bounds(Bounds3D::neumann());
    VelocityFields { cpu, x, y, z }
}

fn smooth(x: f64, y: f64, z: f64) -> f64 {
    300.0 + 20.0 * (PI * x).sin() * (PI * y).cos() + 10.0 * (PI * z).sin()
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
    initial_velocity: VelocityFields,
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
    let mut cpu_field = Scalar3D::constant(cpu_grid.clone(), Location3D::Cell, 0.0);
    for z in 0..nx {
        for y in 0..nx {
            for x in 0..nx {
                let [cx, cy, cz] = cpu_grid.cell_center(x, y, z);
                let radius =
                    ((cx - 0.5) * (cx - 0.5) + (cy - 0.5) * (cy - 0.5) + (cz - 0.5) * (cz - 0.5))
                        .sqrt();
                let inside = radius <= 0.3;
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
                let value = smooth(cx, cy, cz);
                gpu_field[index] = value;
                cpu_field.set_value(x, y, z, value);
            }
        }
    }
    cpu_capacity.set_bounds(Bounds3D::neumann());
    cpu_diffusivity.set_bounds(Bounds3D::neumann());
    let initial_velocity = velocity_fields(&cpu_grid, 0.0);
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
        initial_velocity,
    }
}

fn cpu_model(fixture: &Fixture, velocity: &FaceVector3D) -> AdvectionDiffusion3D {
    AdvectionDiffusion3D::from_fields(velocity.clone(), fixture.cpu_diffusivity.clone())
        .with_capacity(fixture.cpu_capacity.clone())
        .with_scheme(AdvectionScheme::LimitedSecondOrderUpwind)
        .with_time(TimeScheme::Heun)
        .with_bounds(Bounds3D::neumann())
}

fn gpu_model(fixture: &Fixture) -> CoupledModel3D {
    CoupledModel3D::new(
        fixture.dx,
        fixture.dx,
        fixture.dx,
        fixture.initial_velocity.x.clone(),
        fixture.initial_velocity.y.clone(),
        fixture.initial_velocity.z.clone(),
        fixture.gpu_capacity.clone(),
        fixture.gpu_diffusivity.clone(),
        MAX_COURANT,
    )
    .with_scheme(AdvectionScheme3D::LimitedSecondOrderUpwind)
    .with_time(TimeScheme3D::Heun)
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
fn coupled_step_matches_the_cpu_reference_with_time_varying_velocity() {
    let Some((device, _guard)) =
        device_or_skip("coupled_step_matches_the_cpu_reference_with_time_varying_velocity")
    else {
        return;
    };
    let fixture = fixture(16);
    let mut model = cpu_model(&fixture, &fixture.initial_velocity.cpu);
    let mut solver =
        DsTransportSolver3D::new_coupled(&device, fixture.gpu_grid, gpu_model(&fixture))
            .expect("coupled solver");
    let cpu_dt = CflControl3D::new(MAX_COURANT)
        .stable_dt(&model)
        .expect("the driven domain has a CFL limit");
    assert!(
        (solver.stable_dt() - cpu_dt).abs() <= 1.0e-12 * cpu_dt,
        "coupled stable_dt {:e} differs from CflControl3D {cpu_dt:e}",
        solver.stable_dt()
    );
    // The initial time has the largest swirl amplitude, so this step is stable
    // for the whole run and never gets clamped by `step`.
    let dt = 0.9 * solver.stable_dt();
    solver.upload_state(&fixture.gpu_field).expect("upload");

    let mut reference = fixture.cpu_field.clone();
    for step in 0..50 {
        let t = step as f64 * dt;
        let velocity = velocity_fields(&fixture.cpu_grid, t);
        model.velocity = velocity.cpu;
        solver
            .update_velocity(&velocity.x, &velocity.y, &velocity.z)
            .expect("velocity");
        solver.step(dt).expect("step");
        reference = reference.advance(&model, dt).expect("cpu step").state;
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, &fixture);
    println!("50-step 3D coupled GPU vs CPU f64: {error:.3e}");
    // The minmod branch is discontinuous at a local extremum: when the two
    // one-sided differences are both round-off near zero, the double-single
    // limit can take the other branch from f64 and shift a face value by
    // ~1e-9 relative, which then diffuses away.
    assert!(error < 1.0e-8, "3D coupled step drifted to {error:.3e}");
}

#[test]
fn euler_and_upwind_match_the_cpu_reference() {
    let Some((device, _guard)) = device_or_skip("euler_and_upwind_match_the_cpu_reference") else {
        return;
    };
    let fixture = fixture(12);
    let mut reference = fixture.cpu_field.clone();
    let initial = velocity_fields(&fixture.cpu_grid, 0.0);
    let mut model =
        AdvectionDiffusion3D::from_fields(initial.cpu.clone(), fixture.cpu_diffusivity.clone())
            .with_capacity(fixture.cpu_capacity.clone())
            .with_scheme(AdvectionScheme::Upwind)
            .with_time(TimeScheme::Euler)
            .with_bounds(Bounds3D::neumann());
    let gpu_model = CoupledModel3D::new(
        fixture.dx,
        fixture.dx,
        fixture.dx,
        initial.x,
        initial.y,
        initial.z,
        fixture.gpu_capacity.clone(),
        fixture.gpu_diffusivity.clone(),
        MAX_COURANT,
    )
    .with_scheme(AdvectionScheme3D::Upwind)
    .with_time(TimeScheme3D::Euler);
    let mut solver =
        DsTransportSolver3D::new_coupled(&device, fixture.gpu_grid, gpu_model).expect("solver");
    let dt = 0.9 * solver.stable_dt();
    solver.upload_state(&fixture.gpu_field).expect("upload");
    for step in 0..20 {
        let t = step as f64 * dt;
        let velocity = velocity_fields(&fixture.cpu_grid, t);
        model.velocity = velocity.cpu;
        solver
            .update_velocity(&velocity.x, &velocity.y, &velocity.z)
            .expect("velocity");
        solver.step(dt).expect("step");
        reference = reference.advance(&model, dt).expect("cpu step").state;
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, &fixture);
    println!("20-step 3D coupled Euler/upwind GPU vs CPU f64: {error:.3e}");
    assert!(
        error < 1.0e-9,
        "3D coupled Euler/upwind drifted to {error:.3e}"
    );
}

#[test]
fn coupled_dirichlet_walls_match_the_cpu_reference() {
    let Some((device, _guard)) = device_or_skip("coupled_dirichlet_walls_match_the_cpu_reference")
    else {
        return;
    };
    let mut fixture = fixture(12);
    fixture.cpu_field.set_bounds(Bounds3D {
        left: Bc::Dirichlet(310.0),
        right: Bc::Dirichlet(280.0),
        bottom: Bc::Dirichlet(300.0),
        top: Bc::Dirichlet(330.0),
        back: Bc::Dirichlet(290.0),
        front: Bc::Dirichlet(315.0),
    });
    let gpu_bounds = TransportBounds3D {
        left: TransportBc3D::Dirichlet(310.0),
        right: TransportBc3D::Dirichlet(280.0),
        bottom: TransportBc3D::Dirichlet(300.0),
        top: TransportBc3D::Dirichlet(330.0),
        back: TransportBc3D::Dirichlet(290.0),
        front: TransportBc3D::Dirichlet(315.0),
    };
    let model = cpu_model(&fixture, &fixture.initial_velocity.cpu);
    let mut solver = DsTransportSolver3D::new_coupled(
        &device,
        fixture.gpu_grid,
        gpu_model(&fixture).with_bounds(gpu_bounds),
    )
    .expect("coupled solver");
    let dt = 0.9 * solver.stable_dt();
    solver.upload_state(&fixture.gpu_field).expect("upload");

    let mut reference = fixture.cpu_field.clone();
    let (mut cpu_in, mut cpu_out) = (0.0_f64, 0.0_f64);
    for _ in 0..20 {
        solver.step(dt).expect("step");
        let step = reference.advance(&model, dt).expect("cpu step");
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
        "20-step 3D coupled Dirichlet GPU vs CPU f64: {error:.3e}; boundary in/out GPU {gpu_in:.6e}/{gpu_out:.6e}, CPU {cpu_in:.6e}/{cpu_out:.6e}"
    );
    assert!(
        error < 1.0e-9,
        "3D coupled Dirichlet drifted to {error:.3e}"
    );
    assert!(
        ledger_error < 1.0e-9,
        "3D coupled Dirichlet boundary ledger differs by {ledger_error:.3e}"
    );
}

#[test]
fn coupled_periodic_box_matches_the_cpu_reference() {
    let Some((device, _guard)) = device_or_skip("coupled_periodic_box_matches_the_cpu_reference")
    else {
        return;
    };
    let mut fixture = fixture(12);
    fixture.cpu_field.set_bounds(Bounds3D::periodic());
    let model = cpu_model(&fixture, &fixture.initial_velocity.cpu);
    let mut solver = DsTransportSolver3D::new_coupled(
        &device,
        fixture.gpu_grid,
        gpu_model(&fixture).with_bounds(TransportBounds3D::periodic()),
    )
    .expect("coupled solver");
    let dt = 0.9 * solver.stable_dt();
    solver.upload_state(&fixture.gpu_field).expect("upload");

    let mut reference = fixture.cpu_field.clone();
    for _ in 0..20 {
        solver.step(dt).expect("step");
        reference = reference.advance(&model, dt).expect("cpu step").state;
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, &fixture);
    println!("20-step 3D coupled periodic GPU vs CPU f64: {error:.3e}");
    assert!(error < 1.0e-9, "3D coupled periodic drifted to {error:.3e}");
}

#[test]
fn coupled_periodic_box_conserves_energy() {
    let Some((device, _guard)) = device_or_skip("coupled_periodic_box_conserves_energy") else {
        return;
    };
    let fixture = fixture(16);
    let mut solver = DsTransportSolver3D::new_coupled(
        &device,
        fixture.gpu_grid,
        gpu_model(&fixture).with_bounds(TransportBounds3D::periodic()),
    )
    .expect("coupled solver");
    let dt = 0.9 * solver.stable_dt();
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
        "200-step 3D coupled periodic energy drift: {drift:.3e} (boundary in/out {inflow:.3e}/{outflow:.3e})"
    );
    assert!(
        drift < 1.0e-12,
        "3D coupled periodic energy drifted by {drift:.3e}"
    );
}

#[test]
fn coupled_energy_drift_stays_below_threshold_over_500_steps() {
    let Some((device, _guard)) =
        device_or_skip("coupled_energy_drift_stays_below_threshold_over_500_steps")
    else {
        return;
    };
    let fixture = fixture(20);
    let mut solver =
        DsTransportSolver3D::new_coupled(&device, fixture.gpu_grid, gpu_model(&fixture))
            .expect("coupled solver");
    let dt = 0.9 * solver.stable_dt();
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
            let t = done as f64 * dt;
            let velocity = velocity_fields(&fixture.cpu_grid, t);
            solver
                .update_velocity(&velocity.x, &velocity.y, &velocity.z)
                .expect("velocity");
            solver.step(dt).expect("step");
            done += 1;
        }
        let out = solver.read_f64().expect("read");
        let (inflow, outflow) = solver.boundary_totals();
        audit.record(&out, inflow, outflow);
    }
    let drift = audit.max_relative_drift();
    println!(
        "500-step 3D coupled energy drift: {drift:.3e} ({} census buckets, boundary in/out {:.3e}/{:.3e})",
        audit.buckets(),
        solver.boundary_totals().0,
        solver.boundary_totals().1
    );
    assert!(drift < 1.0e-12, "3D coupled energy drifted by {drift:.3e}");
}

#[test]
fn shared_velocity_rejects_mismatched_devices_before_submission() {
    use physis_gpu::{GpuError, StaggeredVelocity3D};

    let Some((device, _guard)) = device_or_skip("shared velocity device checks") else {
        return;
    };
    let Ok(other) = Device::new() else {
        return;
    };
    let fixture = fixture(4);
    let velocity = StaggeredVelocity3D::zeros(&device, fixture.gpu_grid);
    let initial = &fixture.initial_velocity;
    assert!(matches!(
        velocity.write_host(&other, &initial.x, &initial.y, &initial.z),
        Err(GpuError::InvalidConfig(_))
    ));
    assert!(matches!(
        velocity.read_host(&other),
        Err(GpuError::InvalidConfig(_))
    ));
    assert!(matches!(
        DsTransportSolver3D::new_coupled_with_velocity(
            &other,
            fixture.gpu_grid,
            gpu_model(&fixture),
            velocity,
        ),
        Err(GpuError::InvalidConfig(_))
    ));
}
