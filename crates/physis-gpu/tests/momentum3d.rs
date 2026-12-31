//! Agreement tests for the 3D GPU momentum predictor.
//!
//! The device kernel is compared with
//! `IncompressibleFlow3D::predict_velocity` on a 3D body-in-fluid fixture
//! exercising TVD-limited advection, explicit viscosity, Boussinesq buoyancy
//! and Brinkman penalization in double-single. Tests skip cleanly when no GPU
//! adapter is available.

use physis_discir::flow3d::{
    Brinkman3D, Buoyancy3D, FlowBc3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D,
};
use physis_discir::{AdvectionScheme, CflControl3D, FaceVector3D, Grid3D, Region3D, Scalar3D};
use physis_gpu::{
    Device, Grid3D as GpuGrid3D, MomentumAdvection3D, MomentumBc, MomentumBounds3D,
    MomentumBrinkman3D, MomentumBuoyancy3D, MomentumConfig3D, MomentumPredictor3D,
};

/// One GPU test at a time, mirroring the projection tests.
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

const N: usize = 20;
const VISCOSITY: f64 = 1.0e-3;
const DENSITY: f64 = 998.0;
const BODY_FORCE: [f64; 3] = [0.01, -0.002, 0.005];
const GRAVITY: [f64; 3] = [0.0, -9.81, 0.0];
const BETA: f64 = 2.1e-4;
const T_REF: f64 = 293.0;
const PENALTY_TIME: f64 = 2.0e-3;
const SOLID_VELOCITY: [f64; 3] = [0.03, -0.01, 0.02];
const SOLID_OMEGA: [f64; 3] = [0.1, 0.2, 0.4];
const SOLID_PIVOT: [f64; 3] = [0.5, 0.5, 0.5];
const PASSES: usize = 2;

struct Fixture {
    grid: Grid3D,
    body: Region3D,
    body_mask: Vec<bool>,
    temperature: Scalar3D,
    temperature_flat: Vec<f64>,
    flow: IncompressibleFlow3D,
    velocity_x: Vec<f64>,
    velocity_y: Vec<f64>,
    velocity_z: Vec<f64>,
}

fn flatten_x(velocity: &FaceVector3D, nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity((nx + 1) * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                values.push(velocity.x_at(i as isize, j as isize, k as isize));
            }
        }
    }
    values
}

fn flatten_y(velocity: &FaceVector3D, nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(nx * (ny + 1) * nz);
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..nx {
                values.push(velocity.y_at(i as isize, j as isize, k as isize));
            }
        }
    }
    values
}

fn flatten_z(velocity: &FaceVector3D, nx: usize, ny: usize, nz: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(nx * ny * (nz + 1));
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                values.push(velocity.z_at(i as isize, j as isize, k as isize));
            }
        }
    }
    values
}

fn fixture() -> Fixture {
    let grid = Grid3D::cube(1.0, N).expect("cpu grid");
    let body = Region3D::sphere(&grid, SOLID_PIVOT, 0.18);
    let mut flow = IncompressibleFlow3D::new(
        grid.clone(),
        FlowConfig3D::new(VISCOSITY)
            .with_density(DENSITY)
            .with_body_force(BODY_FORCE)
            .with_buoyancy(Buoyancy3D::new(GRAVITY, BETA, T_REF))
            .with_brinkman(Brinkman3D {
                penalty_time: PENALTY_TIME,
                solid_velocity: SOLID_VELOCITY,
                solid_angular_velocity: SOLID_OMEGA,
                solid_pivot: SOLID_PIVOT,
                passes: PASSES,
            })
            .with_bounds(FlowBounds3D::no_slip())
            .with_advection(AdvectionScheme::LimitedSecondOrderUpwind),
    )
    .expect("flow");
    flow.set_body_pivot(SOLID_PIVOT);

    // A smooth swirling field that vanishes at the walls; the body mask and
    // the temperature jump then exercise the limiter and buoyancy.
    flow.set_velocity_fn(|x, y, z| {
        let pi = std::f64::consts::PI;
        let sx = (pi * x).sin();
        let sy = (pi * y).sin();
        let sz = (pi * z).sin();
        let s2x = (2.0 * pi * x).sin();
        let s2y = (2.0 * pi * y).sin();
        let s2z = (2.0 * pi * z).sin();
        [
            0.04 * sx * sy * sz + 0.01 * s2x * sy * sz,
            -0.03 * sx * sy * sz + 0.02 * sx * s2y * sz,
            0.02 * sx * sy * sz + 0.015 * sx * sy * s2z,
        ]
    });

    let mut temperature = Scalar3D::cell(grid.clone());
    let mut body_mask = vec![false; N * N * N];
    let mut temperature_flat = vec![0.0; N * N * N];
    for k in 0..N {
        for j in 0..N {
            for i in 0..N {
                let x = (i as f64 + 0.5) * grid.dx();
                let y = (j as f64 + 0.5) * grid.dy();
                let z = (k as f64 + 0.5) * grid.dz();
                let inside = body.contains(i, j, k);
                let index = i + N * (j + N * k);
                body_mask[index] = inside;
                let value = if inside {
                    600.0
                } else {
                    let r2 = (x - 0.5).powi(2) + (y - 0.68).powi(2) + (z - 0.5).powi(2);
                    293.0 + 40.0 * (-r2 / 0.02).exp()
                };
                temperature.set_value(i, j, k, value);
                temperature_flat[index] = value;
            }
        }
    }

    let velocity_x = flatten_x(flow.velocity(), N, N, N);
    let velocity_y = flatten_y(flow.velocity(), N, N, N);
    let velocity_z = flatten_z(flow.velocity(), N, N, N);
    Fixture {
        grid,
        body,
        body_mask,
        temperature,
        temperature_flat,
        flow,
        velocity_x,
        velocity_y,
        velocity_z,
    }
}

fn max_relative(gpu: &[f64], cpu: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    let mut worst = 0.0_f64;
    for (gpu_value, cpu_value) in gpu.iter().zip(cpu) {
        scale = scale.max(cpu_value.abs());
        worst = worst.max((gpu_value - cpu_value).abs());
    }
    worst / scale.max(f64::MIN_POSITIVE)
}

#[test]
fn gpu_momentum3d_prediction_matches_the_host_predictor() {
    let Some((device, _guard)) =
        device_or_skip("gpu_momentum3d_prediction_matches_the_host_predictor")
    else {
        return;
    };
    let fixture = fixture();
    let dt_requested = 1.0e-4;
    let host = fixture
        .flow
        .predict_velocity(
            &CflControl3D::default(),
            dt_requested,
            Some(&fixture.temperature),
            Some(&fixture.body),
        )
        .expect("host 3D momentum prediction");

    let config = MomentumConfig3D::new(fixture.grid.dx(), fixture.grid.dy(), fixture.grid.dz())
        .with_origin(fixture.grid.origin())
        .with_viscosity(VISCOSITY)
        .with_density(DENSITY)
        .with_body_force(BODY_FORCE)
        .with_buoyancy(MomentumBuoyancy3D {
            gravity: GRAVITY,
            beta: BETA,
            t_ref: T_REF,
        })
        .with_brinkman(MomentumBrinkman3D {
            penalty_time: PENALTY_TIME,
            solid_velocity: SOLID_VELOCITY,
            solid_angular_velocity: SOLID_OMEGA,
            solid_pivot: SOLID_PIVOT,
            passes: PASSES,
        })
        .with_bounds(MomentumBounds3D::no_slip());
    let mut predictor = MomentumPredictor3D::new(
        &device,
        GpuGrid3D::cube(N as u32).expect("gpu grid"),
        &config,
    )
    .expect("gpu 3D momentum predictor");
    let gpu = predictor
        .predict(
            &config,
            host.dt,
            &fixture.velocity_x,
            &fixture.velocity_y,
            &fixture.velocity_z,
            Some(&fixture.temperature_flat),
            Some(&fixture.body_mask),
        )
        .expect("gpu 3D momentum prediction");

    let host_x = flatten_x(&host.velocity, N, N, N);
    let host_y = flatten_y(&host.velocity, N, N, N);
    let host_z = flatten_z(&host.velocity, N, N, N);
    let relative_x = max_relative(&gpu.velocity_x, &host_x);
    let relative_y = max_relative(&gpu.velocity_y, &host_y);
    let relative_z = max_relative(&gpu.velocity_z, &host_z);
    let relative = relative_x.max(relative_y).max(relative_z);
    eprintln!(
        "3D momentum agreement: velocity x {relative_x:e}, y {relative_y:e}, z {relative_z:e}, max {relative:e}"
    );
    assert!(
        relative < 1.0e-8,
        "3D momentum prediction disagrees: x {relative_x:e}, y {relative_y:e}, z {relative_z:e}"
    );

    let drag_scale = host
        .drag
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()))
        .max(1.0e-12);
    let mut drag_error = 0.0_f64;
    for index in 0..3 {
        drag_error = drag_error.max((gpu.drag[index] - host.drag[index]).abs() / drag_scale);
    }
    assert!(
        drag_error < 1.0e-8,
        "Brinkman drag disagrees: {drag_error:e} (gpu {:?}, host {:?})",
        gpu.drag,
        host.drag
    );
    let torque_scale = host
        .penalty_torque
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()))
        .max(1.0e-12);
    let mut torque_error = 0.0_f64;
    for index in 0..3 {
        torque_error = torque_error
            .max((gpu.penalty_torque[index] - host.penalty_torque[index]).abs() / torque_scale);
    }
    eprintln!("3D momentum agreement: drag {drag_error:e}, torque {torque_error:e}");
    assert!(
        torque_error < 1.0e-8,
        "Brinkman torque disagrees: {torque_error:e} (gpu {:?}, host {:?})",
        gpu.penalty_torque,
        host.penalty_torque
    );
}

/// Pairs of side conditions on the three axes with the fluid already moving,
/// under each advection scheme. The device rejects outflow sides in 3D.
#[test]
fn gpu_momentum3d_prediction_matches_every_pair_of_sides() {
    let Some((device, _guard)) =
        device_or_skip("gpu_momentum3d_prediction_matches_every_pair_of_sides")
    else {
        return;
    };
    let n = 8;
    let grid = Grid3D::cube(1.0, n).expect("cpu grid");
    let pairs = [
        (FlowBc3D::NoSlip, FlowBc3D::NoSlip),
        (FlowBc3D::Periodic, FlowBc3D::Periodic),
        (FlowBc3D::Inflow, FlowBc3D::NoSlip),
        (FlowBc3D::NoSlip, FlowBc3D::Inflow),
    ];
    let side = |bc: FlowBc3D| match bc {
        FlowBc3D::NoSlip => MomentumBc::NoSlip,
        FlowBc3D::Periodic => MomentumBc::Periodic,
        FlowBc3D::Inflow => MomentumBc::Inflow,
        FlowBc3D::Outflow => MomentumBc::Outflow,
    };
    let schemes = [
        (AdvectionScheme::Upwind, MomentumAdvection3D::Upwind),
        (
            AdvectionScheme::SecondOrderUpwind,
            MomentumAdvection3D::SecondOrderUpwind,
        ),
        (
            AdvectionScheme::LimitedSecondOrderUpwind,
            MomentumAdvection3D::LimitedSecondOrderUpwind,
        ),
    ];
    let mut worst = 0.0_f64;
    for case in 0..64 {
        let (left, right) = pairs[case % 4];
        let (bottom, top) = pairs[case / 4 % 4];
        let (back, front) = pairs[case / 16];
        let (host_scheme, device_scheme) = schemes[case % 3];
        let mut flow = IncompressibleFlow3D::new(
            grid.clone(),
            FlowConfig3D::new(VISCOSITY)
                .with_bounds(FlowBounds3D {
                    left,
                    right,
                    bottom,
                    top,
                    back,
                    front,
                })
                .with_inflow_velocity(0.2)
                .with_lid_velocity([0.1, -0.05, 0.0])
                .with_advection(host_scheme),
        )
        .expect("flow");
        flow.set_velocity_fn(|x, y, z| {
            [
                0.2 + 0.1 * (5.0 * x + 3.0 * y - z).sin(),
                -0.1 + 0.2 * (4.0 * x - 7.0 * y + 2.0 * z).cos(),
                0.1 * (3.0 * x + y - 6.0 * z).sin(),
            ]
        });
        let host = flow
            .predict_velocity(&CflControl3D::default(), 5.0e-3, None, None)
            .expect("host prediction");
        let config = MomentumConfig3D::new(grid.dx(), grid.dy(), grid.dz())
            .with_viscosity(VISCOSITY)
            .with_bounds(MomentumBounds3D {
                left: side(left),
                right: side(right),
                bottom: side(bottom),
                top: side(top),
                back: side(back),
                front: side(front),
            })
            .with_inflow(0.2)
            .with_lid_velocity([0.1, -0.05, 0.0])
            .with_advection(device_scheme);
        let gpu = MomentumPredictor3D::new(
            &device,
            GpuGrid3D::cube(n as u32).expect("gpu grid"),
            &config,
        )
        .expect("gpu predictor")
        .predict(
            &config,
            host.dt,
            &flatten_x(flow.velocity(), n, n, n),
            &flatten_y(flow.velocity(), n, n, n),
            &flatten_z(flow.velocity(), n, n, n),
            None,
            None,
        )
        .expect("gpu prediction");
        let error = max_relative(&gpu.velocity_x, &flatten_x(&host.velocity, n, n, n))
            .max(max_relative(
                &gpu.velocity_y,
                &flatten_y(&host.velocity, n, n, n),
            ))
            .max(max_relative(
                &gpu.velocity_z,
                &flatten_z(&host.velocity, n, n, n),
            ));
        eprintln!(
            "{left:?}/{right:?}/{bottom:?}/{top:?}/{back:?}/{front:?} {host_scheme:?}: {error:e}"
        );
        worst = worst.max(error);
    }
    assert!(worst < 1.0e-8, "worst disagreement {worst:e}");
}
