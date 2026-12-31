//! Agreement tests for the GPU momentum predictor.
//!
//! The device kernel is compared with `IncompressibleFlow::predict_velocity`
//! on a body-in-fluid 64x64 case exercising TVD-limited advection, explicit
//! viscosity, Boussinesq buoyancy and Brinkman penalization in double-single.
//! Tests skip cleanly when no GPU adapter is available.

use physis_discir::flow::{Brinkman, Buoyancy, FlowBc, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, FaceVector2D, Grid2D, Region, Scalar2D};
use physis_gpu::{
    Device, Grid, MomentumBc, MomentumBounds, MomentumBrinkman, MomentumBuoyancy, MomentumConfig,
    MomentumPredictor,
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

const NX: u32 = 64;
const VISCOSITY: f64 = 1.0e-3;
const DENSITY: f64 = 998.0;
const BODY_FORCE: [f64; 2] = [0.01, -0.002];
const GRAVITY: [f64; 2] = [0.0, -9.81];
const BETA: f64 = 2.1e-4;
const T_REF: f64 = 293.0;
const PENALTY_TIME: f64 = 2.0e-3;
const SOLID_VELOCITY: [f64; 2] = [0.03, -0.01];
const SOLID_OMEGA: f64 = 0.4;
const SOLID_PIVOT: [f64; 2] = [0.5, 0.5];
const PASSES: usize = 2;

struct Fixture {
    grid: Grid2D,
    body: Region,
    body_mask: Vec<bool>,
    temperature: Scalar2D,
    temperature_flat: Vec<f64>,
    flow: IncompressibleFlow,
    velocity_x: Vec<f64>,
    velocity_y: Vec<f64>,
}

fn flatten_x(velocity: &FaceVector2D, nx: usize, ny: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity((nx + 1) * ny);
    for j in 0..ny {
        for i in 0..=nx {
            values.push(velocity.x_at(i as isize, j as isize));
        }
    }
    values
}

fn flatten_y(velocity: &FaceVector2D, nx: usize, ny: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(nx * (ny + 1));
    for j in 0..=ny {
        for i in 0..nx {
            values.push(velocity.y_at(i as isize, j as isize));
        }
    }
    values
}

fn fixture() -> Fixture {
    let grid = Grid2D::square(1.0, NX as usize).expect("cpu grid");
    let body = Region::disk(&grid, SOLID_PIVOT, 0.16);
    let mut flow = IncompressibleFlow::new(
        grid.clone(),
        FlowConfig::new(VISCOSITY)
            .with_density(DENSITY)
            .with_body_force(BODY_FORCE)
            .with_buoyancy(Buoyancy::new(GRAVITY, BETA, T_REF))
            .with_brinkman(Brinkman {
                penalty_time: PENALTY_TIME,
                solid_velocity: SOLID_VELOCITY,
                solid_angular_velocity: SOLID_OMEGA,
                solid_pivot: SOLID_PIVOT,
                passes: PASSES,
            })
            .with_bounds(FlowBounds::no_slip()),
    )
    .expect("flow");
    flow.set_body_pivot(SOLID_PIVOT);

    // A smooth swirling field that vanishes at the walls; the body mask and
    // the temperature jump then exercise the limiter and buoyancy.
    flow.set_velocity_fn(|x, y| {
        let sx = (std::f64::consts::PI * x).sin();
        let sy = (std::f64::consts::PI * y).sin();
        let s2x = (2.0 * std::f64::consts::PI * x).sin();
        let s2y = (2.0 * std::f64::consts::PI * y).sin();
        [
            0.05 * sx * sy + 0.02 * s2x * sy,
            -0.04 * sx * sy + 0.03 * sx * s2y,
        ]
    });

    let mut temperature = Scalar2D::cell(grid.clone());
    let mut body_mask = vec![false; (NX as usize) * (NX as usize)];
    let mut temperature_flat = vec![0.0; (NX as usize) * (NX as usize)];
    for j in 0..NX as usize {
        for i in 0..NX as usize {
            let x = (i as f64 + 0.5) * grid.dx();
            let y = (j as f64 + 0.5) * grid.dy();
            let inside = body.contains(i, j);
            body_mask[j * (NX as usize) + i] = inside;
            let value = if inside {
                600.0
            } else {
                let r2 = (x - 0.5).powi(2) + (y - 0.68).powi(2);
                293.0 + 40.0 * (-r2 / 0.02).exp()
            };
            temperature.set_value(i, j, value);
            temperature_flat[j * (NX as usize) + i] = value;
        }
    }

    let velocity_x = flatten_x(flow.velocity(), NX as usize, NX as usize);
    let velocity_y = flatten_y(flow.velocity(), NX as usize, NX as usize);
    Fixture {
        grid,
        body,
        body_mask,
        temperature,
        temperature_flat,
        flow,
        velocity_x,
        velocity_y,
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
fn gpu_momentum_prediction_matches_the_host_predictor() {
    let Some((device, _guard)) =
        device_or_skip("gpu_momentum_prediction_matches_the_host_predictor")
    else {
        return;
    };
    let fixture = fixture();
    let dt_requested = 1.0e-4;
    let host = fixture
        .flow
        .predict_velocity(
            &CflControl::default(),
            dt_requested,
            Some(&fixture.temperature),
            Some(&fixture.body),
        )
        .expect("host momentum prediction");

    let config = MomentumConfig::new(fixture.grid.dx(), fixture.grid.dy())
        .with_origin(fixture.grid.origin())
        .with_viscosity(VISCOSITY)
        .with_density(DENSITY)
        .with_body_force(BODY_FORCE)
        .with_buoyancy(MomentumBuoyancy {
            gravity: GRAVITY,
            beta: BETA,
            t_ref: T_REF,
        })
        .with_brinkman(MomentumBrinkman {
            penalty_time: PENALTY_TIME,
            solid_velocity: SOLID_VELOCITY,
            solid_angular_velocity: SOLID_OMEGA,
            solid_pivot: SOLID_PIVOT,
            passes: PASSES,
        })
        .with_bounds(MomentumBounds::no_slip());
    let mut predictor =
        MomentumPredictor::new(&device, Grid::new(NX, NX).expect("gpu grid"), &config)
            .expect("gpu momentum predictor");
    let gpu = predictor
        .predict(
            &config,
            host.dt,
            &fixture.velocity_x,
            &fixture.velocity_y,
            Some(&fixture.temperature_flat),
            Some(&fixture.body_mask),
        )
        .expect("gpu momentum prediction");

    let host_x = flatten_x(&host.velocity, NX as usize, NX as usize);
    let host_y = flatten_y(&host.velocity, NX as usize, NX as usize);
    let relative_x = max_relative(&gpu.velocity_x, &host_x);
    let relative_y = max_relative(&gpu.velocity_y, &host_y);
    let relative = relative_x.max(relative_y);
    eprintln!("momentum agreement: velocity x {relative_x:e}, y {relative_y:e}, max {relative:e}");
    assert!(
        relative < 1.0e-8,
        "momentum prediction disagrees: x {relative_x:e}, y {relative_y:e}"
    );

    let drag_scale = host.drag[0].abs().max(host.drag[1].abs()).max(1.0e-12);
    let drag_error = ((gpu.drag[0] - host.drag[0]).abs() / drag_scale)
        .max((gpu.drag[1] - host.drag[1]).abs() / drag_scale);
    assert!(
        drag_error < 1.0e-8,
        "Brinkman drag disagrees: {drag_error:e} (gpu {:?}, host {:?})",
        gpu.drag,
        host.drag
    );
    let torque_scale = host.penalty_torque.abs().max(1.0e-12);
    let torque_error = (gpu.penalty_torque - host.penalty_torque).abs() / torque_scale;
    eprintln!("momentum agreement: drag {drag_error:e}, torque {torque_error:e}");
    assert!(
        torque_error < 1.0e-8,
        "Brinkman torque disagrees: {torque_error:e} (gpu {:e}, host {:e})",
        gpu.penalty_torque,
        host.penalty_torque
    );
}

fn check_boundary_case(
    device: &Device,
    flow: &IncompressibleFlow,
    temperature: &Scalar2D,
    temperature_flat: &[f64],
    config: &MomentumConfig,
    dt: f64,
    label: &str,
) {
    let nx = flow.grid().nx();
    let ny = flow.grid().ny();
    let velocity_x = flatten_x(flow.velocity(), nx, ny);
    let velocity_y = flatten_y(flow.velocity(), nx, ny);
    let host = flow
        .predict_velocity(&CflControl::default(), dt, Some(temperature), None)
        .expect("host prediction");
    let mut predictor = MomentumPredictor::new(
        device,
        Grid::new(nx as u32, ny as u32).expect("gpu grid"),
        config,
    )
    .expect("gpu momentum predictor");
    let gpu = predictor
        .predict(
            config,
            host.dt,
            &velocity_x,
            &velocity_y,
            Some(temperature_flat),
            None,
        )
        .expect("gpu momentum prediction");
    let host_x = flatten_x(&host.velocity, nx, ny);
    let host_y = flatten_y(&host.velocity, nx, ny);
    let relative =
        max_relative(&gpu.velocity_x, &host_x).max(max_relative(&gpu.velocity_y, &host_y));
    eprintln!("{label} momentum agreement: {relative:e}");
    assert!(
        relative < 1.0e-8,
        "{label} momentum prediction disagrees: {relative:e}"
    );
}

#[test]
fn gpu_momentum_prediction_matches_periodic_channel() {
    let Some((device, _guard)) = device_or_skip("gpu_momentum_prediction_matches_periodic_channel")
    else {
        return;
    };
    let n = 32;
    let grid = Grid2D::square(1.0, n).expect("cpu grid");
    let mut flow = IncompressibleFlow::new(
        grid.clone(),
        FlowConfig::new(2.0e-3)
            .with_density(1000.0)
            .with_body_force([0.02, -0.01])
            .with_buoyancy(Buoyancy::new(GRAVITY, BETA, T_REF))
            .with_bounds(FlowBounds::channel())
            .with_lid_velocity(0.35),
    )
    .expect("flow");
    flow.set_velocity_fn(|x, y| {
        [
            0.08 + 0.04 * (2.0 * std::f64::consts::PI * y).sin(),
            0.03 * (2.0 * std::f64::consts::PI * x).cos(),
        ]
    });
    let mut temperature = Scalar2D::cell(grid.clone());
    let mut temperature_flat = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            let x = (i as f64 + 0.5) * grid.dx();
            let y = (j as f64 + 0.5) * grid.dy();
            let value =
                293.0 + 15.0 * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin();
            temperature.set_value(i, j, value);
            temperature_flat[j * n + i] = value;
        }
    }
    let config = MomentumConfig::new(grid.dx(), grid.dy())
        .with_origin(grid.origin())
        .with_viscosity(2.0e-3)
        .with_density(1000.0)
        .with_body_force([0.02, -0.01])
        .with_buoyancy(MomentumBuoyancy {
            gravity: GRAVITY,
            beta: BETA,
            t_ref: T_REF,
        })
        .with_bounds(MomentumBounds::channel())
        .with_lid_velocity(0.35);
    check_boundary_case(
        &device,
        &flow,
        &temperature,
        &temperature_flat,
        &config,
        5.0e-4,
        "periodic channel",
    );
}

#[test]
fn gpu_momentum_prediction_matches_inflow_outflow() {
    let Some((device, _guard)) = device_or_skip("gpu_momentum_prediction_matches_inflow_outflow")
    else {
        return;
    };
    let n = 32;
    let grid = Grid2D::square(1.0, n).expect("cpu grid");
    let flow = IncompressibleFlow::new(
        grid.clone(),
        FlowConfig::new(1.0e-3)
            .with_density(1000.0)
            .with_bounds(FlowBounds::inflow_outflow())
            .with_parabolic_inflow(0.2),
    )
    .expect("flow");
    let temperature = Scalar2D::cell(grid.clone());
    let temperature_flat = vec![T_REF; n * n];
    let config = MomentumConfig::new(grid.dx(), grid.dy())
        .with_origin(grid.origin())
        .with_viscosity(1.0e-3)
        .with_density(1000.0)
        .with_bounds(MomentumBounds::inflow_outflow())
        .with_inflow(0.2, physis_gpu::MomentumInflowProfile::Parabolic);
    check_boundary_case(
        &device,
        &flow,
        &temperature,
        &temperature_flat,
        &config,
        5.0e-4,
        "inflow-outflow",
    );
}

/// Every pair of side conditions on both axes, with the fluid already moving,
/// so that inlets, outlets and wraps meet advection in both directions.
#[test]
fn gpu_momentum_prediction_matches_every_pair_of_sides() {
    let Some((device, _guard)) =
        device_or_skip("gpu_momentum_prediction_matches_every_pair_of_sides")
    else {
        return;
    };
    let n = 12;
    let grid = Grid2D::square(1.0, n).expect("cpu grid");
    let pairs = [
        (FlowBc::NoSlip, FlowBc::NoSlip),
        (FlowBc::Periodic, FlowBc::Periodic),
        (FlowBc::Inflow, FlowBc::Outflow),
        (FlowBc::Outflow, FlowBc::Inflow),
    ];
    let side = |bc: FlowBc| match bc {
        FlowBc::NoSlip => MomentumBc::NoSlip,
        FlowBc::Periodic => MomentumBc::Periodic,
        FlowBc::Inflow => MomentumBc::Inflow,
        FlowBc::Outflow => MomentumBc::Outflow,
    };
    let temperature = Scalar2D::cell(grid.clone());
    let temperature_flat = vec![T_REF; n * n];
    for (left, right) in pairs {
        for (bottom, top) in pairs {
            let mut flow = IncompressibleFlow::new(
                grid.clone(),
                FlowConfig::new(1.0e-3)
                    .with_bounds(FlowBounds {
                        left,
                        right,
                        bottom,
                        top,
                    })
                    .with_parabolic_inflow(0.2),
            )
            .expect("flow");
            flow.set_velocity_fn(|x, y| {
                [
                    0.2 + 0.1 * (5.0 * x + 3.0 * y).sin(),
                    -0.1 + 0.2 * (4.0 * x - 7.0 * y).cos(),
                ]
            });
            let config = MomentumConfig::new(grid.dx(), grid.dy())
                .with_origin(grid.origin())
                .with_viscosity(1.0e-3)
                .with_bounds(MomentumBounds {
                    left: side(left),
                    right: side(right),
                    bottom: side(bottom),
                    top: side(top),
                })
                .with_inflow(0.2, physis_gpu::MomentumInflowProfile::Parabolic);
            check_boundary_case(
                &device,
                &flow,
                &temperature,
                &temperature_flat,
                &config,
                5.0e-3,
                &format!("{left:?}/{right:?}/{bottom:?}/{top:?}"),
            );
        }
    }
}
