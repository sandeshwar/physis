//! Inflow/outflow boundary conditions for the 3D flow.
//!
//! The 3D flow adopts the same `Inflow`/`Outflow` sides as the 2D solver: a
//! uniform normal inlet on the low `x` side, a zero-gradient outlet on the
//! high `x` side, no-slip channel walls (`y`) and a periodic span (`z`).
//!
//! Two checks exercise the boundary treatment:
//!
//! 1. A uniform stream through a slip channel stays uniform, with the
//!    divergence at round-off.
//! 2. A body-forced 3D channel with a uniform inlet develops the plane
//!    Poiseuille parabola `u(y) = f / (2 ν) · y (H − y)`; the profile at
//!    mid-channel matches the analytic parabola to within 1% in relative L2,
//!    the outlet flow equals the inlet flow, and the outlet divergence stays
//!    at round-off.

use physis_discir::flow3d::{FlowBc3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{CflControl3D, Grid3D};

const VISCOSITY: f64 = 0.1;
const BODY_FORCE: f64 = 1.0;
const HEIGHT: f64 = 1.0;
const LENGTH: f64 = 2.0;
const WIDTH: f64 = 1.0;

fn analytic(y: f64) -> f64 {
    BODY_FORCE / (2.0 * VISCOSITY) * y * (HEIGHT - y)
}

fn mean_velocity() -> f64 {
    BODY_FORCE * HEIGHT * HEIGHT / (12.0 * VISCOSITY)
}

fn flux(grid: &Grid3D, flow: &IncompressibleFlow3D, i: usize) -> f64 {
    let area = grid.dy() * grid.dz();
    let mut total = 0.0;
    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            total += flow.velocity().x.value(i as isize, j as isize, k as isize) * area;
        }
    }
    total
}

/// A uniform stream through a slip channel with inflow/outflow stays uniform:
/// the inlet pins `u = U`, the outlet copies the interior, and the projection
/// keeps the divergence at round-off.
#[test]
fn uniform_stream_passes_through_the_inlet_and_outlet() {
    let grid = Grid3D::new(0.0, 0.0, 0.0, LENGTH, HEIGHT, WIDTH, 16, 8, 4).unwrap();
    let bounds = FlowBounds3D {
        left: FlowBc3D::Inflow,
        right: FlowBc3D::Outflow,
        bottom: FlowBc3D::Periodic,
        top: FlowBc3D::Periodic,
        back: FlowBc3D::Periodic,
        front: FlowBc3D::Periodic,
    };
    let speed = 0.7;
    let config = FlowConfig3D::new(1.0e-2)
        .with_bounds(bounds)
        .with_inflow_velocity(speed);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|_, _, _| [speed, 0.0, 0.0]);

    let cfl = CflControl3D::default();
    let mut worst_divergence = 0.0f64;
    for _ in 0..10 {
        let step = flow.step(&cfl, 0.05, None, None).unwrap();
        worst_divergence = worst_divergence.max(step.max_divergence);
    }
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let mut worst_error = 0.0f64;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                let error =
                    (flow.velocity().x.value(i as isize, j as isize, k as isize) - speed).abs();
                worst_error = worst_error.max(error);
            }
        }
    }
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                worst_error = worst_error.max(
                    flow.velocity()
                        .y
                        .value(i as isize, j as isize, k as isize)
                        .abs(),
                );
                worst_error = worst_error.max(
                    flow.velocity()
                        .z
                        .value(i as isize, j as isize, k as isize)
                        .abs(),
                );
            }
        }
    }
    println!(
        "3D uniform inflow/outflow: worst |u - U| = {worst_error:.2e}, max |div v| = {worst_divergence:.2e}"
    );
    assert!(
        worst_error < 1.0e-10,
        "the uniform stream drifted by {worst_error:.2e}"
    );
    assert!(
        worst_divergence < 1.0e-10,
        "the projection left divergence {worst_divergence:.2e}"
    );
}

#[test]
fn developing_channel_matches_poiseuille_at_mid_channel() {
    let grid = Grid3D::new(0.0, 0.0, 0.0, LENGTH, HEIGHT, WIDTH, 16, 16, 4).unwrap();
    let config = FlowConfig3D::new(VISCOSITY)
        .with_body_force([BODY_FORCE, 0.0, 0.0])
        .with_bounds(FlowBounds3D::inflow_outflow())
        .with_inflow_velocity(mean_velocity());
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    let run = flow.run(&CflControl3D::default(), 8.0, 1.0e9).unwrap();
    println!(
        "3D inflow/outflow channel: {} steps, max CFL {:.3}, mean CG {:.1}, max |div v| {:.3e} 1/s",
        run.steps, run.max_courant, run.mean_pressure_iterations, run.max_divergence
    );

    // Cell-centred profile at mid-channel against the plane Poiseuille
    // parabola; the uniform inlet has developed into the parabola by then.
    let mid = grid.nx() / 2;
    let mut error = 0.0;
    let mut norm = 0.0;
    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            let centre = 0.5
                * (flow.velocity().x_at(mid as isize, j as isize, k as isize)
                    + flow
                        .velocity()
                        .x_at(mid as isize + 1, j as isize, k as isize));
            let exact = analytic((j as f64 + 0.5) * grid.dy());
            error += (centre - exact) * (centre - exact);
            norm += exact * exact;
        }
    }
    let l2 = (error / norm).sqrt();

    // Volume flux through the inlet and outlet faces, and the largest
    // divergence in the outlet-adjacent cell layer.
    let inlet_flux = flux(&grid, &flow, 0);
    let outlet_flux = flux(&grid, &flow, grid.nx());
    let relative_flux =
        (outlet_flux - inlet_flux).abs() / (0.5 * (inlet_flux.abs() + outlet_flux.abs()));
    let divergence = flow.velocity().divergence();
    let mut outlet_divergence: f64 = 0.0;
    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            outlet_divergence = outlet_divergence.max(
                divergence
                    .value(grid.nx() as isize - 1, j as isize, k as isize)
                    .abs(),
            );
        }
    }
    println!(
        "mid-channel L2 error {:.4}%; inlet flow {:.6}, outlet flow {:.6}, mismatch {:.2e}; \
         outlet |div v| {:.3e} 1/s, run max |div v| {:.3e} 1/s",
        l2 * 100.0,
        inlet_flux,
        outlet_flux,
        relative_flux,
        outlet_divergence,
        run.max_divergence
    );
    assert!(l2 < 0.01, "relative L2 error {l2:e} exceeds 1%");
    assert!(
        relative_flux < 1.0e-12,
        "outlet flow {outlet_flux} does not match inlet flow {inlet_flux}"
    );
    assert!(
        outlet_divergence < 1.0e-10,
        "outlet divergence {outlet_divergence:e} exceeds 1e-10 1/s"
    );
    assert!(
        run.max_divergence < 1.0e-9,
        "run max divergence {:e} exceeds 1e-9 1/s",
        run.max_divergence
    );
}
