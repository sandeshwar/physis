//! Plane Poiseuille flow in a 3D duct driven by a uniform body force.
//!
//! For a body acceleration `f` along `x` between no-slip walls a distance `H`
//! apart, the steady incompressible profile is the exact parabola
//!
//! ```text
//! u(y) = f / (2 ν) · y (H − y),
//! ```
//!
//! The duct is periodic streamwise (`x`) and spanwise (`z`), so the flow is
//! one-dimensional and the discrete solution should converge to the parabola.
//! The test starts from rest, runs to a steady state, and reports the relative
//! L2 error of the cell-centred velocity profile together with the projection
//! iteration count, the post-projection divergence and the momentum residual.

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{CflControl3D, Grid3D};

const VISCOSITY: f64 = 0.1;
const BODY_FORCE: f64 = 1.0;
const WALL_GAP: f64 = 1.0;

fn analytic(y: f64) -> f64 {
    BODY_FORCE / (2.0 * VISCOSITY) * y * (WALL_GAP - y)
}

fn run(nx: usize, ny: usize, nz: usize, duration: f64) -> (f64, usize, f64) {
    let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, WALL_GAP, 1.0, nx, ny, nz).unwrap();
    let config = FlowConfig3D::new(VISCOSITY)
        .with_body_force([BODY_FORCE, 0.0, 0.0])
        .with_bounds(FlowBounds3D::channel());
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    let run = flow.run(&CflControl3D::default(), duration, 1.0e9).unwrap();
    println!(
        "poiseuille n={}x{}x{}: {} steps, max CFL {:.6}, mean CG {:.1}, max |div v| {:.3e} 1/s",
        nx, ny, nz, run.steps, run.max_courant, run.mean_pressure_iterations, run.max_divergence
    );
    println!("{}", run.momentum);
    assert!(
        run.max_divergence < 1.0e-10,
        "post-projection divergence {:e} exceeds 1e-10 1/s",
        run.max_divergence
    );
    assert!(
        run.momentum.residual_relative() < 1e-9,
        "momentum budget residual {:e}",
        run.momentum.residual_relative()
    );

    let mut error = 0.0;
    let mut norm = 0.0;
    for (i, j, k) in grid.iter_cells() {
        let centre = 0.5
            * (flow.velocity().x_at(i as isize, j as isize, k as isize)
                + flow.velocity().x_at(i as isize + 1, j as isize, k as isize));
        let exact = analytic((j as f64 + 0.5) * grid.dy());
        error += (centre - exact) * (centre - exact);
        norm += exact * exact;
    }
    let l2 = (error / norm).sqrt();
    println!(
        "poiseuille n={}x{}x{}: L2 error {:.4}% of the analytic parabola",
        nx,
        ny,
        nz,
        l2 * 100.0
    );
    (l2, run.steps, run.max_courant)
}

#[test]
fn steady_poiseuille_matches_the_parabola() {
    let (error, steps, courant) = run(4, 16, 4, 8.0);
    assert!(steps > 0);
    // `dt` is clamped against the start-of-step velocity; one step of
    // acceleration toward the steady profile may lift the end-of-step CFL by a
    // fraction of a percent.
    assert!(courant <= 0.5 * 1.01);
    assert!(error < 0.01, "relative L2 error {error:e} exceeds 1%");
}

#[test]
fn poiseuille_error_shrinks_with_resolution() {
    let (coarse, _, _) = run(4, 8, 4, 8.0);
    let (fine, _, _) = run(4, 16, 4, 8.0);
    println!("poiseuille resolution check: coarse {coarse:e}, fine {fine:e}");
    assert!(fine < 0.01);
    assert!(fine <= coarse);
}
