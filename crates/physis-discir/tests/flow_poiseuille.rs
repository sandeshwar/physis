//! Plane Poiseuille flow driven by a uniform body force between no-slip walls.
//!
//! For a body acceleration `f` along `x` between walls a distance `H` apart,
//! the steady incompressible profile is the exact parabola
//!
//! ```text
//! u(y) = f / (2 ν) · y (H − y),
//! ```
//!
//! with `ν` the kinematic viscosity. The streamwise direction is periodic, so
//! the flow is one-dimensional and the discrete solution should converge to the
//! parabola. The test starts from rest, runs to a steady state, and reports the
//! relative L2 error of the cell-centred velocity profile.

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D};

const VISCOSITY: f64 = 0.1;
const BODY_FORCE: f64 = 1.0;
const WALL_GAP: f64 = 1.0;

fn analytic(y: f64) -> f64 {
    BODY_FORCE / (2.0 * VISCOSITY) * y * (WALL_GAP - y)
}

fn run(nx: usize, ny: usize, duration: f64) -> (f64, usize, f64) {
    let grid = Grid2D::new(0.0, 0.0, 1.0, WALL_GAP, nx, ny).unwrap();
    let config = FlowConfig::new(VISCOSITY)
        .with_body_force([BODY_FORCE, 0.0])
        .with_bounds(FlowBounds::channel());
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let run = flow.run(&CflControl::default(), duration, 1.0e9).unwrap();
    println!(
        "poiseuille n={}x{}: {} steps, max CFL {:.3}, mean CG {:.1}",
        nx, ny, run.steps, run.max_courant, run.mean_pressure_iterations
    );
    println!("{}", run.momentum);
    assert!(
        run.momentum.residual_relative() < 1e-9,
        "momentum budget residual {:e}",
        run.momentum.residual_relative()
    );

    let mut error = 0.0;
    let mut norm = 0.0;
    for (i, j) in grid.iter_cells() {
        let centre = 0.5
            * (flow.velocity().x_at(i as isize, j as isize)
                + flow.velocity().x_at(i as isize + 1, j as isize));
        let exact = analytic((j as f64 + 0.5) * grid.dy());
        error += (centre - exact) * (centre - exact);
        norm += exact * exact;
    }
    println!(
        "poiseuille n={}x{}: {} steps, max CFL {:.3}, mean CG {:.1}, L2 error {:.4}%",
        nx,
        ny,
        run.steps,
        run.max_courant,
        run.mean_pressure_iterations,
        (error / norm).sqrt() * 100.0
    );
    ((error / norm).sqrt(), run.steps, run.max_courant)
}

#[test]
fn steady_poiseuille_matches_the_parabola() {
    let (error, steps, courant) = run(8, 32, 6.0);
    assert!(steps > 0);
    // The reported Courant number is evaluated after the step. Here the step
    // is diffusion-limited while the body force also accelerates the fluid,
    // so the post-step value can sit a fraction of a percent above the nominal
    // 0.5 target (the aspect ratio is 4:1 and dx != dy). Bound it within 1%,
    // as the 3D Poiseuille companion does.
    assert!(
        courant <= 0.5 * 1.01 + 1e-12,
        "post-step Courant {courant} exceeds the nominal target by more than 1%"
    );
    assert!(error < 0.01, "relative L2 error {:e} exceeds 1%", error);
}

#[test]
fn poiseuille_error_shrinks_with_resolution() {
    // A coarse and a slightly finer channel: second-order convergence is not
    // required, only that the finer grid is comfortably below 1%.
    let (coarse, _, _) = run(8, 16, 6.0);
    let (fine, _, _) = run(8, 32, 6.0);
    println!("poiseuille resolution check: coarse {coarse:e}, fine {fine:e}");
    assert!(fine < 0.01);
    assert!(fine <= coarse);
}
