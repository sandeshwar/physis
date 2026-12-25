//! Poiseuille flow in a square duct driven by a uniform body force.
//!
//! The duct occupies `0 ≤ y, z ≤ H` with no-slip walls on all four sides and a
//! body acceleration `f` along the periodic streamwise direction `x`. The
//! fully developed solution of
//!
//! ```text
//! ν (∂²u/∂y² + ∂²u/∂z²) = −f
//! ```
//!
//! with `u = 0` on the walls is the odd-mode series
//!
//! ```text
//! u(y, z) = Σ_{m odd} 4 f H² / (ν m³ π³)
//!             · sin(m π y / H)
//!             · [1 − cosh(m π (z − H/2) / H) / cosh(m π / 2)].
//! ```
//!
//! As `H` grows the `cosh` ratio vanishes and the series reduces to the
//! plane-channel parabola `f/(2ν) · y (H − y)`, so this same expression covers
//! the wide-duct limit. The domain is periodic along `x`, so the body force
//! stands in for a constant pressure gradient and there are no entrance or
//! exit regions: this validates the fully developed profile, not a finite
//! length duct.
//!
//! The tests run from rest to steady state and report the relative L2 error of
//! the face-centred streamwise velocity profile together with the centreline
//! velocity and the observed convergence between `n = 8` and `n = 16`.

use physis_discir::flow3d::{FlowBc3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{CflControl3D, Grid3D};

const VISCOSITY: f64 = 0.1;
const BODY_FORCE: f64 = 1.0;
const SIDE: f64 = 1.0;

/// Exact series solution at `(y, z)`, summed until the `1/m³` tail is negligible.
fn analytic(y: f64, z: f64) -> f64 {
    let mut sum = 0.0;
    let mut m = 1usize;
    // Odd modes decay like 1/m³; 241 of them leaves a tail well below 1e-12.
    while m <= 481 {
        let k = (m as f64) * std::f64::consts::PI / SIDE;
        let coeff = 4.0 * BODY_FORCE * SIDE * SIDE
            / (VISCOSITY * (m as f64).powi(3) * std::f64::consts::PI.powi(3));
        let profile = 1.0 - (k * (z - 0.5 * SIDE)).cosh() / (k * 0.5 * SIDE).cosh();
        sum += coeff * (k * y).sin() * profile;
        m += 2;
    }
    sum
}

fn duct_bounds() -> FlowBounds3D {
    FlowBounds3D {
        left: FlowBc3D::Periodic,
        right: FlowBc3D::Periodic,
        bottom: FlowBc3D::NoSlip,
        top: FlowBc3D::NoSlip,
        back: FlowBc3D::NoSlip,
        front: FlowBc3D::NoSlip,
    }
}

struct DuctReport {
    l2: f64,
    max: f64,
    centreline: f64,
    centreline_exact: f64,
}

fn run(n: usize, nx: usize, duration: f64) -> DuctReport {
    let grid = Grid3D::new(0.0, 0.0, 0.0, SIDE, SIDE, SIDE, nx, n, n).unwrap();
    let config = FlowConfig3D::new(VISCOSITY)
        .with_body_force([BODY_FORCE, 0.0, 0.0])
        .with_bounds(duct_bounds());
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    let run = flow.run(&CflControl3D::default(), duration, 1.0e9).unwrap();
    println!(
        "duct n={}x{}x{}: {} steps, max CFL {:.6}, mean CG {:.1}, max |div v| {:.3e} s^-1",
        nx, n, n, run.steps, run.max_courant, run.mean_pressure_iterations, run.max_divergence
    );
    println!("{}", run.momentum);
    assert!(
        run.max_divergence < 1.0e-10,
        "post-projection divergence {:e} exceeds 1e-10 s^-1",
        run.max_divergence
    );
    assert!(
        run.momentum.residual_relative() < 1e-9,
        "momentum budget residual {:e}",
        run.momentum.residual_relative()
    );

    let mut error = 0.0;
    let mut norm = 0.0;
    let mut max_error = 0.0_f64;
    let mut peak = 0.0_f64;
    for (i, j, k) in grid.iter_cells() {
        let u = 0.5
            * (flow.velocity().x_at(i as isize, j as isize, k as isize)
                + flow.velocity().x_at(i as isize + 1, j as isize, k as isize));
        let y = (j as f64 + 0.5) * grid.dy();
        let z = (k as f64 + 0.5) * grid.dz();
        let exact = analytic(y, z);
        error += (u - exact) * (u - exact);
        norm += exact * exact;
        max_error = max_error.max((u - exact).abs());
        peak = peak.max(u);
    }
    let centreline_exact = analytic(0.5 * SIDE, 0.5 * SIDE);
    let l2 = (error / norm).sqrt();
    println!(
        "duct n={}x{}x{}: L2 error {:.4}%, max error {:.4}%, peak u {:.6} (exact {:.6}, rel {:.4}%)",
        nx,
        n,
        n,
        l2 * 100.0,
        max_error / centreline_exact * 100.0,
        peak,
        centreline_exact,
        (peak - centreline_exact).abs() / centreline_exact * 100.0
    );
    DuctReport {
        l2,
        max: max_error,
        centreline: peak,
        centreline_exact,
    }
}

#[test]
fn square_duct_matches_the_series_solution() {
    let report = run(16, 2, 8.0);
    assert!(
        report.l2 < 0.01,
        "relative L2 error {:e} exceeds 1%",
        report.l2
    );
    assert!(
        report.max / report.centreline_exact < 0.01,
        "max relative error {:e} exceeds 1%",
        report.max / report.centreline_exact
    );
    assert!(
        (report.centreline - report.centreline_exact).abs() / report.centreline_exact < 0.005,
        "centreline velocity relative error exceeds 0.5%"
    );
}

#[test]
fn square_duct_error_shrinks_with_resolution() {
    let coarse = run(8, 2, 8.0);
    let fine = run(16, 2, 8.0);
    let ratio = coarse.l2 / fine.l2;
    println!(
        "duct resolution check: coarse {coarse:.3e}, fine {fine:.3e}, ratio {ratio:.2}",
        coarse = coarse.l2,
        fine = fine.l2
    );
    assert!(fine.l2 < 0.01, "fine L2 error {:e} exceeds 1%", fine.l2);
    assert!(
        ratio > 2.5,
        "coarse/fine L2 error ratio {ratio:.2} is below the expected second-order ~4"
    );
}
