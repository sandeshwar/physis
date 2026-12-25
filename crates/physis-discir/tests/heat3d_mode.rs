//! Decay of the lowest Fourier mode in a unit cube against the analytic
//! separable solution.
//!
//! The heat equation `dT/dt = alpha ∇²T` on `[0, 1]³` with zero Dirichlet
//! boundaries admits the separable mode
//!
//! ```text
//! T(x, y, z, t) = sin(πx) sin(πy) sin(πz) exp(-3 π² alpha t).
//! ```
//!
//! The walls stay at zero for all time, so the initial field is the exact
//! cell-centre sampling of the mode and only the spatial/temporal
//! discretisation error remains. Halving the cell size must quarter the L2
//! error.

use physis_discir::*;

const ALPHA: f64 = 0.05;
/// Final time. The slowest mode retains ~93% of its amplitude, so the decay is
/// measurable while the error stays well above round-off.
const T_END: f64 = 0.05;
/// CFL number for the fixed Heun step. Heun doubles the explicit diffusion
/// limit, so 0.8 is 40 % of the stable range.
const COURANT: f64 = 0.8;

fn analytic(x: f64, y: f64, z: f64, t: f64) -> f64 {
    (std::f64::consts::PI * x).sin()
        * (std::f64::consts::PI * y).sin()
        * (std::f64::consts::PI * z).sin()
        * (-3.0 * std::f64::consts::PI.powi(2) * ALPHA * t).exp()
}

struct Measurement {
    relative_l2: f64,
    dt: f64,
    steps: usize,
}

fn run(n: usize) -> Measurement {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        analytic(x, y, z, 0.0)
    });
    field.set_bounds(Bounds3D::dirichlet(0.0));
    let model = AdvectionDiffusion3D::uniform(&grid, [0.0, 0.0, 0.0], ALPHA)
        .with_bounds(Bounds3D::dirichlet(0.0));

    let stable = CflControl3D::new(COURANT)
        .clamp_dt(1.0e9, &model)
        .expect("diffusion has a finite stability limit");
    let steps = (T_END / stable).ceil().max(1.0) as usize;
    let dt = T_END / steps as f64;

    let mut state = field;
    for _ in 0..steps {
        state = state.advance(&model, dt).unwrap().state;
    }

    let (mut error, mut norm) = (0.0, 0.0);
    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let exact = analytic(x, y, z, dt * steps as f64);
        let difference = state.value(i as isize, j as isize, k as isize) - exact;
        error += difference * difference;
        norm += exact * exact;
    }
    Measurement {
        relative_l2: (error / norm).sqrt(),
        dt,
        steps,
    }
}

#[test]
fn unit_cube_fourier_mode_decays_second_order() {
    let coarse = run(16);
    let fine = run(32);
    let order = (coarse.relative_l2 / fine.relative_l2).log2();
    println!(
        "3d heat mode: n=16 steps={} dt={:.4e} relative L2 = {:e}",
        coarse.steps, coarse.dt, coarse.relative_l2
    );
    println!(
        "3d heat mode: n=32 steps={} dt={:.4e} relative L2 = {:e}",
        fine.steps, fine.dt, fine.relative_l2
    );
    println!("3d heat mode observed order (16->32): {order:.3}");

    assert!(
        fine.relative_l2 < 5.0e-4,
        "relative L2 error {:e} exceeds 5e-4",
        fine.relative_l2
    );
    assert!(
        (1.8..=2.2).contains(&order),
        "expected second-order convergence, measured {order:.3}"
    );
}
