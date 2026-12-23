//! A one-cell-deep 3D box reduces to the 2D scalar stencil.
//!
//! The grid is `48 × 48 × 1`, periodic in every direction with a depth equal
//! to the in-plane cell width. For `z`-independent data the `z` flux is
//! identically zero, so the seven-point 3D transport operator must reproduce
//! the five-point 2D operator cell for cell. The prescribed velocities include
//! negative components, which is exactly the case the downwind face bug broke:
//! it is invisible to pure `+x`/`+y` transport.

use physis_discir::*;

const N: usize = 48;
const EXTENT: f64 = 2.0;
const STEPS: usize = 12;

fn initial(x: f64, y: f64) -> f64 {
    let dx = x - 0.7;
    let dy = y - 1.3;
    (-(dx * dx + dy * dy) / (2.0 * 0.18 * 0.18)).exp() + 0.25 * (std::f64::consts::TAU * y).sin()
}

/// Transports the same scalar in 2D and in the 48 × 48 × 1 box with
/// `velocity`, returning the largest difference and the 2D profile.
fn compare(velocity: [f64; 2], diffusivity: f64) -> (Scalar2D, f64) {
    let grid_2d = Grid2D::square(EXTENT, N).unwrap();
    let depth = EXTENT / N as f64;
    let grid_3d = Grid3D::new(0.0, 0.0, 0.0, EXTENT, EXTENT, depth, N, N, 1).unwrap();

    let mut state_2d = Scalar2D::from_fn(grid_2d.clone(), Location::Cell, initial);
    state_2d.set_bounds(Bounds::periodic());
    let mut state_3d =
        Scalar3D::from_fn(grid_3d.clone(), Location3D::Cell, |x, y, _| initial(x, y));
    state_3d.set_bounds(Bounds3D::periodic());

    let mut diffusivity_2d = Scalar2D::cell(grid_2d.clone());
    let mut diffusivity_3d = Scalar3D::cell(grid_3d.clone());
    for j in 0..N {
        for i in 0..N {
            let [x, y] = grid_2d.cell_center(i, j);
            let alpha = diffusivity * (1.0 + 0.5 * (std::f64::consts::TAU * x).sin() * (y).cos());
            diffusivity_2d.set_value(i, j, alpha);
            diffusivity_3d.set_value(i, j, 0, alpha);
        }
    }

    let velocity_2d = FaceVector2D::uniform(&grid_2d, velocity);
    let model_2d = AdvectionDiffusion::from_fields(velocity_2d, diffusivity_2d)
        .with_scheme(AdvectionScheme::Upwind);
    let velocity_3d = FaceVector3D::uniform(&grid_3d, [velocity[0], velocity[1], 0.0]);
    let model_3d = AdvectionDiffusion3D::from_fields(velocity_3d, diffusivity_3d)
        .with_scheme(AdvectionScheme::Upwind);

    let dt = 0.5 * grid_2d.dx() / velocity[0].abs().max(velocity[1].abs());
    for _ in 0..STEPS {
        state_2d = state_2d.advance(&model_2d, dt).unwrap().state;
        state_3d = state_3d.advance(&model_3d, dt).unwrap().state;
    }

    let mut difference = 0.0f64;
    for j in 0..N as isize {
        for i in 0..N as isize {
            difference = difference.max((state_2d.value(i, j) - state_3d.value(i, j, 0)).abs());
        }
    }
    (state_2d, difference)
}

#[test]
fn one_cell_deep_box_reproduces_the_2d_scalar_stencil() {
    let cases = [
        ("+x", [0.03, 0.0], 0.0),
        ("-x", [-0.03, 0.0], 0.0),
        ("+y", [0.0, 0.03], 0.0),
        ("-y", [0.0, -0.03], 0.0),
        ("(-x,+y) diffusive", [-0.02, 0.015], 1.0e-5),
        ("(+x,-y) diffusive", [0.02, -0.015], 1.0e-5),
    ];
    for (label, velocity, diffusivity) in cases {
        let (state_2d, difference) = compare(velocity, diffusivity);
        println!("{label}: max |phi_3d - phi_2d| = {difference:e}");
        assert!(
            difference <= 1e-13,
            "{label}: 3D does not reduce to the 2D stencil (difference {difference:e})"
        );
        assert!(state_2d.max_abs().is_finite());
    }
}
