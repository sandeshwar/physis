//! Advection of a narrow hat in the four cardinal directions.
//!
//! With a unit velocity magnitude and `dt = h / |u|` the Courant number is
//! one, and first-order upwind advection is an exact one-cell shift per step:
//! every direction must move the profile by exactly `u * t / h` cells with no
//! smearing. A direction that reads the wrong cell upstream shows up as a
//! displacement of the profile, not as a small truncation error.

use physis_discir::*;

const N: usize = 16;
const SHIFT: usize = 3;

/// Narrow triangular hat centred on cell `(cx, cy)`.
fn hat(cx: isize, cy: isize, i: isize, j: isize) -> f64 {
    let di = (i - cx).rem_euclid(N as isize);
    let dj = (j - cy).rem_euclid(N as isize);
    let di = di.min(N as isize - di);
    let dj = dj.min(N as isize - dj);
    match di + dj {
        0 => 1.0,
        1 => 0.5,
        _ => 0.0,
    }
}

/// Shifts a cell index by `k` cells along one axis with periodic wrapping.
fn shift(index: isize, k: isize) -> isize {
    (index + k).rem_euclid(N as isize)
}

fn field(grid: &Grid2D, cx: isize, cy: isize) -> Scalar2D {
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |_, _| 0.0);
    for j in 0..N as isize {
        for i in 0..N as isize {
            field.set_value(i as usize, j as usize, hat(cx, cy, i, j));
        }
    }
    field.set_bounds(Bounds::periodic());
    field
}

/// Runs `SHIFT` steps of unit advection in the direction `(sx, sy)` and
/// returns the resulting field and the largest error against the analytic
/// shift.
fn run_direction(sx: isize, sy: isize) -> (Scalar2D, f64) {
    let grid = Grid2D::square(1.0, N).unwrap();
    let h = grid.dx();
    let mut state = field(&grid, 5, 7);
    let model = AdvectionDiffusion::uniform(&grid, [sx as f64, sy as f64], 0.0)
        .with_scheme(AdvectionScheme::Upwind)
        .with_time(TimeScheme::Euler)
        .with_bounds(Bounds::periodic());

    for _ in 0..SHIFT {
        state = state.advance(&model, h).unwrap().state;
    }

    let mut error = 0.0f64;
    for j in 0..N as isize {
        for i in 0..N as isize {
            let expected = hat(5 + sx * SHIFT as isize, 7 + sy * SHIFT as isize, i, j);
            error = error.max((state.value(i, j) - expected).abs());
        }
    }
    (state, error)
}

#[test]
fn unit_advection_shifts_exactly_in_all_four_directions() {
    let directions = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let mut results = Vec::new();
    let mut errors = Vec::new();
    for (sx, sy) in directions {
        let (state, error) = run_direction(sx, sy);
        results.push((sx, sy, state));
        errors.push((sx, sy, error));
    }

    for (sx, sy, error) in &errors {
        println!("direction ({sx:+},{sy:+}): max |phi - analytic| = {error:e}");
    }

    let mut worst = 0.0f64;
    for (sx, sy, error) in &errors {
        worst = worst.max(*error);
        assert!(
            *error <= 1e-13,
            "direction ({:?},{:?}) is not an exact {SHIFT}-cell shift: error {:e}",
            sx,
            sy,
            error
        );
    }

    // Undo each direction's shift and compare the four profiles pairwise.
    let mut pairwise = 0.0f64;
    for (a, (sx_a, sy_a, state_a)) in results.iter().enumerate() {
        for (sx_b, sy_b, state_b) in results.iter().skip(a + 1) {
            for j in 0..N as isize {
                for i in 0..N as isize {
                    let aligned_a = state_a.value(
                        shift(i, sx_a * SHIFT as isize),
                        shift(j, sy_a * SHIFT as isize),
                    );
                    let aligned_b = state_b.value(
                        shift(i, sx_b * SHIFT as isize),
                        shift(j, sy_b * SHIFT as isize),
                    );
                    pairwise = pairwise.max((aligned_a - aligned_b).abs());
                }
            }
        }
    }
    println!("worst analytic error {worst:e}, worst pairwise difference {pairwise:e}");
    assert!(
        pairwise <= 1e-13,
        "the four directions disagree by {pairwise:e} after aligning the shift"
    );
}

/// Runs `steps` substeps of unit advection in direction `(sx, sy)` with the
/// requested reconstruction and integrator, returning the final profile.
///
/// The initial field is a single Fourier mode aligned with the flow, so every
/// direction sees the same one-dimensional operator.
fn run_mode(
    sx: isize,
    sy: isize,
    scheme: AdvectionScheme,
    time: TimeScheme,
    steps: usize,
    dt: f64,
) -> Scalar2D {
    let grid = Grid2D::square(1.0, N).unwrap();
    let mut state = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
        let along = if sx != 0 { x } else { y };
        (std::f64::consts::TAU * along).cos()
    });
    state.set_bounds(Bounds::periodic());
    let model = AdvectionDiffusion::uniform(&grid, [sx as f64, sy as f64], 0.0)
        .with_scheme(scheme)
        .with_time(time)
        .with_bounds(Bounds::periodic());
    for _ in 0..steps {
        state = state.advance(&model, dt).unwrap().state;
    }
    state
}

/// The shipped second-order upwind reconstruction is the same stencil on both
/// axes, so all four cardinal directions must advect a single Fourier mode
/// identically after undoing the `u * t / h = 2` cell shift.
#[test]
fn second_order_upwind_is_direction_symmetric() {
    let grid = Grid2D::square(1.0, N).unwrap();
    let h = grid.dx();
    let steps = 8;

    let mut results = Vec::new();
    for (sx, sy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let state = run_mode(
            sx,
            sy,
            AdvectionScheme::SecondOrderUpwind,
            TimeScheme::Heun,
            steps,
            0.25 * h,
        );
        results.push((sx, sy, state));
    }

    // Reversing the flow must mirror the profile about the domain, and the two
    // axes must carry the same operator (one profile is the transpose of the
    // other). Both are exact identities of the discrete stencil.
    let refl = |index: isize| (-index - 1).rem_euclid(N as isize);
    let mut mirror = 0.0f64;
    for j in 0..N as isize {
        for i in 0..N as isize {
            mirror = mirror.max((results[0].2.value(i, j) - results[1].2.value(refl(i), j)).abs());
            mirror = mirror.max((results[2].2.value(i, j) - results[3].2.value(i, refl(j))).abs());
        }
    }
    let mut transpose = 0.0f64;
    for j in 0..N as isize {
        for i in 0..N as isize {
            transpose = transpose.max((results[2].2.value(i, j) - results[0].2.value(j, i)).abs());
        }
    }
    println!("second-order: mirror mismatch {mirror:e}, +x vs transpose(+y) {transpose:e}");
    assert!(
        mirror <= 1e-13 && transpose <= 1e-13,
        "second-order upwind is not direction-symmetric: mirror {mirror:e}, transpose {transpose:e}"
    );
}
