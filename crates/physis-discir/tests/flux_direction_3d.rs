//! Advection of a narrow hat in the six cardinal directions in 3D.
//!
//! The three-dimensional mirror of `flux_direction.rs`. With a unit velocity
//! magnitude and `dt = h / |u|` the Courant number is one, and first-order
//! upwind advection is an exact one-cell shift per step: every direction must
//! move the profile by exactly `u * t / h` cells with no smearing. A direction
//! that reads the wrong cell upstream shows up as a displacement of the
//! profile, not as a small truncation error.

use physis_discir::*;

const N: usize = 16;
const SHIFT: usize = 3;

/// Narrow triangular hat centred on cell `(cx, cy, cz)`.
fn hat(cx: isize, cy: isize, cz: isize, i: isize, j: isize, k: isize) -> f64 {
    let wrap = |index: isize, centre: isize| {
        let d = (index - centre).rem_euclid(N as isize);
        d.min(N as isize - d)
    };
    match wrap(i, cx) + wrap(j, cy) + wrap(k, cz) {
        0 => 1.0,
        1 => 0.5,
        _ => 0.0,
    }
}

/// Shifts a cell index by `k` cells along one axis with periodic wrapping.
fn shift(index: isize, k: isize) -> isize {
    (index + k).rem_euclid(N as isize)
}

const START: [isize; 3] = [5, 7, 9];

fn field(grid: &Grid3D) -> Scalar3D {
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |_, _, _| 0.0);
    for k in 0..N as isize {
        for j in 0..N as isize {
            for i in 0..N as isize {
                field.set_value(
                    i as usize,
                    j as usize,
                    k as usize,
                    hat(START[0], START[1], START[2], i, j, k),
                );
            }
        }
    }
    field.set_bounds(Bounds3D::periodic());
    field
}

/// Runs `SHIFT` steps of unit advection in the direction `d` and returns the
/// resulting field and the largest error against the analytic shift.
fn run_direction(d: [isize; 3]) -> (Scalar3D, f64) {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let h = grid.dx();
    let mut state = field(&grid);
    let model = AdvectionDiffusion3D::uniform(&grid, d.map(|s| s as f64), 0.0)
        .with_scheme(AdvectionScheme::Upwind)
        .with_time(TimeScheme::Euler)
        .with_bounds(Bounds3D::periodic());

    for _ in 0..SHIFT {
        state = state.advance(&model, h).unwrap().state;
    }

    let mut error = 0.0f64;
    for k in 0..N as isize {
        for j in 0..N as isize {
            for i in 0..N as isize {
                let expected = hat(
                    START[0] + d[0] * SHIFT as isize,
                    START[1] + d[1] * SHIFT as isize,
                    START[2] + d[2] * SHIFT as isize,
                    i,
                    j,
                    k,
                );
                error = error.max((state.value(i, j, k) - expected).abs());
            }
        }
    }
    (state, error)
}

#[test]
fn unit_advection_shifts_exactly_in_all_six_directions() {
    let directions = [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ];
    let mut results = Vec::new();
    let mut errors = Vec::new();
    for d in directions {
        let (state, error) = run_direction(d);
        results.push((d, state));
        errors.push((d, error));
    }

    for (d, error) in &errors {
        println!(
            "direction ({:+},{:+},{:+}): max |phi - analytic| = {error:e}",
            d[0], d[1], d[2]
        );
    }

    let mut worst = 0.0f64;
    for (d, error) in &errors {
        worst = worst.max(*error);
        assert!(
            *error <= 1e-13,
            "direction {:?} is not an exact {SHIFT}-cell shift: error {:e}",
            d,
            error
        );
    }

    // Undo each direction's shift and compare the six profiles pairwise.
    let mut pairwise = 0.0f64;
    for (a, (d_a, state_a)) in results.iter().enumerate() {
        for (d_b, state_b) in results.iter().skip(a + 1) {
            for k in 0..N as isize {
                for j in 0..N as isize {
                    for i in 0..N as isize {
                        let aligned_a = state_a.value(
                            shift(i, d_a[0] * SHIFT as isize),
                            shift(j, d_a[1] * SHIFT as isize),
                            shift(k, d_a[2] * SHIFT as isize),
                        );
                        let aligned_b = state_b.value(
                            shift(i, d_b[0] * SHIFT as isize),
                            shift(j, d_b[1] * SHIFT as isize),
                            shift(k, d_b[2] * SHIFT as isize),
                        );
                        pairwise = pairwise.max((aligned_a - aligned_b).abs());
                    }
                }
            }
        }
    }
    println!("worst analytic error {worst:e}, worst pairwise difference {pairwise:e}");
    assert!(
        pairwise <= 1e-13,
        "the six directions disagree by {pairwise:e} after aligning the shift"
    );
}

/// Runs `steps` substeps of unit advection along `axis` in direction `sign`
/// with the requested reconstruction, returning the final profile of a single
/// Fourier mode aligned with the flow.
fn run_mode(axis: usize, sign: isize, scheme: AdvectionScheme, steps: usize, dt: f64) -> Scalar3D {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let mut state = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        let along = match axis {
            0 => x,
            1 => y,
            _ => z,
        };
        (std::f64::consts::TAU * along).cos()
    });
    state.set_bounds(Bounds3D::periodic());
    let mut velocity = [0.0; 3];
    velocity[axis] = sign as f64;
    let model = AdvectionDiffusion3D::uniform(&grid, velocity, 0.0)
        .with_scheme(scheme)
        .with_time(TimeScheme::Heun)
        .with_bounds(Bounds3D::periodic());
    for _ in 0..steps {
        state = state.advance(&model, dt).unwrap().state;
    }
    state
}

/// Worst mirror and axis-transpose mismatch across the six cardinal
/// directions after undoing the `u * t / h = 2` cell shift.
fn direction_mismatch(scheme: AdvectionScheme) -> (f64, f64) {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let h = grid.dx();
    let steps = 8;

    let mut results = Vec::new();
    for axis in 0..3 {
        for sign in [1, -1] {
            results.push((axis, sign, run_mode(axis, sign, scheme, steps, 0.25 * h)));
        }
    }

    let refl = |index: isize| (-index - 1).rem_euclid(N as isize);
    let mut mirror = 0.0f64;
    for (axis, sign, state) in &results {
        if *sign < 0 {
            continue;
        }
        let positive = state;
        let negative = &results
            .iter()
            .find(|(a, s, _)| a == axis && *s < 0)
            .expect("both signs are present")
            .2;
        for k in 0..N as isize {
            for j in 0..N as isize {
                for i in 0..N as isize {
                    let (mi, mj, mk) = match axis {
                        0 => (refl(i), j, k),
                        1 => (i, refl(j), k),
                        _ => (i, j, refl(k)),
                    };
                    mirror =
                        mirror.max((positive.value(i, j, k) - negative.value(mi, mj, mk)).abs());
                }
            }
        }
    }

    // Each axis sees the same one-dimensional operator, so profile `+x` at
    // `(i, j, k)`, `+y` at `(j, i, k)` and `+z` at `(k, j, i)` must agree.
    let x_state = &results[0].2;
    let y_state = &results[2].2;
    let z_state = &results[4].2;
    let mut transpose = 0.0f64;
    for k in 0..N as isize {
        for j in 0..N as isize {
            for i in 0..N as isize {
                transpose = transpose.max((x_state.value(i, j, k) - y_state.value(j, i, k)).abs());
                transpose = transpose.max((x_state.value(i, j, k) - z_state.value(k, j, i)).abs());
            }
        }
    }
    (mirror, transpose)
}

/// The shipped second-order upwind reconstruction is the same stencil on all
/// three axes, so reversing the flow must mirror the profile about the domain
/// and the axes must carry the same operator.
#[test]
fn second_order_upwind_is_direction_symmetric() {
    let (mirror, transpose) = direction_mismatch(AdvectionScheme::SecondOrderUpwind);
    println!("second-order: mirror mismatch {mirror:e}, axis transposition {transpose:e}");
    assert!(
        mirror <= 1e-13 && transpose <= 1e-13,
        "second-order upwind is not direction-symmetric: mirror {mirror:e}, transpose {transpose:e}"
    );
}

/// The TVD limiter reads the same two one-sided differences on every axis and
/// at either sign of the velocity, so the limited reconstruction must keep the
/// same direction symmetries as the unlimited stencil.
#[test]
fn limited_second_order_upwind_is_direction_symmetric() {
    let (mirror, transpose) = direction_mismatch(AdvectionScheme::LimitedSecondOrderUpwind);
    println!("limited second-order: mirror mismatch {mirror:e}, axis transposition {transpose:e}");
    assert!(
        mirror <= 1e-13 && transpose <= 1e-13,
        "limited second-order upwind is not direction-symmetric: mirror {mirror:e}, transpose {transpose:e}"
    );
}

/// Conservation and monotonicity of the TVD-limited 3D reconstruction.
///
/// The profile has a sharp jump from `1` to `0` and a second step, advected
/// diagonally through the periodic cube. The unlimited second-order stencil
/// extrapolates across the jump and leaves fluid overshooting on both sides
/// of it; the limited stencil must instead stay inside the initial range of
/// the profile: no value above the peak and none below the floor. The
/// transport is also flux conservative, so the domain integral is preserved.
#[test]
fn limited_second_order_upwind_stays_within_the_initial_range_in_3d() {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let h = grid.dx();
    let mut initial = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, _| {
        if x < 0.25 {
            1.0
        } else if x < 0.5 {
            0.0
        } else {
            0.25 + 0.25 * y
        }
    });
    initial.set_bounds(Bounds3D::periodic());
    let before = initial.volume_integral();

    let mut ranges = Vec::new();
    for scheme in [
        AdvectionScheme::LimitedSecondOrderUpwind,
        AdvectionScheme::SecondOrderUpwind,
    ] {
        let mut state = initial.clone();
        let model = AdvectionDiffusion3D::uniform(&grid, [0.5, 0.25, 0.125], 0.0)
            .with_scheme(scheme)
            .with_bounds(Bounds3D::periodic());
        for _ in 0..12 {
            state = state.advance(&model, 0.5 * h).unwrap().state;
        }
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for k in 0..N as isize {
            for j in 0..N as isize {
                for i in 0..N as isize {
                    let value = state.value(i, j, k);
                    low = low.min(value);
                    high = high.max(value);
                }
            }
        }
        println!(
            "{scheme:?} 3D step profile: range [{low:.6}, {high:.6}] (initial [0, 1]), integral drift {:e}",
            state.volume_integral() - before
        );
        ranges.push((low, high, state.volume_integral() - before));
    }
    let (limited_low, limited_high, limited_drift) = ranges[0];
    let (unlimited_low, unlimited_high, _) = ranges[1];
    assert!(
        limited_low >= -1e-13,
        "the limited reconstruction undershot the floor, low = {limited_low:e}"
    );
    assert!(
        limited_high <= 1.0 + 1e-13,
        "the limited reconstruction overshot the peak, high = {limited_high:e}"
    );
    assert!(
        limited_drift.abs() <= 1e-12,
        "the limited update is not conservative: drift {limited_drift:e}"
    );
    assert!(
        unlimited_low < -1e-3 || unlimited_high > 1.0 + 1e-3,
        "the unlimited reconstruction should overshoot the initial range, got [{unlimited_low:e}, {unlimited_high:e}]"
    );
}
