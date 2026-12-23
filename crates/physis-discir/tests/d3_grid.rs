//! The 3D grid, region masks, 7-point operators and boundary conventions.
//!
//! Every ghost-fill rule is checked against the 2D convention: Neumann copies
//! the adjacent interior layer, Dirichlet places the wall on the boundary face
//! (`2w - interior` for cell centres), and periodic wraps.

use physis_discir::*;

#[test]
fn grid_metrics_and_face_areas_follow_spacing() {
    let grid = Grid3D::new(0.0, 0.0, 0.0, 2.0, 1.0, 0.5, 20, 10, 5).unwrap();
    assert_eq!(grid.cell_count(), 1000);
    assert!((grid.volume() - 1.0e-3).abs() < 1e-18);
    assert!((grid.face_area_x() - 0.01).abs() < 1e-15);
    assert!((grid.face_area_y() - 0.01).abs() < 1e-15);
    assert!((grid.face_area_z() - 0.01).abs() < 1e-15);
    assert!((grid.cell_center(0, 0, 0)[2] - 0.05).abs() < 1e-15);
    assert!(Grid3D::cube(1.0, 0).is_err());
    println!("grid: {grid}");
}

#[test]
fn gradient_and_laplacian_are_exact_on_polynomials() {
    let grid = Grid3D::cube(1.0, 16).unwrap();
    let linear = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        2.0 * x - 3.0 * y + 4.0 * z
    });
    let grad = linear.gradient();
    assert!((grad.x.value(4, 7, 9) - 2.0).abs() < 1e-12);
    assert!((grad.y.value(4, 7, 9) + 3.0).abs() < 1e-12);
    assert!((grad.z.value(4, 7, 9) - 4.0).abs() < 1e-12);

    let quadratic = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        x * x + y * y + z * z
    });
    let lap = quadratic.laplacian();
    // The 7-point stencil is exact for a quadratic.
    assert!((lap.value(8, 3, 12) - 6.0).abs() < 1e-12);
}

#[test]
fn boundary_conventions_match_two_dimensions() {
    let grid = Grid3D::cube(1.0, 8).unwrap();

    // Neumann: mirror the adjacent interior layer, so the wall gradient is 0.
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, _, _| x);
    field.set_bounds(Bounds3D::neumann());
    let grad = field.gradient();
    assert!(grad.x.value(0, 3, 3).abs() < 1e-14);
    assert!(grad.x.value(8, 3, 3).abs() < 1e-14);

    // Dirichlet: the wall sits on the boundary face, ghost is 2w - interior.
    let mut field = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    field.set_bounds(Bounds3D::dirichlet(0.0));
    assert_eq!(field.value(-1, 3, 3), -1.0);
    assert_eq!(field.value(8, 3, 3), -1.0);
    // Cell centre at dx/2 from the wall: (1 - 0) / (dx/2) = 16.
    let grad = field.gradient();
    assert!((grad.x.value(0, 3, 3) - 16.0).abs() < 1e-12);

    // Periodic: the ghost ring is the opposite interior layer.
    let mut field = Scalar3D::cell(grid.clone());
    field.set_bounds(Bounds3D::periodic());
    for (i, j, k) in grid.iter_cells() {
        field.set_value(i, j, k, i as f64 + 10.0 * j as f64 + 100.0 * k as f64);
    }
    field.apply_boundary();
    assert_eq!(field.value(-1, 2, 2), 7.0 + 20.0 + 200.0);
    assert_eq!(field.value(2, -1, 2), 2.0 + 70.0 + 200.0);
    assert_eq!(field.value(2, 2, 8), 2.0 + 20.0 + 0.0);
}

#[test]
fn sphere_region_partitions_the_domain_and_approximates_its_volume() {
    let grid = Grid3D::cube(2.0, 80).unwrap();
    let ball = Region3D::sphere(&grid, [1.0, 1.0, 1.0], 0.05);
    let fluid = ball.complement();
    assert_eq!(ball.count() + fluid.count(), grid.cell_count());
    assert!(ball.intersection(&fluid).is_empty());
    let exact = 4.0 / 3.0 * std::f64::consts::PI * 0.05_f64.powi(3);
    let relative = (ball.volume(&grid) - exact).abs() / exact;
    println!(
        "sphere mask: {} cells, volume {:.4e} m^3 vs analytic {:.4e} m^3 ({:.1} %)",
        ball.count(),
        ball.volume(&grid),
        exact,
        relative * 100.0
    );
    assert!(relative < 0.3);
}

#[test]
fn cfl_control_caps_the_step_at_the_three_axis_limit() {
    let grid = Grid3D::cube(1.0, 20).unwrap();
    let model = AdvectionDiffusion3D::uniform(&grid, [0.2, -0.1, 0.05], 1.0e-4);
    let control = CflControl3D::new(0.5);
    let limit = control.stable_dt(&model).expect("diffusion limits dt");
    let clamped = control.clamp_dt(1.0e9, &model).unwrap();
    assert!((clamped - limit).abs() < 1e-15 * limit);
    assert!((control.local_cfl(&model, clamped).max_abs() - 0.5).abs() < 1e-12);
    assert!(control.clamp_dt(0.0, &model).is_err());
    assert!(control.clamp_dt(f64::NAN, &model).is_err());

    let still = AdvectionDiffusion3D::uniform(&grid, [0.0, 0.0, 0.0], 0.0);
    assert!(control.stable_dt(&still).is_none());
    println!("3d cfl limit {limit:.6e} s");
}

#[test]
fn scalar_volume_integral_uses_the_cell_volume() {
    let grid = Grid3D::new(0.0, 0.0, 0.0, 2.0, 1.0, 0.5, 20, 10, 5).unwrap();
    let field = Scalar3D::constant(grid.clone(), Location3D::Cell, 3.0);
    let exact = 3.0 * grid.volume() * grid.cell_count() as f64;
    let integral = field.volume_integral();
    assert!(
        (integral - exact).abs() <= 1e-14 * exact,
        "{integral} vs {exact}"
    );
}
