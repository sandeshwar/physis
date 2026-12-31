//! CFL control: the stable step is a hard cap, and two-level local time
//! stepping keeps every cell inside that cap while staying conservative.

use physis_discir::*;

fn fast_slow_model(grid: &Grid2D) -> AdvectionDiffusion {
    // A fast jet on the left half and a nearly still region on the right.
    let mut velocity = FaceVector2D::zero(grid);
    for j in 0..grid.ny() {
        for i in 0..=grid.nx() {
            velocity
                .x
                .set(i, j, [if i <= grid.nx() / 2 { 1.0 } else { 0.02 }]);
            velocity.y.set(i, j, [0.0]);
        }
    }
    AdvectionDiffusion::from_fields(
        velocity,
        Scalar2D::constant(grid.clone(), Location::Cell, 1.0e-4),
    )
    .with_bounds(Bounds::periodic())
}

#[test]
fn requested_dt_is_clamped_to_the_stability_limit() {
    let grid = Grid2D::square(1.0, 64).unwrap();
    let model = fast_slow_model(&grid);
    let control = CflControl::new(0.5);
    let limit = control.stable_dt(&model).expect("the jet has a limit");

    let clamped = control.clamp_dt(1.0e9, &model).unwrap();
    assert!(clamped <= limit);
    assert!(clamped < 1.0e9);
    // The limit corresponds exactly to the configured maximum CFL number.
    assert!((control.local_cfl(&model, clamped).max_abs() - 0.5).abs() < 1e-12);
    // A diffuse-only model is limited by the diffusion term.
    let diffusive = AdvectionDiffusion::uniform(&grid, [0.0, 0.0], 1.0e-3);
    let diffusion_limit = CflControl::new(0.5).stable_dt(&diffusive).unwrap();
    let dx = grid.dx();
    assert!((diffusion_limit - 0.5 / (4.0 * 1.0e-3 / (dx * dx))).abs() < 1e-12 * diffusion_limit);
    // Invalid requests are reported, not clamped to nonsense.
    assert!(control.clamp_dt(0.0, &model).is_err());
    assert!(control.clamp_dt(f64::NAN, &model).is_err());
    println!("advection limit {clamped:.6e} s, diffusion limit {diffusion_limit:.6e} s");
}

#[test]
fn stepping_at_the_clamped_dt_stays_stable() {
    let grid = Grid2D::square(1.0, 64).unwrap();
    let model = fast_slow_model(&grid);
    let control = CflControl::new(0.5);
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
        (-((x - 0.25) * (x - 0.25) + (y - 0.5) * (y - 0.5)) / 0.01).exp()
    });
    field.set_bounds(Bounds::periodic());
    let dt = control.clamp_dt(10.0, &model).unwrap();
    let mut state = field;
    for _ in 0..40 {
        let step = state.advance(&model, dt).unwrap();
        assert!(step.state.max_abs().is_finite());
        state = step.state;
    }
    assert!(state.max_abs() <= 1.0 + 1e-9, "advection must not amplify");
    assert!(control.local_cfl(&model, dt).max_abs() <= 0.5 + 1e-12);
}

#[test]
fn local_substepping_uses_both_buckets_and_conserves() {
    let n = 64;
    let grid = Grid2D::square(1.0, n).unwrap();
    // Only the Euler scheme splits a moving fluid into buckets.
    let model = fast_slow_model(&grid).with_time(TimeScheme::Euler);
    let control = CflControl::new(0.5);
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
        (-((x - 0.25) * (x - 0.25) + (y - 0.5) * (y - 0.5)) / 0.01).exp()
    });
    field.set_bounds(Bounds::periodic());

    let coarse_dt = control.clamp_dt(1.0e9, &model).unwrap();
    let local = field.advance_local(&model, &control, coarse_dt).unwrap();
    println!(
        "bucket split: {} fine / {} coarse cells at CFL {:.3}, fine dt {:.3e}, coarse dt {:.3e}",
        local.fine_cells, local.coarse_cells, local.max_courant, local.fine_dt, local.coarse_dt
    );
    assert!(local.fine_cells > 0 && local.coarse_cells > 0);
    assert!(local.max_courant <= control.max_courant + 1e-12);
    assert!((local.coarse_dt - 2.0 * local.fine_dt).abs() < 1e-15);

    // Advance a fixed physical time with local stepping.
    let total = 0.05;
    let mut ledger = ConservationLedger::new();
    ledger.begin_scalar(&field);
    let reference_input = field.clone();
    let mut state = field;
    let mut time = 0.0;
    let mut steps = 0;
    while time < total - 1e-12 {
        let step = state.advance_local(&model, &control, total - time).unwrap();
        assert!(step.max_courant <= control.max_courant + 1e-12);
        ledger.account_flux(&step.fluxes, step.coarse_dt);
        time += step.coarse_dt;
        state = step.state;
        steps += 1;
    }
    let report = ledger.finish(Some(&state), None);
    println!("local stepping: {steps} coarse steps, t={time:.6}");
    println!("{report}");
    assert!(report.mass_drift_relative() < 1e-12);

    // Reference: the same number of half steps without the coarse bucket.
    let mut reference = reference_input;
    for _ in 0..2 * steps {
        reference = reference.advance(&model, coarse_dt / 2.0).unwrap().state;
    }
    let (mut sq, mut norm) = (0.0, 0.0);
    for (i, j) in grid.iter_cells() {
        let a = state.value(i as isize, j as isize);
        let b = reference.value(i as isize, j as isize);
        sq += (a - b) * (a - b);
        norm += b * b;
    }
    let difference = (sq / norm).sqrt();
    println!("difference from uniform fine stepping: {difference:e}");
    assert!(
        difference < 0.05,
        "two-level stepping drifted {difference:e}"
    );
}

/// Local stepping must not amplify a step carried around a periodic box, where
/// nothing can leave through the walls. It used to reach -19.6 and 22.9.
#[test]
fn local_stepping_keeps_an_advected_step_bounded() {
    let grid = Grid2D::new(0.0, 0.0, 1.0, 1.0 / 32.0, 128, 4).unwrap();
    let bounds = Bounds::periodic();
    let model = AdvectionDiffusion::uniform(&grid, [1.0, 0.0], 0.0).with_bounds(bounds);
    let mut local = Scalar2D::from_fn(grid, Location::Cell, |x, _| {
        f64::from(u8::from(x > 0.1 && x < 0.3))
    });
    local.set_bounds(bounds);
    let mut whole = local.clone();
    let control = CflControl::default();
    let dt = control.stable_dt(&model).unwrap();
    for _ in 0..(8.0 / dt) as usize {
        local = local.advance_local(&model, &control, dt).unwrap().state;
        whole = whole.advance(&model, dt).unwrap().state;
    }
    assert!(local.max_abs() < 1.1, "{}", local.max_abs());
    assert_eq!(local, whole);
}
