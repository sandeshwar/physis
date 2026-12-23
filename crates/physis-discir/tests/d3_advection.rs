//! Flux-form advection in 3D: total mass changes only through the boundary.
//!
//! A uniform velocity carries every face flux of a constant field with the same
//! value into and out of a cell, so the discrete divergence is exactly zero and
//! the conserved total is unchanged to the last bit. A Gaussian in a periodic
//! box exercises the non-trivial path: its total may only move by round-off.

use physis_discir::*;

const SPEED: [f64; 3] = [0.25, 0.125, 0.05];
const SIGMA: f64 = 0.08;
const CENTRE: [f64; 3] = [0.3, 0.3, 0.5];

fn initial(x: f64, y: f64, z: f64) -> f64 {
    let dx = x - CENTRE[0];
    let dy = y - CENTRE[1];
    let dz = z - CENTRE[2];
    (-(dx * dx + dy * dy + dz * dz) / (2.0 * SIGMA * SIGMA)).exp()
}

#[test]
fn uniform_transport_leaves_a_constant_field_bitwise_unchanged() {
    let grid = Grid3D::cube(1.0, 24).unwrap();
    let field = Scalar3D::constant(grid.clone(), Location3D::Cell, 7.0);
    let model = AdvectionDiffusion3D::uniform(&grid, SPEED, 0.0).with_bounds(Bounds3D::periodic());

    let mut state = field.clone();
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_scalar(&state);
    for _ in 0..40 {
        let step = state.advance(&model, 0.004).unwrap();
        ledger.account_flux(&step.fluxes, 0.004);
        state = step.state;
    }
    let report = ledger.finish(Some(&state), None);
    println!("constant advection: {}", report.mass_drift_relative());

    assert!((state.max_abs() - 7.0).abs() < 1e-14);
    // Every interior face flux cancels exactly against its twin, so the total
    // mass drift is exactly zero, not merely small.
    assert_eq!(report.mass_drift, 0.0);
    assert_eq!(report.mass_final, report.mass_initial);
    // The boundary terms of a periodic domain are equal and cancel.
    assert_eq!(report.mass_in - report.mass_out, 0.0);
}

#[test]
fn gaussian_advection_conserves_mass_to_round_off() {
    let n = 48;
    let grid = Grid3D::cube(1.0, n).unwrap();
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, initial);
    field.set_bounds(Bounds3D::periodic());
    let model = AdvectionDiffusion3D::uniform(&grid, SPEED, 0.0).with_bounds(Bounds3D::periodic());

    let total_time = 0.2;
    let dt = CflControl3D::new(0.5)
        .clamp_dt(total_time, &model)
        .expect("uniform flow has a finite CFL limit");
    let steps = (total_time / dt).round() as usize;

    let mut state = field;
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_scalar(&state);
    for _ in 0..steps {
        let step = state.advance(&model, dt).unwrap();
        ledger.account_flux(&step.fluxes, dt);
        state = step.state;
    }
    let report = ledger.finish(Some(&state), None);
    let drift = report.mass_drift_relative();
    println!(
        "gaussian advection: n={n} steps={steps} dx={:.4e} dt={dt:.4e} relative mass drift = {drift:e}",
        grid.dx()
    );
    assert!(drift < 1e-12, "mass drift {drift:e} exceeds 1e-12");
    assert!(state.max_abs() > 0.9);
}

#[test]
fn boundary_balance_explains_every_unit_of_mass_that_leaves() {
    // Dirichlet walls let the scalar drain out; the ledger must still close.
    let grid = Grid3D::cube(1.0, 16).unwrap();
    let mut field = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    field.set_bounds(Bounds3D::dirichlet(0.0));
    let model = AdvectionDiffusion3D::uniform(&grid, [0.0, 0.0, 0.0], 1.0e-2)
        .with_bounds(Bounds3D::dirichlet(0.0));

    let mut state = field;
    let mut ledger = ConservationLedger3D::new();
    ledger.begin_scalar(&state);
    for _ in 0..5 {
        let step = state.advance(&model, 0.001).unwrap();
        ledger.account_flux(&step.fluxes, 0.001);
        state = step.state;
    }
    let report = ledger.finish(Some(&state), None);
    println!("dirichlet drain: {report}");
    assert!(report.mass_out > 0.0);
    assert!(
        report.mass_drift_relative() < 1e-12,
        "balance does not close: {report}"
    );
}
