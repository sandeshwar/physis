//! Advection of a Gaussian in uniform periodic flow.
//!
//! The flux-form update moves the same face flux into and out of adjacent
//! cells, so the total mass changes only through the (here empty, periodic)
//! domain boundary. The second-order upwind reconstruction keeps the error
//! second order in the cell size.

use physis_discir::*;

const SPEED: [f64; 2] = [0.25, 0.125];
const SIGMA: f64 = 0.08;
const CENTRE: [f64; 2] = [0.3, 0.3];
const FINAL_TIME: f64 = 0.2;

fn initial(x: f64, y: f64) -> f64 {
    let dx = x - CENTRE[0];
    let dy = y - CENTRE[1];
    (-(dx * dx + dy * dy) / (2.0 * SIGMA * SIGMA)).exp()
}

fn exact(x: f64, y: f64, t: f64) -> f64 {
    initial(x - SPEED[0] * t, y - SPEED[1] * t)
}

struct Run {
    error: f64,
    mass_drift: f64,
    steps: usize,
}

fn run(n: usize) -> Run {
    let grid = Grid2D::square(1.0, n).unwrap();
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, initial);
    field.set_bounds(Bounds::periodic());
    let model = AdvectionDiffusion::uniform(&grid, SPEED, 0.0).with_bounds(Bounds::periodic());

    let dt = CflControl::new(0.5)
        .clamp_dt(FINAL_TIME, &model)
        .expect("uniform flow has a finite CFL limit");
    let steps = (FINAL_TIME / dt).round() as usize;

    let mut ledger = ConservationLedger::new();
    ledger.begin_scalar(&field);
    let mut state = field;
    for _ in 0..steps {
        let step = state.advance(&model, dt).unwrap();
        ledger.account_flux(&step.fluxes, dt);
        state = step.state;
    }
    let report = ledger.finish(Some(&state), None);

    let time = dt * steps as f64;
    let mut error = 0.0;
    let mut norm = 0.0;
    for (i, j) in grid.iter_cells() {
        let [x, y] = grid.cell_center(i, j);
        let target = exact(x, y, time);
        let difference = state.value(i as isize, j as isize) - target;
        error += difference * difference;
        norm += target * target;
    }
    Run {
        error: (error / norm).sqrt(),
        mass_drift: report.mass_drift_relative(),
        steps,
    }
}

#[test]
fn upwind_advection_conserves_mass_to_machine_precision() {
    let result = run(128);
    println!(
        "advection: n=128 steps={} relative mass drift = {:e}",
        result.steps, result.mass_drift
    );
    assert!(
        result.mass_drift < 1e-12,
        "mass drift {:e} exceeds 1e-12",
        result.mass_drift
    );
}

#[test]
fn gaussian_advection_is_second_order_in_space() {
    let mut previous: Option<f64> = None;
    let mut orders = Vec::new();
    for n in [32, 64, 128, 256] {
        let result = run(n);
        let order = previous.map(|error| (error / result.error).log2());
        if let Some(order) = order {
            orders.push(order);
        }
        println!(
            "advection refinement: n={n:3} steps={:2} relative L2 = {:e} order = {order:?} mass drift = {:e}",
            result.steps, result.error, result.mass_drift
        );
        assert!(result.mass_drift < 1e-12);
        previous = Some(result.error);
    }
    let mean = orders.iter().sum::<f64>() / orders.len() as f64;
    println!("mean measured order: {mean:.3}");
    assert!(
        orders.iter().all(|order| *order > 1.8),
        "every refinement step must show a second-order rate: {orders:?}"
    );
    assert!(mean > 1.9, "mean measured order {mean}");
}

#[test]
fn upwind_reconstruction_is_available_and_conservative() {
    let grid = Grid2D::square(1.0, 64).unwrap();
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, initial);
    field.set_bounds(Bounds::periodic());
    let model = AdvectionDiffusion::uniform(&grid, SPEED, 0.0)
        .with_bounds(Bounds::periodic())
        .with_scheme(AdvectionScheme::Upwind);
    let mut ledger = ConservationLedger::new();
    ledger.begin_scalar(&field);
    let mut state = field;
    for _ in 0..40 {
        let step = state.advance(&model, 0.002).unwrap();
        ledger.account_flux(&step.fluxes, 0.002);
        state = step.state;
    }
    let report = ledger.finish(Some(&state), None);
    println!("first-order upwind: {}", report.mass_drift_relative());
    assert!(report.mass_drift_relative() < 1e-12);
    assert!(state.max_abs() > 0.5);
}
