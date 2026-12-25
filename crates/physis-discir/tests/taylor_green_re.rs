//! Taylor–Green decay accuracy as the Reynolds number rises.
//!
//! The analytic vortex
//!
//! ```text
//! u =  sin(x) cos(y) e^{-2νt},   v = -cos(x) sin(y) e^{-2νt}
//! ```
//!
//! has kinetic energy `E(t) = π² e^{-4νt}`, so it reaches half its initial
//! energy at `t½ = ln 2 / (4ν)` and decays at the rate `4ν`. The second-order
//! upwind momentum advection adds a numerical viscosity that scales with
//! `|v| h / ν`, so at a fixed resolution the extra decay grows as `ν` falls.
//! This test sweeps `ν ∈ {0.05, 0.02, 0.01}` at `32²` and `64²` and reports
//! the measured half-life and decay-rate error, then checks the coarsest
//! resolution that holds the error below 2 % at the highest Reynolds number.

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D, KahanSum};

const AMPLITUDE: f64 = 0.05;
const VISCOSITIES: [f64; 3] = [0.05, 0.02, 0.01];
const RESOLUTIONS: [usize; 2] = [32, 64];

fn kinetic_energy(flow: &IncompressibleFlow) -> f64 {
    let grid = flow.grid().clone();
    let volume = grid.volume();
    let mut sum = KahanSum::new();
    for (i, j) in grid.iter_cells() {
        let (ii, jj) = (i as isize, j as isize);
        let u = 0.5 * (flow.velocity().x_at(ii, jj) + flow.velocity().x_at(ii + 1, jj));
        let v = 0.5 * (flow.velocity().y_at(ii, jj) + flow.velocity().y_at(ii, jj + 1));
        sum.add(0.5 * (u * u + v * v) * volume);
    }
    sum.value()
}

struct Decay {
    n: usize,
    viscosity: f64,
    half_life: f64,
    analytic_half_life: f64,
    rate_error_pct: f64,
    steps: usize,
}

fn run_decay(n: usize, viscosity: f64) -> Decay {
    let extent = std::f64::consts::TAU;
    let grid = Grid2D::new(0.0, 0.0, extent, extent, n, n).unwrap();
    let config = FlowConfig::new(viscosity).with_bounds(FlowBounds::periodic());
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    flow.set_velocity_fn(|x, y| {
        [
            AMPLITUDE * x.sin() * y.cos(),
            -AMPLITUDE * x.cos() * y.sin(),
        ]
    });

    let initial = kinetic_energy(&flow);
    let target = 0.5 * initial;
    let cfl = CflControl::default();
    let mut steps = 0usize;
    let mut previous_time = 0.0;
    let mut previous_energy = initial;
    let half_life = loop {
        flow.step(&cfl, 1.0e9, None, None).unwrap();
        steps += 1;
        let time = flow.time();
        let energy = kinetic_energy(&flow);
        if energy <= target {
            let span = previous_energy.ln() - energy.ln();
            let fraction = if span > 0.0 {
                (previous_energy.ln() - target.ln()) / span
            } else {
                1.0
            };
            break previous_time + fraction * (time - previous_time);
        }
        previous_time = time;
        previous_energy = energy;
    };

    let analytic_half_life = 2.0_f64.ln() / (4.0 * viscosity);
    let measured_rate = 2.0_f64.ln() / half_life;
    let rate_error_pct = (measured_rate / (4.0 * viscosity) - 1.0) * 100.0;
    Decay {
        n,
        viscosity,
        half_life,
        analytic_half_life,
        rate_error_pct,
        steps,
    }
}

#[test]
fn decay_rate_error_grows_with_reynolds_number() {
    let mut rows = Vec::new();
    for viscosity in VISCOSITIES {
        for n in RESOLUTIONS {
            rows.push(run_decay(n, viscosity));
        }
    }

    println!(
        "{:>5} {:>6} {:>5} {:>10} {:>10} {:>10} {:>7}",
        "Re", "nu", "n", "t_half", "t_half_ex", "rate_err%", "steps"
    );
    for row in &rows {
        println!(
            "{:>5.1} {:>6.3} {:>5} {:>10.4} {:>10.4} {:>9.3}% {:>7}",
            AMPLITUDE / row.viscosity,
            row.viscosity,
            row.n,
            row.half_life,
            row.analytic_half_life,
            row.rate_error_pct,
            row.steps
        );
    }

    for row in &rows {
        assert!(
            row.rate_error_pct > 0.0,
            "nu={} n={}: upwind diffusion should only accelerate decay, got {:.3}%",
            row.viscosity,
            row.n,
            row.rate_error_pct
        );
    }

    for n in RESOLUTIONS {
        let errors: Vec<f64> = rows
            .iter()
            .filter(|row| row.n == n)
            .map(|row| row.rate_error_pct)
            .collect();
        assert!(
            errors[0] < errors[1] && errors[1] < errors[2],
            "n={n}: decay-rate error should grow as nu falls, got {errors:?}"
        );
    }
}

#[test]
fn coarsest_resolution_holds_two_percent_at_highest_reynolds() {
    let viscosity = *VISCOSITIES.last().unwrap();
    let mut smallest_passing = None;
    for n in [16, 24, 32, 48] {
        let decay = run_decay(n, viscosity);
        println!(
            "nu={viscosity:.3} n={n}: t_half={:.4} (exact {:.4}), rate error {:.3}%",
            decay.half_life, decay.analytic_half_life, decay.rate_error_pct
        );
        if decay.rate_error_pct < 2.0 && smallest_passing.is_none() {
            smallest_passing = Some(n);
        }
    }
    assert_eq!(
        smallest_passing,
        Some(32),
        "expected 32x32 to be the coarsest grid below 2% at nu={viscosity}"
    );
}
