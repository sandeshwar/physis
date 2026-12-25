//! Backward-facing step reattachment length against the Armaly et al. (1983)
//! measurement.
//!
//! Geometry: a plane channel of upstream height `h = 1` (equal to the step
//! height `S = h`) expands 1:2 to a downstream height `2h`. The step itself is
//! an immersed Brinkman block occupying `x <= 6`, `y <= 1`; the open upstream
//! channel is the upper half (`y in [h, 2h]`), the downstream channel is the
//! full `2h`. The inlet on `x = 0` is a uniform stream `U = 1` over the full
//! `2h` boundary (the lower half lies inside the solid block and carries no
//! fluid), the outlet on `x = 16` is zero-gradient, and the `y = 0`, `y = 2h`
//! walls are no-slip. The step is `6h` downstream of the inlet so a uniform
//! inlet has room to develop before separation.
//!
//! The Reynolds number is the inlet hydraulic-diameter definition used by
//! Armaly et al., `Re_D = U * (2h) / nu`, so `Re_D = 200` has `nu = 0.01` and
//! `Re_D = 400` has `nu = 0.005`.
//!
//! The reattachment point is the zero of the near-wall streamwise velocity in
//! the first cell row downstream of the step (row `j = 0`, at `y = dy/2`).
//! Because the wall face itself is no-slip (`u = 0`), that cell-row velocity
//! has the sign of the wall shear and changes sign once, from reverse flow
//! inside the recirculation bubble to forward flow after reattachment. The
//! zero crossing is linearly interpolated between adjacent cell centres and
//! reported in step heights `L/H`.
//!
//! References:
//!
//! * B. F. Armaly, F. Durst, J. C. F. Pereira and B. Schonung,
//!   "Experimental and theoretical investigation of backward-facing step
//!   flow", J. Fluid Mech. 127 (1983) 473-496. Expansion ratio 1.9423,
//!   fully developed parabolic inlet. The published reattachment length is
//!   `x_r/S` ~ 4.8-5.0 at `Re_D = 200` (the ANSYS VMFL064 benchmark target is
//!   5.0 and the Feel++ transcription of Armaly gives 4.83) and ~ 8.5 at
//!   `Re_D = 400` (Feel++ transcription: 6.73 at `Re_D = 300`, 7.97 at
//!   `Re_D = 350`).
//!
//! Resolution caveat: the measured value depends noticeably on both grid
//! directions. On the `80 x 24` grid used by the tests (`dx = 0.2`, `dy = 1/12`,
//! 12 cells per step height across the downstream channel) the reattachment
//! length is 4.59 at `Re_D = 200` (about 6% below the parabolic-inlet
//! measurement) and 6.86 at `Re_D = 400` (about 19% below). Refining the
//! wall-normal spacing alone moves the `Re_D = 200` value up from 4.24
//! (8 cells/S, asserted below) to 4.59 (12 cells/S); a separate 16 cells/S
//! check reaches 4.8. The uniform inlet and the finite developing length push
//! the same way (a thinner, higher-momentum near-wall layer than a fully
//! developed parabolic inlet), so the coarse-grid values are a lower bound and
//! the tests assert wide resolution-aware bands rather than the literature
//! digits.

use physis_discir::flow::{Brinkman, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D, Region};

const UPSTREAM_HEIGHT: f64 = 1.0;
const DOWNSTREAM_HEIGHT: f64 = 2.0;
const STEP_HEIGHT: f64 = 1.0;
const UPSTREAM_LENGTH: f64 = 6.0;
const TOTAL_LENGTH: f64 = 16.0;
const INFLOW: f64 = 1.0;
const PENALTY_TIME: f64 = 1.0e-4;
const PRESSURE_TOLERANCE: f64 = 1.0e-8;
const CELLS_ACROSS: usize = 24;
const STREAMWISE_CELLS: usize = 80;

/// Published Armaly et al. (1983) reattachment length at `Re_D = 200`:
/// 4.8-5.0 across the Feel++ transcription (4.83) and the ANSYS VMFL064
/// benchmark target (5.0, Fluent 4.91).
const LITERATURE_RE200: f64 = 4.9;
/// Published Armaly et al. (1983) reattachment length at `Re_D = 400`
/// (interpolated from the Feel++ transcription of the Armaly curve).
const LITERATURE_RE400: f64 = 8.5;

struct StepReport {
    reattachment: f64,
    reverse_extent: f64,
    near_wall_min: f64,
    flux_mismatch: f64,
    max_divergence: f64,
    mean_pressure_iterations: f64,
    duration: f64,
}

/// Near-wall streamwise velocity at column `i` in the first row above the
/// downstream wall.
fn near_wall_u(flow: &IncompressibleFlow, i: usize) -> f64 {
    0.5 * (flow.velocity().x_at(i as isize, 0) + flow.velocity().x_at(i as isize + 1, 0))
}

/// Finds the first reverse-to-forward crossing of the near-wall velocity
/// downstream of the step and interpolates its position in step heights.
fn reattachment_length(flow: &IncompressibleFlow, grid: &Grid2D) -> (f64, f64) {
    let start = (UPSTREAM_LENGTH / grid.dx()).round() as usize;
    let mut previous_x = start as f64 * grid.dx();
    let mut previous_u = near_wall_u(flow, start);
    let mut reverse_extent = 0.0f64;
    for i in start + 1..grid.nx() {
        let x = (i as f64 + 0.5) * grid.dx();
        let u = near_wall_u(flow, i);
        if u < 0.0 {
            reverse_extent = x - UPSTREAM_LENGTH;
        }
        if previous_u < 0.0 && u >= 0.0 {
            let fraction = -previous_u / (u - previous_u);
            let x_reattach = previous_x + fraction * (x - previous_x);
            return ((x_reattach - UPSTREAM_LENGTH) / STEP_HEIGHT, reverse_extent);
        }
        previous_x = x;
        previous_u = u;
    }
    (f64::NAN, reverse_extent)
}

/// Volume flux through the open part of the inlet (`y > h`) and through the
/// outlet, per unit depth.
fn inlet_and_outlet_flux(flow: &IncompressibleFlow, grid: &Grid2D) -> (f64, f64) {
    let area = grid.face_area_x();
    let open_first_row = grid.ny() / 2;
    let mut q_in = 0.0;
    for j in open_first_row..grid.ny() {
        q_in += flow.velocity().x_at(0, j as isize) * area;
    }
    let mut q_out = 0.0;
    for j in 0..grid.ny() {
        q_out += flow.velocity().x_at(grid.nx() as isize, j as isize) * area;
    }
    (q_in, q_out)
}

fn run(nx: usize, ny: usize, viscosity: f64, duration: f64) -> StepReport {
    let grid = Grid2D::new(0.0, 0.0, TOTAL_LENGTH, DOWNSTREAM_HEIGHT, nx, ny).unwrap();
    let step = Region::from_fn(&grid, |x, y| x <= UPSTREAM_LENGTH && y <= UPSTREAM_HEIGHT);
    let config = FlowConfig::new(viscosity)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_inflow_velocity(INFLOW)
        .with_brinkman(Brinkman::new(PENALTY_TIME))
        .with_pressure_tolerance(PRESSURE_TOLERANCE);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    // Start from a plug flow in the open channel; the step block and the
    // downstream bottom wall carry no fluid.
    flow.set_velocity_fn(|x, y| {
        if y > UPSTREAM_HEIGHT || x > UPSTREAM_LENGTH {
            [INFLOW, 0.0]
        } else {
            [0.0, 0.0]
        }
    });

    let cfl = CflControl::new(1.0);
    let mut max_divergence = 0.0f64;
    let mut total_iterations = 0usize;
    let mut steps = 0usize;
    while flow.time() < duration - 1.0e-12 {
        let step_result = flow
            .step(&cfl, duration - flow.time(), None, Some(&step))
            .unwrap();
        max_divergence = max_divergence.max(step_result.max_divergence);
        total_iterations += step_result.pressure_iterations;
        steps += 1;
    }

    let (reattachment, reverse_extent) = reattachment_length(&flow, &grid);
    let (q_in, q_out) = inlet_and_outlet_flux(&flow, &grid);
    let flux_mismatch = (q_out - q_in).abs() / q_in.abs();
    let start = (UPSTREAM_LENGTH / grid.dx()).round() as usize;
    let near_wall_min = (start..grid.nx())
        .map(|i| near_wall_u(&flow, i))
        .fold(f64::INFINITY, f64::min);

    StepReport {
        reattachment,
        reverse_extent,
        near_wall_min,
        flux_mismatch,
        max_divergence,
        mean_pressure_iterations: total_iterations as f64 / steps as f64,
        duration: flow.time(),
    }
}

fn print_report(name: &str, grid_cells: (usize, usize), report: &StepReport, literature: f64) {
    println!(
        "backward step {name}, {nx}x{ny} ({} cells per step height in y):\n  \
         L/H = {:.3} (published ~{literature:.1}, ratio {:.3})\n  \
         near-wall reverse flow reaches x/S = {:.3}, min u_wall = {:.3e}\n  \
         inlet/outlet flux mismatch = {:.2e}, max |div v| = {:.2e}, mean CG = {:.1}\n  \
         T = {:.0}",
        grid_cells.1 / 2,
        report.reattachment,
        report.reattachment / literature,
        report.reverse_extent,
        report.near_wall_min,
        report.flux_mismatch,
        report.max_divergence,
        report.mean_pressure_iterations,
        report.duration,
        nx = grid_cells.0,
        ny = grid_cells.1,
    );
}

#[test]
fn backward_step_at_re_200() {
    let report = run(STREAMWISE_CELLS, CELLS_ACROSS, 0.01, 60.0);
    print_report(
        "Re_D=200",
        (STREAMWISE_CELLS, CELLS_ACROSS),
        &report,
        LITERATURE_RE200,
    );

    assert!(
        report.reattachment.is_finite(),
        "no reverse-to-forward crossing downstream of the step"
    );
    assert!(
        report.near_wall_min < 0.0,
        "no reverse flow on the downstream wall (min u_wall = {:.3e})",
        report.near_wall_min
    );
    // Resolution-aware band around the measured coarse-grid value (the
    // published parabolic-inlet measurement is 4.83-5.0).
    assert!(
        (4.0..=5.3).contains(&report.reattachment),
        "L/H = {:.3} fell outside the resolution-limited band 4.0-5.3",
        report.reattachment
    );
    assert!(
        report.flux_mismatch < 1.0e-2,
        "inlet/outlet flux mismatch {:.2e} is too large",
        report.flux_mismatch
    );
    assert!(
        report.max_divergence < 1.0e-6,
        "max |div v| {:.2e} exceeds 1e-6",
        report.max_divergence
    );

    // Refining the wall-normal spacing moves the reattachment length up
    // towards the published parabolic-inlet value; the coarse-grid result is
    // a lower bound.
    let coarse = run(STREAMWISE_CELLS, 16, 0.01, 60.0);
    println!(
        "resolution check Re_D=200, 8 cells/S: L/H = {:.3}",
        coarse.reattachment
    );
    assert!(
        coarse.reattachment < report.reattachment,
        "expected the finer wall grid to lengthen the bubble: coarse {:.3}, fine {:.3}",
        coarse.reattachment,
        report.reattachment
    );
}

#[test]
fn backward_step_at_re_400() {
    let report = run(STREAMWISE_CELLS, CELLS_ACROSS, 0.005, 140.0);
    print_report(
        "Re_D=400",
        (STREAMWISE_CELLS, CELLS_ACROSS),
        &report,
        LITERATURE_RE400,
    );

    assert!(
        report.reattachment.is_finite(),
        "no reverse-to-forward crossing downstream of the step"
    );
    assert!(
        report.near_wall_min < 0.0,
        "no reverse flow on the downstream wall (min u_wall = {:.3e})",
        report.near_wall_min
    );
    // The bubble grows with Reynolds number; the coarse grid still sits
    // below the parabolic-inlet measurement (~8.5 at Re_D=400).
    assert!(
        (6.0..=8.5).contains(&report.reattachment),
        "L/H = {:.3} fell outside the resolution-limited band 6.0-8.5",
        report.reattachment
    );
    assert!(
        report.flux_mismatch < 1.0e-2,
        "inlet/outlet flux mismatch {:.2e} is too large",
        report.flux_mismatch
    );
    assert!(
        report.max_divergence < 1.0e-6,
        "max |div v| {:.2e} exceeds 1e-6",
        report.max_divergence
    );
}
