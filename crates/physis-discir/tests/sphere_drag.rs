//! Flow past a sphere at Re = 100 in a 3D box.
//!
//! The sphere is a Brinkman penalized region of diameter `D = 0.1` in a box
//! with a uniform inflow on the low `x` side, a zero-gradient outlet on the
//! high `x` side, no-slip walls in `y` and a periodic span in `z`. The free
//! stream is `U = 1`, so `Re = U D / ν = 100` at `ν = 1e-3`.
//!
//! The drag force is the discrete momentum balance of the immersed interface:
//! the reaction to the momentum the fluid loses to the body, integrated from
//! the step's Brinkman impulse, plus the pressure impulse on the body faces
//! the projection does not advance (the same audit as the 2D cylinder),
//!
//! ```text
//! F = -(drag_impulse + body_pressure_impulse) / dt,
//! ```
//!
//! normalized by the projected frontal area,
//! `C_D = F / (0.5 ρ U² π D²/4)`.
//!
//! References:
//!
//! * R. Clift, J. R. Grace, M. E. Weber, *Bubbles, Drops, and Particles*,
//!   Academic Press, 1978, chapter 4 (steady axisymmetric sphere drag):
//!   `C_D ≈ 1.09` for an unconfined sphere at `Re = 100`.
//! * H. Schlichting, *Boundary-Layer Theory*, 7th ed., 1979, sphere drag
//!   curve: `C_D ≈ 1.09` at `Re = 100`.
//!
//! The box is deliberately coarse — 6 cells per diameter — and the no-slip
//! side walls confine the sphere to a blockage ratio `D/H = 0.2`. Wall
//! confinement raises the drag above the unconfined benchmark and numerical
//! diffusion of the coarse grid blunts the wake, so the measured value sits
//! above `1.09`; the tests assert a wide, resolution- and confinement-aware
//! band around it. The test is sized to finish in about a minute.

use physis_discir::flow3d::{Brinkman3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{CflControl3D, Grid3D, Region3D, Scalar3D};
use std::time::Instant;

const DIAMETER: f64 = 0.1;
const RADIUS: f64 = DIAMETER / 2.0;
const INFLOW: f64 = 1.0;
const VISCOSITY: f64 = 1.0e-3;
const BOX_LENGTH: f64 = 0.5;
const BOX_HEIGHT: f64 = 0.5;
const CENTRE: [f64; 3] = [0.2, BOX_HEIGHT / 2.0, BOX_HEIGHT / 2.0];
const PENALTY_TIME: f64 = 1.0e-4;
const MAX_COURANT: f64 = 0.9;
const PRESSURE_TOLERANCE: f64 = 1.0e-8;

/// Unconfined sphere drag at `Re = 100` (Clift, Grace & Weber 1978).
const LITERATURE_CD: f64 = 1.09;
/// Coarse-grid, confined band around the measured value (`D/H = 0.2`, 6
/// cells/D). Wall confinement alone would predict a rise of order 20–40 %
/// above the unconfined benchmark; the band is wide enough to cover the
/// coarse-grid uncertainty either side of the measured value.
const RESOLUTION_BAND: std::ops::RangeInclusive<f64> = 1.2..=1.8;

struct SphereReport {
    cells_per_diameter: f64,
    cd: f64,
    cd_brinkman: f64,
    cd_pressure: f64,
    blockage: f64,
    steps: usize,
    mean_pressure_iterations: f64,
    max_divergence: f64,
}

/// Pressure impulse on the body over one step, using the same convention as
/// the 2D cylinder drag audit: sum the pressure gradient over every `x` face
/// that touches the body, weighted by the face volume. The pressure is stored
/// as `ρ φ`, so the resulting integral is the force in pascals and the `dt`
/// factor turns it into an impulse in N·s.
fn body_pressure_impulse_x(pressure: &Scalar3D, body: &Region3D, grid: &Grid3D, dt: f64) -> f64 {
    let gradient = pressure.gradient();
    let volume = grid.dx() * grid.dy() * grid.dz();
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let mut impulse = 0.0;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                let west = i > 0 && body.contains(i - 1, j, k);
                let east = i < nx && body.contains(i, j, k);
                if west || east {
                    let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
                    impulse +=
                        weight * volume * gradient.x.value(i as isize, j as isize, k as isize);
                }
            }
        }
    }
    dt * impulse
}

fn run(nx: usize, ny: usize, nz: usize, duration: f64) -> SphereReport {
    let grid = Grid3D::new(
        0.0, 0.0, 0.0, BOX_LENGTH, BOX_HEIGHT, BOX_HEIGHT, nx, ny, nz,
    )
    .unwrap();
    let body = Region3D::sphere(&grid, CENTRE, RADIUS);
    let config = FlowConfig3D::new(VISCOSITY)
        .with_bounds(FlowBounds3D::inflow_outflow())
        .with_inflow_velocity(INFLOW)
        .with_brinkman(Brinkman3D::new(PENALTY_TIME))
        .with_pressure_tolerance(PRESSURE_TOLERANCE);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|_, _, _| [INFLOW, 0.0, 0.0]);

    let cfl = CflControl3D::new(MAX_COURANT);
    let frontal_area = std::f64::consts::PI * DIAMETER * DIAMETER / 4.0;
    let scale = 0.5 * INFLOW * INFLOW * frontal_area;
    let settle = 0.75 * duration;
    let mut total_iterations = 0usize;
    let mut steps = 0usize;
    let mut worst_divergence: f64 = 0.0;
    let mut tail_cd = Vec::new();
    let mut tail_brinkman = Vec::new();
    let mut tail_pressure = Vec::new();
    while flow.time() < duration {
        let step = flow
            .step(&cfl, duration - flow.time(), None, Some(&body))
            .unwrap();
        steps += 1;
        total_iterations += step.pressure_iterations;
        worst_divergence = worst_divergence.max(step.max_divergence);
        let pressure_impulse = body_pressure_impulse_x(flow.pressure(), &body, &grid, step.dt);
        let brinkman = -step.impulse.drag[0] / step.dt / scale;
        let pressure = -pressure_impulse / step.dt / scale;
        if flow.time() >= settle {
            tail_cd.push(brinkman + pressure);
            tail_brinkman.push(brinkman);
            tail_pressure.push(pressure);
        }
    }

    let mean = |series: &[f64]| series.iter().sum::<f64>() / series.len() as f64;
    SphereReport {
        cells_per_diameter: DIAMETER / grid.dx(),
        cd: mean(&tail_cd),
        cd_brinkman: mean(&tail_brinkman),
        cd_pressure: mean(&tail_pressure),
        blockage: DIAMETER / BOX_HEIGHT,
        steps,
        mean_pressure_iterations: total_iterations as f64 / steps as f64,
        max_divergence: worst_divergence,
    }
}

#[test]
fn sphere_at_re_100() {
    let start = Instant::now();
    let report = run(30, 30, 30, 0.8);
    let wall_clock = start.elapsed().as_secs_f64();
    println!(
        "sphere Re=100, {:.1} cells/D, blockage {:.2}:\n  \
         Cd = {:.4} (brinkman {:.4}, pressure {:.4})\n  \
         {} steps, mean CG {:.1}, max |div v| = {:.2e}, wall clock {:.1} s",
        report.cells_per_diameter,
        report.blockage,
        report.cd,
        report.cd_brinkman,
        report.cd_pressure,
        report.steps,
        report.mean_pressure_iterations,
        report.max_divergence,
        wall_clock,
    );
    println!(
        "  literature: unconfined Re=100 sphere Cd ≈ {:.2} (Clift, Grace & Weber 1978)",
        LITERATURE_CD
    );

    // The confining side walls push the drag above the unconfined benchmark;
    // a coarse 6 cells/D grid adds numerical diffusion. Both effects keep the
    // measured value inside the wide band, and the drag must sit above the
    // unconfined reference rather than below it.
    assert!(
        report.cd > LITERATURE_CD,
        "Cd {:.4} is not above the unconfined reference {LITERATURE_CD}",
        report.cd
    );
    assert!(
        RESOLUTION_BAND.contains(&report.cd),
        "Cd {:.4} fell outside the resolution-limited band {RESOLUTION_BAND:?}",
        report.cd
    );
    assert!(
        report.max_divergence < 0.05,
        "max |div v| {:.2e} exceeds 0.05",
        report.max_divergence
    );
}
