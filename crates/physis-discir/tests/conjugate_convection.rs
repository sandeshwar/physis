//! Conjugate natural convection in 2D: a hot solid disc in a cold buoyant
//! fluid.
//!
//! A disc of finite heat capacity and conductivity starts at `HOT` in a square
//! cavity filled with cold fluid. The solid is made no-slip by Brinkman
//! penalization, the walls are adiabatic no-slip boundaries, and the only
//! driving force is the Boussinesq buoyancy `-β (T - T_ref) g`. Unlike the
//! fixed-temperature sphere validation, the solid is not clamped: it conducts
//! heat into the fluid, the fluid warms and rises, and the solid cools toward
//! the fluid.
//!
//! The problem is nondimensionalised with a unit square, a disc of radius
//! `R = 0.12` (`D = 0.24`), `Pr = ν/α = 1`, `β ΔT = 1` and `g = 10`, giving a
//! diameter Rayleigh number
//!
//! ```text
//! Ra_D = g β ΔT D³ / (ν α) = 1382.
//! ```
//!
//! The solid has four times the volumetric heat capacity of the fluid and ten
//! times its thermal diffusivity, so it stores heat and spreads it quickly to
//! its surface while the fluid carries it away in a rising plume. The test
//! reports the mean upward velocity in the plume column above the disc, the
//! drop in the solid's mean temperature, the thermal-energy drift of the fully
//! coupled step, and a comparison across three grid resolutions.
//!
//! A quantitative benchmark such as de Vahl Davis natural convection in a
//! differentially heated cavity is outside this test's scope: that benchmark
//! prescribes fixed wall temperatures rather than a finite-capacity conducting
//! body, so the free solid cooling and the plume are reported as qualitative
//! evidence of the coupled pair rather than as a Nusselt-number validation.

use std::sync::OnceLock;

use physis_core::{Quantity, parse_unit};
use physis_discir::flow::{Brinkman, Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{
    CflControl, ConservationLedger, Grid2D, HeatCapacity, KahanSum, Location, Material, Region,
    Scalar2D,
};

const EXTENT: f64 = 1.0;
const CENTRE: [f64; 2] = [0.5, 0.35];
const RADIUS: f64 = 0.12;
const HOT: f64 = 1.0;
const COLD: f64 = 0.0;
const BETA: f64 = 1.0;
const GRAVITY: f64 = 10.0;
const VISCOSITY: f64 = 0.01;
const FLUID_DIFFUSIVITY: f64 = 0.01;
const SOLID_DIFFUSIVITY: f64 = 0.1;
const FLUID_CAPACITY: f64 = 1.0;
const SOLID_CAPACITY: f64 = 4.0;
const PENALTY_TIME: f64 = 0.002;
const DURATION: f64 = 0.4;
const DT_REQUEST: f64 = 0.01;
const CFL: f64 = 0.5;
const RESOLUTIONS: [usize; 3] = [32, 48, 64];

struct CaseReport {
    n: usize,
    steps: usize,
    simulated_time: f64,
    solid_cells: usize,
    plume_mean: f64,
    plume_peak: f64,
    solid_mean_initial: f64,
    solid_mean_final: f64,
    solid_drop: f64,
    fluid_mean_final: f64,
    energy_drift_relative: f64,
    temperature_min: f64,
    temperature_max: f64,
    mean_cg: f64,
}

fn material(name: &'static str, capacity: f64, diffusivity: f64) -> Material {
    let quantity = |value: f64, unit: &str| Quantity::new(value, parse_unit(unit).unwrap());
    Material::new(
        name,
        &quantity(1.0, "kg/m^3"),
        &quantity(capacity, "J/(kg*K)"),
        &quantity(capacity * diffusivity, "W/(m*K)"),
        &quantity(0.0, "Pa*s"),
        &quantity(0.0, "1/K"),
        &quantity(COLD, "K"),
    )
    .unwrap()
}

fn run_case(n: usize) -> CaseReport {
    let grid = Grid2D::square(EXTENT, n).unwrap();
    let solid = Region::disk(&grid, CENTRE, RADIUS);
    let fluid = solid.complement();

    let solid_material = material("Solid", SOLID_CAPACITY, SOLID_DIFFUSIVITY);
    let fluid_material = material("Fluid", FLUID_CAPACITY, FLUID_DIFFUSIVITY);
    let mut capacity = HeatCapacity::zeroed(&grid);
    capacity.assign(&solid, &solid_material);
    capacity.assign(&fluid, &fluid_material);

    let mut diffusivity = Scalar2D::cell(grid.clone());
    for (i, j) in solid.cells() {
        diffusivity.set_value(i, j, SOLID_DIFFUSIVITY);
    }
    for (i, j) in fluid.cells() {
        diffusivity.set_value(i, j, FLUID_DIFFUSIVITY);
    }

    let mut temperature = Scalar2D::constant(grid.clone(), Location::Cell, COLD);
    for (i, j) in solid.cells() {
        temperature.set_value(i, j, HOT);
    }
    let solid_mean_initial = mean_over(&temperature, &solid);

    let config = FlowConfig::new(VISCOSITY)
        .with_buoyancy(Buoyancy::new([0.0, -GRAVITY], BETA, COLD))
        .with_brinkman(Brinkman::new(PENALTY_TIME))
        .with_bounds(FlowBounds::no_slip());
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();

    let mut ledger = ConservationLedger::new();
    ledger.begin_energy(&temperature, &capacity);
    let cfl = CflControl::new(CFL);
    let mut steps = 0usize;
    let mut total_iterations = 0usize;
    let mut temperature_min = f64::INFINITY;
    let mut temperature_max = f64::NEG_INFINITY;

    while flow.time() < DURATION - 1.0e-12 {
        let remaining = DURATION - flow.time();
        let model = flow.thermal_model(capacity.field(), &diffusivity);
        let dt = cfl
            .clamp_dt(
                flow.clamp_dt(&cfl, DT_REQUEST.min(remaining)).unwrap(),
                &model,
            )
            .unwrap();
        let fstep = flow
            .step(&cfl, dt, Some(&temperature), Some(&solid))
            .unwrap();
        let model = flow.thermal_model(capacity.field(), &diffusivity);
        let tstep = temperature.advance(&model, fstep.dt).unwrap();
        ledger.account_flux(&tstep.fluxes, fstep.dt);
        temperature = tstep.state;

        for (i, j) in grid.iter_cells() {
            let value = temperature.value(i as isize, j as isize);
            temperature_min = temperature_min.min(value);
            temperature_max = temperature_max.max(value);
        }
        total_iterations += fstep.pressure_iterations;
        steps += 1;
    }

    let report = ledger.finish(None, Some((&temperature, &capacity)));
    let energy_drift_relative = report.energy_drift.abs()
        / report
            .energy_initial
            .abs()
            .max(report.energy_final.abs())
            .max(f64::MIN_POSITIVE);

    let velocity = flow.velocity();
    let mut sum = KahanSum::new();
    let mut count = 0usize;
    let mut plume_peak: f64 = 0.0;
    for (i, j) in fluid.cells() {
        let [x, y] = grid.cell_center(i, j);
        let v = 0.5
            * (velocity.y_at(i as isize, j as isize) + velocity.y_at(i as isize, j as isize + 1));
        let in_plume =
            (x - CENTRE[0]).abs() <= RADIUS && y > CENTRE[1] + RADIUS && y < EXTENT - grid.dy();
        if in_plume {
            sum.add(v);
            count += 1;
            plume_peak = plume_peak.max(v);
        }
    }
    let plume_mean = sum.value() / count.max(1) as f64;

    let solid_mean_final = mean_over(&temperature, &solid);
    let fluid_mean_final = mean_over(&temperature, &fluid);

    CaseReport {
        n,
        steps,
        simulated_time: flow.time(),
        solid_cells: solid.count(),
        plume_mean,
        plume_peak,
        solid_mean_initial,
        solid_mean_final,
        solid_drop: solid_mean_initial - solid_mean_final,
        fluid_mean_final,
        energy_drift_relative,
        temperature_min,
        temperature_max,
        mean_cg: total_iterations as f64 / steps.max(1) as f64,
    }
}

fn mean_over(temperature: &Scalar2D, region: &Region) -> f64 {
    let mut sum = KahanSum::new();
    for (i, j) in region.cells() {
        sum.add(temperature.value(i as isize, j as isize));
    }
    sum.value() / region.count().max(1) as f64
}

fn rayleigh_number() -> f64 {
    GRAVITY * BETA * (HOT - COLD) * (2.0 * RADIUS).powi(3) / (VISCOSITY * FLUID_DIFFUSIVITY)
}

fn print_report(report: &CaseReport) {
    println!(
        "n={:2}^2: {} steps, t={:.3} s, {} solid cells, mean CG {:.1}",
        report.n, report.steps, report.simulated_time, report.solid_cells, report.mean_cg
    );
    println!(
        "  plume above disc: mean upward {:.4e}, peak upward {:.4e}",
        report.plume_mean, report.plume_peak
    );
    println!(
        "  solid mean temperature {:.4} -> {:.4} (drop {:.4}); fluid mean {:.4}",
        report.solid_mean_initial,
        report.solid_mean_final,
        report.solid_drop,
        report.fluid_mean_final
    );
    println!(
        "  energy drift {:.3e} relative; temperature range [{:.4}, {:.4}]",
        report.energy_drift_relative, report.temperature_min, report.temperature_max
    );
}

fn reports() -> &'static [CaseReport; RESOLUTIONS.len()] {
    static REPORTS: OnceLock<[CaseReport; RESOLUTIONS.len()]> = OnceLock::new();
    REPORTS.get_or_init(|| RESOLUTIONS.map(run_case))
}

fn assert_case_is_physical(report: &CaseReport) {
    assert!(
        report.simulated_time >= DURATION - 1.0e-9,
        "n={} stopped at t={:.3}",
        report.n,
        report.simulated_time
    );
    assert!(
        report.plume_mean > 1.0e-3,
        "n={} plume did not rise: mean upward velocity {:.3e}",
        report.n,
        report.plume_mean
    );
    assert!(
        report.plume_peak > report.plume_mean,
        "n={} plume peak ({:.3e}) should exceed its mean ({:.3e})",
        report.n,
        report.plume_peak,
        report.plume_mean
    );
    assert!(
        report.solid_drop > 1.0e-2,
        "n={} solid barely cooled: mean drop {:.4}",
        report.n,
        report.solid_drop
    );
    assert!(
        report.fluid_mean_final > COLD,
        "n={} fluid did not warm: mean temperature {:.4}",
        report.n,
        report.fluid_mean_final
    );
    assert!(
        report.energy_drift_relative < 1.0e-12,
        "n={} energy drift {:e} exceeds 1e-12",
        report.n,
        report.energy_drift_relative
    );
    assert!(
        report.temperature_min >= COLD - 1.0e-12,
        "n={} temperature undershot the ambient: {:.3e}",
        report.n,
        report.temperature_min
    );
    assert!(
        report.temperature_max <= HOT + 1.0e-12,
        "n={} temperature overshot the hot solid: {:.3e}",
        report.n,
        report.temperature_max
    );
}

#[test]
fn hot_solid_cools_into_a_rising_buoyant_plume() {
    let report = &reports()[RESOLUTIONS.len() - 1];
    print_report(report);
    println!("diameter Rayleigh number Ra_D = {:.0}", rayleigh_number());
    assert_case_is_physical(report);
}

#[test]
fn plume_and_solid_cooling_converge_with_resolution() {
    let cases = reports();
    for case in cases {
        print_report(case);
        assert_case_is_physical(case);
    }
    let [coarse, medium, fine] = cases;
    println!(
        "resolution trend: solid drop {:.4} (n={}) -> {:.4} (n={}) -> {:.4} (n={}); \
         plume mean {:.4e} -> {:.4e} -> {:.4e}",
        coarse.solid_drop,
        coarse.n,
        medium.solid_drop,
        medium.n,
        fine.solid_drop,
        fine.n,
        coarse.plume_mean,
        medium.plume_mean,
        fine.plume_mean
    );

    // The solid's cooling is the most robust integral quantity: it converges
    // from below as the grid resolves the interface and its boundary layer.
    let coarse_gap = medium.solid_drop - coarse.solid_drop;
    let fine_gap = fine.solid_drop - medium.solid_drop;
    assert!(
        coarse_gap > 0.0 && fine_gap > 0.0,
        "solid cooling did not increase with resolution: {:.4}, {:.4}, {:.4}",
        coarse.solid_drop,
        medium.solid_drop,
        fine.solid_drop
    );
    assert!(
        fine_gap < coarse_gap,
        "refinement increment did not shrink: {:.4e}, {:.4e}",
        coarse_gap,
        fine_gap
    );
    assert!(
        (fine.solid_drop - coarse.solid_drop).abs() / fine.solid_drop < 0.05,
        "coarse and fine solid drops disagree by more than 5%: {:.4} vs {:.4}",
        coarse.solid_drop,
        fine.solid_drop
    );

    // The mean plume speed is well resolved by all three grids.
    for case in cases {
        let discrepancy = (case.plume_mean - fine.plume_mean).abs() / fine.plume_mean;
        assert!(
            discrepancy < 0.10,
            "n={} plume mean {:.4e} differs from the fine grid by {:.1}%",
            case.n,
            case.plume_mean,
            100.0 * discrepancy
        );
    }
}
