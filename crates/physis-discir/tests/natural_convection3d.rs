//! Natural convection around a hot sphere in a 3D box.
//!
//! A sphere held at a fixed temperature sits at the centre of a closed cube
//! filled with cold fluid. The only driving force is the Boussinesq buoyancy
//! `-β (T - T_ref) g`; the sphere is made no-slip by Brinkman penalization and
//! the tank walls are adiabatic no-slip walls. The warmed fluid forms a plume
//! that rises along the vertical axis above the sphere.
//!
//! The problem is nondimensionalised with a unit cube, a sphere of radius 0.2
//! (diameter `D = 0.4`), `Pr = ν/α = 1`, `β ΔT = 1` and `g = 10`, giving a
//! diameter Rayleigh number
//!
//! ```text
//! Ra_D = g β ΔT D³ / (ν α) = 6400.
//! ```
//!
//! The test reports the mean and peak upward velocity in the plume column, the
//! mirror symmetry in `x` and `z`, the thermal-energy drift with the
//! TVD-limited advection in place, and the convergence of the plume peak
//! velocity from a coarse to a finer grid.
//!
//! As an external benchmark, Churchill's correlation for natural convection
//! from an isothermal sphere,
//!
//! ```text
//! Nu_D = 2 + 0.589 Ra_D^{1/4} / [1 + (0.469/Pr)^{9/16}]^{4/9},
//! ```
//!
//! gives `Nu_D ≈ 6.21` at `Ra_D = 6400` and `Pr = 1`. The test estimates the
//! Nusselt number from the energy the fixed-temperature sphere injects during
//! the last fifth of the run (it approaches the flux that would leave a
//! Dirichlet sphere through its analytical area `4πR²`). On these grids the
//! immersed sphere is stair-stepped and its thermal boundary layer is only one
//! to two cells thick, so the estimate is indicative rather than a converged
//! quantitative validation.

use std::f64::consts::PI;
use std::sync::OnceLock;

use physis_discir::flow3d::{
    Brinkman3D, Buoyancy3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D,
};
use physis_discir::{
    AdvectionDiffusion3D, CflControl3D, Grid3D, HeatCapacity3D, KahanSum, Location3D, Material,
    Region3D, Scalar3D,
};

const EXTENT: f64 = 1.0;
const RADIUS: f64 = 0.2;
const CENTRE: [f64; 3] = [0.5, 0.5, 0.5];
const HOT: f64 = 1.0;
const COLD: f64 = 0.0;
const BETA: f64 = 1.0;
const GRAVITY: f64 = 10.0;
const VISCOSITY: f64 = 0.01;
const DIFFUSIVITY: f64 = 0.01;
const PRANDTL: f64 = VISCOSITY / DIFFUSIVITY;
const PENALTY_TIME: f64 = 0.002;
const DURATION: f64 = 0.6;
const DT_REQUEST: f64 = 0.01;
const CFL: f64 = 0.5;
/// Fraction of the run over which the quasi-steady heat transfer is averaged.
const STEADY_WINDOW: f64 = 0.2;
const RESOLUTIONS: [usize; 3] = [12, 16, 20];

struct CaseReport {
    n: usize,
    steps: usize,
    simulated_time: f64,
    sphere_cells: usize,
    plume_mean: f64,
    plume_peak: f64,
    symmetry_temperature: f64,
    symmetry_velocity: f64,
    energy_drift_relative: f64,
    nusselt: f64,
    nusselt_steady: f64,
    temperature_min: f64,
    temperature_max: f64,
    mean_cg: f64,
}

/// Churchill's correlation for natural convection from an isothermal sphere,
/// valid for `Ra_D ≤ 1e11` and `Pr ≥ 0.7`.
fn churchill_nusselt(ra: f64, pr: f64) -> f64 {
    2.0 + 0.589 * ra.powf(0.25) / (1.0 + (0.469 / pr).powf(9.0 / 16.0)).powf(4.0 / 9.0)
}

/// Nusselt number implied by a total heat amount `energy` injected over
/// `elapsed` seconds through the sphere's analytical surface `4πR²`.
fn nusselt_from_energy(energy: f64, elapsed: f64, capacity: f64) -> f64 {
    let diameter = 2.0 * RADIUS;
    let area = 4.0 * PI * RADIUS * RADIUS;
    energy * diameter / (capacity * DIFFUSIVITY * area * (HOT - COLD) * elapsed)
}

fn run_case(n: usize) -> CaseReport {
    let grid = Grid3D::cube(EXTENT, n).unwrap();
    let sphere = Region3D::sphere(&grid, CENTRE, RADIUS);
    let fluid = sphere.complement();

    let mut temperature = Scalar3D::constant(grid.clone(), Location3D::Cell, COLD);
    for (i, j, k) in sphere.cells() {
        temperature.set_value(i, j, k, HOT);
    }

    // A uniform heat capacity leaves the scalar diffusivity equal to
    // `DIFFUSIVITY` and scales the energy ledger consistently.
    let capacity = HeatCapacity3D::uniform(&grid, &Material::water());
    let cell_capacity = capacity.at(0, 0, 0);
    let diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, DIFFUSIVITY);

    let config = FlowConfig3D::new(VISCOSITY)
        .with_buoyancy(Buoyancy3D::new([0.0, -GRAVITY, 0.0], BETA, COLD))
        .with_brinkman(Brinkman3D::new(PENALTY_TIME))
        .with_bounds(FlowBounds3D::no_slip());
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();

    let cfl = CflControl3D::new(CFL);
    let volume = grid.volume();
    let initial_energy = capacity.energy(&temperature);
    let mut injected = KahanSum::new();
    let mut steady_injected = KahanSum::new();
    let mut steady_time = 0.0;
    let mut steps = 0usize;
    let mut total_iterations = 0usize;
    let mut temperature_min = f64::INFINITY;
    let mut temperature_max = f64::NEG_INFINITY;

    while flow.time() < DURATION - 1.0e-12 {
        let remaining = DURATION - flow.time();
        let thermal: AdvectionDiffusion3D = flow.thermal_model(capacity.field(), &diffusivity);
        let dt = cfl
            .clamp_dt(
                flow.clamp_dt(&cfl, DT_REQUEST.min(remaining)).unwrap(),
                &thermal,
            )
            .unwrap();
        let fstep = flow
            .step(&cfl, dt, Some(&temperature), Some(&sphere))
            .unwrap();
        let model = flow.thermal_model(capacity.field(), &diffusivity);
        let tstep = temperature.advance(&model, fstep.dt).unwrap();
        let mut state = tstep.state;

        // The sphere is an isothermal body: restore its cells to HOT and book
        // the energy that requires as the heat the sphere supplies.
        for (i, j, k) in sphere.cells() {
            let old = state.value(i as isize, j as isize, k as isize);
            let amount = cell_capacity * (HOT - old) * volume;
            injected.add(amount);
            if flow.time() >= DURATION * (1.0 - STEADY_WINDOW) {
                steady_injected.add(amount);
            }
            state.set_value(i, j, k, HOT);
        }
        if flow.time() >= DURATION * (1.0 - STEADY_WINDOW) {
            steady_time += fstep.dt;
        }
        temperature = state;

        for (i, j, k) in grid.iter_cells() {
            let value = temperature.value(i as isize, j as isize, k as isize);
            temperature_min = temperature_min.min(value);
            temperature_max = temperature_max.max(value);
        }
        total_iterations += fstep.pressure_iterations;
        steps += 1;
    }

    let final_energy = capacity.energy(&temperature);
    let drift = (final_energy - initial_energy) - injected.value();
    let energy_scale = injected
        .value()
        .abs()
        .max(initial_energy.abs())
        .max(f64::MIN_POSITIVE);
    let energy_drift_relative = drift.abs() / energy_scale;

    let velocity = flow.velocity();
    let mut sum = KahanSum::new();
    let mut count = 0usize;
    let mut plume_peak: f64 = 0.0;
    for (i, j, k) in fluid.cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let v = 0.5
            * (velocity.y_at(i as isize, j as isize, k as isize)
                + velocity.y_at(i as isize, j as isize + 1, k as isize));
        let in_plume = (x - CENTRE[0]).abs() <= RADIUS
            && (z - CENTRE[2]).abs() <= RADIUS
            && y > CENTRE[1] + RADIUS
            && y < EXTENT - grid.dy();
        if in_plume {
            sum.add(v);
            count += 1;
            plume_peak = plume_peak.max(v);
        }
    }
    let plume_mean = sum.value() / count.max(1) as f64;

    // Mirror symmetry in x and z: temperature is even and the normal velocity
    // components are odd, measured relative to the scales of the fields.
    let mut temp_asym: f64 = 0.0;
    let mut temp_scale: f64 = 0.0;
    for (i, j, k) in grid.iter_cells() {
        let value = temperature.value(i as isize, j as isize, k as isize);
        temp_scale = temp_scale.max((value - COLD).abs());
        let mirror_x = temperature.value((n - 1 - i) as isize, j as isize, k as isize);
        let mirror_z = temperature.value(i as isize, j as isize, (n - 1 - k) as isize);
        temp_asym = temp_asym.max((value - mirror_x).abs());
        temp_asym = temp_asym.max((value - mirror_z).abs());
    }
    let symmetry_temperature = temp_asym / temp_scale.max(f64::MIN_POSITIVE);

    let mut vel_asym: f64 = 0.0;
    let mut vel_scale: f64 = 0.0;
    for (i, j, k) in grid.iter_cells() {
        let (i, j, k) = (i as isize, j as isize, k as isize);
        let u = velocity.x_at(i, j, k);
        vel_scale = vel_scale.max(u.abs());
        vel_asym = vel_asym.max((u + velocity.x_at(n as isize - i, j, k)).abs());
        vel_asym = vel_asym.max((u - velocity.x_at(i, j, n as isize - 1 - k)).abs());

        let w = velocity.z_at(i, j, k);
        vel_scale = vel_scale.max(w.abs());
        vel_asym = vel_asym.max((w + velocity.z_at(i, j, n as isize - k)).abs());
        vel_asym = vel_asym.max((w - velocity.z_at(n as isize - 1 - i, j, k)).abs());

        let v = velocity.y_at(i, j, k);
        vel_scale = vel_scale.max(v.abs());
        vel_asym = vel_asym.max((v - velocity.y_at(n as isize - 1 - i, j, k)).abs());
        vel_asym = vel_asym.max((v - velocity.y_at(i, j, n as isize - 1 - k)).abs());
    }
    let symmetry_velocity = vel_asym / vel_scale.max(f64::MIN_POSITIVE);

    CaseReport {
        n,
        steps,
        simulated_time: flow.time(),
        sphere_cells: sphere.count(),
        plume_mean,
        plume_peak,
        symmetry_temperature,
        symmetry_velocity,
        energy_drift_relative,
        nusselt: nusselt_from_energy(injected.value(), flow.time(), cell_capacity),
        nusselt_steady: nusselt_from_energy(
            steady_injected.value(),
            steady_time.max(f64::MIN_POSITIVE),
            cell_capacity,
        ),
        temperature_min,
        temperature_max,
        mean_cg: total_iterations as f64 / steps.max(1) as f64,
    }
}

fn reports() -> &'static [CaseReport; RESOLUTIONS.len()] {
    static REPORTS: OnceLock<[CaseReport; RESOLUTIONS.len()]> = OnceLock::new();
    REPORTS.get_or_init(|| RESOLUTIONS.map(run_case))
}

fn print_report(report: &CaseReport) {
    println!(
        "n={:2}^3: {} steps, t={:.3} s, {} sphere cells, mean CG {:.1}",
        report.n, report.steps, report.simulated_time, report.sphere_cells, report.mean_cg
    );
    println!(
        "  plume above sphere: mean upward {:.4e}, peak upward {:.4e}",
        report.plume_mean, report.plume_peak
    );
    println!(
        "  symmetry: temperature {:.2e}, velocity {:.2e}",
        report.symmetry_temperature, report.symmetry_velocity
    );
    println!(
        "  energy drift {:.3e} relative; temperature range [{:.4}, {:.4}]",
        report.energy_drift_relative, report.temperature_min, report.temperature_max
    );
    println!(
        "  Nusselt estimate: {:.2} over the run, {:.2} over the last {:.0}% (correlation {:.2})",
        report.nusselt,
        report.nusselt_steady,
        100.0 * STEADY_WINDOW,
        churchill_nusselt(rayleigh_number(), PRANDTL)
    );
}

fn rayleigh_number() -> f64 {
    GRAVITY * BETA * (HOT - COLD) * (2.0 * RADIUS).powi(3) / (VISCOSITY * DIFFUSIVITY)
}

#[test]
fn hot_sphere_drives_a_symmetric_rising_plume_with_conserved_energy() {
    let report = &reports()[RESOLUTIONS.len() - 1];
    print_report(report);

    let ra = rayleigh_number();
    let correlation = churchill_nusselt(ra, PRANDTL);
    let discrepancy = (report.nusselt_steady - correlation).abs() / correlation;
    println!(
        "indicative comparison at Ra_D = {ra:.0}, Pr = {PRANDTL:.1}: \
         steady Nu {:.2} vs Churchill {correlation:.2} (relative difference {:.1}%)",
        report.nusselt_steady,
        100.0 * discrepancy
    );

    assert!(report.simulated_time >= DURATION - 1.0e-9);
    assert!(
        report.plume_mean > 1.0e-2,
        "the plume did not rise: mean upward velocity {:.3e}",
        report.plume_mean
    );
    assert!(
        report.plume_peak > report.plume_mean,
        "the plume peak ({:.3e}) should exceed its mean ({:.3e})",
        report.plume_peak,
        report.plume_mean
    );
    assert!(
        report.symmetry_temperature < 1.0e-10,
        "temperature mirror asymmetry {:.3e} exceeds 1e-10",
        report.symmetry_temperature
    );
    assert!(
        report.symmetry_velocity < 1.0e-10,
        "velocity mirror asymmetry {:.3e} exceeds 1e-10",
        report.symmetry_velocity
    );
    assert!(
        report.energy_drift_relative < 1.0e-12,
        "energy drift {:e} exceeds 1e-12 with TVD advection in place",
        report.energy_drift_relative
    );
    // The TVD limiter keeps the advected temperature inside the physical range
    // between the cold bulk and the hot sphere.
    assert!(
        report.temperature_min >= COLD - 1.0e-12,
        "temperature undershot the ambient: {:.3e}",
        report.temperature_min
    );
    assert!(
        report.temperature_max <= HOT + 1.0e-12,
        "temperature overshot the hot sphere: {:.3e}",
        report.temperature_max
    );
    // The Nusselt number must at least exceed the pure-conduction limit of 2,
    // and stay within reach of the sphere correlation at this resolution.
    assert!(
        report.nusselt_steady > 2.0,
        "Nusselt estimate {:.2} is below the conduction limit",
        report.nusselt_steady
    );
    assert!(
        discrepancy < 0.30,
        "Nusselt estimate {:.2} differs from Churchill {:.2} by {:.1}%",
        report.nusselt_steady,
        correlation,
        100.0 * discrepancy
    );
}

#[test]
fn plume_peak_velocity_increases_from_coarse_to_fine_grids() {
    let cases = reports();
    for case in cases {
        print_report(case);
    }
    let [coarse, medium, fine] = cases;
    println!(
        "resolution trend: plume peak {:.4e} (n={}) -> {:.4e} (n={}) -> {:.4e} (n={}), \
         plume mean {:.4e} -> {:.4e} -> {:.4e}",
        coarse.plume_peak,
        coarse.n,
        medium.plume_peak,
        medium.n,
        fine.plume_peak,
        fine.n,
        coarse.plume_mean,
        medium.plume_mean,
        fine.plume_mean
    );

    for case in cases {
        assert!(
            case.plume_mean > 0.0,
            "n={} plume mean is not upward: {:.3e}",
            case.n,
            case.plume_mean
        );
        assert!(
            case.plume_peak > case.plume_mean,
            "n={} plume peak {:.3e} does not exceed mean {:.3e}",
            case.n,
            case.plume_peak,
            case.plume_mean
        );
        assert!(
            case.symmetry_temperature < 1.0e-10 && case.symmetry_velocity < 1.0e-10,
            "n={} broke x/z symmetry: temperature {:.2e}, velocity {:.2e}",
            case.n,
            case.symmetry_temperature,
            case.symmetry_velocity
        );
        assert!(
            case.energy_drift_relative < 1.0e-12,
            "n={} energy drift {:e} exceeds 1e-12",
            case.n,
            case.energy_drift_relative
        );
    }

    // Refining the grid resolves the sphere's boundary layer and raises the
    // peak speed. The increment should shrink as the grid is refined.
    let coarse_gap = medium.plume_peak - coarse.plume_peak;
    let fine_gap = fine.plume_peak - medium.plume_peak;
    assert!(
        coarse_gap > 0.0 && fine_gap > 0.0,
        "plume peak did not increase with resolution: {:.3e}, {:.3e}, {:.3e}",
        coarse.plume_peak,
        medium.plume_peak,
        fine.plume_peak
    );
    assert!(
        fine_gap < coarse_gap,
        "refinement increment did not shrink: coarse->medium {:.3e}, medium->fine {:.3e}",
        coarse_gap,
        fine_gap
    );
    assert!(
        (fine.plume_peak - coarse.plume_peak).abs() / fine.plume_peak < 0.5,
        "coarse and fine plume peaks disagree too strongly: {:.3e} vs {:.3e}",
        coarse.plume_peak,
        fine.plume_peak
    );
    // The heat-transfer estimate rises toward the correlation with resolution.
    assert!(
        coarse.nusselt_steady < medium.nusselt_steady
            && medium.nusselt_steady < fine.nusselt_steady,
        "steady Nusselt estimate did not increase with resolution: {:.2}, {:.2}, {:.2}",
        coarse.nusselt_steady,
        medium.nusselt_steady,
        fine.nusselt_steady
    );
}
