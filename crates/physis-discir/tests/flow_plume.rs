//! A hot steel sphere in a cold water tank: the buoyant plume rises and the
//! temperature field conserves energy.
//!
//! The sphere is stationary and enforced by Brinkman penalization; the water
//! temperature feeds the Boussinesq force `-β (T − T_ref) g`. Over a short run
//! the heated water above the sphere gains upward velocity while the flux-form
//! temperature update keeps the thermal energy drift at round-off.

use physis_discir::flow::{Brinkman, Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{
    CflControl, ConservationLedger, Grid2D, HeatCapacity, KahanSum, Location, Material, Region,
    Scalar2D,
};

const EXTENT: f64 = 2.0;
const RADIUS: f64 = 0.12;
const CENTRE: [f64; 2] = [1.0, 0.7];
const HOT: f64 = 600.0;
const COLD: f64 = 293.15;
const GRAVITY: f64 = 9.81;

#[test]
fn hot_sphere_drives_a_rising_plume_and_conserves_energy() {
    let n = 48;
    let grid = Grid2D::square(EXTENT, n).unwrap();
    let sphere = Region::disk(&grid, CENTRE, RADIUS);
    let fluid = sphere.complement();
    let water = Material::water();
    let steel = Material::steel();

    let mut temperature = Scalar2D::constant(grid.clone(), Location::Cell, COLD);
    for (i, j) in sphere.cells() {
        temperature.set_value(i, j, HOT);
    }
    // A thin warmed water boundary layer around the sphere stands in for the
    // heat the 600 K body has already conducted into the fluid; it is what
    // becomes buoyant and rises as the plume.
    for (i, j) in fluid.cells() {
        let [x, y] = grid.cell_center(i, j);
        let distance = ((x - CENTRE[0]).powi(2) + (y - CENTRE[1]).powi(2)).sqrt();
        if distance <= RADIUS + 0.1 {
            temperature.set_value(i, j, 480.0);
        }
    }

    let mut capacity = HeatCapacity::zeroed(&grid);
    capacity.assign(&sphere, &steel);
    capacity.assign(&fluid, &water);

    let mut conductivity = Scalar2D::cell(grid.clone());
    for (i, j) in fluid.cells() {
        conductivity.set_value(i, j, water.conductivity());
    }
    for (i, j) in sphere.cells() {
        conductivity.set_value(i, j, steel.conductivity());
    }
    let mut diffusivity = Scalar2D::cell(grid.clone());
    for (i, j) in grid.iter_cells() {
        let (ii, jj) = (i as isize, j as isize);
        diffusivity.set_value(i, j, conductivity.value(ii, jj) / capacity.at(ii, jj));
    }

    let viscosity = water.dynamic_viscosity() / water.density();
    let config = FlowConfig::new(viscosity)
        .with_density(water.density())
        .with_buoyancy(Buoyancy::from_material([0.0, -GRAVITY], &water))
        .with_brinkman(Brinkman::new(1.0e-3))
        .with_bounds(FlowBounds::no_slip());
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();

    let mut ledger = ConservationLedger::new();
    ledger.begin_energy(&temperature, &capacity);
    let cfl = CflControl::new(0.5);
    let duration = 1.2;
    let mut steps = 0;
    let mut last_slip = 0.0;
    let mut max_courant: f64 = 0.0;
    let mut total_iterations = 0usize;
    while flow.time() < duration - 1e-12 {
        let fstep = flow
            .step(&cfl, 0.02, Some(&temperature), Some(&sphere))
            .unwrap();
        let model = flow.thermal_model(capacity.field(), &diffusivity);
        let tstep = temperature.advance(&model, fstep.dt).unwrap();
        ledger.account_flux(&tstep.fluxes, fstep.dt);
        temperature = tstep.state;
        last_slip = fstep.slip_speed;
        max_courant = max_courant.max(fstep.courant);
        total_iterations += fstep.pressure_iterations;
        steps += 1;
    }
    let mean_iterations = total_iterations as f64 / steps as f64;
    let report = ledger.finish(None, Some((&temperature, &capacity)));

    // Mean upward velocity in the plume core just above the sphere.
    let mut sum = KahanSum::new();
    let mut count = 0usize;
    let mut max_up: f64 = 0.0;
    for (i, j) in fluid.cells() {
        let [x, y] = grid.cell_center(i, j);
        let v = 0.5
            * (flow.velocity().y_at(i as isize, j as isize)
                + flow.velocity().y_at(i as isize, j as isize + 1));
        max_up = max_up.max(v);
        let in_plume = (x - CENTRE[0]).abs() < 2.0 * RADIUS
            && y > CENTRE[1] + RADIUS
            && y < CENTRE[1] + 4.0 * RADIUS;
        if in_plume {
            sum.add(v);
            count += 1;
        }
    }
    let mean_upward = sum.value() / count as f64;
    println!("max upward velocity anywhere: {max_up:.3e} m/s over {count} plume cells");

    println!(
        "plume: {steps} steps, max CFL {max_courant:.3}, mean CG {mean_iterations:.1}, mean upward velocity above sphere {mean_upward:.3e} m/s, slip {last_slip:.2e} m/s"
    );
    println!(
        "energy: initial {:.6e} J, final {:.6e} J, drift {:.3e} J (relative {:e})",
        report.energy_initial,
        report.energy_final,
        report.energy_drift,
        report.energy_drift_relative()
    );

    assert!(steps > 0);
    assert!(max_courant <= 0.5 + 1e-9);
    assert!(
        mean_upward > 1.0e-3,
        "the plume above the sphere did not rise (mean v = {mean_upward:e})"
    );
    assert!(
        report.energy_drift_relative() < 1e-9,
        "energy drift {:e} exceeds 1e-9 with buoyancy on",
        report.energy_drift_relative()
    );
}
