//! A hot sphere in cold water: the buoyant plume rises in 3D.
//!
//! The sphere is stationary and enforced by Brinkman penalization over a
//! [`Region3D`] mask; the water temperature feeds the Boussinesq force
//! `-β (T − T_ref) g` with a 3D gravity vector. Over a short run the heated
//! water above the sphere gains upward velocity while the flux-form 3D
//! temperature update keeps the thermal energy drift at round-off. The test
//! reports the mean and peak upward velocity in the plume, the post-projection
//! divergence and the momentum budget residual.

use physis_discir::flow3d::{
    Brinkman3D, Buoyancy3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D,
};
use physis_discir::{
    CflControl3D, ConservationLedger3D, Grid3D, HeatCapacity3D, KahanSum, Location3D, Material,
    Region3D, Scalar3D,
};

const EXTENT: f64 = 2.0;
const RADIUS: f64 = 0.15;
const CENTRE: [f64; 3] = [1.0, 1.0, 1.0];
const HOT: f64 = 600.0;
const COLD: f64 = 293.15;
const GRAVITY: f64 = 9.81;

#[test]
fn hot_sphere_drives_a_rising_plume_and_conserves_energy() {
    let n = 24;
    let grid = Grid3D::cube(EXTENT, n).unwrap();
    let sphere = Region3D::sphere(&grid, CENTRE, RADIUS);
    let fluid = sphere.complement();
    let water = Material::water();
    let steel = Material::steel();

    let mut temperature = Scalar3D::constant(grid.clone(), Location3D::Cell, COLD);
    for (i, j, k) in sphere.cells() {
        temperature.set_value(i, j, k, HOT);
    }
    // A thin warmed water boundary layer around the sphere stands in for the
    // heat the 600 K body has already conducted into the fluid.
    for (i, j, k) in fluid.cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let distance =
            ((x - CENTRE[0]).powi(2) + (y - CENTRE[1]).powi(2) + (z - CENTRE[2]).powi(2)).sqrt();
        if distance <= RADIUS + 0.1 {
            temperature.set_value(i, j, k, 480.0);
        }
    }

    let mut capacity = HeatCapacity3D::zeroed(&grid);
    capacity.assign(&sphere, &steel);
    capacity.assign(&fluid, &water);

    let mut diffusivity = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let (ii, jj, kk) = (i as isize, j as isize, k as isize);
        let conductivity = if sphere.contains(i, j, k) {
            steel.conductivity()
        } else {
            water.conductivity()
        };
        diffusivity.set_value(i, j, k, conductivity / capacity.at(ii, jj, kk));
    }

    let viscosity = water.dynamic_viscosity() / water.density();
    let config = FlowConfig3D::new(viscosity)
        .with_density(water.density())
        .with_buoyancy(Buoyancy3D::from_material([0.0, -GRAVITY, 0.0], &water))
        .with_brinkman(Brinkman3D::new(1.0e-3))
        .with_bounds(FlowBounds3D::no_slip());
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();

    let mut ledger = ConservationLedger3D::new();
    ledger.begin_energy(&temperature, &capacity);
    let cfl = CflControl3D::new(0.5);
    let duration = 0.6;
    let mut steps = 0;
    let mut last_slip = 0.0;
    let mut max_courant: f64 = 0.0;
    let mut max_divergence: f64 = 0.0;
    let mut total_iterations = 0usize;
    let mut momentum = physis_discir::flow3d::MomentumBalance3D::begin(flow.momentum());
    let mut min_temperature = f64::INFINITY;
    let mut max_temperature = f64::NEG_INFINITY;
    while flow.time() < duration - 1e-12 {
        let remaining = duration - flow.time();
        let fstep = flow
            .step(
                &cfl,
                0.02f64.min(remaining),
                Some(&temperature),
                Some(&sphere),
            )
            .unwrap();
        let model = flow.thermal_model(capacity.field(), &diffusivity);
        let tstep = temperature.advance(&model, fstep.dt).unwrap();
        ledger.account_flux(&tstep.fluxes, fstep.dt);
        temperature = tstep.state;
        for (i, j, k) in grid.iter_cells() {
            let value = temperature.value(i as isize, j as isize, k as isize);
            min_temperature = min_temperature.min(value);
            max_temperature = max_temperature.max(value);
        }
        momentum.account(&fstep.impulse, fstep.inflow, fstep.outflow);
        last_slip = fstep.slip_speed;
        max_courant = max_courant.max(fstep.courant);
        max_divergence = max_divergence.max(fstep.max_divergence);
        total_iterations += fstep.pressure_iterations;
        steps += 1;
    }
    let mean_iterations = total_iterations as f64 / steps.max(1) as f64;
    let report = ledger.finish(None, Some((&temperature, &capacity)));
    let momentum = momentum.finish(flow.momentum());

    // Upward velocity in the plume core just above the sphere.
    let mut sum = KahanSum::new();
    let mut count = 0usize;
    let mut max_up: f64 = 0.0;
    for (i, j, k) in fluid.cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let v = 0.5
            * (flow.velocity().y_at(i as isize, j as isize, k as isize)
                + flow.velocity().y_at(i as isize, j as isize + 1, k as isize));
        max_up = max_up.max(v);
        let in_plume = (x - CENTRE[0]).abs() < 2.0 * RADIUS
            && (z - CENTRE[2]).abs() < 2.0 * RADIUS
            && y > CENTRE[1] + RADIUS
            && y < CENTRE[1] + 4.0 * RADIUS;
        if in_plume {
            sum.add(v);
            count += 1;
        }
    }
    let mean_upward = sum.value() / count.max(1) as f64;

    println!(
        "plume n={n}^3: {steps} steps, t={:.3} s, max CFL {max_courant:.3}, mean CG {mean_iterations:.1}",
        flow.time()
    );
    println!(
        "plume velocity above sphere over {count} cells: mean {mean_upward:.4e} m/s, peak {max_up:.4e} m/s, slip {last_slip:.2e} m/s"
    );
    println!(
        "plume temperature range over the run: [{min_temperature:.3}, {max_temperature:.3}] K (initial [{COLD:.2}, {HOT:.2}] K)"
    );
    println!("projection: max |div v| over the run {max_divergence:.3e} 1/s");
    println!("{momentum}");
    println!(
        "momentum: residual ({:e}, {:e}, {:e}) rel {:e}",
        momentum.residual[0],
        momentum.residual[1],
        momentum.residual[2],
        momentum.residual_relative()
    );
    println!(
        "energy: drift {:.3e} J (relative {:e})",
        report.energy_drift,
        report.energy_drift_relative()
    );

    assert!(steps > 0);
    assert!(
        mean_upward > 1.0e-3,
        "the plume did not rise (mean v = {mean_upward:e})"
    );
    assert!(
        min_temperature >= COLD - 1e-9,
        "the plume undershot the ambient temperature: {min_temperature:e} K < {COLD}"
    );
    assert!(
        max_temperature <= HOT + 1e-9,
        "the plume overshot the hot body: {max_temperature:e} K > {HOT}"
    );
    assert!(max_up > mean_upward);
    assert!(
        max_divergence < 1.0e-10,
        "post-projection divergence {max_divergence:e} exceeds 1e-10 1/s"
    );
    assert!(
        momentum.residual_relative() < 1.0e-5,
        "momentum budget residual {:e}",
        momentum.residual_relative()
    );
    assert!(
        report.energy_drift_relative() < 1e-9,
        "energy drift {:e} exceeds 1e-9 with buoyancy on",
        report.energy_drift_relative()
    );
}
