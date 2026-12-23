//! 2D/3D consistency: a one-cell-deep 3D box reproduces the 2D solver.
//!
//! The 3D grid is `nx × ny × 1`, periodic in `z` with a depth equal to the
//! in-plane cell width, so for `z`-independent data the `z` links of the
//! seven-point stencil vanish (`w = 0`, periodic ghosts copy the single layer)
//! and the discrete momentum, pressure, Brinkman and buoyancy operators reduce
//! to their 2D counterparts. Periodic rather than no-slip `z` walls matter: a
//! no-slip pair one cell apart would add the real wall drag `-4ν u / dz²`,
//! which a 2D solve of the same data cannot have. With the first-order upwind
//! momentum reconstruction — the scheme the 2D solver uses — both codes take
//! identical steps on the same data.
//!
//! The case is the 2D plume: a hot steel disk in water, driven by Boussinesq
//! buoyancy with gravity along `y`. The test reports two reductions:
//!
//! 1. the coupled flow (MAC advection, projection, buoyancy, Brinkman) with the
//!    temperature held fixed, compared on the velocity field;
//! 2. the temperature transport, compared with both solvers transporting the
//!    same field with the same prescribed divergence-free velocity.
//!
//! The temperature in the coupled run is held fixed because the crate's 3D
//! scalar transport ([`physis_discir::advection3d`]) is outside this module:
//! it predates the 2D direction fix and picks the downwind cell for negative
//! face speeds, so it does not reduce cell for cell to the 2D flux at present.
//! Carrying that transport into this comparison would measure that difference,
//! not the flow solver's.

use physis_discir::flow::{Brinkman, Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::flow3d::{
    Brinkman3D, Buoyancy3D, FlowBc3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D,
};
use physis_discir::{
    AdvectionDiffusion, AdvectionDiffusion3D, AdvectionScheme, CflControl, CflControl3D,
    FaceVector2D, FaceVector3D, Grid2D, Grid3D, HeatCapacity, HeatCapacity3D, KahanSum, Location,
    Location3D, Material, Region, Region3D, Scalar2D, Scalar3D,
};

const EXTENT: f64 = 2.0;
const RADIUS: f64 = 0.12;
const CENTRE: [f64; 2] = [1.0, 0.7];
const HOT: f64 = 600.0;
const COLD: f64 = 293.15;
const GRAVITY: f64 = 9.81;
const N: usize = 48;
const STEPS: usize = 40;
const DT: f64 = 0.02;
/// Prescribed upward transport speed for the temperature comparison.
const TRANSPORT_SPEED: f64 = 0.02;

/// Identical initial temperature, capacity and diffusivity on both grids.
fn fields_2d(grid: &Grid2D, sphere: &Region) -> (Scalar2D, HeatCapacity, Scalar2D) {
    let water = Material::water();
    let steel = Material::steel();
    let fluid = sphere.complement();
    let mut temperature = Scalar2D::constant(grid.clone(), Location::Cell, COLD);
    for (i, j) in sphere.cells() {
        temperature.set_value(i, j, HOT);
    }
    for (i, j) in fluid.cells() {
        let [x, y] = grid.cell_center(i, j);
        let distance = ((x - CENTRE[0]).powi(2) + (y - CENTRE[1]).powi(2)).sqrt();
        if distance <= RADIUS + 0.1 {
            temperature.set_value(i, j, 480.0);
        }
    }
    let mut capacity = HeatCapacity::zeroed(grid);
    capacity.assign(sphere, &steel);
    capacity.assign(&fluid, &water);
    let mut diffusivity = Scalar2D::cell(grid.clone());
    for (i, j) in grid.iter_cells() {
        let (ii, jj) = (i as isize, j as isize);
        let conductivity = if sphere.contains(i, j) {
            steel.conductivity()
        } else {
            water.conductivity()
        };
        diffusivity.set_value(i, j, conductivity / capacity.at(ii, jj));
    }
    (temperature, capacity, diffusivity)
}

fn fields_3d(grid: &Grid3D, sphere: &Region3D) -> (Scalar3D, HeatCapacity3D, Scalar3D) {
    let water = Material::water();
    let steel = Material::steel();
    let fluid = sphere.complement();
    let mut temperature = Scalar3D::constant(grid.clone(), Location3D::Cell, COLD);
    for (i, j, k) in sphere.cells() {
        temperature.set_value(i, j, k, HOT);
    }
    for (i, j, k) in fluid.cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let distance =
            ((x - CENTRE[0]).powi(2) + (y - CENTRE[1]).powi(2) + (z - 0.5 * grid.dz()).powi(2))
                .sqrt();
        if distance <= RADIUS + 0.1 {
            temperature.set_value(i, j, k, 480.0);
        }
    }
    let mut capacity = HeatCapacity3D::zeroed(grid);
    capacity.assign(sphere, &steel);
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
    (temperature, capacity, diffusivity)
}

/// Builds the 2D/3D pair (grids, regions, fields) for the plume case.
struct Pair {
    grid_2d: Grid2D,
    grid_3d: Grid3D,
    sphere_2d: Region,
    sphere_3d: Region3D,
    temperature_2d: Scalar2D,
    temperature_3d: Scalar3D,
    capacity_2d: HeatCapacity,
    capacity_3d: HeatCapacity3D,
    diffusivity_2d: Scalar2D,
    diffusivity_3d: Scalar3D,
}

fn pair() -> Pair {
    let grid_2d = Grid2D::square(EXTENT, N).unwrap();
    let sphere_2d = Region::disk(&grid_2d, CENTRE, RADIUS);
    let (temperature_2d, capacity_2d, diffusivity_2d) = fields_2d(&grid_2d, &sphere_2d);
    let depth = EXTENT / N as f64;
    let grid_3d = Grid3D::new(0.0, 0.0, 0.0, EXTENT, EXTENT, depth, N, N, 1).unwrap();
    let sphere_3d = Region3D::sphere(&grid_3d, [CENTRE[0], CENTRE[1], 0.5 * depth], RADIUS);
    let (temperature_3d, capacity_3d, diffusivity_3d) = fields_3d(&grid_3d, &sphere_3d);
    Pair {
        grid_2d,
        grid_3d,
        sphere_2d,
        sphere_3d,
        temperature_2d,
        temperature_3d,
        capacity_2d,
        capacity_3d,
        diffusivity_2d,
        diffusivity_3d,
    }
}

#[test]
fn one_cell_deep_box_reproduces_the_2d_flow() {
    let water = Material::water();
    let viscosity = water.dynamic_viscosity() / water.density();
    let Pair {
        grid_2d,
        grid_3d,
        sphere_2d,
        sphere_3d,
        temperature_2d,
        temperature_3d,
        capacity_2d,
        capacity_3d,
        diffusivity_2d,
        diffusivity_3d,
    } = pair();
    assert_eq!(sphere_2d.count(), sphere_3d.count());

    // 1. Coupled flow with a fixed temperature field.
    let config_2d = FlowConfig::new(viscosity)
        .with_density(water.density())
        .with_buoyancy(Buoyancy::from_material([0.0, -GRAVITY], &water))
        .with_brinkman(Brinkman::new(1.0e-3))
        .with_bounds(FlowBounds::no_slip())
        .with_pressure_tolerance(1.0e-13);
    let mut flow_2d = IncompressibleFlow::new(grid_2d.clone(), config_2d).unwrap();
    let config_3d = FlowConfig3D::new(viscosity)
        .with_density(water.density())
        .with_buoyancy(Buoyancy3D::from_material([0.0, -GRAVITY, 0.0], &water))
        .with_brinkman(Brinkman3D::new(1.0e-3))
        // Periodic `z`: a no-slip pair of `z` walls one cell apart would add a
        // real wall-drag term (`-4ν u / dz²`) that has no 2D counterpart.
        .with_bounds(FlowBounds3D {
            left: FlowBc3D::NoSlip,
            right: FlowBc3D::NoSlip,
            bottom: FlowBc3D::NoSlip,
            top: FlowBc3D::NoSlip,
            back: FlowBc3D::Periodic,
            front: FlowBc3D::Periodic,
        })
        .with_advection(AdvectionScheme::Upwind)
        .with_pressure_tolerance(1.0e-13);
    let mut flow_3d = IncompressibleFlow3D::new(grid_3d.clone(), config_3d).unwrap();

    let cfl_2d = CflControl::new(0.5);
    let cfl_3d = CflControl3D::new(0.5);
    let mut max_dt_difference: f64 = 0.0;
    let mut max_divergence_3d: f64 = 0.0;
    let mut max_speed_2d: f64 = 0.0;
    for _ in 0..STEPS {
        let step_2d = flow_2d
            .step(&cfl_2d, DT, Some(&temperature_2d), Some(&sphere_2d))
            .unwrap();
        let step_3d = flow_3d
            .step(&cfl_3d, DT, Some(&temperature_3d), Some(&sphere_3d))
            .unwrap();
        max_dt_difference = max_dt_difference.max((step_2d.dt - step_3d.dt).abs());
        max_divergence_3d = max_divergence_3d.max(step_3d.max_divergence);
        max_speed_2d = max_speed_2d.max(step_2d.max_speed);
    }

    let mut velocity_difference: f64 = 0.0;
    let mut spurious_w: f64 = 0.0;
    for (i, j) in grid_2d.iter_cells() {
        let (ii, jj) = (i as isize, j as isize);
        let u2 = 0.5 * (flow_2d.velocity().x_at(ii, jj) + flow_2d.velocity().x_at(ii + 1, jj));
        let v2 = 0.5 * (flow_2d.velocity().y_at(ii, jj) + flow_2d.velocity().y_at(ii, jj + 1));
        let u3 =
            0.5 * (flow_3d.velocity().x_at(ii, jj, 0) + flow_3d.velocity().x_at(ii + 1, jj, 0));
        let v3 =
            0.5 * (flow_3d.velocity().y_at(ii, jj, 0) + flow_3d.velocity().y_at(ii, jj + 1, 0));
        spurious_w = spurious_w
            .max(flow_3d.velocity().z_at(ii, jj, 0).abs())
            .max(flow_3d.velocity().z_at(ii, jj, 1).abs());
        velocity_difference = velocity_difference
            .max((u2 - u3).abs())
            .max((v2 - v3).abs());
    }
    let velocity_relative = velocity_difference / max_speed_2d.max(f64::MIN_POSITIVE);

    // 2. Temperature transport with the same prescribed velocity in both codes.
    let velocity_2d = FaceVector2D::uniform(&grid_2d, [0.0, TRANSPORT_SPEED]);
    let model_2d = AdvectionDiffusion::from_fields(velocity_2d, diffusivity_2d.clone())
        .with_capacity(capacity_2d.field().clone())
        .with_scheme(AdvectionScheme::Upwind);
    let velocity_3d = FaceVector3D::uniform(&grid_3d, [0.0, TRANSPORT_SPEED, 0.0]);
    let model_3d = AdvectionDiffusion3D::from_fields(velocity_3d, diffusivity_3d.clone())
        .with_capacity(capacity_3d.field().clone())
        .with_scheme(AdvectionScheme::Upwind);
    let mut transported_2d = temperature_2d.clone();
    let mut transported_3d = temperature_3d.clone();
    for _ in 0..STEPS {
        transported_2d = transported_2d.advance(&model_2d, DT).unwrap().state;
        transported_3d = transported_3d.advance(&model_3d, DT).unwrap().state;
    }
    let mut temperature_difference: f64 = 0.0;
    let mut temperature_scale = KahanSum::new();
    for (i, j) in grid_2d.iter_cells() {
        let (ii, jj) = (i as isize, j as isize);
        temperature_difference = temperature_difference
            .max((transported_2d.value(ii, jj) - transported_3d.value(ii, jj, 0)).abs());
        temperature_scale.add(transported_2d.value(ii, jj).abs());
    }
    let temperature_relative = temperature_difference
        / (temperature_scale.value() / grid_2d.cell_count() as f64).max(f64::MIN_POSITIVE);

    println!(
        "2d/3d consistency: {STEPS} steps of {DT} s, max dt difference {max_dt_difference:.3e} s, max speed {max_speed_2d:.4e} m/s"
    );
    println!(
        "velocity: max |Δu| {velocity_difference:.3e} m/s (relative {velocity_relative:.3e}), 3d spurious |w| {spurious_w:.3e} m/s, max |div v| {max_divergence_3d:.3e} 1/s"
    );
    println!(
        "temperature transport at {TRANSPORT_SPEED} m/s: max |ΔT| {temperature_difference:.3e} K (relative {temperature_relative:.3e})"
    );

    assert!(
        max_dt_difference < 1e-12,
        "the two solvers took different steps ({max_dt_difference:e} s)"
    );
    assert!(
        velocity_relative < 1e-2,
        "velocity differs by {velocity_relative:e}"
    );
    assert!(
        temperature_relative < 1e-2,
        "temperature differs by {temperature_relative:e}"
    );
    assert!(
        spurious_w < 1e-12,
        "the slab developed a z velocity {spurious_w:e}"
    );
    assert!(max_divergence_3d < 1e-10);
}

#[test]
fn zz_debug_impulse() {
    let water = Material::water();
    let viscosity = water.dynamic_viscosity() / water.density();
    let Pair {
        grid_2d,
        grid_3d,
        sphere_2d,
        sphere_3d,
        temperature_2d,
        temperature_3d,
        ..
    } = pair();
    let config_2d = FlowConfig::new(viscosity)
        .with_density(water.density())
        .with_buoyancy(Buoyancy::from_material([0.0, -GRAVITY], &water))
        .with_brinkman(Brinkman::new(1.0e-3));
    let mut flow_2d = IncompressibleFlow::new(grid_2d.clone(), config_2d).unwrap();
    let config_3d = FlowConfig3D::new(viscosity)
        .with_density(water.density())
        .with_buoyancy(Buoyancy3D::from_material([0.0, -GRAVITY, 0.0], &water))
        .with_brinkman(Brinkman3D::new(1.0e-3))
        .with_advection(AdvectionScheme::Upwind);
    let mut flow_3d = IncompressibleFlow3D::new(grid_3d.clone(), config_3d).unwrap();
    for step in 0..6 {
        let s2 = flow_2d
            .step(
                &CflControl::new(0.5),
                DT,
                Some(&temperature_2d),
                Some(&sphere_2d),
            )
            .unwrap();
        let s3 = flow_3d
            .step(
                &CflControl3D::new(0.5),
                DT,
                Some(&temperature_3d),
                Some(&sphere_3d),
            )
            .unwrap();
        println!(
            "step {step}: adv d {:+.2e} visc d {:+.2e} pres d {:+.2e} buoy d {:+.2e} drag d {:+.2e}",
            s3.impulse.advective[1] - s2.impulse.advective[1],
            s3.impulse.viscous[1] - s2.impulse.viscous[1],
            s3.impulse.pressure[1] - s2.impulse.pressure[1],
            s3.impulse.buoyancy[1] - s2.impulse.buoyancy[1],
            s3.impulse.drag[1] - s2.impulse.drag[1]
        );
        println!(
            "        buoy 2d {:+.6e} 3d {:+.6e} | pres 2d {:+.6e} 3d {:+.6e} | visc 2d {:+.6e} 3d {:+.6e} | drag 2d {:+.6e} 3d {:+.6e}",
            s2.impulse.buoyancy[1],
            s3.impulse.buoyancy[1],
            s2.impulse.pressure[1],
            s3.impulse.pressure[1],
            s2.impulse.viscous[1],
            s3.impulse.viscous[1],
            s2.impulse.drag[1],
            s3.impulse.drag[1]
        );
    }
}
