//! The two equilibrium limits of the 3D rigid body: neutral buoyancy and zero
//! gravity must leave the sphere at rest, and a translating body must
//! re-rasterise its [`Region3D`](physis_discir::Region3D) as it crosses cells.

use physis_discir::flow3d::{Brinkman3D, Flow3DBody, FlowBounds3D, FlowConfig3D, RigidBody3D};
use physis_discir::{CflControl3D, Grid3D, Region3D};

const FLUID_DENSITY: f64 = 998.0;
const RADIUS: f64 = 0.02;
const EXTENT: f64 = 0.1;
const GRAVITY: f64 = 9.81;
const VISCOSITY: f64 = 0.5;

fn coupled_with(density: f64, gravity: [f64; 3], velocity: [f64; 3], n: usize) -> Flow3DBody {
    let grid = Grid3D::cube(EXTENT, n).unwrap();
    let config = FlowConfig3D::new(VISCOSITY / FLUID_DENSITY)
        .with_density(FLUID_DENSITY)
        .with_brinkman(Brinkman3D::new(1.0e-4))
        .with_bounds(FlowBounds3D::no_slip())
        .with_pressure_tolerance(1.0e-8);
    let body = RigidBody3D::new(
        [0.5 * EXTENT; 3],
        velocity,
        RADIUS,
        density,
        FLUID_DENSITY,
        gravity,
    )
    .unwrap();
    Flow3DBody::new(grid, config, body).unwrap()
}

#[test]
fn neutrally_buoyant_sphere_stays_put() {
    let mut coupled = coupled_with(FLUID_DENSITY, [0.0, -GRAVITY, 0.0], [0.0; 3], 12);
    let start = coupled.body().centre;
    let cfl = CflControl3D::new(1.0);
    let mut steps = 0usize;
    while coupled.time() < 0.5 - 1e-12 {
        coupled.step(&cfl, 1.0e9, None).unwrap();
        steps += 1;
    }
    let end = coupled.body().centre;
    let excursion = (end[0] - start[0])
        .hypot(end[1] - start[1])
        .hypot(end[2] - start[2]);
    let speed = coupled
        .body()
        .velocity
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    println!(
        "neutral buoyancy: {steps} steps, centre ({:.9}, {:.9}, {:.9}) m, \
         excursion {excursion:.3e} m, speed {speed:.3e} m/s",
        end[0], end[1], end[2]
    );
    assert!(
        excursion < 1.0e-12,
        "a matched-density sphere moved {excursion:e} m"
    );
    assert!(
        speed < 1.0e-12,
        "a matched-density sphere drifted at {speed:e} m/s"
    );
}

#[test]
fn zero_gravity_body_does_not_drift() {
    let mut coupled = coupled_with(1003000.0, [0.0; 3], [0.0; 3], 12);
    let start = coupled.body().centre;
    let cfl = CflControl3D::new(1.0);
    let mut steps = 0usize;
    while coupled.time() < 0.5 - 1e-12 {
        coupled.step(&cfl, 1.0e9, None).unwrap();
        steps += 1;
    }
    let end = coupled.body().centre;
    let drift = (end[0] - start[0])
        .hypot(end[1] - start[1])
        .hypot(end[2] - start[2]);
    let travelled = coupled.body().travelled;
    println!(
        "zero gravity: {steps} steps, centre ({:.9}, {:.9}, {:.9}) m, \
         drift {drift:.3e} m, travelled {travelled:.3e} m",
        end[0], end[1], end[2]
    );
    assert!(
        drift < 1.0e-12,
        "zero-gravity drift {drift:e} m exceeds 1e-12"
    );
    assert!(
        travelled < 1.0e-12,
        "zero-gravity path {travelled:e} m exceeds 1e-12"
    );
}

#[test]
fn a_moving_sphere_re_rasterises_its_region() {
    let mut coupled = coupled_with(FLUID_DENSITY, [0.0; 3], [0.0, -0.05, 0.0], 12);
    let grid = coupled.grid().clone();
    let initial = coupled.region().clone();
    let cfl = CflControl3D::new(1.0);
    let mut changed = 0usize;
    let mut steps = 0usize;
    let mut previous = initial.clone();
    while coupled.time() < 0.5 - 1e-12 {
        let step = coupled.step(&cfl, 1.0e9, None).unwrap();
        let current = coupled.region();
        assert_eq!(
            *current,
            Region3D::sphere(&grid, coupled.body().centre, coupled.body().radius),
            "the stored region must be rasterised from the new centre"
        );
        if step.region_changed {
            assert_ne!(*current, previous);
            changed += 1;
        } else {
            assert_eq!(*current, previous);
        }
        previous = current.clone();
        steps += 1;
    }
    let moved = initial != *coupled.region();
    println!(
        "re-rasterisation: {steps} steps, mask changed on {changed} steps, \
         travel {:.3e} m",
        coupled.body().travelled
    );
    assert!(moved, "a translating sphere must repaint its mask");
    assert!(changed > 0, "at least one step must report a changed mask");
}
