//! 2D/3D consistency for a case that is effectively two-dimensional.
//!
//! The 3D hot-sphere case on a 100 × 100 × 1 grid has adiabatic `z` walls, so
//! the seven-point stencil reduces exactly to the five-point 2D one and the
//! solution must match the 2D reference after the same simulated time.

use physis_discir::*;

const DT_REQUEST: f64 = 0.02;

#[test]
fn one_cell_deep_sphere_matches_the_2d_reference() {
    let mut two_d = HotSphereCase::standard();
    let mut three_d = Sphere3D::standard();

    let sphere_2d = two_d.sphere().clone();
    let sphere_3d = three_d.sphere().clone();
    let fluid_2d = two_d.fluid();
    let fluid_3d = three_d.fluid();

    assert_eq!(sphere_2d.count(), sphere_3d.count());
    let initial_sphere_2d = two_d.mean_temperature(&sphere_2d);
    let initial_water_2d = two_d.mean_temperature(&fluid_2d);
    assert!((three_d.mean_temperature(&sphere_3d) - initial_sphere_2d).abs() < 1e-12);
    assert!((three_d.mean_temperature(&fluid_3d) - initial_water_2d).abs() < 1e-10);

    let run_2d = two_d
        .run(DURATION, &CflControl::new(0.5), DT_REQUEST)
        .unwrap();
    let run_3d = three_d
        .run(DURATION, &CflControl3D::new(0.5), DT_REQUEST)
        .unwrap();

    let sphere_2d = two_d.mean_temperature(&sphere_2d);
    let sphere_3d = three_d.mean_temperature(&sphere_3d);
    let water_2d = two_d.mean_temperature(&fluid_2d);
    let water_3d = three_d.mean_temperature(&fluid_3d);

    let sphere_difference = (sphere_3d - sphere_2d).abs() / sphere_2d.abs();
    let water_difference = (water_3d - water_2d).abs() / water_2d.abs();

    println!(
        "2d: {} steps, t={:.6} s, sphere {sphere_2d:.9} K, water {water_2d:.9} K (energy drift {:e})",
        run_2d.steps,
        run_2d.simulated_time,
        run_2d.conservation.energy_drift_relative()
    );
    println!(
        "3d: {} steps, t={:.6} s, sphere {sphere_3d:.9} K, water {water_3d:.9} K (energy drift {:e})",
        run_3d.steps,
        run_3d.simulated_time,
        run_3d.conservation.energy_drift_relative()
    );
    println!(
        "relative difference: sphere {:.3e}, water {:.3e}",
        sphere_difference, water_difference
    );

    assert!((run_3d.simulated_time - run_2d.simulated_time).abs() < 1e-9);
    assert!(
        sphere_difference < 1e-2,
        "sphere mean temperature differs by {sphere_difference:e}"
    );
    assert!(
        water_difference < 1e-2,
        "water mean temperature differs by {water_difference:e}"
    );
    assert!(run_3d.conservation.energy_in == 0.0 && run_3d.conservation.energy_out == 0.0);
    assert!(run_3d.conservation.energy_drift_relative() < 1e-9);
}
