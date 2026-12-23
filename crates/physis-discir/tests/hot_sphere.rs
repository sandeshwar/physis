//! End-to-end run of the blueprint's example A: five simulated seconds of a
//! 600 K steel sphere in a 293.15 K water tank, on the 2 cm reference grid.

use physis_discir::*;

/// Requested step: small enough to resolve the first seconds of cooling, the
/// CFL control is free to shrink it further.
const DT_REQUEST: f64 = 0.02;

#[test]
fn five_second_hot_sphere_run_conserves_energy() {
    let mut case = HotSphereCase::standard();
    let sphere = case.sphere().clone();
    let fluid = case.fluid();
    let hot_before = case.mean_temperature(&sphere);
    let cold_before = case.mean_temperature(&fluid);

    let control = CflControl::new(0.5);
    let run = case.run(DURATION, &control, DT_REQUEST).unwrap();
    println!("{run}");
    println!(
        "sphere mean {hot_before:.3} K -> {:.3} K, water mean {cold_before:.3} K -> {:.3} K",
        case.mean_temperature(&sphere),
        case.mean_temperature(&fluid)
    );

    assert!((run.simulated_time - DURATION).abs() < 1e-9);
    assert!(run.steps > 0);
    assert!(run.max_courant <= control.max_courant + 1e-12);
    // Adiabatic tank walls: nothing may cross the boundary.
    assert_eq!(run.conservation.energy_in, 0.0);
    assert_eq!(run.conservation.energy_out, 0.0);
    assert!(
        run.conservation.energy_drift_relative() < 1e-9,
        "energy drift {:e} exceeds 1e-9",
        run.conservation.energy_drift_relative()
    );
    println!(
        "energy drift: {:e} J (relative {:e})",
        run.conservation.energy_drift,
        run.conservation.energy_drift_relative()
    );

    assert!(case.mean_temperature(&sphere) < hot_before);
    assert!(case.mean_temperature(&fluid) > cold_before);
    assert!(case.mean_temperature(&sphere) > case.mean_temperature(&fluid));
}

#[test]
fn energy_is_the_machine_precision_invariant() {
    // A shorter run on a coarser grid: the drift must still be at round-off
    // level, independent of resolution and step count.
    let mut case = HotSphereCase::new(60, 60).unwrap();
    let run = case.run(0.5, &CflControl::default(), 0.01).unwrap();
    let drift = run.conservation.energy_drift_relative();
    println!(
        "coarse 0.5 s run: {drift:e} relative drift over {} steps",
        run.steps
    );
    assert!(drift < 1e-9);
    assert!(
        drift < 1e-12,
        "flux-form energy drift should be at round-off"
    );
}
