//! The solver must advance the model selected by the checked thermal laws.
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const HEAT: &str = include_str!("../../../examples/conduction_2d.phys");
const FLOW: &str = include_str!("../../../examples/hot_sphere_2d.phys");
const FLOW_3D: &str = include_str!("../../../examples/hot_sphere_3d.phys");

fn run(source: &str) -> Output {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "physis-thermal-{}-{}.phys",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, source).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_physis"))
        .arg("run")
        .arg(&path)
        .args(["--backend", "cpu", "--grid", "32", "--steps", "2"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    result
}

fn temperatures(source: &str) -> Vec<String> {
    let result = run(source);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let temperatures: Vec<_> = String::from_utf8(result.stdout)
        .unwrap()
        .lines()
        .filter(|line| line.contains("mean temperature:"))
        .map(str::to_owned)
        .collect();
    assert_eq!(temperatures.len(), 2);
    temperatures
}

#[test]
fn capacity_uses_the_density_named_by_the_equation_in_either_order() {
    let baseline = temperatures(HEAT);
    let changed = temperatures(&HEAT.replace("rho0: 998.0", "rho0: 10.0"));
    assert_ne!(baseline, changed);
    for water in [
        "rho0: 998.0<kg/m³>, rho: 10.0<kg/m³>",
        "rho: 10.0<kg/m³>, rho0: 998.0<kg/m³>",
    ] {
        let source = HEAT.replace("rho0: 998.0<kg/m³>", water);
        assert_eq!(temperatures(&source), baseline);
        assert_eq!(temperatures(&source.replace("m.rho0", "m.rho")), changed);
    }
}

#[test]
fn incompatible_momentum_and_thermal_densities_are_rejected() {
    let both = FLOW.replace("rho: 998.0", "rho: 10.0");
    for mismatch in ["m.rho0 * g", "m.rho0 * (∂v"] {
        let source = both.replace(mismatch, &mismatch.replace("rho0", "rho"));
        let result = run(&source);
        assert_eq!(
            result.status.code(),
            Some(2),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn unsupported_mechanical_conditions_are_rejected_before_stepping() {
    for (source, imposed) in [(FLOW, "(3, 1)<m/s>"), (FLOW_3D, "(3, 1, 0)<m/s>")] {
        for changed in [
            source.replace("Sphere.vel + Sphere.omega × (x - Sphere.pos)", imposed),
            source.replace("sigma · n_out", "2 * sigma · n_out"),
            source.replace("∫_S traction dA", "∫_S (2 * traction) dA"),
            source.replace("Sphere.ext_torque +=", "Sphere.ext_torque -="),
        ] {
            let result = run(&changed);
            let detail = String::from_utf8_lossy(&result.stderr);
            assert_eq!(result.status.code(), Some(2), "{detail}");
            assert!(
                detail.contains("unsupported mechanical interface"),
                "{detail}"
            );
        }
    }
}

#[test]
fn standard_interfaces_keep_working_with_renamed_stress_and_default_motion() {
    for (source, motion) in [
        (FLOW, "vel: (0, 0)<m/s>, omega: 0<rad/s>,"),
        (FLOW_3D, "vel: (0, 0, 0)<m/s>, omega: (0, 0, 0)<rad/s>,"),
    ] {
        let changed = source.replace("sigma", "stress").replace(motion, "");
        assert!(!changed.contains("omega:"));
        let result = run(&changed);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn signed_quantities_keep_the_sign_and_convert_the_unit() {
    for (literal, expected) in [("-0.002<rad/ms>", "-2"), ("+2<rad/s>", "2")] {
        let result = run(&FLOW.replace("omega: 0<rad/s>", &format!("omega: {literal}")));
        let notes = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{notes}");
        assert!(
            notes.contains(&format!("angular velocity {expected} rad/s")),
            "{notes}"
        );
    }
}

#[test]
fn invalid_material_signs_are_rejected_before_building_the_grid_fields() {
    for source in [
        HEAT.replace("rho0: 998.0", "rho0: -998.0")
            .replace("cp: 4184.0", "cp: -4184.0"),
        HEAT.replace("k: 0.60", "k: -0.60"),
        HEAT.replace("mu: 1.0e-3", "mu: -1.0e-3"),
    ] {
        let result = run(&source);
        let detail = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{detail}");
        assert!(
            detail.contains("Water:") && detail.contains("must be"),
            "{detail}"
        );
    }
}

#[test]
fn each_coefficient_uses_its_own_phase() {
    for source in [
        include_str!("../../../examples/thermal_phases_2d.phys"),
        include_str!("../../../examples/thermal_phases_3d.phys"),
    ] {
        let baseline = temperatures(source);
        let flat = source
            .replacen("rho: 7850.0", "rho: 4000.0", 1)
            .replacen("cp: 490.0", "cp: 250.0", 1)
            .replacen("k: 45.0", "k: 2.0", 1);
        assert_ne!(flat, source);
        assert_eq!(temperatures(&flat), baseline);
        for changed in [
            flat.replace("rho: 7850.0", "rho: 4000.0"),
            flat.replace("cp: 490.0", "cp: 250.0"),
            flat.replace("k: 45.0", "k: 2.0"),
        ] {
            assert_ne!(temperatures(&changed), baseline);
        }
    }
}
