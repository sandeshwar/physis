//! Inputs that the reference solver cannot represent must fail before stepping.
use std::fs;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const CONDUCTION: &str = include_str!("../../../examples/conduction_2d.phys");
const SPHERE_3D: &str = include_str!("../../../examples/hot_sphere_3d.phys");
const TISSUE: &str = include_str!("../../../examples/tissue_oxygen_2d.phys");
const TISSUE_3D: &str = include_str!("../../../examples/tissue_oxygen_3d.phys");

fn invoke(command: &str, source: &str) -> Output {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let file = std::env::temp_dir().join(format!(
        "physis-lowering-{}-{}.phys",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&file, source).unwrap();
    let mut cli = Command::new(env!("CARGO_BIN_EXE_physis"));
    cli.arg(command).arg(&file);
    if command == "run" {
        let grid = if source.contains("domain Tissue") {
            "6"
        } else {
            "40"
        };
        cli.args(["--backend", "cpu", "--steps", "1", "--grid", grid]);
    }
    let output = cli.output().unwrap();
    fs::remove_file(file).unwrap();
    output
}

fn rejected(source: &str, message: &str) {
    let output = invoke("run", source);
    let error = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{error}");
    assert!(error.contains(message), "{error}");
    assert!(output.stdout.is_empty());
}

#[test]
fn overflowed_literals_fail_at_the_source() {
    for source in [
        CONDUCTION.replace("600.0<K>", "1e999<K>"),
        CONDUCTION.replace("5.0<s>", "1e999<s>"),
    ] {
        for command in ["check", "run"] {
            let output = invoke(command, &source);
            assert!(!output.status.success());
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("numeric literal must be finite")
            );
        }
    }
}

#[test]
fn conversion_to_si_must_also_be_finite() {
    rejected(&CONDUCTION.replace("5.0<s>", "1e308<ks>"), "must be finite");
}

#[test]
fn modified_heat_flux_and_capacity_are_not_silently_replaced() {
    for source in [CONDUCTION, SPHERE_3D] {
        rejected(
            &source.replace("m.k * ∇", "0.0 * m.k * ∇"),
            "unsupported energy equation",
        );
        rejected(
            &source.replace("m.rho * m.cp", "2.0 * m.rho * m.cp"),
            "unsupported energy equation",
        );
    }
}

#[test]
fn the_interface_must_enforce_temperature_continuity() {
    rejected(
        &CONDUCTION.replace("T|_S == Sphere.T_s|_S", "T|_S == 2.0 * Sphere.T_s|_S"),
        "temperature continuity",
    );
}

#[test]
fn a_right_or_partial_vessel_cannot_feed_the_left_face() {
    for source in [
        TISSUE.replace("-0.1..0", "1..1.1"),
        TISSUE.replace("-0.1..0, 0..1", "-0.1..0, 0..0.5"),
        TISSUE_3D.replace("-0.05..0", "0.5..0.55"),
    ] {
        rejected(&source, "entire left");
    }
}

#[test]
fn reference_heat_law_and_equivalent_vessel_units_still_run() {
    let converted = TISSUE.replace(
        "Volume2D<mm> [box: (-0.1..0, 0..1)",
        "Volume2D<um> [box: (-100..0, 0..1000)",
    );
    assert_ne!(converted, TISSUE);
    let stationary = CONDUCTION.replace("∂T/∂t + v · ∇T", "∂T/∂t");
    for source in [CONDUCTION, &stationary, &converted] {
        let output = invoke("run", source);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn thermal_laws_must_act_on_their_own_domains() {
    for source in [CONDUCTION, SPHERE_3D] {
        rejected(
            &source.replace("over Sphere conserves energy", "over Tank conserves energy"),
            "over the body",
        );
        rejected(
            &source.replace(
                r"over Tank \ Sphere conserves energy",
                "over Sphere conserves energy",
            ),
            "fluid law must be declared",
        );
    }
}

#[test]
fn thermal_flux_modifications_cannot_be_ignored() {
    for source in [CONDUCTION, SPHERE_3D] {
        rejected(
            &source.replace("(-Water.k *", "(-0.0 * Water.k *"),
            "normal heat flux",
        );
    }
}

#[test]
fn three_dimensional_conduction_still_accepts_an_interface_without_momentum() {
    let start = SPHERE_3D.find("law FluidMomentum").unwrap();
    let end = SPHERE_3D.find("law FluidThermal").unwrap();
    let mut source = SPHERE_3D.to_owned();
    source.replace_range(start..end, "");
    let output = invoke("run", &source);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn wall_flux_direction_and_permeability_must_match_the_solver() {
    for source in [TISSUE, TISSUE_3D] {
        rejected(
            &source.replace("O2_blood|_M - O2_tissue|_M", "O2_tissue|_M - O2_blood|_M"),
            "unsupported wall flux",
        );
        rejected(
            &source.replace("== permeability *", "== 0.0 * permeability *"),
            "unsupported wall flux",
        );
    }
}

#[test]
fn reservoir_field_comes_from_the_flux_equation() {
    let source = TISSUE.replace(
        "field O2_blood",
        "field Unused : Scalar<mol/m³> @Cell over Vessel = 0.0<mol/m³>\nfield O2_blood",
    );
    let output = invoke("run", &source);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn omitted_permeability_still_gives_the_fixed_reservoir() {
    let source = TISSUE.replace("    let permeability : Scalar<m/s> = 5.0e-3<m/s>\n", "");
    let output = invoke("run", &source);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn mass_action_units_must_match_the_reaction_order() {
    let source = TISSUE.replace(
        "reaction AerobicRespiration",
        "species A in Tissue { formula: C2H4 }
         species B in Tissue { formula: C2H4 }
         field A : Scalar<mol/m³> @Cell over Tissue = 1.0<mol/m³>
         reaction Isomerise over Tissue conserves atoms {
            A -> B
            rate : mass_action(k: 1.0<1/s>)
         }
         reaction AerobicRespiration",
    );
    rejected(
        &source.replace("1.0<1/s>", "1.0<m/s>"),
        "mass-action rate constant",
    );
    rejected(
        &source.replace("1.0<1/s>", "1.0, k: 1.0"),
        "exactly one rate constant",
    );
    let product_total = |source: &str| {
        let output = invoke("run", source);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .find(|line| line.starts_with("B total:"))
            .unwrap()
            .to_owned()
    };
    let total = product_total(&source);
    assert_eq!(
        product_total(&source.replace("1.0<1/s>", "0.001<1/ms>")),
        total
    );
    assert_ne!(product_total(&source.replace("1.0<1/s>", "0.001")), total);
}

#[test]
fn transposed_velocity_gradients_do_not_enable_buoyancy() {
    let source = include_str!("../../../examples/hot_sphere_2d.phys")
        .lines()
        .filter(|line| !line.contains("let f_buoy"))
        .collect::<Vec<_>>()
        .join("\n")
        .replace(" + f_buoy", "");
    assert!(source.contains("(∇v)^T"));
    let output = invoke("run", &source);
    let notes = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{notes}");
    assert!(notes.contains("no buoyant force is applied"), "{notes}");
    assert!(!notes.contains("Boussinesq"), "{notes}");
}

#[test]
fn momentum_equations_must_match_the_projection_solver() {
    for source in [
        include_str!("../../../examples/hot_sphere_2d.phys"),
        SPHERE_3D,
    ] {
        for changed in [
            source.replace("∇ · sigma + f_buoy", "∇ · sigma - f_buoy"),
            source.replace("m.beta *", "0.0 * m.beta *"),
            source.replace("m.mu *", "0.0 * m.mu *"),
            source.replace("∇ · v == 0<1/s>", "∇ · v == 1<1/s>"),
        ] {
            rejected(&changed, "unsupported momentum equation");
        }
    }
}

#[test]
fn conflicting_arguments_cannot_silently_override_physical_inputs() {
    rejected(
        &CONDUCTION.replace("radius: 5<cm>", "radius: 5<cm>, radius: 6<cm>"),
        "duplicate argument `radius`",
    );
    rejected(
        &CONDUCTION.replace("max_courant: 0.5", "max_courant: 0.1, max_courant: 0.9"),
        "duplicate argument `max_courant`",
    );
    rejected(
        &TISSUE.replace("Km:", "Km: 1<mol/m³>, Km:"),
        "duplicate argument `Km`",
    );
}

#[test]
fn relative_solver_tolerances_require_dimensionless_values() {
    let source = CONDUCTION.replace(
        "    timestep",
        "    surrogate FluidThermal via learned_operator(error_bound: 1e-3)\n    timestep",
    );
    rejected(
        &source.replace("error_bound: 1e-3", "error_bound: 5<Pa>"),
        "`error_bound`",
    );
    rejected(
        &source.replace("error_bound: 1e-3", "error_bound: 1, error_bound: 0.1"),
        "duplicate argument `error_bound`",
    );
    rejected(
        &source.replace("max_courant: 0.5", "max_courant: 0.5<s>"),
        "`max_courant`",
    );
    let output = invoke(
        "run",
        &source.replace("error_bound: 1e-3", "error_bound: 1<mm/m>"),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
