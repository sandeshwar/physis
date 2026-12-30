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
    rejected_with_code(source, message, 2);
}

fn rejected_with_code(source: &str, message: &str, code: i32) {
    let output = invoke("run", source);
    let error = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(code), "{error}");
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

fn conduction_3d() -> String {
    // Removing momentum also removes the stress used by the mechanical
    // interface. Keep both thermal interface equations.
    let mut source = SPHERE_3D.to_owned();
    for (start, end) in [
        ("law FluidMomentum", "law FluidThermal"),
        ("    v|_S", "    T|_S"),
    ] {
        source.replace_range(source.find(start).unwrap()..source.find(end).unwrap(), "");
    }
    source
}

#[test]
fn thermal_laws_must_act_on_their_own_domains() {
    for source in [CONDUCTION, &conduction_3d()] {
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
    let output = invoke("run", &conduction_3d());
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
    for wrong_units in ["1.0<m/s>", "0.001"] {
        let output = invoke("run", &source.replace("1.0<1/s>", wrong_units));
        let error = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{error}");
        assert!(
            error.contains("Isomerise") && error.contains("expected `1/s`"),
            "{error}"
        );
        assert!(output.stdout.is_empty());
    }
    let duplicate = invoke("run", &source.replace("1.0<1/s>", "1.0<1/s>, k: 1.0<1/s>"));
    let duplicate_error = String::from_utf8_lossy(&duplicate.stderr);
    assert_eq!(duplicate.status.code(), Some(1), "{duplicate_error}");
    assert!(
        duplicate_error.contains("exactly one rate constant"),
        "{duplicate_error}"
    );
    assert!(duplicate.stdout.is_empty());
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
    assert_ne!(
        product_total(&source.replace("1.0<1/s>", "0.001<1/s>")),
        total
    );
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
fn energy_law_rejects_unexpected_equation_and_assign_but_keeps_phase_examples() {
    rejected(
        &CONDUCTION.replace(
            "m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)",
            "m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)\n    T == 300.0<K>",
        ),
        "unsupported energy equation",
    );
    rejected(
        &CONDUCTION.replace(
            "m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)",
            "m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)\n    m.rho += 10.0<kg/m³>",
        ),
        "unsupported energy equation",
    );
    rejected(
        &CONDUCTION.replace(
            "m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)",
            "m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)\n    m.k = 1.0<W/(m*K)>",
        ),
        "unsupported energy equation",
    );
    for source in [
        include_str!("../../../examples/thermal_phases_2d.phys"),
        include_str!("../../../examples/thermal_phases_3d.phys"),
    ] {
        let output = invoke("run", source);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn open_channel_validates_momentum_law_and_notes_unused_fields_and_constitutive() {
    let channel = r#"domain Channel : Volume2D<m> [box: (0..2, 0..1), adaptive: 1cm..5cm, inflow: 0.1<m/s>]

material Water {
    rho0: 1000.0<kg/m³>, mu: 10.0<Pa*s>
}

field v : Vector<m/s> @Edge over Channel = (0.1, 0)<m/s>
field p : Scalar<Pa> @Cell over Channel = 0<Pa>

law ChannelMomentum(m: Water) over Channel conserves momentum {
    let sigma : SymTensor<Pa> = -p * I + m.mu * (∇v + (∇v)^T)
    m.rho0 * (∂v/∂t + (v · ∇)v) == ∇ · sigma
    ∇ · v == 0<1/s>
}

solve ChannelFlow for 30.0<s> {
    timestep : local_cfl(max_courant: 0.5)
}
"#;
    rejected(
        &channel.replace("m.mu *", "0.0 * m.mu *"),
        "unsupported momentum equation",
    );
    let with_extra = channel
        .replace(
            "mu: 10.0<Pa*s>",
            "mu: 10.0<Pa*s>, constitutive mu = 10.0<Pa*s>",
        )
        .replace(
            "field p : Scalar<Pa> @Cell over Channel = 0<Pa>",
            "field p : Scalar<Pa> @Cell over Channel = 0<Pa>\nfield Extra : Scalar<K> @Cell over Channel = 300.0<K>",
        );
    let output = invoke("run", &with_extra);
    let notes = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{notes}");
    assert!(
        notes.contains("field `Extra` is not used by the open channel momentum solve"),
        "{notes}"
    );
    assert!(
        notes.contains("constitutive `mu` in material `Water`"),
        "{notes}"
    );
}

#[test]
fn conflicting_arguments_cannot_silently_override_physical_inputs() {
    rejected(
        &CONDUCTION.replace("radius: 5<cm>", "radius: 5<cm>, radius: 6<cm>"),
        "duplicate argument `radius`",
    );
    rejected_with_code(
        &CONDUCTION.replace("max_courant: 0.5", "max_courant: 0.1, max_courant: 0.9"),
        "takes a single `max_courant`",
        1,
    );
    rejected(
        &TISSUE.replace("Km:", "Km: 1<mol/m³>, Km:"),
        "duplicate argument `Km`",
    );
}

#[test]
fn cli_notes_ignored_steps_and_population_gpu_fallback() {
    let pop = Command::new(env!("CARGO_BIN_EXE_physis"))
        .args([
            "run",
            "../../examples/population_growth.phys",
            "--backend",
            "gpu",
            "--steps",
            "1",
        ])
        .output()
        .unwrap();
    let pop_stderr = String::from_utf8_lossy(&pop.stderr);
    assert!(pop.status.success(), "{pop_stderr}");
    assert!(
        pop_stderr.contains("no GPU path for stochastic population runs"),
        "{pop_stderr}"
    );
    assert!(
        pop_stderr.contains("--steps is ignored by stochastic population runs"),
        "{pop_stderr}"
    );

    let upscale = Command::new(env!("CARGO_BIN_EXE_physis"))
        .args([
            "run",
            "../../examples/conduction_2d.phys",
            "--upscale",
            "8",
            "--steps",
            "1",
        ])
        .output()
        .unwrap();
    let upscale_stderr = String::from_utf8_lossy(&upscale.stderr);
    assert!(upscale.status.success(), "{upscale_stderr}");
    assert!(
        upscale_stderr.contains("--steps is ignored by steady --upscale"),
        "{upscale_stderr}"
    );
}

#[test]
fn relative_solver_tolerances_require_dimensionless_values() {
    let source = CONDUCTION.replace(
        "    timestep",
        "    surrogate FluidThermal via learned_operator(error_bound: 1e-3)\n    timestep",
    );
    rejected_with_code(
        &source.replace("error_bound: 1e-3", "error_bound: 5<Pa>"),
        "`error_bound` must be dimensionless",
        1,
    );
    rejected(
        &source.replace("error_bound: 1e-3", "error_bound: 1, error_bound: 0.1"),
        "duplicate argument `error_bound`",
    );
    rejected_with_code(
        &source.replace("max_courant: 0.5", "max_courant: 0.5<s>"),
        "`max_courant` must be dimensionless",
        1,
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

#[test]
fn a_velocity_cannot_carry_heat_through_a_body_of_another_material() {
    let moving = CONDUCTION.replace("= (0, 0)<m/s>", "= (0.01, 0)<m/s>");
    assert_ne!(moving, CONDUCTION);
    rejected(&moving, "a uniform velocity would flow through body");

    // With one material throughout there is nothing to cross, so it advects.
    let uniform = moving.replace(
        "rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)>",
        "rho: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)>",
    );
    let output = invoke("run", &uniform);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
