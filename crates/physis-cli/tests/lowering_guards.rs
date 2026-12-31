//! Inputs that the reference solver cannot represent must fail before stepping.
use std::fs;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const CONDUCTION: &str = include_str!("../../../examples/conduction_2d.phys");
const SPHERE_2D: &str = include_str!("../../../examples/hot_sphere_2d.phys");
const SOFT_BLOCK: &str = include_str!("../../../examples/soft_block_2d.phys");
const PHASES: &str = include_str!("../../../examples/thermal_phases_2d.phys");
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

fn accepted(source: &str, message: &str) {
    let output = invoke("run", source);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stdout.contains(message) || stderr.contains(message),
        "missing `{message}`\n{stdout}\n{stderr}"
    );
}

#[test]
fn buoyancy_uses_the_gravity_the_source_declares() {
    let law = "    let f_buoy";
    assert!(SPHERE_2D.contains(law) && SPHERE_3D.contains(law));
    let with_g =
        |g: &str| SPHERE_2D.replace(law, &format!("    let g : Vector<m/s^2> = {g}\n{law}"));
    let released = |source: &str, gravity: &str| {
        let changed = source.replace(
            "body Sphere : RigidBody<Steel> {",
            &format!("body Sphere : RigidBody<Steel> {{\n    gravity: {gravity},"),
        );
        assert_ne!(changed, source);
        changed
    };
    // Neither, the law alone, the body alone, and both in agreement.
    accepted(SPHERE_2D, "g [0.0, -9.80665] m/s² (standard gravity");
    accepted(
        &with_g("(0, 0)<m/s^2>"),
        "g [0.0, 0.0] m/s² (declared by the law)",
    );
    accepted(
        &with_g("(150, 0)<cm/s^2>"),
        "g [1.5, 0.0] m/s² (declared by the law)",
    );
    accepted(
        &released(SPHERE_2D, "(0, -1.62)<m/s^2>"),
        "g [0.0, -1.62] m/s² (the body's declared gravity)",
    );
    accepted(
        &released(&with_g("(0, -1.62)<m/s^2>"), "(0, -1.62)<m/s^2>"),
        "g [0.0, -1.62] m/s² (declared by the law)",
    );
    rejected(
        &released(&with_g("(0, -9.81)<m/s^2>"), "(0, -1.62)<m/s^2>"),
        "the fluid and the body share one gravity",
    );
    accepted(
        &released(SPHERE_3D, "(0, 0, -1.62)<m/s^2>"),
        "g [0.0, 0.0, -1.62] m/s² (the body's declared gravity)",
    );
}

#[test]
fn a_soft_body_uses_or_rejects_every_declared_property() {
    let named = SOFT_BLOCK
        .replace("E: 200.0<GPa>", "youngs_modulus: 200.0<GPa>")
        .replace("nu: 0.3", "poisson_ratio: 0.3");
    accepted(&named, "E = 2e11 Pa, nu = 0.3");
    let with = |property: &str| SOFT_BLOCK.replace("nu: 0.3", &format!("nu: 0.3, {property}"));
    accepted(
        &with("cp: 490<J/(kg*K)>"),
        "`cp` is not used by the MPM solve",
    );
    rejected(
        &with("youngs_modulu: 1<Pa>"),
        "`youngs_modulu` is not used by an MPM material",
    );
    rejected(
        &with("poisson: 0.2"),
        "`nu` and `poisson` declare the same property",
    );
    let body = |property: &str| {
        SOFT_BLOCK.replace(
            "pos: (0.2, 0.25)<m>,",
            &format!("pos: (0.2, 0.25)<m>, {property},"),
        )
    };
    rejected(
        &body("yield_strength: 1<Pa>"),
        "body property `yield_strength` is not supported",
    );
    rejected(
        &body("yield_stress: 1<Pa>, sigma_y: 2<Pa>"),
        "`yield_stress` and `sigma_y` declare the same property",
    );
    accepted(&body("label: \"block\""), "E = 2e11 Pa");
}

/// Outside the range where a crack costs its fracture energy, a run says so.
#[test]
fn an_uncalibrated_fracture_energy_is_reported() {
    let bar = |properties: &str| {
        let source = format!(
            "domain Air : Volume3D<m> [box: (-0.06..0.12, -0.06..0.12, -0.06..0.26), adaptive: 1mm..5cm]
material Tissue {{ rho: 1000.0<kg/m³>, E: 1.0e4<Pa>, nu: 0.3 }}
body Bar : SoftBody<Tissue> {{
    shape: Box3D(size: (0.06, 0.06, 0.2)<m>), pos: (0.03, 0.03, 0.1)<m>,
    spacing: 0.02<m>, grip_velocity: 0.05<m/s>, {properties}
}}
solve Tension for 0.001<s> {{ timestep : local_cfl(max_courant: 0.1) }}"
        );
        let output = invoke("run", &source);
        let notes = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{notes}");
        notes
    };
    let within = bar("fracture_strength: 200<Pa>, fracture_energy: 1.6<J/m^2>");
    assert!(!within.contains("warning"), "{within}");
    let resolved =
        bar("fracture_strength: 200<Pa>, fracture_energy: 1.6<J/m^2>, fracture_band: 0.06<m>");
    assert!(!resolved.contains("warning"), "{resolved}");
    let narrow =
        bar("fracture_strength: 200<Pa>, fracture_energy: 1.6<J/m^2>, fracture_band: 0.02<m>");
    assert!(narrow.contains("up to 3.0 times G_c"), "{narrow}");
    let tough = bar("fracture_strength: 200<Pa>, fracture_energy: 4.0<J/m^2>");
    assert!(tough.contains("may lose contact first"), "{tough}");
    let brittle = bar("fracture_strength: 2000<Pa>, fracture_energy: 1.6<J/m^2>");
    assert!(brittle.contains("dissipates 12.5 times G_c"), "{brittle}");
}

#[test]
fn declarations_the_chosen_solver_would_drop_are_refused() {
    let population = "\nspecies Bacterium in Tank\n\
        population Colony : Agents<Bacterium> over Tank {\n\
            species: Bacterium\n count: 100\n birth: 0.5<1/s>\n death: 0.1<1/s>\n}\n";
    rejected(
        &format!("{CONDUCTION}{population}"),
        "runs only the stochastic population solver",
    );
    for extra in [
        "body Extra : RigidBody<Steel> { shape: Circle2D(radius: 1<cm>), pos: (0.1, 0.1)<m> }",
        "field T : Scalar<K> @Cell over Air = 300<K>",
    ] {
        rejected(
            &format!("{SOFT_BLOCK}\n{extra}\n"),
            "runs only the material point solver",
        );
    }
}

#[test]
fn local_checks_of_an_energy_law_are_evaluated() {
    let accepted = invoke("run", PHASES);
    let error = String::from_utf8_lossy(&accepted.stderr);
    assert!(accepted.status.success(), "{error}");
    for (held, stated, name) in [
        ("alpha == 1.437e-7<m²/s>", "alpha == 5.0<m²/s>", "alpha"),
        ("alpha == 1.437e-7<m²/s>", "alpha == 1.0e-7<m²/s>", "alpha"),
        ("parity == 1", "parity == 42", "parity"),
        ("vx == 0<m/s>", "vx == 1e-9<m/s>", "vx"),
        ("T_view == 600.0<K>", "T_view == 5.0<K>", "T_view"),
    ] {
        assert!(PHASES.contains(held));
        rejected(
            &PHASES.replace(held, stated),
            &format!("the check on `{name}` does not hold"),
        );
    }
    // A check that cannot be evaluated is refused as well.
    rejected(
        &PHASES.replace("remainder(7, 2)", "erf(2)"),
        "cannot evaluate the check on `parity`",
    );
}

#[test]
fn a_soft_body_cannot_leave_the_domain_unnoticed() {
    let falling = SOFT_BLOCK
        .replace("0.005<s>", "0.4<s>")
        .replace("200.0<GPa>", "1.0e6<Pa>");
    let run = |source: &str| {
        let file = std::env::temp_dir().join(format!(
            "physis-soft-{}-{}.phys",
            std::process::id(),
            source.len()
        ));
        fs::write(&file, source).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_physis"))
            .args(["run", "--backend", "cpu", "--json"])
            .arg(&file)
            .output()
            .unwrap();
        fs::remove_file(file).unwrap();
        output
    };
    // The lowest material points start 0.175 m above the face: 0.189 s.
    let open = run(&falling);
    let error = String::from_utf8_lossy(&open.stderr);
    assert!(!open.status.success());
    assert!(
        error.contains("leaves the domain through its low y face at t = 1.89"),
        "{error}"
    );
    for wall in ["free_slip", "no_slip"] {
        let closed = run(&falling.replace("5cm]", &format!("5cm, boundary: {wall}]")));
        let error = String::from_utf8_lossy(&closed.stderr);
        assert!(closed.status.success(), "{error}");
        // It bounces: it stays above the floor and gains no energy over the
        // 154 J that gravity gave it (m g y, with the mass and height above).
        let report = String::from_utf8_lossy(&closed.stdout);
        let figure = |name: &str| -> f64 {
            let line = report.lines().find(|line| line.contains(name)).unwrap();
            let (_, value) = line.split_once(": ").unwrap();
            value.trim_end_matches(',').parse().unwrap()
        };
        let height = figure("\"centre_of_mass_height\"");
        assert!((0.05..0.25).contains(&height), "{wall}: {height}");
        let energy = figure("\"total_mechanical_energy\"");
        assert!((0.0..154.1).contains(&energy), "{wall}: {energy}");
    }
    rejected(
        &SOFT_BLOCK.replace("5cm]", "5cm, boundary: periodic]"),
        "`boundary` must be `free_slip` or `no_slip` for a `SoftBody`",
    );
    rejected(
        &CONDUCTION.replace("5cm]", "5cm, boundary: free_slip]"),
        "the boundary attribute requires a scalar equation system",
    );
}
