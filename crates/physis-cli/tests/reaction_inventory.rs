//! End-to-end species and element balances, including steady-state warm-up.
use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const TISSUE: &str = include_str!("../../../examples/tissue_oxygen_2d.phys");
const SLAB: &str = include_str!("../../../examples/tissue_oxygen_3d.phys");

fn run(source: &str, args: &[&str]) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let file = std::env::temp_dir().join(format!(
        "physis-inventory-{}-{}.phys",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&file, source).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_physis"))
        .arg("run")
        .arg(&file)
        .args(["--backend", "cpu", "--steps", "1", "--json"])
        .args(args)
        .output()
        .unwrap();
    fs::remove_file(file).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json = String::from_utf8(output.stdout).unwrap();
    assert!(number(&json, "element_drift") < 1e-12, "{json}");
    json
}

fn number(json: &str, key: &str) -> f64 {
    json.split_once(&format!("\"{key}\": "))
        .unwrap_or_else(|| panic!("no {key} in {json}"))
        .1
        .split([',', '}'])
        .next()
        .unwrap()
        .trim()
        .parse()
        .unwrap()
}

fn glucose(source: &str, initial: &str) -> String {
    source.replace(
        "field O2_blood",
        &format!(
            "field Glucose : Scalar<mol/m³> @Cell over Tissue = {initial}<mol/m³>\nfield O2_blood"
        ),
    )
}

#[test]
fn finite_glucose_limits_all_products_even_during_warmup() {
    // A second reaction with no net change selects the general RK4 path.
    let rk = TISSUE.replace(
        "couple CapillaryWall",
        "reaction Identity over Tissue conserves atoms {
        O2_tissue -> O2_tissue
        rate : mass_action(k: 0.001<1/s>)
    }
    couple CapillaryWall",
    );
    for source in [TISSUE, &rk] {
        for initial in ["0.0", "1.0e-7"] {
            let report = run(&glucose(source, initial), &["--grid", "4"]);
            assert_eq!(number(&report, "o2_consumed"), 0.);
            assert_eq!(number(&report, "Glucose"), 0.);
            let initial_mol = initial.parse::<f64>().unwrap() * 1e-6;
            for (name, coefficient) in [("CO2", 6.), ("H2O", 6.)] {
                assert!(
                    (number(&report, name) - coefficient * initial_mol).abs() < 1e-25,
                    "{report}"
                );
            }
        }
    }
}

#[test]
fn an_empty_spatial_slab_has_no_glucose_to_consume() {
    for engine in ["--spatial-exact", "--spatial-tau"] {
        let report = run(&glucose(SLAB, "0.0"), &["--grid", "4", engine]);
        assert!(number(&report, "o2_inflow") > 0.);
        assert_eq!(number(&report, "o2_consumed"), 0.);
        assert_eq!(number(&report, "CO2"), 0.);
        assert!(report.contains("\"integer_ledger_exact\": true"));
    }
}

#[test]
fn omitted_glucose_is_buffered_and_exchange_is_counted() {
    let report = run(TISSUE, &["--grid", "4"]);
    assert!(report.contains("buffered at 1 mol/m³"));
    assert_eq!(number(&report, "Glucose"), 1e-6);
    let carbon = report.split_once("\"element\": \"C\"").unwrap().1;
    let supplied = number(carbon, "supplied");
    assert!(supplied > 0.);
    assert!((supplied - number(&report, "o2_consumed")).abs() < 1e-22);
}

#[test]
fn both_wall_laws_leave_an_unrelated_diffusing_tracer_sealed() {
    let tracer = TISSUE.replace(
        "species O2_blood",
        "species Tracer in Tissue { formula: Na, D: 2.0e-9<m²/s> }\nspecies O2_blood",
    );
    let fixed = tracer
        .lines()
        .filter(|line| !line.contains("let permeability"))
        .collect::<Vec<_>>()
        .join("\n");
    for source in [tracer, fixed] {
        let report = run(&source, &["--grid", "4"]);
        assert_eq!(number(&report, "Tracer"), 0.);
        assert!(number(&report, "o2_supplied") > 0.);
    }
}

#[test]
fn splitting_a_term_preserves_the_default_grid_and_analytic_length() {
    // A shorter slab keeps this test small without forcing the resolution.
    let source = TISSUE.replace("0..1", "0..0.2");
    let grouped = run(&source, &[]);
    let split = run(
        &source.replace("6 O2_tissue", "1 O2_tissue + 5 O2_tissue"),
        &[],
    );
    for key in ["nx", "ny", "analytic_lambda", "o2_consumed", "O2_tissue"] {
        assert_eq!(number(&grouped, key), number(&split, key), "{key}");
    }
}

/// The accounting window starts from the steady state, so its length cannot
/// change the profile.
#[test]
fn a_3d_run_starts_from_the_steady_state() {
    for engine in ["--spatial-exact", "--spatial-tau"] {
        let args = ["--grid", "8", engine];
        let short = run(&SLAB.replace("for 5.0<s>", "for 0.001<s>"), &args);
        let long = run(&SLAB.replace("for 5.0<s>", "for 40.0<s>"), &args);
        for key in ["min_tissue_o2", "mean_tissue_o2"] {
            let (short, long) = (number(&short, key), number(&long, key));
            assert!(
                (short - long).abs() < 1e-3 * long,
                "{engine} {key}: {short} vs {long}"
            );
        }
        assert!(short.contains("\"warmup_converged\": true"));
    }
}

/// Two reactions far faster than the step share the oxygen by their rates, in
/// either declaration order.
#[test]
fn fast_3d_reactions_share_the_substrate_in_any_order() {
    let reaction = |name: &str, product: &str, rate: &str| {
        format!(
            "reaction {name} over Tissue conserves atoms {{\n    \
             O2_tissue + E -> E + {product}\n    rate : mass_action({rate}<m³/(mol*s)>)\n}}\n"
        )
    };
    let start = SLAB.find("reaction Aerobic").unwrap();
    let end = SLAB.find("couple Capillary").unwrap();
    let species = "species C1 in Tissue { formula: O2 }\n\
                   species C2 in Tissue { formula: O2 }\n\
                   species E in Tissue { formula: H2 }\n\
                   field E : Scalar<mol/m³> @Cell over Tissue = 20.0<mol/m³>\n";
    let fast = reaction("Fast", "C1", "1.0");
    let slow = reaction("Slow", "C2", "0.1");
    let head = SLAB[..start].replace("field O2_blood", &format!("{species}field O2_blood"));
    let tail = SLAB[end..].replace("for 5.0<s>", "for 0.2<s>");
    let totals = [[&fast, &slow], [&slow, &fast]].map(|[first, second]| {
        let report = run(&format!("{head}{first}{second}{tail}"), &["--grid", "4"]);
        [number(&report, "C1"), number(&report, "C2")]
    });
    for [c1, c2] in totals {
        assert!((c2 / (c1 + c2) - 1.0 / 11.0).abs() < 1e-3, "{c1} {c2}");
    }
    assert!((totals[0][0] - totals[1][0]).abs() < 1e-6 * totals[0][0]);
}
