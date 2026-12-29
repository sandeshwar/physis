//! CLI reachability for tensor-classified `.phys` programs.
//!
//! Isotropic (and thermoelastic) elasticity programs classify as tensor
//! programs with no scalar evolution equation; they must reach the
//! equations execution path through `physis run` instead of panicking in
//! lowering. Non-dispatchable `TensorLaw` programs must surface the
//! equations runtime's explicit not-executed error (exit 2), also without
//! panicking. Sources mirror `crates/physis-equations/tests/classification.rs`.
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{fs, path::PathBuf};

const ISOTROPIC: &str = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
material Steel { lambda: 1e11<Pa>, lame_mu: 5e10<Pa>, rho: 7800<kg/m³> }
field u : Vector<m> @Edge over Sheet = (0.1, -0.05)<m>
field v : Vector<m/s> @Edge over Sheet = (0, 0)<m/s>
field sigma : SymTensor<Pa> over Sheet
law Motion(m: Steel) over Sheet {
    d/dt(u) == v
    d/dt(v) == div(sigma) / m.rho
}
solve Test for 0.01<s> { timestep: fixed(dt: 1<ms>) }
"#;

const TENSOR_LAW: &str = r#"
domain Chamber : Volume2D<m> [box: (0..1, 0..1)]
material Air { rho0: 1.204<kg/m³>, mu: 1.825e-5<Pa*s> }
field v : Vector<m/s> @Edge over Chamber = (0, 0)<m/s>
field p : Scalar<Pa> @Cell over Chamber = 101325<Pa>
field sigma : SymTensor<Pa> over Chamber
law FluidMomentum(m: Air) over Chamber {
    let tau : SymTensor<Pa> = -p * I + m.mu * (grad(v) + transpose(grad(v)))
    d/dt(v) == div(sigma) / m.rho0
}
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#;

fn temp_source_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "physis-classification-{tag}-{}-{nanos}.phys",
        std::process::id()
    ))
}

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .args(args)
        .output()
        .unwrap()
}

fn run_source(tag: &str, source: &str) -> Output {
    let path = temp_source_path(tag);
    fs::write(&path, source).unwrap();
    let out = invoke(&[
        "run",
        path.to_str().expect("temp path is UTF-8"),
        "--grid",
        "4",
    ]);
    let _ = fs::remove_file(&path);
    out
}

fn combined(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

#[test]
fn isotropic_elasticity_program_runs_via_cli_without_panic() {
    let out = run_source("iso", ISOTROPIC);
    let text = combined(&out);
    assert!(!text.contains("panicked"), "CLI panicked:\n{text}");
    assert_eq!(
        out.status.code(),
        Some(0),
        "isotropic elasticity run must exit 0:\n{text}"
    );
    assert!(text.contains("steps: 10"), "{text}");
}

#[test]
fn tensor_law_program_errors_via_cli_without_panic() {
    let out = run_source("tensorlaw", TENSOR_LAW);
    let text = combined(&out);
    assert!(!text.contains("panicked"), "CLI panicked:\n{text}");
    assert_eq!(
        out.status.code(),
        Some(2),
        "TensorLaw run must exit 2 with the explicit runtime error:\n{text}"
    );
    assert!(text.contains("TensorLaw"), "{text}");
    assert!(
        text.contains("physis_equations::tensor::Elasticity2d"),
        "{text}"
    );
}
