//! `physis` with modules of building blocks.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn physis(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .args(args)
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .output()
        .unwrap()
}

/// Standard output of a call that must work.
fn output(args: &[&str]) -> String {
    let result = physis(args);
    let errors = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(0), "{args:?}: {errors}");
    String::from_utf8(result.stdout).unwrap()
}

/// Exit code and standard error of a call that must fail.
fn refusal(args: &[&str]) -> (i32, String) {
    let result = physis(args);
    let errors = String::from_utf8(result.stderr).unwrap();
    (result.status.code().unwrap(), errors)
}

struct Temporary(PathBuf);

impl Temporary {
    fn new(name: &str, source: &str) -> Self {
        let name = format!("physis-{name}-{}.phys", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::write(&path, source).unwrap();
        Self(path)
    }

    fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

const BALL: &str = "object Ball {
    piece ball { shape: sphere(5<cm>), material: structural_steel }
}
scene Drop for 0.4<s> {
    floor: structural_steel
    temperature: 293.15<K>
    place ball = Ball() { stands_at: (0, 0, 50)<cm> }
}
";

#[test]
fn the_starter_files_check_compile_and_keep_their_format() {
    for name in [
        "hammer", "table", "cup", "kitchen", "pendulum", "chest", "bend", "warm",
    ] {
        let path = format!("examples/blocks/{name}.phys");
        assert!(output(&["check", &path]).starts_with("ok: "), "{name}");
        // `fmt` prints the file again with the same meaning; it drops comments.
        let formatted = Temporary::new(name, &output(&["fmt", &path]));
        output(&["fmt", "--check", formatted.path()]);
    }
    let table = output(&["compile", "examples/blocks/table.phys"]);
    assert!(
        table.starts_with("object Table: 23.3289 kg, balance point"),
        "{table}"
    );
    assert!(
        table.contains("\n  leg4: 1.2956 kg of oak_along_grain\n"),
        "{table}"
    );
    assert!(table.ends_with("scene Stand: 1 s, table\n"), "{table}");
    assert!(output(&["verify", "examples/blocks/table.phys"]).contains("kind: building blocks"));
}

#[test]
fn a_bent_bar_is_in_the_report() {
    let file = "examples/blocks/bend.phys";
    let text = output(&["run", file]);
    assert!(text.contains("bent for good:\n"), "{text}");
    assert!(text.contains("dented by 0."), "{text}");
    assert!(
        text.contains("bending of metal for good: computed"),
        "{text}"
    );
    // A bend is no glue.
    assert!(!text.contains("glue between"), "{text}");
    assert!(!text.contains("breaking of the glue"), "{text}");

    let json = output(&["run", file, "--json"]);
    for part in [
        "\"bends\":[{\"of\":\"bar\",",
        "\"angle\":0.2",
        "\"dent\":0.000",
        "\"lost_in_bends\":4",
        "\"lost_to_air\":0",
    ] {
        assert!(json.contains(part), "{part}: {json}");
    }
}

#[test]
fn a_scene_runs_and_reports() {
    let ball = Temporary::new("ball", BALL);
    let text = output(&["run", ball.path()]);
    assert!(
        text.starts_with("scene Drop after 0.400 s:\n  ball: 4.1103 kg at ("),
        "{text}"
    );
    assert!(text.contains("0.319 s: ball and floor at 3.13"), "{text}");
    assert!(text.contains("effects on ball:"), "{text}");

    let json = output(&["run", ball.path(), "--json", "--scene", "Drop"]);
    for part in [
        "{\"scene\":\"Drop\",\"backend\":\"cpu\",\"simulated_seconds\":0.4,",
        "\"objects\":[{\"name\":\"ball\",\"mass\":4.1102",
        "\"hits\":[{\"time\":0.319",
        "\"between\":[\"floor\",\"ball\"]",
        "\"breaks\":[],",
        "\"hinges\":[],",
        "\"unexplained_motion\":",
        "\"assumed\":false",
        "\"treatment\":\"computed\"",
    ] {
        assert!(json.contains(part), "{part} is missing in {json}");
    }
}

#[test]
fn hinges_are_reported() {
    let file = "examples/blocks/pendulum.phys";
    let text = output(&["run", file]);
    assert!(text.contains("\n  hammer on floor: 21.7"), "{text}");
    let json = output(&["run", file, "--json"]);
    let (_, hinge) = json.split_once("\"hinges\":[{").expect("there is one");
    assert!(hinge.starts_with("\"between\":[\"floor\",\"hammer\"],\"position\":["));
    for part in ["\"axis\":[", "\"force\":21.7", "\"time\":0.3"] {
        assert!(hinge.contains(part), "{part} is missing in {hinge}");
    }
}

#[test]
fn a_file_with_several_scenes_needs_a_choice() {
    let (code, message) = refusal(&["run", "examples/blocks/kitchen.phys"]);
    assert_eq!(code, 2);
    assert_eq!(message, "error: choose a scene with --scene: Rest, Slide\n");
    let (code, message) = refusal(&["run", "examples/blocks/table.phys", "--scene", "Fall"]);
    assert_eq!(code, 2);
    assert_eq!(message, "error: there is no scene Fall, only: Stand\n");
    let (code, message) = refusal(&["run", "examples/conduction_2d.phys", "--scene", "Fall"]);
    assert_eq!(code, 2);
    assert!(
        message.contains("requires a module with scenes"),
        "{message}"
    );
}

#[test]
fn options_and_commands_for_other_modules_are_refused() {
    let file = "examples/blocks/table.phys";
    for option in [
        &["--steps", "3"][..],
        &["--grid", "8"],
        &["--amr"],
        &["--mpm"],
        &["--csv", "none.csv"],
        &["--vti", "none.vti"],
        &["--checkpoint-out", "none.json"],
    ] {
        let (code, message) = refusal(&[&["run", file], option].concat());
        assert_eq!(code, 2, "{option:?}: {message}");
        assert!(message.contains(option[0]), "{option:?}: {message}");
    }
    assert_eq!(refusal(&["run", file, "--backend", "gpu"]).0, 3);
    assert_eq!(refusal(&["compile", file, "--grid", "8"]).0, 2);
}

#[test]
fn problems_are_shown_with_their_place() {
    let wrong = Temporary::new("wrong", &BALL.replace("5<cm>", "5<kg>"));
    let (code, message) = refusal(&["check", wrong.path()]);
    assert_eq!(code, 1);
    let place = format!(
        "{}:2:32: error: Ball: `radius` needs a length",
        wrong.path()
    );
    assert!(message.starts_with(&place), "{message}");
    assert_eq!(message.lines().count(), 1, "{message}");
    assert_eq!(refusal(&["run", wrong.path()]), (1, message));

    let json = physis(&["check", wrong.path(), "--json"]);
    assert_eq!(json.status.code(), Some(1));
    let json = String::from_utf8(json.stdout).unwrap();
    assert!(json.starts_with("{\"ok\":false,\"items\":2,\"diagnostics\":[{\"severity\":\"error\""));
    assert!(json.contains("\"line\":2,\"column\":32"), "{json}");
    assert!(json.ends_with("\"declaration\":\"Ball\"}]}\n"), "{json}");

    let mixed = Temporary::new("mixed", &format!("domain D : Volume2D<m>\n{BALL}"));
    let (code, message) = refusal(&["check", mixed.path()]);
    assert_eq!(code, 1);
    assert!(message.contains("cannot share a module"), "{message}");
}

#[test]
fn a_missing_value_stops_the_run_and_names_it() {
    let longer = Temporary::new("longer", &BALL.replace("0.4<s>", "3<s>"));
    let (code, message) = refusal(&["run", longer.path()]);
    assert_eq!(code, 2);
    assert!(
        message.starts_with("error: Drop stopped after "),
        "{message}"
    );
    let hint = "assume restitution of structural_steel and structural_steel: VALUE\n";
    assert!(message.ends_with(hint), "{message}");
}
