//! End-to-end checkpoint writing (`run --checkpoint-out`) and
//! restart validation/inspection (`resume`) for equation programs.
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{fs, path::PathBuf};

fn temp_checkpoint_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "physis-checkpoint-{tag}-{}-{nanos}.json",
        std::process::id()
    ))
}

fn example(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/equations")
        .join(name)
}

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .args(args)
        .output()
        .unwrap()
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Extracts the raw JSON token following `"key":` (up to `,` or `}`).
fn json_token<'a>(text: &'a str, key: &str) -> &'a str {
    let marker = format!("\"{key}\":");
    let start = text.find(&marker).expect("key in checkpoint JSON") + marker.len();
    let rest = &text[start..];
    let end = rest.find([',', '}']).expect("token terminator");
    &rest[..end]
}

#[test]
fn run_writes_checkpoint_and_resume_reports_it() {
    let checkpoint = temp_checkpoint_path("oscillator");
    let _ = fs::remove_file(&checkpoint);
    let checkpoint_arg = checkpoint.to_str().expect("temp path is UTF-8").to_owned();
    let example = example("oscillator.phys");
    let out = invoke(&[
        "run",
        example.to_str().expect("example path is UTF-8"),
        "--steps",
        "3",
        "--checkpoint-out",
        &checkpoint_arg,
    ]);
    assert!(
        out.status.success(),
        "run failed: {}\n{}",
        stdout(&out),
        stderr(&out)
    );
    assert!(checkpoint.is_file(), "checkpoint file was not written");

    let text = fs::read_to_string(&checkpoint).expect("checkpoint is readable");
    assert!(text.contains(r#""format_version":1"#), "{text}");
    assert!(text.contains(r#""solver_id":"physis-equations""#), "{text}");
    assert!(text.contains(r#""rng_state":0"#), "{text}");
    assert!(text.contains(r#""pending_events":[]"#), "{text}");
    assert!(text.contains(r#""values""#), "{text}");
    assert!(text.contains(r#""displacement""#), "{text}");
    let step = json_token(&text, "step").to_owned();
    let time = json_token(&text, "time").to_owned();

    let out = invoke(&["resume", &checkpoint_arg]);
    assert!(out.status.success(), "resume failed: {}", stderr(&out));
    let report = stdout(&out);
    for needle in [
        "solver_id: physis-equations".to_string(),
        "format_version: 1".to_string(),
        format!("step: {step}"),
        format!("time: {time}"),
        "rng_state: 0".to_string(),
        "field values:".to_string(),
        "field displacement:".to_string(),
        "pending_events: 0".to_string(),
    ] {
        assert!(
            report.contains(&needle),
            "resume report missing {needle:?}:\n{report}"
        );
    }
    let _ = fs::remove_file(&checkpoint);
}

#[test]
fn resume_rejects_garbage_without_panicking() {
    let path = temp_checkpoint_path("garbage");
    fs::write(&path, "this is not a checkpoint").unwrap();
    let out = invoke(&["resume", path.to_str().unwrap()]);
    assert!(
        !out.status.success(),
        "garbage checkpoint unexpectedly accepted"
    );
    let message = stderr(&out);
    assert!(message.contains("malformed checkpoint"), "{message}");
    let _ = fs::remove_file(&path);
}

#[test]
fn resume_rejects_unsupported_format_version() {
    let path = temp_checkpoint_path("version99");
    fs::write(
        &path,
        r#"{"format_version":99,"solver_id":"physis-equations","step":0,"time":0,"fields":[],"rng_state":0,"pending_events":[]}"#,
    )
    .unwrap();
    let out = invoke(&["resume", path.to_str().unwrap()]);
    assert!(
        !out.status.success(),
        "version 99 checkpoint unexpectedly accepted"
    );
    let message = stderr(&out);
    assert!(
        message.contains("unsupported checkpoint format version 99"),
        "{message}"
    );
    let _ = fs::remove_file(&path);
}

#[test]
fn checkpoint_out_is_rejected_for_non_equation_runs() {
    let checkpoint = temp_checkpoint_path("unsupported");
    let _ = fs::remove_file(&checkpoint);
    let example =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/hot_sphere_2d.phys");
    let out = invoke(&[
        "run",
        example.to_str().expect("example path is UTF-8"),
        "--checkpoint-out",
        checkpoint.to_str().unwrap(),
    ]);
    assert!(
        !out.status.success(),
        "non-equation run unexpectedly accepted --checkpoint-out"
    );
    let message = stderr(&out);
    assert!(
        message.contains("--checkpoint-out only supports equation programs"),
        "{message}"
    );
    assert!(
        !checkpoint.exists(),
        "no checkpoint may be written for an unsupported run"
    );
}

#[test]
fn help_and_completions_document_checkpoint_support() {
    let out = invoke(&["run", "--help"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("--checkpoint-out"),
        "{}",
        stdout(&out)
    );

    let out = invoke(&["--help"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("resume"), "{}", stdout(&out));

    let out = invoke(&["resume", "--help"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let help = stdout(&out);
    assert!(help.contains("does not"), "{help}");
    assert!(help.contains("physis-runtime"), "{help}");

    let out = invoke(&["completions", "bash"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("resume"),
        "bash completions miss resume"
    );
}
