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
    assert!(help.contains("--model"), "{help}");
    assert!(help.contains("already complete"), "{help}");

    let out = invoke(&["completions", "bash"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("resume"),
        "bash completions miss resume"
    );
}

/// Final mean of `field` in a `run --json` / `resume --model --json` report.
fn json_field_mean(report: &str, field: &str) -> f64 {
    let marker = format!("\"{field}\":");
    let start = report.find(&marker).expect("field in JSON report") + marker.len();
    let tail = &report[start..];
    let mean_marker = "\"mean_si\":";
    let mean_at = tail.find(mean_marker).expect("mean_si in JSON report") + mean_marker.len();
    let rest = &tail[mean_at..];
    let end = rest.find(',').expect("mean terminator");
    rest[..end].trim().parse().expect("mean_si is numeric")
}

/// Final mean of `field` in the human report line `<field> (SI): min .., mean ..`.
fn human_field_mean(report: &str, field: &str) -> f64 {
    let marker = format!("{field} (SI):");
    let start = report.find(&marker).expect("field in human report") + marker.len();
    let tail = &report[start..];
    let mean_at = tail.find("mean ").expect("mean in human report") + "mean ".len();
    let rest = &tail[mean_at..];
    let end = rest.find(',').expect("mean terminator");
    rest[..end].trim().parse().expect("human mean is numeric")
}

/// Writes the 3-step oscillator checkpoint used by the resume tests.
fn oscillator_partial_checkpoint(tag: &str) -> PathBuf {
    let checkpoint = temp_checkpoint_path(tag);
    let _ = fs::remove_file(&checkpoint);
    let example = example("oscillator.phys");
    let out = invoke(&[
        "run",
        example.to_str().expect("example path is UTF-8"),
        "--steps",
        "3",
        "--checkpoint-out",
        checkpoint.to_str().expect("temp path is UTF-8"),
    ]);
    assert!(
        out.status.success(),
        "partial run failed: {}\n{}",
        stdout(&out),
        stderr(&out)
    );
    checkpoint
}

#[test]
fn resume_with_model_matches_uninterrupted_run() {
    let example = example("oscillator.phys");
    let example_arg = example.to_str().expect("example path is UTF-8").to_owned();
    let full = invoke(&["run", &example_arg, "--json"]);
    assert!(full.status.success(), "full run failed: {}", stderr(&full));
    let full_text = stdout(&full);
    let total_steps: usize = json_token(&full_text, "steps")
        .trim()
        .parse()
        .expect("full steps is numeric");
    assert!(total_steps > 3, "oscillator should run past step 3");

    let checkpoint = oscillator_partial_checkpoint("resume-equivalence");
    let checkpoint_arg = checkpoint.to_str().expect("temp path is UTF-8").to_owned();

    let resumed = invoke(&["resume", &checkpoint_arg, "--model", &example_arg]);
    assert!(
        resumed.status.success(),
        "resume --model failed: {}\n{}",
        stdout(&resumed),
        stderr(&resumed)
    );
    let human = stdout(&resumed);
    for needle in [
        "resumed from step: 3".to_string(),
        format!("ran steps: {}", total_steps - 3),
        "backend: cpu".to_string(),
    ] {
        assert!(human.contains(&needle), "missing {needle:?}:\n{human}");
    }
    for field in ["displacement", "speed"] {
        let drift = (human_field_mean(&human, field) - json_field_mean(&full_text, field)).abs();
        assert!(drift < 1e-12, "{field} human split drift {drift:e}");
    }

    let resumed_json = invoke(&["resume", &checkpoint_arg, "--model", &example_arg, "--json"]);
    assert!(
        resumed_json.status.success(),
        "resume --model --json failed: {}",
        stderr(&resumed_json)
    );
    let resumed_text = stdout(&resumed_json);
    assert_eq!(
        json_token(&resumed_text, "steps").trim(),
        (total_steps - 3).to_string(),
        "resume --json steps should be the continuation leg:\n{resumed_text}"
    );
    for field in ["displacement", "speed"] {
        let expected = json_field_mean(&full_text, field);
        let actual = json_field_mean(&resumed_text, field);
        let drift = (actual - expected).abs();
        assert!(
            drift < 1e-12,
            "{field} split drift {drift:e}: resumed {actual} vs uninterrupted {expected}"
        );
    }
    let _ = fs::remove_file(&checkpoint);
}

/// These programs are limited by stability, so they take more steps than the
/// nominal count and only the clock says when they are done.
#[test]
fn resume_reaches_the_horizon_of_a_stability_limited_run() {
    for (name, steps) in [
        ("heat_3d.phys", "1"),
        ("gpu_heat.phys", "3"),
        ("thermal_drift_2d.phys", "189"),
    ] {
        let model = example(name);
        let model = model.to_str().expect("example path is UTF-8");
        let checkpoint = temp_checkpoint_path(&format!("resume-horizon-{name}"));
        let checkpoint_arg = checkpoint.to_str().expect("temp path is UTF-8");
        let cpu = ["--backend", "cpu"];
        let full = invoke(&["run", model, cpu[0], cpu[1], "--json"]);
        assert!(full.status.success(), "{name}: {}", stderr(&full));
        let part = invoke(&[
            "run",
            model,
            cpu[0],
            cpu[1],
            "--steps",
            steps,
            "--checkpoint-out",
            checkpoint_arg,
        ]);
        assert!(part.status.success(), "{name}: {}", stderr(&part));
        let resumed = invoke(&["resume", checkpoint_arg, "--model", model, "--json"]);
        assert!(resumed.status.success(), "{name}: {}", stderr(&resumed));
        let (full, resumed) = (stdout(&full), stdout(&resumed));
        let number = |text: &str, key: &str| -> f64 {
            json_token(text, key)
                .trim()
                .parse()
                .expect("numeric JSON value")
        };
        assert_eq!(
            number(&resumed, "simulated_seconds"),
            number(&full, "simulated_seconds"),
            "{name} stopped short of the horizon"
        );
        assert_eq!(
            number(&resumed, "steps") + steps.parse::<f64>().unwrap(),
            number(&full, "steps"),
            "{name}"
        );
        let mean = |text: &str| number(&text[text.find("\"fields\"").unwrap()..], "mean_si");
        let (a, b) = (mean(&resumed), mean(&full));
        assert!((a - b).abs() <= 1e-12 * b.abs(), "{name}: {a} vs {b}");
        let _ = fs::remove_file(&checkpoint);
    }
}

#[test]
fn resume_with_model_reports_already_complete_and_rejects_past_horizon() {
    let checkpoint = temp_checkpoint_path("resume-complete");
    let _ = fs::remove_file(&checkpoint);
    let example = example("oscillator.phys");
    let example_arg = example.to_str().expect("example path is UTF-8").to_owned();
    let checkpoint_arg = checkpoint.to_str().expect("temp path is UTF-8").to_owned();
    let full = invoke(&["run", &example_arg, "--checkpoint-out", &checkpoint_arg]);
    assert!(full.status.success(), "full run failed: {}", stderr(&full));

    let out = invoke(&["resume", &checkpoint_arg, "--model", &example_arg]);
    assert!(out.status.success(), "resume failed: {}", stderr(&out));
    assert!(
        stdout(&out).contains("already complete"),
        "{}",
        stdout(&out)
    );

    let text = fs::read_to_string(&checkpoint).expect("checkpoint is readable");
    let time = json_token(&text, "time");
    let past = text.replace(&format!("\"time\":{time}"), "\"time\":999999.0");
    assert_ne!(past, text, "checkpoint time must be edited");
    let past_path = temp_checkpoint_path("resume-past");
    fs::write(&past_path, past).unwrap();
    let out = invoke(&[
        "resume",
        past_path.to_str().unwrap(),
        "--model",
        &example_arg,
    ]);
    assert_eq!(out.status.code(), Some(2), "{}", stdout(&out));
    let message = stderr(&out);
    assert!(message.contains("past horizon"), "{message}");
    let _ = fs::remove_file(&checkpoint);
    let _ = fs::remove_file(&past_path);
}

#[test]
fn resume_with_model_rejects_wrong_solver_id() {
    let checkpoint = oscillator_partial_checkpoint("resume-wrong-solver");
    let edited = temp_checkpoint_path("resume-wrong-solver-edited");
    let text = fs::read_to_string(&checkpoint).expect("checkpoint is readable");
    fs::write(
        &edited,
        text.replace(
            "\"solver_id\":\"physis-equations\"",
            "\"solver_id\":\"other-solver\"",
        ),
    )
    .unwrap();
    let example = example("oscillator.phys");
    let out = invoke(&[
        "resume",
        edited.to_str().unwrap(),
        "--model",
        example.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2), "{}", stdout(&out));
    let message = stderr(&out);
    assert!(message.contains("solver_id 'other-solver'"), "{message}");
    assert!(message.contains("physis-equations"), "{message}");
    let _ = fs::remove_file(&checkpoint);
    let _ = fs::remove_file(&edited);
}

#[test]
fn resume_with_model_rejects_unknown_field() {
    let checkpoint = oscillator_partial_checkpoint("resume-unknown-field");
    let edited = temp_checkpoint_path("resume-unknown-field-edited");
    let text = fs::read_to_string(&checkpoint).expect("checkpoint is readable");
    fs::write(
        &edited,
        text.replace("\"displacement\"", "\"displacemenx\""),
    )
    .unwrap();
    let example = example("oscillator.phys");
    let out = invoke(&[
        "resume",
        edited.to_str().unwrap(),
        "--model",
        example.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(2), "{}", stdout(&out));
    let message = stderr(&out);
    assert!(
        message.contains("unknown initial field 'displacemenx'"),
        "{message}"
    );
    let _ = fs::remove_file(&checkpoint);
    let _ = fs::remove_file(&edited);
}
