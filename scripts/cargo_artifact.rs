//! Build the benchmark and ABI fixtures with the caller's Cargo profile.
//! Cargo decides freshness, feature selection and artifact names.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// Cargo test binaries live in the profile's deps directory. Cargo run
/// binaries live in the profile directory itself.
pub fn profile_dir() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate executable: {e}"))?;
    let mut directory = exe.parent().ok_or("executable has no directory")?;
    if directory.ends_with("deps") {
        directory = directory
            .parent()
            .ok_or("missing Cargo profile directory")?;
    }
    Ok(directory.to_owned())
}

/// Build the CLI, or a named C library when `library` is provided. FFI tests
/// pass their own surrogate setting. The benchmark uses the CLI defaults.
pub fn build(
    root: &Path,
    library: Option<&str>,
    surrogate: Option<bool>,
) -> Result<PathBuf, String> {
    build_in(root, &profile_dir()?, library, surrogate)
}

pub(crate) fn build_in(
    root: &Path,
    directory: &Path,
    library: Option<&str>,
    surrogate: Option<bool>,
) -> Result<PathBuf, String> {
    let mut command = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    command.current_dir(root);
    command.args([
        "build",
        "--locked",
        "--message-format=json-render-diagnostics",
    ]);
    let profile = directory
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("invalid Cargo profile")?;
    command.args([
        "--profile",
        if profile == "debug" { "dev" } else { profile },
    ]);
    // Preserve a --target-dir supplied to the outer Cargo invocation, even if
    // it wasn't set via CARGO_TARGET_DIR. The JSON response is authoritative.
    command
        .arg("--target-dir")
        .arg(directory.parent().ok_or("missing target directory")?);
    if library.is_some() {
        command.args(["-p", "physis-ffi", "--lib"]);
    } else {
        command.args(["-p", "physis-cli", "--bin", "physis"]);
    }
    if let Some(enabled) = surrogate {
        command.arg("--no-default-features");
        if enabled {
            command.args(["--features", "surrogate"]);
        }
    }
    let output = command
        .output()
        .map_err(|e| format!("cannot invoke {command:?}: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{command:?} failed with {}:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let messages =
        String::from_utf8(output.stdout).map_err(|e| format!("invalid Cargo output: {e}"))?;
    artifact(&messages, library)
        .ok_or_else(|| format!("{command:?} did not report the requested artifact"))
}

pub(crate) fn artifact(messages: &str, library: Option<&str>) -> Option<PathBuf> {
    messages.lines().find_map(|line| {
        let message: Value = serde_json::from_str(line).ok()?;
        if message["reason"] != "compiler-artifact" {
            return None;
        }
        let target = message["target"]["name"].as_str()?;
        match library {
            None if target == "physis" => message["executable"].as_str().map(PathBuf::from),
            Some(name) if target == "physis_ffi" => message["filenames"]
                .as_array()?
                .iter()
                .filter_map(|file| file.as_str().map(PathBuf::from))
                .find(|path| path.file_name().is_some_and(|file| file == name)),
            _ => None,
        }
    })
}
