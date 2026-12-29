//! Drives the exported symbols the way a C host does: through `extern "C"`
//! declarations, not the Rust API.

#![allow(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char};
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use physis_ffi::{
    PHYSIS_ERROR_BUFFER_TOO_SMALL, PHYSIS_ERROR_CHECK, PHYSIS_ERROR_INVALID_ARGUMENT,
    PHYSIS_ERROR_UTF8, PhysisDiagnostic, PhysisDiagnostics, PhysisSeverity,
};

unsafe extern "C" {
    fn physis_version() -> *const c_char;
    unsafe fn physis_check(source: *const c_char, len: usize) -> PhysisDiagnostics;
    unsafe fn physis_diagnostics_free(diagnostics: *mut PhysisDiagnostics);
    unsafe fn physis_run_file(
        path: *const c_char,
        json_out: *mut c_char,
        json_len: *mut usize,
    ) -> i32;
}

const BROKEN: &str = "law X { 1<m> == 1<s> }\n";
const BROKEN_MESSAGE: &str = "X: equation `1<m> == 1<s>` is dimensionally unbalanced";
const TRUNCATED: &str = "domain Tank : Volume2D<m> [box: (0..1,";

struct Checked {
    status: i32,
    messages: Vec<Located>,
}

#[derive(Debug)]
struct Located {
    severity: PhysisSeverity,
    line: usize,
    column: usize,
    message: String,
}

fn check(source: &str) -> Checked {
    let diagnostics = unsafe { physis_check(source.as_ptr().cast::<c_char>(), source.len()) };
    let mut messages = Vec::new();
    if !diagnostics.items.is_null() {
        // SAFETY: the library returns `count` valid entries when `items` is
        // non-null, and owns them until `physis_diagnostics_free`.
        let items = unsafe { std::slice::from_raw_parts(diagnostics.items, diagnostics.count) };
        for item in items {
            messages.push(Located {
                severity: item.severity,
                line: item.line,
                column: item.column,
                message: message_of(item),
            });
        }
    }
    let mut diagnostics = diagnostics;
    let status = diagnostics.status;
    // SAFETY: `diagnostics` came from `physis_check` and is freed exactly once.
    unsafe { physis_diagnostics_free(&mut diagnostics) };
    assert_eq!(diagnostics.count, 0, "free must reset the batch");
    assert!(
        diagnostics.items.is_null(),
        "free must clear the item pointer"
    );
    Checked { status, messages }
}

fn message_of(item: &PhysisDiagnostic) -> String {
    if item.message.is_null() {
        return String::new();
    }
    // SAFETY: each non-null message is a NUL-terminated string owned by the
    // batch, which is still live here.
    unsafe { CStr::from_ptr(item.message) }
        .to_string_lossy()
        .into_owned()
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/physis-ffi lives under the repository root")
        .to_path_buf()
}

fn target_dir() -> PathBuf {
    let exe = std::env::current_exe().expect("test binary path");
    exe.parent()
        .and_then(Path::parent)
        .expect("test binary lives under target/<profile>/deps")
        .to_path_buf()
}

/// `cargo test` only links the `rlib`; the static and shared libraries that the
/// C and Python callers load are not artifacts of a test run. They are rebuilt
/// on every call rather than only when a file is missing: a library left over
/// from an older checkout keeps answering with that revision's physics, so the
/// host tests would silently validate obsolete code. That is exactly how the C
/// ABI kept reporting the thermal-only grid after the CLI grew the coupled flow
/// path.
///
/// Each rebuild holds a lock shared by every process that builds into this
/// target directory, and the path is resolved only after the build succeeds and
/// the artifact exists. A rebuild replaces the library, so without the lock a
/// test in another process can hold a path that is briefly absent mid-replace.
fn ensure_ffi_library(library_name: &str) -> PathBuf {
    let target = target_dir();
    let _lock = BuildLock::acquire(&target);
    build_ffi_libraries(&target);
    wait_for_file(&target.join(library_name))
}

/// A lock file in the system temp directory, keyed by the canonical target
/// directory, so it coordinates separate test binary processes as well as the
/// threads of one binary. Cargo's own artifact-directory lock serialises the
/// compilation but not the final replacement of `target/<profile>/lib*`, which
/// is the window this test can observe.
struct BuildLock {
    file: File,
}

impl BuildLock {
    fn acquire(target: &Path) -> BuildLock {
        let path = lock_path(target);
        let file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap_or_else(|err| panic!("open the build lock {}: {err}", path.display()));
        loop {
            match file.lock() {
                Ok(()) => return BuildLock { file },
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => panic!("lock {}: {err}", path.display()),
            }
        }
    }
}

impl Drop for BuildLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Stable across processes: a 64-bit FNV-1a hash of the canonical target path.
fn lock_path(target: &Path) -> PathBuf {
    let canonical = fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in canonical.as_os_str().as_encoded_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    std::env::temp_dir().join(format!("physis-ffi-build-{hash:016x}.lock"))
}

/// Waits briefly for an artifact that a concurrent rebuild may be replacing.
/// Every rebuild that reaches this point already holds [`BuildLock`], so the
/// retry only covers writers that do not use it, such as `cargo clean`.
fn wait_for_file(path: &Path) -> PathBuf {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !path.is_file() {
        assert!(
            Instant::now() < deadline,
            "library not built at {}; run `cargo build -p physis-ffi`",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    path.to_path_buf()
}

fn build_ffi_libraries(target: &Path) {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let mut build = Command::new(cargo);
    build
        .arg("build")
        .arg("-p")
        .arg("physis-ffi")
        .arg("--target-dir")
        .arg(target.parent().expect("target profile directory"))
        .current_dir(repo_root());
    if is_release_profile(target) {
        build.arg("--release");
    }
    let status = build
        .status()
        .expect("run cargo to build the FFI libraries");
    assert!(status.success(), "cargo build -p physis-ffi failed");
}

/// Whether `target` is the `release` profile directory.
fn is_release_profile(target: &Path) -> bool {
    target.file_name().is_some_and(|name| name == "release")
}

/// Builds `physis` on demand so the CLI side of a comparison is the binary
/// compiled from this checkout, not one installed elsewhere.
fn ensure_cli_binary() -> PathBuf {
    // Ask Cargo to check for stale binaries once per test process.
    static CLI: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    CLI.get_or_init(|| {
        let target = target_dir();
        let name = if cfg!(windows) {
            "physis.exe"
        } else {
            "physis"
        };
        let binary = target.join(name);
        let _lock = BuildLock::acquire(&target);
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
        let mut build = Command::new(cargo);
        build
            .args(["build", "-p", "physis-cli", "--target-dir"])
            .arg(target.parent().expect("target profile directory"))
            .current_dir(repo_root());
        if is_release_profile(&target) {
            build.arg("--release");
        }
        let status = build
            .status()
            .expect("run cargo to build the physis binary");
        assert!(status.success(), "cargo build -p physis-cli failed");
        wait_for_file(&binary)
    })
    .clone()
}

/// Runs `physis run --json --backend cpu` on `path` and returns its report.
fn cli_report(path: &Path) -> String {
    let output = Command::new(ensure_cli_binary())
        .arg("run")
        .arg(path)
        .args(["--json", "--backend", "cpu"])
        .output()
        .expect("run the physis binary");
    assert!(
        output.status.success(),
        "physis run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("the report is UTF-8")
}

/// Splits one report object into its top-level `"key": value` fields.
///
/// `simulate::to_json` writes one field per line, so a line-wise split is
/// enough for a field-by-field comparison and needs no JSON dependency.
fn fields(json: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in json.lines() {
        let Some(rest) = line.trim().strip_prefix('"') else {
            continue;
        };
        let Some((key, value)) = rest.split_once("\": ") else {
            continue;
        };
        let value = value.strip_suffix(',').unwrap_or(value).trim();
        map.insert(key.to_string(), value.to_string());
    }
    map
}

fn run_report(path: &Path) -> Result<String, i32> {
    let path = CString::new(path.to_str().expect("UTF-8 path")).expect("no NUL in path");
    // `elapsed_seconds` is formatted at full precision, so the report can grow
    // between the size query and the call that fills the buffer.
    let mut needed = 0usize;
    // SAFETY: a null buffer queries the required size.
    let status = unsafe { physis_run_file(path.as_ptr(), std::ptr::null_mut(), &mut needed) };
    if status != PHYSIS_ERROR_BUFFER_TOO_SMALL {
        return Err(status);
    }
    assert!(needed > 0, "the query must report a buffer size");
    for _ in 0..3 {
        needed += 64;
        // A nonzero fill makes a missing terminator observable.
        let mut buffer = vec![0xa5u8; needed];
        // SAFETY: `buffer` holds `needed` writable bytes and `needed` is passed
        // as the capacity.
        let status =
            unsafe { physis_run_file(path.as_ptr(), buffer.as_mut_ptr().cast(), &mut needed) };
        if status == 0 {
            assert!(needed >= 1 && needed <= buffer.len());
            assert_eq!(buffer[needed - 1], 0, "the JSON must be NUL-terminated");
            buffer.truncate(needed - 1);
            return Ok(String::from_utf8(buffer).expect("the report is UTF-8"));
        }
        if status != PHYSIS_ERROR_BUFFER_TOO_SMALL {
            return Err(status);
        }
    }
    panic!("the report size kept changing");
}

#[test]
fn version_is_exported() {
    // SAFETY: `physis_version` returns a static NUL-terminated string.
    let version = unsafe { CStr::from_ptr(physis_version()) };
    assert_eq!(version.to_str().expect("UTF-8"), env!("CARGO_PKG_VERSION"));
}

#[test]
fn good_file_yields_zero_diagnostics() {
    let source = fs::read_to_string(repo_root().join("examples/hot_sphere_2d.phys"))
        .expect("the hot-sphere example exists");
    let checked = check(&source);
    assert_eq!(checked.status, 0, "messages: {:?}", checked.messages);
    assert!(checked.messages.is_empty());
}

#[test]
fn broken_file_matches_the_cli_message() {
    let checked = check(BROKEN);
    assert_eq!(checked.status, PHYSIS_ERROR_CHECK);
    assert_eq!(checked.messages.len(), 1);
    assert_eq!(checked.messages[0].severity, PhysisSeverity::Error);
    assert_eq!(checked.messages[0].message, BROKEN_MESSAGE);
    assert_eq!(
        (checked.messages[0].line, checked.messages[0].column),
        (1, 9),
        "semantic diagnostics must carry the offending span"
    );
}

#[test]
fn truncated_source_reports_an_error_instead_of_crashing() {
    let checked = check(TRUNCATED);
    assert_eq!(checked.status, PHYSIS_ERROR_CHECK);
    assert_eq!(checked.messages.len(), 1);
    assert_eq!(checked.messages[0].severity, PhysisSeverity::Error);
    assert_eq!(checked.messages[0].message, "expected `)`");
    assert_eq!(
        (checked.messages[0].line, checked.messages[0].column),
        (1, 38),
        "syntax errors must carry the offending span"
    );
}

/// Renders one host diagnostic exactly as `physis check` does, to prove the
/// message, severity and span fields agree with the CLI.
#[test]
fn check_diagnostics_match_the_cli_line_for_line() {
    let dir = std::env::temp_dir().join(format!("physis-ffi-check-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create the scratch directory");
    for (name, source) in [("broken.phys", BROKEN), ("truncated.phys", TRUNCATED)] {
        let path = dir.join(name);
        fs::write(&path, source).expect("write the module");
        let checked = check(source);
        assert_eq!(checked.status, PHYSIS_ERROR_CHECK, "{name}");
        let mut host = String::new();
        for item in &checked.messages {
            let severity = match item.severity {
                PhysisSeverity::Error => "error",
                PhysisSeverity::Warning => "warning",
            };
            host.push_str(&format!(
                "{}:{}:{}: {severity}: {}\n",
                path.display(),
                item.line,
                item.column,
                item.message
            ));
        }
        let output = Command::new(ensure_cli_binary())
            .arg("check")
            .arg(&path)
            .output()
            .expect("run physis check");
        assert_eq!(output.status.code(), Some(1), "{name}");
        assert_eq!(
            String::from_utf8_lossy(&output.stderr),
            host,
            "the host diagnostics must match `physis check` for {name}"
        );
        let _ = fs::remove_file(&path);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn invalid_utf8_and_null_are_rejected() {
    let bytes = [0xff_u8, 0xfe, 0x00];
    // SAFETY: the pointer is valid for the three bytes we pass.
    let diagnostics = unsafe { physis_check(bytes.as_ptr().cast::<c_char>(), bytes.len()) };
    assert_eq!(diagnostics.status, PHYSIS_ERROR_UTF8);
    assert_eq!(diagnostics.count, 0);
    let mut diagnostics = diagnostics;
    // SAFETY: freeing an empty batch is valid.
    unsafe { physis_diagnostics_free(&mut diagnostics) };

    // SAFETY: a null source is a documented invalid argument, not a crash.
    let diagnostics = unsafe { physis_check(std::ptr::null(), 0) };
    assert_eq!(diagnostics.status, PHYSIS_ERROR_INVALID_ARGUMENT);
}

#[test]
fn run_file_returns_the_cli_json() {
    let example = repo_root().join("examples/hot_sphere_2d.phys");
    let report = run_report(&example).expect("the reference example runs");
    assert!(report.starts_with("{\n"), "unexpected report: {report}");
    for expected in [
        "\"backend\": \"cpu\",",
        "\"mass_drift\": 0.0,",
        "\"mass_drift_relative\": 0.0,",
        "\"energy_drift\": 0.0,",
        "\"energy_drift_relative\": 0.0,",
        "\"sphere_mean_temperature\": 598.9964179614548,",
        "\"water_mean_temperature\": 293.15173665174956,",
        "\"max_velocity\": 0.0019743470570060713,",
        "\"mean_upward_velocity_above_sphere\": 0.00015403032286221945,",
        "\"max_divergence\": 1.8388068845354155e-15,",
        "\"plume_cells\": 48,",
        "\"body_net_force\": [0.0, 0.0],",
        "\"body_traction\": null,",
        "\"operator_split\": \"momentum prediction (advection, viscosity, buoyancy) -> Brinkman penalization -> pressure projection -> energy advection-diffusion with the projected velocity\",",
        "\"grid\": {\"nx\": 80, \"ny\": 80, \"dx\": 0.025},",
        "\"notes\": [\"body `Sphere`:",
    ] {
        assert!(
            report.contains(expected),
            "missing {expected} in:\n{report}"
        );
    }
    assert!(report.trim_end().ends_with('}'));

    // The host must compute what the CLI computes, so compare every field but
    // the wall-clock one against `physis run --json --backend cpu`.
    let mut host = fields(&report);
    let mut cli = fields(&cli_report(&example));
    host.remove("elapsed_seconds");
    cli.remove("elapsed_seconds");
    assert_eq!(
        host.keys().collect::<Vec<_>>(),
        cli.keys().collect::<Vec<_>>(),
        "the host report and `physis run` disagree on which fields exist"
    );
    for (key, value) in &cli {
        assert_eq!(
            host.get(key),
            Some(value),
            "field `{key}` differs: host {:?}, cli {value}",
            host.get(key)
        );
    }
}

#[test]
fn run_file_reports_check_errors_as_a_status() {
    let broken =
        std::env::temp_dir().join(format!("physis-ffi-broken-{}.phys", std::process::id()));
    fs::write(&broken, BROKEN).expect("write the broken module");
    let status = run_report(&broken).expect_err("a broken module must not produce JSON");
    let _ = fs::remove_file(&broken);
    assert_eq!(status, PHYSIS_ERROR_CHECK);
}

#[test]
fn run_file_reports_non_utf8_source_as_a_status() {
    let path =
        std::env::temp_dir().join(format!("physis-ffi-encoding-{}.phys", std::process::id()));
    fs::write(&path, [0xff, 0xfe]).unwrap();
    let status = run_report(&path).expect_err("invalid source encoding must not produce JSON");
    let _ = fs::remove_file(&path);
    assert_eq!(status, PHYSIS_ERROR_UTF8);
}

#[test]
fn c_example_compiles_and_runs() {
    if Command::new("cc").arg("--version").output().is_err() {
        eprintln!("skipping: cc is not available");
        return;
    }
    let repo = repo_root();
    let library = ensure_ffi_library(static_library_name());
    let out_dir = std::env::temp_dir().join(format!("physis-ffi-cc-{}", std::process::id()));
    fs::create_dir_all(&out_dir).expect("create the scratch directory");
    let binary = out_dir.join("physis-check");

    let mut build = Command::new("cc");
    build
        .arg("-std=c11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg(repo.join("examples/embed/check.c"))
        .arg("-I")
        .arg(repo.join("bindings/include"))
        .arg(&library)
        .arg("-o")
        .arg(&binary)
        .arg("-lm")
        .arg("-lpthread");
    if !cfg!(target_os = "macos") {
        build.arg("-ldl");
    }
    let status = build.status().expect("run cc");
    assert!(status.success(), "cc failed to link the static library");

    let output = Command::new(&binary)
        .arg(repo.join("examples/hot_sphere_2d.phys"))
        .output()
        .expect("run the compiled example");
    assert!(
        output.status.success(),
        "example failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("ok: no diagnostics"), "stdout: {stdout}");
    assert!(
        stdout.contains(env!("CARGO_PKG_VERSION")),
        "stdout: {stdout}"
    );

    let broken = out_dir.join("broken.phys");
    fs::write(&broken, BROKEN).expect("write the broken module");
    let output = Command::new(&binary)
        .arg(&broken)
        .output()
        .expect("run the compiled example on a broken module");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&format!(
            "{}:1:9: error: {BROKEN_MESSAGE}",
            broken.display()
        )),
        "the C host must print the CLI's path:line:column shape: {stderr}"
    );
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn python_demo_prints_drift_numbers() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipping: python3 is not available");
        return;
    }
    let repo = repo_root();
    let shared = ensure_ffi_library(shared_library_name());
    let output = Command::new("python3")
        .arg("-m")
        .arg("physis")
        .arg("examples/hot_sphere_2d.phys")
        .current_dir(&repo)
        .env("PYTHONPATH", repo.join("bindings/python"))
        .env("PHYSIS_LIB", &shared)
        .output()
        .expect("run the Python demo");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "python demo failed: {stderr}");
    assert!(
        stdout.contains("grid: 80 x 80 cells (0.025 m per cell)"),
        "the demo must run the coupled flow grid: {stdout}"
    );
    assert!(stdout.contains("mass drift: 0.0"), "stdout: {stdout}");
    assert!(stdout.contains("energy drift: 0.0"), "stdout: {stdout}");
    assert!(
        stdout.contains("sphere mean temperature: 598.9964179614548 K"),
        "stdout: {stdout}"
    );
    assert!(
        stdout.contains("water mean temperature: 293.15173665174956 K"),
        "stdout: {stdout}"
    );
    assert!(
        stdout.contains("max velocity: 0.0019743470570060713 m/s"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("plume cells: 48"), "stdout: {stdout}");
    assert!(stdout.contains("body traction: None"), "stdout: {stdout}");
    assert!(
        stdout.contains("operator split: momentum prediction"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("note: body `Sphere`:"), "stdout: {stdout}");
}

fn static_library_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "libphysis_ffi.a"
    } else if cfg!(target_os = "windows") {
        "physis_ffi.lib"
    } else {
        "libphysis_ffi.a"
    }
}

fn shared_library_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "libphysis_ffi.dylib"
    } else if cfg!(target_os = "windows") {
        "physis_ffi.dll"
    } else {
        "libphysis_ffi.so"
    }
}

#[test]
fn compiled_equation_fields_are_available_to_hosts() {
    let path = repo_root().join("examples/equations/oscillator.phys");
    let json = run_report(&path).unwrap();
    for expected in [
        "\"solver\": \"compiled finite volume (SSP-RK2)\"",
        "\"steps\": 1571",
        "\"displacement\": {",
        "\"speed\": {",
        "\"mean_si\": -1.000000",
    ] {
        assert!(json.contains(expected), "{json}");
    }
}
