//! The C ABI itself: plain `repr(C)` types and `extern "C"` entry points.
//!
//! The only `unsafe` in this crate lives here. Each block documents the pointer
//! contract it relies on; every pointer that crosses the boundary is checked
//! for null before it is read.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_int};
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;
use std::slice;
use std::str;
use std::time::Instant;

use physis_physir::Severity as CheckSeverity;
use physis_physir::check::check as check_items;
use physis_syntax::parse;

/// No error: the call completed and found no error-severity diagnostics.
pub const PHYSIS_OK: c_int = 0;
/// `physis_check` found at least one error-severity diagnostic.
pub const PHYSIS_ERROR_CHECK: c_int = 1;
/// The module file could not be read.
pub const PHYSIS_ERROR_IO: c_int = 2;
/// The reference solver rejected a step.
pub const PHYSIS_ERROR_SOLVER: c_int = 3;
/// The JSON buffer handed to `physis_run_file` is missing or too small.
pub const PHYSIS_ERROR_BUFFER_TOO_SMALL: c_int = 4;
/// A null or otherwise unusable pointer argument.
pub const PHYSIS_ERROR_INVALID_ARGUMENT: c_int = -1;
/// A source or path argument was not valid UTF-8.
pub const PHYSIS_ERROR_UTF8: c_int = -2;
/// A panic was caught before it could cross the FFI boundary.
pub const PHYSIS_ERROR_PANIC: c_int = -3;

/// Severity of one diagnostic, numbered to match `physis_severity` in the C
/// header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysisSeverity {
    /// The module is rejected, matching `physis check` exiting `1`.
    Error = 0,
    /// Advisory: the module is accepted and the run continues.
    Warning = 1,
}

impl From<CheckSeverity> for PhysisSeverity {
    fn from(severity: CheckSeverity) -> Self {
        match severity {
            CheckSeverity::Error => Self::Error,
            CheckSeverity::Warning => Self::Warning,
        }
    }
}

/// One diagnostic message, its severity and the 1-based source location of
/// the offending span.
///
/// `message` points at a NUL-terminated UTF-8 string owned by the surrounding
/// [`PhysisDiagnostics`]; do not free it directly.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PhysisDiagnostic {
    /// NUL-terminated message text, as `physis check` prints it after the
    /// `path:line:column: severity:` prefix.
    pub message: *mut c_char,
    /// Whether the diagnostic is an error or a warning.
    pub severity: PhysisSeverity,
    /// 1-based line of the offending span, matching `physis check`.
    pub line: usize,
    /// 1-based column of the offending span, matching `physis check`.
    pub column: usize,
}

/// A batch of diagnostics returned by [`physis_check`].
///
/// Release it with [`physis_diagnostics_free`]; the function also resets every
/// field, so a second call is harmless.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PhysisDiagnostics {
    /// Number of entries in `items`.
    pub count: usize,
    /// Heap-allocated array of `count` diagnostics, or null when `count == 0`.
    pub items: *mut PhysisDiagnostic,
    /// [`PHYSIS_OK`], [`PHYSIS_ERROR_CHECK`], or a negative error code.
    pub status: c_int,
}

impl PhysisDiagnostics {
    fn error(status: c_int) -> Self {
        Self {
            count: 0,
            items: ptr::null_mut(),
            status,
        }
    }
}

/// Returns the crate version as a static NUL-terminated string.
#[unsafe(no_mangle)]
pub extern "C" fn physis_version() -> *const c_char {
    // No allocation and no shared state; this cannot panic, but it is wrapped
    // like every other entry point so the rule holds uniformly.
    match catch_unwind(AssertUnwindSafe(|| {
        static VERSION: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
        VERSION.as_ptr().cast::<c_char>()
    })) {
        Ok(version) => version,
        Err(_) => ptr::null(),
    }
}

/// Parses and checks `source` (`len` bytes, not NUL-terminated).
///
/// Each returned [`PhysisDiagnostic`] carries the message text, severity and
/// 1-based source span that `physis check` prints.
///
/// # Safety
///
/// `source` must point to at least `len` readable bytes for the duration of the
/// call, or be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physis_check(source: *const c_char, len: usize) -> PhysisDiagnostics {
    match catch_unwind(AssertUnwindSafe(|| check_source(source, len))) {
        Ok(diagnostics) => diagnostics,
        Err(_) => PhysisDiagnostics::error(PHYSIS_ERROR_PANIC),
    }
}

fn check_source(source: *const c_char, len: usize) -> PhysisDiagnostics {
    if source.is_null() {
        return PhysisDiagnostics::error(PHYSIS_ERROR_INVALID_ARGUMENT);
    }
    if len > isize::MAX as usize {
        return PhysisDiagnostics::error(PHYSIS_ERROR_INVALID_ARGUMENT);
    }
    // SAFETY: the caller promises `len` readable bytes at `source`, which the
    // null and length checks above have validated.
    let bytes = unsafe { slice::from_raw_parts(source.cast::<u8>(), len) };
    let Ok(text) = str::from_utf8(bytes) else {
        return PhysisDiagnostics::error(PHYSIS_ERROR_UTF8);
    };
    collect_diagnostics(text)
}

/// One diagnostic before it is copied into the ABI struct.
struct Collected {
    severity: PhysisSeverity,
    line: usize,
    column: usize,
    message: String,
}

fn collect_diagnostics(source: &str) -> PhysisDiagnostics {
    let mut collected: Vec<Collected> = Vec::new();
    match parse(source) {
        Ok(items) => {
            for diagnostic in check_items(&items) {
                let (line, column) = line_column(source, diagnostic.span.start);
                collected.push(Collected {
                    severity: diagnostic.severity.into(),
                    line,
                    column,
                    message: diagnostic.message,
                });
            }
        }
        Err(errors) => {
            for error in errors {
                let (line, column) = line_column(source, error.span.start);
                collected.push(Collected {
                    severity: PhysisSeverity::Error,
                    line,
                    column,
                    message: error.message,
                });
            }
        }
    }
    into_abi(collected)
}

fn line_column(source: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(source.len());
    let mut line = 1;
    let mut column = 1;
    for (index, ch) in source.char_indices() {
        if index >= clamped {
            break;
        }
        if ch == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}

fn into_abi(collected: Vec<Collected>) -> PhysisDiagnostics {
    if collected.is_empty() {
        return PhysisDiagnostics::error(PHYSIS_OK);
    }
    let failed = collected
        .iter()
        .any(|item| item.severity == PhysisSeverity::Error);
    let items: Vec<PhysisDiagnostic> = collected
        .into_iter()
        .map(|item| PhysisDiagnostic {
            message: leak_message(&item.message),
            severity: item.severity,
            line: item.line,
            column: item.column,
        })
        .collect();
    let count = items.len();
    // A boxed slice allocates exactly `count` elements, which lets
    // `physis_diagnostics_free` rebuild it without tracking a capacity.
    let items = Box::into_raw(items.into_boxed_slice()).cast::<PhysisDiagnostic>();
    PhysisDiagnostics {
        count,
        items,
        status: if failed {
            PHYSIS_ERROR_CHECK
        } else {
            PHYSIS_OK
        },
    }
}

fn leak_message(message: &str) -> *mut c_char {
    let sanitised: String = message
        .chars()
        .map(|ch| if ch == '\0' { ' ' } else { ch })
        .collect();
    match CString::new(sanitised) {
        Ok(text) => text.into_raw(),
        // Interior NULs are already replaced, so this is unreachable.
        Err(_) => CString::default().into_raw(),
    }
}

/// Releases the diagnostics returned by [`physis_check`].
///
/// # Safety
///
/// `diagnostics` must be null or point to a writable [`PhysisDiagnostics`]
/// value returned by [`physis_check`] that has not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physis_diagnostics_free(diagnostics: *mut PhysisDiagnostics) {
    // The body only frees our own allocations, but keep the no-panic rule.
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if diagnostics.is_null() {
            return;
        }
        // SAFETY: the caller passes a live `PhysisDiagnostics` by pointer, per
        // the contract above.
        let diagnostics = unsafe { &mut *diagnostics };
        if diagnostics.items.is_null() {
            diagnostics.count = 0;
            diagnostics.status = PHYSIS_OK;
            return;
        }
        // SAFETY: `items` came from `Box::into_raw` on a slice of exactly
        // `count` elements in `into_abi`; this call recreates that owner.
        let items = unsafe {
            Box::from_raw(ptr::slice_from_raw_parts_mut(
                diagnostics.items,
                diagnostics.count,
            ))
        };
        for item in items.iter() {
            if !item.message.is_null() {
                // SAFETY: each message came from `CString::into_raw` in
                // `leak_message` and is freed exactly once here.
                drop(unsafe { CString::from_raw(item.message) });
            }
        }
        diagnostics.count = 0;
        diagnostics.items = ptr::null_mut();
        diagnostics.status = PHYSIS_OK;
    }));
}

/// Runs `path` and writes the `physis run --json` report into `json_out`.
///
/// `*json_len` is the capacity of `json_out` in bytes on entry and the required
/// size in bytes on return (both including the terminating NUL). Pass a null
/// `json_out` with `*json_len == 0` to query the size; the call then returns
/// [`PHYSIS_ERROR_BUFFER_TOO_SMALL`] without writing. A size query runs the
/// solver too. Allow room for changes in the length of `elapsed_seconds` when
/// retrying a call.
///
/// The host path always runs the reference CPU solver, because this crate does
/// not link the GPU backend. The report's `backend` field therefore reads
/// `"cpu"`, including for modules whose `physis run` default (`auto`) would
/// choose a GPU.
///
/// # Safety
///
/// A non-null `path` must point to a readable NUL-terminated string. A non-null
/// `json_len` must point to an initialised, writable `size_t`. When `json_out` is
/// non-null it must point to at least `*json_len` writable bytes disjoint from
/// `json_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physis_run_file(
    path: *const c_char,
    json_out: *mut c_char,
    json_len: *mut usize,
) -> c_int {
    match catch_unwind(AssertUnwindSafe(|| run_file_impl(path, json_out, json_len))) {
        Ok(status) => status,
        Err(_) => PHYSIS_ERROR_PANIC,
    }
}

fn run_file_impl(path: *const c_char, json_out: *mut c_char, json_len: *mut usize) -> c_int {
    if path.is_null() || json_len.is_null() {
        return PHYSIS_ERROR_INVALID_ARGUMENT;
    }
    // SAFETY: the caller promises a NUL-terminated string at `path`.
    let path = unsafe { CStr::from_ptr(path) };
    let Ok(path) = path.to_str() else {
        return PHYSIS_ERROR_UTF8;
    };
    match render_report(Path::new(path)) {
        Ok(json) => write_json(&json, json_out, json_len),
        Err(status) => status,
    }
}

/// Renders the `physis run --json` object for `path` with the whole solve
/// horizon.
fn render_report(path: &Path) -> Result<String, c_int> {
    render_report_within(path, None)
}

/// Renders the `physis run --json` object for `path`, capped at `steps` steps
/// when one is given.
///
/// This is the single entry point both `physis_run_file` and the equivalence
/// test use, so the host report and the CLI report cannot describe different
/// physics: the CLI calls the same `lower_with_grid` and `simulate::execute`
/// compiled from these sources.
fn render_report_within(path: &Path, steps: Option<u32>) -> Result<String, c_int> {
    let started = Instant::now();
    let source = fs::read_to_string(path).map_err(|err| match err.kind() {
        std::io::ErrorKind::InvalidData => PHYSIS_ERROR_UTF8,
        _ => PHYSIS_ERROR_IO,
    })?;
    let items = parse(&source).map_err(|_| PHYSIS_ERROR_CHECK)?;
    if check_items(&items)
        .iter()
        .any(|diagnostic| diagnostic.severity == CheckSeverity::Error)
    {
        return Err(PHYSIS_ERROR_CHECK);
    }
    let config = crate::lower::lower_with_grid(&items, None).map_err(|_| PHYSIS_ERROR_CHECK)?;
    let mut outcome = crate::simulate::execute(&config, steps).map_err(|_| PHYSIS_ERROR_SOLVER)?;
    outcome.elapsed = started.elapsed();
    Ok(crate::simulate::to_json(&outcome, &config))
}

fn write_json(json: &str, json_out: *mut c_char, json_len: *mut usize) -> c_int {
    let bytes = json.as_bytes();
    // SAFETY: `json_len` is checked non-null by the caller entry point.
    let capacity = unsafe { *json_len };
    let needed = bytes.len().saturating_add(1);
    if json_out.is_null() || capacity < needed {
        // SAFETY: as above; reporting the requirement is the query path.
        unsafe { *json_len = needed };
        return PHYSIS_ERROR_BUFFER_TOO_SMALL;
    }
    // SAFETY: the caller promises `capacity` writable bytes at `json_out` and
    // `capacity >= needed`, so the copy and the NUL terminator fit.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), json_out, bytes.len());
        *json_out.add(bytes.len()) = 0;
        *json_len = needed;
    }
    PHYSIS_OK
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use super::render_report_within;

    /// The only field that legitimately differs between two runs of the same
    /// physics: wall-clock time.
    const VOLATILE: &[&str] = &["elapsed_seconds"];

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crates/physis-ffi lives under the repository root")
            .to_path_buf()
    }

    fn target_dir() -> PathBuf {
        std::env::current_exe()
            .expect("test binary path")
            .parent()
            .and_then(Path::parent)
            .expect("test binary lives under target/<profile>/deps")
            .to_path_buf()
    }

    /// Builds `physis` on demand so the CLI side of the comparison is always
    /// the binary compiled from the sources in this checkout, never a
    /// previously installed one.
    fn cli_binary() -> PathBuf {
        let name = if cfg!(windows) {
            "physis.exe"
        } else {
            "physis"
        };
        let target = target_dir();
        let binary = target.join(name);
        // A binary left by another checkout can exist at the same path.
        // Let Cargo check its inputs before comparing the reports.
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
        let mut build = Command::new(cargo);
        build
            .args(["build", "-p", "physis-cli", "--target-dir"])
            .arg(target.parent().expect("target profile directory"))
            .current_dir(repo_root());
        if target.file_name().is_some_and(|name| name == "release") {
            build.arg("--release");
        }
        let status = build
            .status()
            .expect("run cargo to build the physis binary");
        assert!(status.success(), "cargo build -p physis-cli failed");
        binary
    }

    fn cli_report(path: &Path, steps: u32) -> String {
        let output = Command::new(cli_binary())
            .arg("run")
            .arg(path)
            .args(["--steps", &steps.to_string(), "--json", "--backend", "cpu"])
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

    #[test]
    fn host_report_matches_the_cli_field_by_field() {
        let path = repo_root().join("examples/hot_sphere_2d.phys");
        let host = render_report_within(&path, Some(1)).expect("the host path runs the example");
        let cli = cli_report(&path, 1);

        let mut host = fields(&host);
        let mut cli = fields(&cli);
        for volatile in VOLATILE {
            host.remove(*volatile);
            cli.remove(*volatile);
        }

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

        // The equivalence above would also hold if both sides regressed to the
        // thermal-only lowering, so pin the coupled shape explicitly.
        assert_eq!(
            host.get("backend").map(String::as_str),
            Some("\"cpu\""),
            "the host path is CPU-only and must say so"
        );
        assert_eq!(
            host.get("grid").map(String::as_str),
            Some("{\"nx\": 80, \"ny\": 80, \"dx\": 0.025}"),
            "the coupled flow grid resolves the body with 4 cells across"
        );
        assert!(
            host.contains_key("plume_cells"),
            "the coupled flow figures (plume, pressure, divergence) must be present"
        );
        assert_eq!(
            host.get("operator_split").map(String::as_str),
            Some(format!("\"{}\"", crate::simulate::FLOW_SPLIT).as_str()),
            "the coupled operator split must be reported"
        );
    }
}
