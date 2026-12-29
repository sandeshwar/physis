//! Link the system OpenMPI library when (and only when) the `mpi`
//! feature is enabled.
//!
//! The library is looked up under `$MPI_HOME` when that environment
//! variable is set, otherwise under `/opt/homebrew` (the Homebrew
//! OpenMPI prefix on this machine: `lib/libmpi.dylib`). With the
//! feature off this script emits nothing and the crate links no MPI
//! library at all, keeping the default build std-only.

use std::path::Path;

fn main() {
    println!("cargo:rerun-if-env-changed=MPI_HOME");
    if std::env::var_os("CARGO_FEATURE_MPI").is_none() {
        return;
    }
    let prefix = std::env::var("MPI_HOME").unwrap_or_else(|_| "/opt/homebrew".to_string());
    let lib_dir = Path::new(&prefix).join("lib");
    let dylib = lib_dir.join("libmpi.dylib");
    let so = lib_dir.join("libmpi.so");
    if !dylib.exists() && !so.exists() {
        panic!(
            "physis-distributed: `mpi` feature requested but OpenMPI libmpi was not found in {prefix} (looked for {} and {}); install OpenMPI there or set MPI_HOME to an OpenMPI prefix",
            dylib.display(),
            so.display()
        );
    }
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=mpi");
}
