//! Link the system HDF5 C library when the `hdf5` feature is enabled.
//!
//! This script does nothing unless Cargo sets `CARGO_FEATURE_HDF5`
//! (i.e. the crate was built with `--features hdf5`). When the
//! feature is on it points the linker at the HDF5 library under
//! `$HDF5_DIR/lib` when `HDF5_DIR` is set and non-empty, and at
//! `/opt/homebrew/lib` otherwise (the Homebrew prefix on macOS).
//! No C header is needed at build time: `src/hdf5_link.rs` declares
//! the handful of HDF5 entry points it calls.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=HDF5_DIR");
    if env::var_os("CARGO_FEATURE_HDF5").is_none() {
        return;
    }
    let prefix = env::var_os("HDF5_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/opt/homebrew"));
    let lib = prefix.join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=hdf5");
}
