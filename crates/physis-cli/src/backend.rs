//! Backend selection for `physis run`.
//!
//! `auto` prefers the GPU when an adapter exists and falls back to the CPU with
//! a printed note otherwise. An explicit `gpu` never falls back: without an
//! adapter it fails, and the caller exits 3 so a script cannot mistake a silent
//! CPU run for a GPU one.

use std::fmt;

use physis_gpu::{Device, GpuError};

/// The backend asked for on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum BackendRequest {
    /// Use the GPU when one is available, otherwise the CPU.
    Auto,
    /// Use the CPU finite-volume solver.
    Cpu,
    /// Require the GPU; fail when no adapter exists.
    Gpu,
}

/// What a request resolved to.
pub enum Resolution {
    /// The CPU path, with an optional note explaining a fallback.
    Cpu {
        /// Printed when the request fell back from the GPU.
        note: Option<String>,
    },
    /// The GPU path, with the acquired device.
    Gpu(Box<Device>),
}

impl fmt::Debug for Resolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu { .. } => write!(f, "Cpu"),
            Self::Gpu(device) => write!(f, "Gpu({})", device.info()),
        }
    }
}

/// Resolves `request` against an adapter lookup.
///
/// `acquire` is only called when the GPU is a possibility, so `--backend cpu`
/// never touches the graphics stack.
///
/// # Errors
///
/// Returns the message for an explicit `gpu` request without an adapter.
pub fn resolve(
    request: BackendRequest,
    acquire: impl FnOnce() -> Result<Device, GpuError>,
) -> Result<Resolution, String> {
    match request {
        BackendRequest::Cpu => Ok(Resolution::Cpu { note: None }),
        BackendRequest::Gpu => acquire()
            .map(Box::new)
            .map(Resolution::Gpu)
            .map_err(|error| {
                format!(
                    "--backend gpu was requested but no usable GPU adapter is available ({error})"
                )
            }),
        BackendRequest::Auto => match acquire() {
            Ok(device) => Ok(Resolution::Gpu(Box::new(device))),
            Err(error) => Ok(Resolution::Cpu {
                note: Some(format!(
                    "no GPU adapter is available ({error}); falling back to the CPU backend \
                     (pass --backend gpu to make this an error)"
                )),
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{BackendRequest, Resolution, resolve};

    #[test]
    fn auto_falls_back_with_a_visible_note() {
        let resolution = resolve(BackendRequest::Auto, || {
            Err(physis_gpu::GpuError::NoAdapter("test".to_owned()))
        })
        .expect("auto never fails");
        match resolution {
            Resolution::Cpu { note: Some(note) } => {
                assert!(note.contains("no GPU adapter is available"), "{note}");
                assert!(note.contains("falling back to the CPU backend"), "{note}");
            }
            other => panic!("auto should fall back to the CPU, got {other:?}"),
        }
    }

    #[test]
    fn explicit_gpu_reports_the_missing_adapter() {
        let error = match resolve(BackendRequest::Gpu, || {
            Err(physis_gpu::GpuError::NoAdapter("test".to_owned()))
        }) {
            Ok(resolution) => panic!("explicit gpu must not fall back, got {resolution:?}"),
            Err(error) => error,
        };
        assert!(error.contains("--backend gpu"), "{error}");
        assert!(error.contains("no usable GPU adapter"), "{error}");
    }

    #[test]
    fn cpu_never_touches_the_graphics_stack() {
        let resolution = resolve(BackendRequest::Cpu, || {
            panic!("cpu must not acquire an adapter")
        })
        .expect("cpu always resolves");
        assert!(matches!(resolution, Resolution::Cpu { note: None }));
    }
}
