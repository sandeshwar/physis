//! Execution-backend adapters.
//!
//! [`ThreadTransport`] is a real working backend (std threads, used
//! by the halo stencil runner). The MPI and multi-GPU entry points
//! are *explicitly unavailable*: they return
//! [`DistributedError::BackendUnavailable`] with a reason instead of
//! silently degrading, because no MPI library is linked in this
//! workspace and this crate deliberately has no `wgpu` dependency
//! (GPU adapter enumeration lives in `physis-gpu`).

use crate::DistributedError;

/// A transport that can report how many ranks it provides.
pub trait Transport {
    fn name(&self) -> &str;
    fn ranks(&self) -> usize;
}

/// Std-threads transport with `ranks` workers.
/// Each rank maps to one scoped thread in halo::run_parallel_stencil.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadTransport {
    pub ranks: usize,
}

impl ThreadTransport {
    pub fn new(ranks: usize) -> Result<Self, DistributedError> {
        if ranks == 0 {
            return Err(DistributedError::InvalidInput(
                "ranks must be at least 1".to_string(),
            ));
        }
        Ok(Self { ranks })
    }
}

impl Transport for ThreadTransport {
    fn name(&self) -> &str {
        "std-threads"
    }
    fn ranks(&self) -> usize {
        self.ranks
    }
}

/// MPI transport handle. Unobtainable in this workspace: see
/// mpi_transport, which always returns BackendUnavailable.
#[derive(Debug)]
pub struct MpiTransport;

/// Request an MPI transport. Always fails in this workspace because
/// no MPI library is linked; point users at ThreadTransport or the
/// launched process workers in physis-discir instead.
pub fn mpi_transport() -> Result<MpiTransport, DistributedError> {
    Err(DistributedError::BackendUnavailable { backend: "mpi".to_string(), reason: "no MPI library is linked in this workspace; use ThreadTransport (std threads) or the process workers in physis-discir".to_string() })
}

/// A request for a number of GPU adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiGpuRequest {
    pub requested: usize,
}

impl MultiGpuRequest {
    pub fn new(requested: usize) -> Self {
        Self { requested }
    }
}

/// Select `requested` GPU adapter indices.
///
/// Without a wgpu dependency here, GPU adapter enumeration lives in
/// physis-gpu. Honest behaviour: requested == 0 is InvalidInput,
/// requested == 1 yields the single default adapter [0], and
/// requested > 1 is BackendUnavailable (multi-GPU is not supported
/// by the wgpu adapter layer yet).
pub fn select_gpu_adapters(requested: usize) -> Result<Vec<usize>, DistributedError> {
    match requested {
        0 => Err(DistributedError::InvalidInput("requested GPU adapter count must be at least 1".to_string())),
        1 => Ok(vec![0]),
        _ => Err(DistributedError::BackendUnavailable { backend: "multi-gpu".to_string(), reason: "multi-GPU not supported by the wgpu adapter layer yet; GPU adapter enumeration lives in physis-gpu".to_string() }),
    }
}

/// Convenience wrapper taking a MultiGpuRequest.
pub fn select_gpu_adapters_for_request(
    request: &MultiGpuRequest,
) -> Result<Vec<usize>, DistributedError> {
    select_gpu_adapters(request.requested)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn thread_transport_reports_name_and_ranks() {
        let transport = ThreadTransport::new(4).unwrap();
        assert_eq!(transport.name(), "std-threads");
        assert_eq!(transport.ranks(), 4);
        assert!(matches!(
            ThreadTransport::new(0),
            Err(DistributedError::InvalidInput(_))
        ));
    }
    #[test]
    fn mpi_transport_is_explicitly_unavailable() {
        match mpi_transport() {
            Err(DistributedError::BackendUnavailable { backend, reason }) => {
                assert_eq!(backend, "mpi");
                assert!(reason.contains("no MPI library is linked"));
            }
            other => panic!("expected BackendUnavailable, got {other:?}"),
        }
    }
    #[test]
    fn gpu_adapter_selection_is_honest() {
        assert!(matches!(
            select_gpu_adapters(0),
            Err(DistributedError::InvalidInput(_))
        ));
        assert_eq!(select_gpu_adapters(1).unwrap(), vec![0]);
        assert!(matches!(
            select_gpu_adapters(2),
            Err(DistributedError::BackendUnavailable { .. })
        ));
        assert_eq!(
            select_gpu_adapters_for_request(&MultiGpuRequest::new(1)).unwrap(),
            vec![0]
        );
    }
}
