//! Execution-backend adapters.
//!
//! [`ThreadTransport`] is a real working backend (std threads, used
//! by the halo stencil runner), as is the process transport in
//! [`crate::process`] (spawned `physis-distributed-worker` processes
//! over stdin/stdout pipes; NOT MPI). The MPI entry point is a real
//! OpenMPI transport only when the `mpi` feature is enabled (then
//! [`mpi_transport`] initializes MPI via the `mpi` module and this
//! handle owns that context); without the feature it returns
//! [`DistributedError::BackendUnavailable`] with a reason instead of
//! silently degrading. The multi-GPU entry point is likewise
//! explicitly unavailable, because this crate deliberately has no
//! `wgpu` dependency (GPU adapter enumeration lives in `physis-gpu`).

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

/// MPI transport handle.
///
/// Obtain it from [`mpi_transport`]. Under the `mpi` feature the
/// handle owns the MPI context that initialized MPI (see that
/// module for the single-init lifecycle contract) and `size`/`rank`
/// are snapshots taken from `MPI_Comm_size` / `MPI_Comm_rank` on
/// `MPI_COMM_WORLD` at construction. Dropping the handle drops the
/// context, finalizing MPI when it was the last live context.
/// Without the `mpi` feature [`mpi_transport`] always fails, so no
/// genuine instance can be obtained (use the process transport in
/// [`crate::process`] instead - honest process pipes, not MPI).
#[derive(Debug)]
pub struct MpiTransport {
    /// Number of ranks in `MPI_COMM_WORLD` at construction.
    pub size: usize,
    /// This process's rank at construction.
    pub rank: usize,
    #[cfg(feature = "mpi")]
    context: crate::mpi::MpiContext,
}

impl Transport for MpiTransport {
    fn name(&self) -> &str {
        "mpi"
    }
    fn ranks(&self) -> usize {
        self.size
    }
}

impl MpiTransport {
    /// The owning MPI context (only with the `mpi` feature).
    #[cfg(feature = "mpi")]
    pub fn context(&self) -> &crate::mpi::MpiContext {
        &self.context
    }

    /// Explicitly release the owning MPI context; finalizes MPI if
    /// this was the last live context (only with the `mpi` feature).
    #[cfg(feature = "mpi")]
    pub fn shutdown(self) {
        let Self { context, .. } = self;
        context.shutdown();
    }
}

/// Request an MPI transport.
///
/// With the `mpi` feature: initializes MPI (once per process, via
/// the `mpi` module context), snapshots size/rank, and returns a
/// handle owning the context. Without the feature: always fails
/// with [`DistributedError::BackendUnavailable`], pointing users at
/// ThreadTransport, the process transport in [`crate::process`]
/// (`run_parallel_stencil_process` over pipes to spawned
/// physis-distributed-worker binaries), or the launched process
/// workers in physis-discir instead of pretending to work.
#[cfg(feature = "mpi")]
pub fn mpi_transport() -> Result<MpiTransport, DistributedError> {
    let context = crate::mpi::MpiContext::init()?;
    let size = context.size()?;
    let rank = context.rank()?;
    if size < 1 {
        return Err(DistributedError::WorkerFailed(format!(
            "MPI_Comm_size returned {size}; expected at least 1"
        )));
    }
    if rank < 0 || rank >= size {
        return Err(DistributedError::WorkerFailed(format!(
            "MPI_Comm_rank returned {rank}; expected a rank in 0..{size}"
        )));
    }
    Ok(MpiTransport {
        size: size as usize,
        rank: rank as usize,
        context,
    })
}

/// Request an MPI transport (feature `mpi` disabled: unavailable).
#[cfg(not(feature = "mpi"))]
pub fn mpi_transport() -> Result<MpiTransport, DistributedError> {
    Err(DistributedError::BackendUnavailable { backend: "mpi".to_string(), reason: "no MPI library is linked in this workspace (build with --features mpi to link the system OpenMPI); use ThreadTransport (std threads), the process transport crate::process::run_parallel_stencil_process (process pipes to physis-distributed-worker, not MPI), or the process workers in physis-discir".to_string() })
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
    #[cfg(not(feature = "mpi"))]
    fn mpi_transport_is_explicitly_unavailable() {
        match mpi_transport() {
            Err(DistributedError::BackendUnavailable { backend, reason }) => {
                assert_eq!(backend, "mpi");
                assert!(reason.contains("no MPI library is linked"));
                assert!(reason.contains("run_parallel_stencil_process"));
            }
            other => panic!("expected BackendUnavailable, got {other:?}"),
        }
    }
    #[test]
    #[cfg(feature = "mpi")]
    fn mpi_transport_reports_snapshot() {
        // Singleton MPI (no mpirun needed): cargo test outside
        // mpirun still runs MPI_Init in-process with size 1.
        let transport = mpi_transport().unwrap();
        assert!(transport.size >= 1);
        assert!(transport.rank < transport.size);
        assert_eq!(transport.name(), "mpi");
        assert_eq!(transport.ranks(), transport.size);
        assert!(transport.context().rank().unwrap() >= 0);
        transport.shutdown();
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
