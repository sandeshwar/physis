//! Minimal, feature-gated OpenMPI bindings (`mpi` feature only).
//!
//! This is the one module in `physis-distributed` allowed to use
//! `unsafe` (crate-level `unsafe_code = "deny"`, allowed here): a
//! thin hand-written FFI over the system OpenMPI (`libmpi`, linked by
//! `build.rs` from `/opt/homebrew` or `$MPI_HOME`) covering exactly
//! what the 1D halo exchange needs - `MPI_Init` / `MPI_Finalize`,
//! `MPI_Comm_size` / `MPI_Comm_rank` on `MPI_COMM_WORLD`, and
//! `MPI_Sendrecv` for `f64` buffers. No extra crates are used.
//!
//! Handles follow the OpenMPI headers (`mpi.h` in OpenMPI 5.x):
//!
//! - `MPI_Comm` is `struct ompi_communicator_t *` and `MPI_Datatype`
//!   is `struct ompi_datatype_t *`, so both are represented here as
//!   `*mut c_void`. The predefined handles are macros over the
//!   address of an extern variable: `MPI_COMM_WORLD` is
//!   `(MPI_Comm)&ompi_mpi_comm_world` and `MPI_DOUBLE` is
//!   `(MPI_Datatype)&ompi_mpi_double` (`struct ompi_predefined_*_t`),
//!   so the FFI declares those extern statics and passes their
//!   addresses - never a fabricated null handle.
//! - `MPI_STATUS_IGNORE` is `((MPI_Status *)0)` in OpenMPI, but
//!   instead of relying on the ignore path each `MPI_Sendrecv` call
//!   passes a pointer to a real, zeroed, oversized status buffer
//!   whose contents are then discarded. A real status object is
//!   valid for every MPI implementation and cannot be written
//!   through a null or undersized pointer.
//!
//! # Lifecycle contract (single-init, single-threaded MPI calls)
//!
//! MPI allows `MPI_Init` only once per process. [`MpiContext::init`]
//! enforces that with a [`Once`] plus an atomic reference count:
//! every successful `init` increments the count and dropping a
//! context (or calling [`MpiContext::shutdown`]) decrements it;
//! `MPI_Finalize` runs when the last handle goes away. After
//! finalization the process cannot be re-initialized - `init` then
//! returns [`DistributedError::WorkerFailed`] - so a process using
//! this module should initialize once, do its exchanges, shut down,
//! and exit. Interleaving `init`/`shutdown` concurrently from
//! several threads is unsupported; serialize lifecycle calls, and
//! serialize the MPI calls themselves (the default MPI thread level
//! `MPI_THREAD_SINGLE` makes no concurrent-call promise).
#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};

use crate::DistributedError;

/// `MPI_Comm` in OpenMPI is `struct ompi_communicator_t *`; the
/// actual handle value is only ever passed through to libmpi.
type MpiComm = *mut c_void;
/// `MPI_Datatype` in OpenMPI is `struct ompi_datatype_t *`.
type MpiDatatype = *mut c_void;

/// Stand-in for OpenMPI's `struct ompi_predefined_communicator_t` /
/// `ompi_predefined_datatype_t` globals. Only their addresses are
/// ever taken (that address *is* the predefined handle); the Rust
/// type is never constructed or dereferenced.
#[allow(dead_code)]
#[repr(C)]
struct OpaquePredefined {
    _private: [u8; 0],
}

/// Every `MPI_Sendrecv` gets a pointer to one of these. The public
/// fields mirror `struct ompi_status_public_t` in `mpi.h`
/// (`MPI_SOURCE`, `MPI_TAG`, `MPI_ERROR`, `_cancelled`, `_ucount`);
/// trailing reserved words make the buffer deliberately oversized
/// so libmpi writing its public status can never overrun it. The
/// contents are discarded by the caller.
#[allow(dead_code)]
#[repr(C)]
struct MpiStatus {
    mpi_source: c_int,
    mpi_tag: c_int,
    mpi_error: c_int,
    mpi_cancelled: c_int,
    mpi_ucount: usize,
    _reserved: [usize; 4],
}

impl MpiStatus {
    fn zeroed() -> Self {
        Self {
            mpi_source: 0,
            mpi_tag: 0,
            mpi_error: 0,
            mpi_cancelled: 0,
            mpi_ucount: 0,
            _reserved: [0; 4],
        }
    }
}

unsafe extern "C" {
    // Predefined-handle globals; MPI_COMM_WORLD / MPI_DOUBLE are
    // defined in mpi.h as the address of each of these.
    static ompi_mpi_comm_world: OpaquePredefined;
    static ompi_mpi_double: OpaquePredefined;

    fn MPI_Init(argc: *mut c_int, argv: *mut *mut *mut c_char) -> c_int;
    fn MPI_Finalize() -> c_int;
    fn MPI_Comm_size(comm: MpiComm, size: *mut c_int) -> c_int;
    fn MPI_Comm_rank(comm: MpiComm, rank: *mut c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn MPI_Sendrecv(
        sendbuf: *const c_void,
        sendcount: c_int,
        sendtype: MpiDatatype,
        dest: c_int,
        sendtag: c_int,
        recvbuf: *mut c_void,
        recvcount: c_int,
        recvtype: MpiDatatype,
        source: c_int,
        recvtag: c_int,
        comm: MpiComm,
        status: *mut MpiStatus,
    ) -> c_int;
}

/// `MPI_COMM_WORLD` as the FFI handle: `&ompi_mpi_comm_world`.
///
/// # Safety
/// The returned pointer is the address of a libmpi-owned global;
/// it is only passed straight back into libmpi calls and is never
/// dereferenced or freed by Rust code.
unsafe fn comm_world() -> MpiComm {
    ptr::addr_of!(ompi_mpi_comm_world) as *mut c_void
}

/// `MPI_DOUBLE` as the FFI handle: `&ompi_mpi_double`.
///
/// # Safety
/// Same contract as [`comm_world`].
unsafe fn mpi_double() -> MpiDatatype {
    ptr::addr_of!(ompi_mpi_double) as *mut c_void
}

/// Tags for the two halves of [`MpiContext::halo_exchange_1d`].
///
/// The exchange is two pairwise swaps: with the previous neighbour
/// (send our first cell, receive their last) and with the next
/// neighbour (send our last cell, receive their first). Counterpart
/// calls on the two ranks must agree on tags, and with the
/// single-tag public [`MpiContext::sendrecv`] the two halves would
/// be indistinguishable when size == 2 (previous == next), so the
/// halo exchange uses distinct send/recv tags internally:
/// first-to-previous travels under `TAG_FIRST_TO_PREV` and
/// last-to-next under `TAG_LAST_TO_NEXT`, each direction matching
/// the counterpart call's receive tag.
const TAG_FIRST_TO_PREV: c_int = 1000;
const TAG_LAST_TO_NEXT: c_int = 1001;

static MPI_INIT_ONCE: Once = Once::new();
static MPI_INIT_RC: AtomicI32 = AtomicI32::new(0);
static MPI_REFCOUNT: AtomicUsize = AtomicUsize::new(0);
static MPI_FINALIZED: AtomicBool = AtomicBool::new(false);

fn mpi_failed(operation: &str, rc: c_int) -> DistributedError {
    DistributedError::WorkerFailed(format!("{operation} failed with MPI error code {rc}"))
}

fn check_tag(tag: c_int, what: &str) -> Result<(), DistributedError> {
    // The MPI standard guarantees tag support for 0..=32767.
    if !(0..=32767).contains(&tag) {
        return Err(DistributedError::InvalidInput(format!(
            "{what} tag {tag} out of range 0..=32767"
        )));
    }
    Ok(())
}

/// Guard handle for the process-wide MPI environment.
///
/// Obtained from [`MpiContext::init`]; see the module docs for the
/// single-init lifecycle contract. Dropping the last live context
/// calls `MPI_Finalize`; [`MpiContext::shutdown`] is the explicit
/// consuming spelling of dropping one handle.
#[derive(Debug)]
pub struct MpiContext {
    _private: PhantomData<()>,
}

impl MpiContext {
    /// Initialize MPI (`MPI_Init`) if this process has not already,
    /// and return a handle owning one reference to the environment.
    ///
    /// Subsequent calls in the same process return further handles
    /// without calling `MPI_Init` again. Returns
    /// [`DistributedError::WorkerFailed`] if `MPI_Init` failed, or
    /// if MPI was already finalized (MPI cannot be re-initialized
    /// so the process must exit after shutdown).
    pub fn init() -> Result<Self, DistributedError> {
        if MPI_FINALIZED.load(Ordering::SeqCst) {
            return Err(DistributedError::WorkerFailed(
                "MPI already finalized in this process; MPI_Init may only be called once, so create contexts before shutdown and exit after it"
                    .to_string(),
            ));
        }
        MPI_INIT_ONCE.call_once(|| {
            // SAFETY: null argc/argv is the documented way to let
            // MPI take the process arguments untouched.
            let rc = unsafe { MPI_Init(ptr::null_mut(), ptr::null_mut()) };
            MPI_INIT_RC.store(rc, Ordering::SeqCst);
        });
        let rc = MPI_INIT_RC.load(Ordering::SeqCst);
        if rc != 0 {
            return Err(mpi_failed("MPI_Init", rc));
        }
        if MPI_FINALIZED.load(Ordering::SeqCst) {
            return Err(DistributedError::WorkerFailed(
                "MPI already finalized in this process; MPI_Init may only be called once, so create contexts before shutdown and exit after it"
                    .to_string(),
            ));
        }
        MPI_REFCOUNT.fetch_add(1, Ordering::SeqCst);
        Ok(Self {
            _private: PhantomData,
        })
    }

    /// Explicitly release this handle. If it was the last live
    /// context, `MPI_Finalize` runs now; otherwise finalization is
    /// deferred until the last handle is dropped or shut down.
    /// Equivalent to dropping `self`, spelled out for call sites
    /// that want the intent visible.
    pub fn shutdown(self) {
        drop(self);
    }

    /// Number of ranks in `MPI_COMM_WORLD` (`MPI_Comm_size`).
    pub fn size(&self) -> Result<i32, DistributedError> {
        let mut size: c_int = 0;
        // SAFETY: comm_world() is the MPI_COMM_WORLD handle and
        // `size` is a valid out-pointer for the duration of the call.
        let rc = unsafe { MPI_Comm_size(comm_world(), &mut size) };
        if rc != 0 {
            return Err(mpi_failed("MPI_Comm_size", rc));
        }
        Ok(size)
    }

    /// This process's rank in `MPI_COMM_WORLD` (`MPI_Comm_rank`).
    pub fn rank(&self) -> Result<i32, DistributedError> {
        let mut rank: c_int = 0;
        // SAFETY: as in `size`.
        let rc = unsafe { MPI_Comm_rank(comm_world(), &mut rank) };
        if rc != 0 {
            return Err(mpi_failed("MPI_Comm_rank", rc));
        }
        Ok(rank)
    }

    /// Blocking send/receive of `f64` buffers (`MPI_Sendrecv`) with
    /// one tag used for both sending and receiving: sends `send` to
    /// `dest`, receives into `recv` from `source`, both under `tag`.
    ///
    /// `send` and `recv` cannot alias in safe Rust (one is a shared
    /// slice, the other mutable) and `MPI_Sendrecv` requires distinct
    /// buffers, so that precondition holds by construction. A
    /// nonzero MPI return code maps to
    /// [`DistributedError::WorkerFailed`] carrying the code; an
    /// out-of-range tag or a buffer longer than `i32::MAX` is
    /// [`DistributedError::InvalidInput`].
    pub fn sendrecv(
        &self,
        send: &[f64],
        dest: i32,
        recv: &mut [f64],
        source: i32,
        tag: i32,
    ) -> Result<(), DistributedError> {
        self.sendrecv_tagged(send, dest, tag, recv, source, tag)
    }

    /// `MPI_Sendrecv` with independent send/receive tags; the
    /// counterpart-matching primitive behind
    /// [`MpiContext::halo_exchange_1d`].
    #[allow(clippy::too_many_arguments)]
    fn sendrecv_tagged(
        &self,
        send: &[f64],
        dest: i32,
        sendtag: i32,
        recv: &mut [f64],
        source: i32,
        recvtag: i32,
    ) -> Result<(), DistributedError> {
        check_tag(sendtag, "send")?;
        check_tag(recvtag, "receive")?;
        let send_count = c_int::try_from(send.len()).map_err(|_| {
            DistributedError::InvalidInput(format!(
                "send buffer of {} f64 exceeds MPI count range",
                send.len()
            ))
        })?;
        let recv_count = c_int::try_from(recv.len()).map_err(|_| {
            DistributedError::InvalidInput(format!(
                "receive buffer of {} f64 exceeds MPI count range",
                recv.len()
            ))
        })?;
        let mut status = MpiStatus::zeroed();
        // SAFETY: comm_world()/mpi_double() are the predefined
        // handles; both slices live for the whole blocking call and
        // are non-overlapping (shared vs mutable borrow); counts
        // were just checked to fit c_int; `status` is a valid
        // oversized MPI_Status buffer (never null). The call blocks
        // until the transfer completes, so the buffers cannot be
        // mutated or dropped underneath libmpi.
        let rc = unsafe {
            MPI_Sendrecv(
                send.as_ptr().cast::<c_void>(),
                send_count,
                mpi_double(),
                dest,
                sendtag,
                recv.as_mut_ptr().cast::<c_void>(),
                recv_count,
                mpi_double(),
                source,
                recvtag,
                comm_world(),
                &mut status,
            )
        };
        if rc != 0 {
            return Err(mpi_failed("MPI_Sendrecv", rc));
        }
        Ok(())
    }

    /// Periodic one-cell halo values for a local chunk.
    ///
    /// Returns `(left, right)`: the last cell of the previous rank
    /// in the ring and the first cell of the next rank, exchanged
    /// with `MPI_Sendrecv` under distinct tags (see the tag
    /// constants). Neighbours wrap periodically: previous is
    /// `(rank - 1 + size) % size`, next is `(rank + 1) % size`.
    /// With a single rank there is no communication and the halos
    /// are this chunk's own opposite edges, `(chunk.last(),
    /// chunk.first())`, matching the serial periodic definition.
    ///
    /// Errors: [`DistributedError::InvalidInput`] for an empty
    /// chunk; [`DistributedError::WorkerFailed`] if a size/rank
    /// query or an exchange fails.
    pub fn halo_exchange_1d(&self, chunk: &[f64]) -> Result<(f64, f64), DistributedError> {
        if chunk.is_empty() {
            return Err(DistributedError::InvalidInput(
                "halo_exchange_1d: chunk must not be empty".to_string(),
            ));
        }
        let size = self.size()?;
        let rank = self.rank()?;
        if size < 1 {
            return Err(DistributedError::WorkerFailed(format!(
                "MPI_Comm_size returned {size}; expected at least 1"
            )));
        }
        if !(0..size).contains(&rank) {
            return Err(DistributedError::WorkerFailed(format!(
                "MPI_Comm_rank returned {rank}; expected a rank in 0..{size}"
            )));
        }
        if size == 1 {
            return Ok((chunk[chunk.len() - 1], chunk[0]));
        }
        let prev = (rank - 1 + size) % size;
        let next = (rank + 1) % size;
        let first = chunk[0];
        let last = chunk[chunk.len() - 1];
        let mut left_halo = [0.0f64; 1];
        let mut right_halo = [0.0f64; 1];
        // Two pairwise swaps. The "to previous" call (send our
        // first cell, receive their last) is matched by the
        // previous rank's "to next" call, and vice versa - see
        // the tag constants. If every rank ran "to previous"
        // first, the ring would deadlock with blocking Sendrecv:
        // each rank waits for a receive whose counterpart send is
        // the other rank's second call, which nobody reaches.
        // Odd/even ordering (even ranks: previous first; odd
        // ranks: next first) breaks the cycle, the standard
        // red-black ordering for blocking ring exchanges; it also
        // works for size == 2, where previous == next and the
        // distinct tags keep the two directions apart.
        if rank % 2 == 0 {
            self.sendrecv_tagged(
                &[first],
                prev,
                TAG_FIRST_TO_PREV,
                &mut left_halo,
                prev,
                TAG_LAST_TO_NEXT,
            )?;
            self.sendrecv_tagged(
                &[last],
                next,
                TAG_LAST_TO_NEXT,
                &mut right_halo,
                next,
                TAG_FIRST_TO_PREV,
            )?;
        } else {
            self.sendrecv_tagged(
                &[last],
                next,
                TAG_LAST_TO_NEXT,
                &mut right_halo,
                next,
                TAG_FIRST_TO_PREV,
            )?;
            self.sendrecv_tagged(
                &[first],
                prev,
                TAG_FIRST_TO_PREV,
                &mut left_halo,
                prev,
                TAG_LAST_TO_NEXT,
            )?;
        }
        Ok((left_halo[0], right_halo[0]))
    }
}

impl Drop for MpiContext {
    fn drop(&mut self) {
        if MPI_REFCOUNT.fetch_sub(1, Ordering::SeqCst) == 1 {
            MPI_FINALIZED.store(true, Ordering::SeqCst);
            // SAFETY: this was the last live context (refcount went
            // 1 -> 0), so MPI_Finalize is called exactly once, by
            // the dropping thread, after MPI_Init succeeded - a
            // context only exists if init() returned Ok.
            let rc = unsafe { MPI_Finalize() };
            if rc != 0 {
                // Drop cannot return the error; surface it on
                // stderr rather than swallowing it silently.
                eprintln!("physis-distributed: MPI_Finalize failed with MPI error code {rc}");
            }
        }
    }
}
