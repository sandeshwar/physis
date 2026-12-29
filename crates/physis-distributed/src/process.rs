//! Process transport over OS pipes: spawned worker processes, NOT MPI.
//!
//! Honest naming: this module is a *process* transport, not an MPI
//! transport. No MPI library is linked anywhere in this workspace
//! (checked: no mpi.h under /opt/homebrew/include at implementation
//! time). Instead, the parent spawns one child copy of the
//! physis-distributed-worker binary per rank and talks to it over its
//! stdin/stdout pipes. That gives real OS process isolation and
//! realism similar in spirit to a launched MPI job, without claiming
//! MPI semantics (no MPI_Comm, no message tags, no collective ops).
//!
//! Protocol (line-based, flush after every message):
//!
//! - Parent: GRID <global_len> <rank> <ranks> <steps>
//!   Worker: INIT <start> <end> (the Decomposition1d range for rank)
//! - Parent: VALUES <v0> <v1> ... (this rank chunk, local_len values)
//!   Worker: READY <local_len>
//! - Per step, parent orchestrates the halo exchange: it computes the
//!   one-cell halos for every rank from the previous-step snapshot
//!   (periodic wrap: rank 0 takes its left halo from the last rank and
//!   its right halo from rank 1, etc.; with one rank both halos come
//!   from its own opposite edges), then sends each worker:
//!   STEP <left_halo> <right_halo>
//!   Worker: VALUES <new v0> <new v1> ... (chunk after one step)
//! - Parent: QUIT; worker exits.
//!
//! Values are formatted with {:.17e} (18 significant decimal digits),
//! which round-trips every finite binary64 value exactly, so the
//! bitwise-equality guarantee below does not depend on Display
//! shortest-form behaviour.
//!
//! Stencil: a closure cannot be serialized to another process, so the
//! worker implements one FIXED diffusion stencil, documented here and
//! in the worker binary: next = 0.25 * (left + right) + 0.5 * center
//! (equivalently 0.25*left + 0.5*center + 0.25*right mathematically;
//! the parenthesized form is used so arithmetic order matches the
//! diffusion closure in halo.rs tests bit for bit). For interior
//! cells left/right are the neighbouring cells in the worker chunk;
//! for edge cells they are the parent-supplied halos.
//!
//! Worker binary location (documented fragility): locating a sibling
//! binary built by Cargo is inherently fragile. Search order:
//! 1. PHYSI_DIST_WORKER env var (exact spelling), then its alias
//!    PHYSIS_DIST_WORKER, if set (used verbatim; spawn failure then
//!    surfaces as WorkerFailed).
//! 2. Sibling of the current executable (current_exe dir join
//!    physis-distributed-worker).
//! 3. Parent of that sibling dir join the binary name (Cargo test
//!    executables live in target/debug/deps/, binaries in
//!    target/debug/), and that parent's debug/ subdir.
//! 4. Compile-time fallback: CARGO_MANIFEST_DIR/../../target/debug/
//!    physis-distributed-worker via the env! macro.
//!    If none exists, the compile-time candidate is returned and spawn
//!    fails with WorkerFailed naming it. Set PHYSI_DIST_WORKER in
//!    non-Cargo layouts. Note: `cargo test` alone builds a libtest-
//!    harness copy of the worker bin under target/debug/deps/ (its main
//!    is the test harness, not spawnable as a worker) and does not place
//!    the real binary at target/debug/physis-distributed-worker, so the
//!    unit tests call a test-only helper that runs
//!    `cargo build --bin physis-distributed-worker` on demand when the
//!    located path does not exist yet.
//!
//! steps == 0 returns the input unchanged without spawning (matching
//! halo::run_parallel_stencil). ranks == 1 still spawns one worker,
//! so process scaling measurements are honest at every rank count.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::DistributedError;
use crate::halo::Decomposition1d;

#[cfg(windows)]
const WORKER_BINARY_NAME: &str = "physis-distributed-worker.exe";
#[cfg(not(windows))]
const WORKER_BINARY_NAME: &str = "physis-distributed-worker";

fn worker_failed(rank: usize, msg: impl std::fmt::Display) -> DistributedError {
    DistributedError::WorkerFailed(format!("rank {rank}: {msg}"))
}

/// Format a VALUES line. Values use {:.17e} for exact round-trip.
fn format_values_line(prefix: &str, values: &[f64]) -> String {
    let mut line = String::from(prefix);
    for value in values {
        line.push_str(&format!(" {value:.17e}"));
    }
    line
}

/// Spawn one worker process from binary with piped stdin/stdout.
///
/// Spawn failure (missing binary, not executable) is WorkerFailed.
/// This crate-internal seam exists so tests can exercise the failure
/// path directly with a nonexistent path instead of mutating process
/// environment variables, which would race across parallel tests.
pub(crate) fn spawn_with_binary(binary: &Path) -> Result<Child, DistributedError> {
    Command::new(binary)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|err| {
            DistributedError::WorkerFailed(format!(
                "failed to spawn worker binary {}: {err}",
                binary.display()
            ))
        })
}

/// Locate the physis-distributed-worker binary. See module docs for
/// the search order and fragility notes.
pub(crate) fn locate_worker_binary() -> PathBuf {
    if let Some(path) = std::env::var_os("PHYSI_DIST_WORKER") {
        return PathBuf::from(path);
    }
    if let Some(path) = std::env::var_os("PHYSIS_DIST_WORKER") {
        return PathBuf::from(path);
    }
    let compile_time = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/debug")
        .join(WORKER_BINARY_NAME);
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(WORKER_BINARY_NAME));
        if let Some(parent) = dir.parent() {
            candidates.push(parent.join(WORKER_BINARY_NAME));
            candidates.push(parent.join("debug").join(WORKER_BINARY_NAME));
        }
    }
    candidates.push(compile_time.clone());
    for candidate in &candidates {
        if candidate.is_file() {
            return candidate.clone();
        }
    }
    compile_time
}

#[cfg(test)]
pub(crate) fn ensure_worker_binary_built_for_test() {
    if locate_worker_binary().is_file() {
        return;
    }
    static BUILD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = BUILD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if locate_worker_binary().is_file() {
        return;
    }
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let status = Command::new(&cargo)
        .args([
            "build",
            "-p",
            "physis-distributed",
            "--bin",
            "physis-distributed-worker",
            "--manifest-path",
        ])
        .arg(&manifest)
        .status()
        .expect("failed to run cargo build for worker binary");
    assert!(
        status.success(),
        "cargo build for physis-distributed-worker failed: {status}"
    );
    assert!(
        locate_worker_binary().is_file(),
        "worker binary still not found at {:?} after cargo build",
        locate_worker_binary()
    );
}

struct Worker {
    rank: usize,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Worker {
    fn send_line(&mut self, line: &str) -> Result<(), DistributedError> {
        writeln!(self.stdin, "{line}").map_err(|err| {
            worker_failed(self.rank, format!("writing to worker stdin failed: {err}"))
        })?;
        self.stdin.flush().map_err(|err| {
            worker_failed(self.rank, format!("flushing worker stdin failed: {err}"))
        })?;
        Ok(())
    }

    fn read_line(&mut self) -> Result<String, DistributedError> {
        let mut line = String::new();
        let read = self.stdout.read_line(&mut line).map_err(|err| {
            worker_failed(self.rank, format!("reading worker stdout failed: {err}"))
        })?;
        if read == 0 {
            return Err(worker_failed(
                self.rank,
                "worker closed stdout (EOF) before completing the protocol",
            ));
        }
        Ok(line.trim_end_matches(['\r', '\n']).to_string())
    }

    fn terminate(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn finish(&mut self) -> Result<(), DistributedError> {
        let _ = writeln!(self.stdin, "QUIT");
        let _ = self.stdin.flush();
        let status = self.child.wait().map_err(|err| {
            worker_failed(self.rank, format!("waiting for worker exit failed: {err}"))
        })?;
        if status.success() {
            Ok(())
        } else {
            Err(worker_failed(
                self.rank,
                format!("worker exited with {status}"),
            ))
        }
    }
}

fn parse_values_reply(rank: usize, line: &str) -> Result<Vec<f64>, DistributedError> {
    let mut tokens = line.split_whitespace();
    match tokens.next() {
        Some("VALUES") => {}
        other => {
            return Err(worker_failed(
                rank,
                format!(
                    "unexpected worker reply {line:?} (expected VALUES ..., got {other:?} first token)"
                ),
            ));
        }
    }
    tokens
        .map(|token| {
            token.parse::<f64>().map_err(|err| {
                worker_failed(
                    rank,
                    format!("unparseable float {token:?} in worker reply: {err}"),
                )
            })
        })
        .collect()
}

fn spawn_and_init_with_binary(
    binary: &Path,
    rank: usize,
    decomposition: Decomposition1d,
    steps: usize,
    chunk: &[f64],
) -> Result<Worker, DistributedError> {
    let mut child = spawn_with_binary(binary)?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| worker_failed(rank, "worker stdin pipe unavailable"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| worker_failed(rank, "worker stdout pipe unavailable"))?;
    let mut worker = Worker {
        rank,
        child,
        stdin,
        stdout: BufReader::new(stdout),
    };

    let init_result = (|| -> Result<(), DistributedError> {
        worker.send_line(&format!(
            "GRID {} {rank} {} {steps}",
            decomposition.global_len, decomposition.ranks
        ))?;
        let init_line = worker.read_line()?;
        let tokens: Vec<&str> = init_line.split_whitespace().collect();
        if tokens.len() != 3 || tokens[0] != "INIT" {
            return Err(worker_failed(
                rank,
                format!("unexpected reply to GRID: {init_line:?} (expected INIT <start> <end>)"),
            ));
        }
        let start: usize = tokens[1].parse().map_err(|err| {
            worker_failed(
                rank,
                format!("unparseable INIT start {:?}: {err}", tokens[1]),
            )
        })?;
        let end: usize = tokens[2].parse().map_err(|err| {
            worker_failed(rank, format!("unparseable INIT end {:?}: {err}", tokens[2]))
        })?;
        let expected = decomposition.local_range(rank);
        if (start, end) != expected {
            return Err(worker_failed(
                rank,
                format!(
                    "worker INIT range ({start}, {end}) does not match decomposition range {expected:?}"
                ),
            ));
        }
        worker.send_line(&format_values_line("VALUES", chunk))?;
        let ready_line = worker.read_line()?;
        let tokens: Vec<&str> = ready_line.split_whitespace().collect();
        if tokens.len() != 2 || tokens[0] != "READY" {
            return Err(worker_failed(
                rank,
                format!("unexpected reply to VALUES: {ready_line:?} (expected READY <len>)"),
            ));
        }
        let ready_len: usize = tokens[1].parse().map_err(|err| {
            worker_failed(
                rank,
                format!("unparseable READY len {:?}: {err}", tokens[1]),
            )
        })?;
        if ready_len != chunk.len() {
            return Err(worker_failed(
                rank,
                format!(
                    "worker READY len {ready_len} does not match chunk len {}",
                    chunk.len()
                ),
            ));
        }
        Ok(())
    })();
    if let Err(err) = init_result {
        worker.terminate();
        return Err(err);
    }
    Ok(worker)
}

/// Run the fixed diffusion stencil via spawned worker processes.
///
/// values is split with Decomposition1d into ranks chunks, one worker
/// process per rank. The parent orchestrates halo exchange each step
/// (see module protocol docs). The result is bitwise identical to the
/// serial diffusion loop using
///   next = 0.25 * (left + right) + 0.5 * center
/// with periodic boundaries, provided inputs round-trip through the
/// {:.17e} wire format (they do for all finite f64).
///
/// Errors: InvalidInput for zero ranks, empty values, or
/// ranks > len (from Decomposition1d, before any spawn);
/// WorkerFailed on spawn failure, pipe/protocol failure, or a worker
/// exiting nonzero.
pub fn run_parallel_stencil_process(
    values: Vec<f64>,
    ranks: usize,
    steps: usize,
) -> Result<Vec<f64>, DistributedError> {
    let binary = locate_worker_binary();
    run_parallel_stencil_process_with_binary(values, ranks, steps, &binary)
}

pub(crate) fn run_parallel_stencil_process_with_binary(
    values: Vec<f64>,
    ranks: usize,
    steps: usize,
    binary: &Path,
) -> Result<Vec<f64>, DistributedError> {
    let decomposition = Decomposition1d::new(values.len(), ranks)?;
    if steps == 0 {
        return Ok(values);
    }
    let mut chunks: Vec<Vec<f64>> = (0..ranks)
        .map(|rank| {
            let (start, end) = decomposition.local_range(rank);
            values[start..end].to_vec()
        })
        .collect();

    let mut workers: Vec<Worker> = Vec::with_capacity(ranks);
    for (rank, chunk) in chunks.iter().enumerate() {
        match spawn_and_init_with_binary(binary, rank, decomposition, steps, chunk) {
            Ok(worker) => workers.push(worker),
            Err(err) => {
                for worker in &mut workers {
                    worker.terminate();
                }
                return Err(err);
            }
        }
    }

    let step_result = {
        let mut run_steps = || -> Result<(), DistributedError> {
            for _step in 0..steps {
                // Halos from the previous-step snapshot for every rank
                // first, so sequential STEP sends cannot leak updated
                // values into a neighbour halo within the same step.
                // Periodic wrap is handled here by the parent: rank 0
                // left halo comes from the last rank, last rank right
                // halo from rank 0; ranks == 1 uses its own edges.
                let halos: Vec<(f64, f64)> = (0..ranks)
                    .map(|rank| {
                        let prev = (rank + ranks - 1) % ranks;
                        let next = (rank + 1) % ranks;
                        (chunks[prev][chunks[prev].len() - 1], chunks[next][0])
                    })
                    .collect();
                let mut new_chunks: Vec<Vec<f64>> = Vec::with_capacity(ranks);
                for (rank, worker) in workers.iter_mut().enumerate() {
                    let (left_halo, right_halo) = halos[rank];
                    worker.send_line(&format!("STEP {left_halo:.17e} {right_halo:.17e}"))?;
                    let reply = worker.read_line()?;
                    let vals = parse_values_reply(rank, &reply)?;
                    if vals.len() != chunks[rank].len() {
                        return Err(worker_failed(
                            rank,
                            format!(
                                "STEP reply has {} values, expected {}",
                                vals.len(),
                                chunks[rank].len()
                            ),
                        ));
                    }
                    new_chunks.push(vals);
                }
                chunks = new_chunks;
            }
            Ok(())
        };
        run_steps()
    };
    if let Err(err) = step_result {
        for worker in &mut workers {
            worker.terminate();
        }
        return Err(err);
    }

    for worker in &mut workers {
        if let Err(err) = worker.finish() {
            for other in &mut workers {
                other.terminate();
            }
            return Err(err);
        }
    }

    let mut result = Vec::with_capacity(values.len());
    for chunk in chunks {
        result.extend(chunk);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diffusion(left: f64, center: f64, right: f64) -> f64 {
        0.25 * (left + right) + 0.5 * center
    }

    fn lcg_values(len: usize, mut state: u64) -> Vec<f64> {
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    fn serial_stencil(values: &[f64], steps: usize) -> Vec<f64> {
        let mut current = values.to_vec();
        let n = current.len();
        for _ in 0..steps {
            let mut next = Vec::with_capacity(n);
            for i in 0..n {
                let left = current[(i + n - 1) % n];
                let right = current[(i + 1) % n];
                next.push(diffusion(left, current[i], right));
            }
            current = next;
        }
        current
    }

    #[test]
    fn process_stencil_matches_serial_bitwise_ranks_1_2_4() {
        ensure_worker_binary_built_for_test();
        let initial = lcg_values(37, 0x1234_5678_9abc_def0);
        let expected = serial_stencil(&initial, 15);
        for ranks in [1usize, 2, 4] {
            assert_eq!(
                run_parallel_stencil_process(initial.clone(), ranks, 15).unwrap(),
                expected,
                "ranks={ranks}"
            );
        }
    }

    #[test]
    fn process_stencil_edge_cases() {
        ensure_worker_binary_built_for_test();
        let initial = lcg_values(4, 42);
        assert_eq!(
            run_parallel_stencil_process(initial.clone(), 4, 7).unwrap(),
            serial_stencil(&initial, 7)
        );
        let single = vec![3.5];
        assert_eq!(
            run_parallel_stencil_process(single.clone(), 1, 5).unwrap(),
            serial_stencil(&single, 5)
        );
    }

    #[test]
    fn process_zero_steps_is_identity() {
        let initial = lcg_values(8, 99);
        assert_eq!(
            run_parallel_stencil_process(initial.clone(), 3, 0).unwrap(),
            initial
        );
    }

    #[test]
    fn process_rejects_invalid() {
        assert!(matches!(
            run_parallel_stencil_process(vec![1.0, 2.0], 3, 1),
            Err(DistributedError::InvalidInput(_))
        ));
        assert!(matches!(
            run_parallel_stencil_process(vec![1.0], 0, 1),
            Err(DistributedError::InvalidInput(_))
        ));
        assert!(matches!(
            run_parallel_stencil_process(Vec::new(), 1, 1),
            Err(DistributedError::InvalidInput(_))
        ));
    }

    #[test]
    fn spawn_with_binary_nonexistent_is_worker_failed() {
        let missing = Path::new("/nonexistent/physis-distributed-worker-does-not-exist");
        assert!(
            matches!(
                spawn_with_binary(missing),
                Err(DistributedError::WorkerFailed(_))
            ),
            "expected WorkerFailed for missing binary"
        );
    }

    #[test]
    fn process_run_with_nonexistent_binary_is_worker_failed() {
        let missing = Path::new("/nonexistent/physis-distributed-worker-does-not-exist");
        assert!(matches!(
            run_parallel_stencil_process_with_binary(vec![1.0, 2.0], 1, 1, missing),
            Err(DistributedError::WorkerFailed(_))
        ));
    }
}
