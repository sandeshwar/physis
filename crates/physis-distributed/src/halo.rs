//! 1D structured domain decomposition and periodic halo exchange.
//!
//! A global 1D array is split into contiguous chunks whose sizes differ
//! by at most one cell. run_parallel_stencil gives each chunk to a
//! scoped std thread; every step each worker publishes its edge values
//! to its neighbours over mpsc channels arranged as a ring (periodic
//! wrap-around), receives one-cell halos, and computes its interior
//! from the previous step snapshot. Every cell is evaluated exactly
//! once per step from the same snapshot values the serial loop would
//! see, so the parallel result is bitwise identical to serial.

use std::sync::mpsc::{Receiver, Sender, channel};

use crate::DistributedError;

/// A contiguous 1D partition of a global array into ranks chunks.
///
/// Invariants enforced by new: ranks >= 1, global_len >= 1, and
/// global_len >= ranks so every rank owns at least one cell (empty
/// ranks are not supported). Chunk sizes differ by at most one: with
/// base = global_len / ranks and rem = global_len % ranks, the first
/// rem ranks own base + 1 cells and the rest own base cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decomposition1d {
    pub global_len: usize,
    pub ranks: usize,
}

impl Decomposition1d {
    pub fn new(global_len: usize, ranks: usize) -> Result<Self, DistributedError> {
        if ranks == 0 {
            return Err(DistributedError::InvalidInput(
                "ranks must be at least 1".to_string(),
            ));
        }
        if global_len == 0 {
            return Err(DistributedError::InvalidInput(
                "global_len must be at least 1".to_string(),
            ));
        }
        if ranks > global_len {
            return Err(DistributedError::InvalidInput(format!(
                "ranks ({ranks}) must not exceed global_len ({global_len}); empty ranks are not supported"
            )));
        }
        Ok(Self { global_len, ranks })
    }

    /// Half-open [start, end) range owned by rank.
    /// Panics if rank >= ranks, mirroring slice indexing.
    pub fn local_range(&self, rank: usize) -> (usize, usize) {
        assert!(rank < self.ranks, "rank out of range");
        let base = self.global_len / self.ranks;
        let rem = self.global_len % self.ranks;
        let start = rank * base + rank.min(rem);
        let len = base + usize::from(rank < rem);
        (start, start + len)
    }

    pub fn local_len(&self, rank: usize) -> usize {
        let (start, end) = self.local_range(rank);
        end - start
    }
}
/// Extract periodic halo values surrounding range in global.
/// Returns (left, right): cell before range.0 wrapping to last global
/// cell when range.0 == 0, and cell after range.1 wrapping to first
/// global cell when range.1 == global.len().
/// Panics if global is empty or range is out of bounds.
pub fn halo_values_1d(global: &[f64], range: (usize, usize)) -> (f64, f64) {
    assert!(!global.is_empty(), "global must not be empty");
    let (start, end) = range;
    assert!(start <= end && end <= global.len(), "range out of bounds");
    let n = global.len();
    let left = global[(start + n - 1) % n];
    let right = global[end % n];
    (left, right)
}

/// Compute one-cell halos for a local chunk from its neighbours.
/// Returns (last cell of left_neighbor, first cell of right_neighbor).
/// An empty neighbour means this rank itself (single-rank periodic),
/// falling back to the chunk own opposite edge.
/// Panics if local is empty.
pub fn exchange_halos(local: &[f64], left_neighbor: &[f64], right_neighbor: &[f64]) -> (f64, f64) {
    assert!(!local.is_empty(), "local chunk must not be empty");
    let left_halo = left_neighbor
        .last()
        .copied()
        .unwrap_or_else(|| local[local.len() - 1]);
    let right_halo = right_neighbor.first().copied().unwrap_or(local[0]);
    (left_halo, right_halo)
}
/// Apply a periodic 1D stencil steps times in parallel.
///
/// values is split with Decomposition1d into ranks chunks. Scoped
/// threads (one per rank, spawned once for the whole run) loop over
/// the steps: each step a worker sends edge values to ring neighbours
/// over mpsc channels, receives halos, and computes each owned cell
/// as f(left, center, right) from the previous step snapshot, with
/// periodic boundaries. Sends precede receives and std mpsc channels
/// are unbounded, so a step cannot deadlock on the ring. With
/// ranks == 1 the stencil runs on the calling thread.
///
/// The result is bitwise identical to serial application provided f
/// is a pure per-cell function (one call per cell per step).
///
/// Errors: InvalidInput for zero ranks, empty values, or ranks > len;
/// WorkerFailed if a worker cannot exchange halos.
pub fn run_parallel_stencil(
    values: Vec<f64>,
    ranks: usize,
    steps: usize,
    f: impl Fn(f64, f64, f64) -> f64 + Sync,
) -> Result<Vec<f64>, DistributedError> {
    let decomposition = Decomposition1d::new(values.len(), ranks)?;
    if steps == 0 {
        return Ok(values);
    }
    if ranks == 1 {
        let mut current = values;
        let n = current.len();
        for _ in 0..steps {
            let mut next = Vec::with_capacity(n);
            for i in 0..n {
                let left = current[(i + n - 1) % n];
                let right = current[(i + 1) % n];
                next.push(f(left, current[i], right));
            }
            current = next;
        }
        return Ok(current);
    }
    let mut chunks: Vec<Vec<f64>> = (0..ranks)
        .map(|rank| {
            let (start, end) = decomposition.local_range(rank);
            values[start..end].to_vec()
        })
        .collect();
    let mut to_next_tx: Vec<Option<Sender<(f64, f64)>>> = (0..ranks).map(|_| None).collect();
    let mut to_prev_tx: Vec<Option<Sender<(f64, f64)>>> = (0..ranks).map(|_| None).collect();
    let mut from_prev_rx: Vec<Option<Receiver<(f64, f64)>>> = (0..ranks).map(|_| None).collect();
    let mut from_next_rx: Vec<Option<Receiver<(f64, f64)>>> = (0..ranks).map(|_| None).collect();
    for i in 0..ranks {
        let next = (i + 1) % ranks;
        let (tx, rx) = channel();
        to_next_tx[i] = Some(tx);
        from_prev_rx[next] = Some(rx);
        let prev = (i + ranks - 1) % ranks;
        let (tx, rx) = channel();
        to_prev_tx[i] = Some(tx);
        from_next_rx[prev] = Some(rx);
    }
    let f_ref = &f;
    let gathered: Result<Vec<Vec<f64>>, DistributedError> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ranks);
        for rank in 0..ranks {
            let mut chunk = std::mem::take(&mut chunks[rank]);
            let tx_to_next = to_next_tx[rank].take().expect("sender wired");
            let tx_to_prev = to_prev_tx[rank].take().expect("sender wired");
            let rx_from_prev = from_prev_rx[rank].take().expect("receiver wired");
            let rx_from_next = from_next_rx[rank].take().expect("receiver wired");
            handles.push(scope.spawn(move || -> Result<Vec<f64>, DistributedError> {
                for _ in 0..steps {
                    let first = chunk[0];
                    let last = chunk[chunk.len() - 1];
                    tx_to_next.send((first, last)).map_err(|_| {
                        DistributedError::WorkerFailed(format!("rank {rank}: next channel closed"))
                    })?;
                    tx_to_prev.send((first, last)).map_err(|_| {
                        DistributedError::WorkerFailed(format!("rank {rank}: prev channel closed"))
                    })?;
                    let (_prev_first, prev_last) = rx_from_prev.recv().map_err(|_| {
                        DistributedError::WorkerFailed(format!("rank {rank}: missing prev halo"))
                    })?;
                    let (next_first, _next_last) = rx_from_next.recv().map_err(|_| {
                        DistributedError::WorkerFailed(format!("rank {rank}: missing next halo"))
                    })?;
                    let mut next_chunk = Vec::with_capacity(chunk.len());
                    for j in 0..chunk.len() {
                        let left = if j == 0 { prev_last } else { chunk[j - 1] };
                        let right = if j + 1 == chunk.len() {
                            next_first
                        } else {
                            chunk[j + 1]
                        };
                        next_chunk.push(f_ref(left, chunk[j], right));
                    }
                    chunk = next_chunk;
                }
                Ok(chunk)
            }));
        }
        let mut results = Vec::with_capacity(ranks);
        for handle in handles {
            match handle.join() {
                Ok(Ok(chunk)) => results.push(chunk),
                Ok(Err(err)) => return Err(err),
                Err(_) => {
                    return Err(DistributedError::WorkerFailed(
                        "worker thread panicked".to_string(),
                    ));
                }
            }
        }
        Ok(results)
    });
    let chunks = gathered?;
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
    fn serial_stencil<F: Fn(f64, f64, f64) -> f64>(values: &[f64], steps: usize, f: F) -> Vec<f64> {
        let mut current = values.to_vec();
        let n = current.len();
        for _ in 0..steps {
            let mut next = Vec::with_capacity(n);
            for i in 0..n {
                let left = current[(i + n - 1) % n];
                let right = current[(i + 1) % n];
                next.push(f(left, current[i], right));
            }
            current = next;
        }
        current
    }
    #[test]
    fn decomposition_partitions_global_exactly() {
        for &(len, ranks) in &[
            (10usize, 1usize),
            (10, 2),
            (10, 3),
            (10, 4),
            (7, 3),
            (16, 4),
            (5, 5),
            (1, 1),
            (37, 4),
        ] {
            let decomp = Decomposition1d::new(len, ranks).unwrap();
            let mut expected_start = 0;
            let mut sizes = Vec::new();
            for rank in 0..ranks {
                let (start, end) = decomp.local_range(rank);
                assert_eq!(start, expected_start);
                assert_eq!(decomp.local_len(rank), end - start);
                sizes.push(end - start);
                expected_start = end;
            }
            assert_eq!(expected_start, len);
            assert!(*sizes.iter().max().unwrap() - *sizes.iter().min().unwrap() <= 1);
        }
    }
    #[test]
    fn decomposition_known_ranges() {
        let decomp = Decomposition1d::new(10, 3).unwrap();
        assert_eq!(decomp.local_range(0), (0, 4));
        assert_eq!(decomp.local_range(1), (4, 7));
        assert_eq!(decomp.local_range(2), (7, 10));
    }
    #[test]
    fn decomposition_rejects_invalid() {
        assert!(matches!(
            Decomposition1d::new(0, 1),
            Err(DistributedError::InvalidInput(_))
        ));
        assert!(matches!(
            Decomposition1d::new(10, 0),
            Err(DistributedError::InvalidInput(_))
        ));
        assert!(matches!(
            Decomposition1d::new(3, 4),
            Err(DistributedError::InvalidInput(_))
        ));
    }
    #[test]
    #[should_panic]
    fn local_range_out_of_bounds_panics() {
        let _ = Decomposition1d::new(4, 2).unwrap().local_range(2);
    }
    #[test]
    fn halo_values_wrap_periodically() {
        let global = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(halo_values_1d(&global, (0, 2)), (3.0, 2.0));
        assert_eq!(halo_values_1d(&global, (2, 4)), (1.0, 0.0));
        assert_eq!(halo_values_1d(&global, (1, 3)), (0.0, 3.0));
        assert_eq!(halo_values_1d(&global, (0, 4)), (3.0, 0.0));
    }
    #[test]
    fn exchange_halos_takes_neighbour_edges() {
        assert_eq!(
            exchange_halos(&[10.0, 11.0], &[8.0, 9.0], &[12.0, 13.0]),
            (9.0, 12.0)
        );
        assert_eq!(exchange_halos(&[10.0, 11.0], &[], &[]), (11.0, 10.0));
    }
    #[test]
    fn parallel_stencil_matches_serial_bitwise() {
        let initial = lcg_values(37, 0x1234_5678_9abc_def0);
        let expected = serial_stencil(&initial, 25, diffusion);
        for ranks in [1usize, 2, 3, 4] {
            assert_eq!(
                run_parallel_stencil(initial.clone(), ranks, 25, diffusion).unwrap(),
                expected,
                "ranks={ranks}"
            );
        }
    }
    #[test]
    fn parallel_stencil_matches_serial_edge_cases() {
        let initial = lcg_values(4, 42);
        assert_eq!(
            run_parallel_stencil(initial.clone(), 4, 7, diffusion).unwrap(),
            serial_stencil(&initial, 7, diffusion)
        );
        let single = vec![3.5];
        assert_eq!(
            run_parallel_stencil(single.clone(), 1, 5, diffusion).unwrap(),
            serial_stencil(&single, 5, diffusion)
        );
        let initial = lcg_values(11, 7);
        let stencil = |l: f64, c: f64, r: f64| l - 2.0 * c + r + 0.125 * c * r;
        assert_eq!(
            run_parallel_stencil(initial.clone(), 3, 9, stencil).unwrap(),
            serial_stencil(&initial, 9, stencil)
        );
    }
    #[test]
    fn parallel_stencil_zero_steps_is_identity() {
        let initial = lcg_values(8, 99);
        assert_eq!(
            run_parallel_stencil(initial.clone(), 3, 0, diffusion).unwrap(),
            initial
        );
    }
    #[test]
    fn parallel_stencil_rejects_invalid() {
        assert!(matches!(
            run_parallel_stencil(vec![1.0, 2.0], 3, 1, diffusion),
            Err(DistributedError::InvalidInput(_))
        ));
        assert!(matches!(
            run_parallel_stencil(vec![1.0], 0, 1, diffusion),
            Err(DistributedError::InvalidInput(_))
        ));
        assert!(matches!(
            run_parallel_stencil(Vec::new(), 1, 1, diffusion),
            Err(DistributedError::InvalidInput(_))
        ));
    }
}
