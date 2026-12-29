//! Pure scaling-efficiency formulas and a harness-agnostic
//! weak-scaling measurement helper.
//!
//! The pure helpers run no timed work themselves: callers (tests,
//! benches, or a real transport harness) supply elapsed times or a
//! closure that returns them. The one exception is
//! [`measure_weak_scaling_process`], which times the process
//! transport in [`crate::process`] directly.

use std::time::Instant;

use crate::DistributedError;
use crate::process::run_parallel_stencil_process;

/// One measured point: work done per rank and the elapsed seconds
/// that work took.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalingPoint {
    pub work_per_rank: f64,
    pub elapsed_s: f64,
}

/// Weak-scaling efficiency of `point` relative to `baseline`.
///
/// Equal work per rank runs on both, so ideal (perfect) weak scaling
/// keeps elapsed constant and efficiency is `baseline.elapsed /
/// point.elapsed`: 1.0 is perfect, below 1.0 means the larger run
/// took proportionally longer per unit of per-rank work.
pub fn weak_scaling_efficiency(baseline: &ScalingPoint, point: &ScalingPoint) -> f64 {
    baseline.elapsed_s / point.elapsed_s
}

/// Strong-scaling efficiency for a fixed total `work` run serially
/// in `t1` seconds and on `n` ranks in `tn` seconds:
/// `(t1 / tn) / n`. 1.0 is perfect linear speedup.
pub fn strong_scaling_efficiency(work: f64, t1: f64, tn: f64, n: f64) -> f64 {
    let _ = work;
    (t1 / tn) / n
}

/// Run a weak-scaling sweep through a caller-supplied harness.
///
/// For each rank count `r` in `ranks` (in input order), the closure
/// `run` is called once with the *total* work
/// `r * work_per_rank` truncated to `usize` (work is therefore
/// expected to be an integral count such as cells or steps), and the
/// returned elapsed seconds are recorded in a [`ScalingPoint`] with
/// the given `work_per_rank`. Weak-scaling efficiency of each point
/// against the first can then be computed with
/// [`weak_scaling_efficiency`].
pub fn measure_weak_scaling<F: Fn(usize) -> f64>(
    ranks: &[usize],
    work_per_rank: f64,
    run: F,
) -> Vec<ScalingPoint> {
    ranks
        .iter()
        .map(|&r| {
            let total_work = (r as f64 * work_per_rank) as usize;
            ScalingPoint {
                work_per_rank,
                elapsed_s: run(total_work),
            }
        })
        .collect()
}

/// Measure weak scaling of the process transport over pipes.
///
/// For each rank count in ranks_list (in input order), builds a
/// deterministic global array of global_len_per_rank * ranks cells,
/// times one run_parallel_stencil_process(values, ranks, steps) call
/// with Instant, and records a ScalingPoint whose work_per_rank is
/// global_len_per_rank as f64 (cells per rank; steps is fixed across
/// the sweep, so per-rank work is proportional across points).
/// Weak efficiency of a point against the first point is then
/// weak_scaling_efficiency(&points[0], point).
///
/// This spawns real worker processes per rank on localhost pipes;
/// measured elapsed therefore includes process spawn and pipe
/// round-trip overhead. No efficiency threshold should be asserted
/// on a shared machine from this alone.
///
/// Errors: InvalidInput if global_len_per_rank is 0 or any rank
/// count is invalid (propagated from the process run); WorkerFailed
/// if a worker cannot be spawned or driven.
pub fn measure_weak_scaling_process(
    global_len_per_rank: usize,
    ranks_list: &[usize],
    steps: usize,
) -> Result<Vec<ScalingPoint>, DistributedError> {
    if global_len_per_rank == 0 {
        return Err(DistributedError::InvalidInput(
            "global_len_per_rank must be at least 1".to_string(),
        ));
    }
    let mut points = Vec::with_capacity(ranks_list.len());
    for &ranks in ranks_list {
        let global_len = global_len_per_rank.checked_mul(ranks).ok_or_else(|| {
            DistributedError::InvalidInput(format!(
                "global_len overflow: {global_len_per_rank} cells/rank * {ranks} ranks"
            ))
        })?;
        let values = deterministic_values(global_len);
        let start = Instant::now();
        let _result = run_parallel_stencil_process(values, ranks, steps)?;
        points.push(ScalingPoint {
            work_per_rank: global_len_per_rank as f64,
            elapsed_s: start.elapsed().as_secs_f64(),
        });
    }
    Ok(points)
}

fn deterministic_values(len: usize) -> Vec<f64> {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weak_efficiency_exact_values() {
        let baseline = ScalingPoint {
            work_per_rank: 100.0,
            elapsed_s: 2.0,
        };
        assert_eq!(
            weak_scaling_efficiency(
                &baseline,
                &ScalingPoint {
                    work_per_rank: 100.0,
                    elapsed_s: 2.0
                }
            ),
            1.0
        );
        assert_eq!(
            weak_scaling_efficiency(
                &baseline,
                &ScalingPoint {
                    work_per_rank: 100.0,
                    elapsed_s: 4.0
                }
            ),
            0.5
        );
        assert_eq!(
            weak_scaling_efficiency(
                &baseline,
                &ScalingPoint {
                    work_per_rank: 100.0,
                    elapsed_s: 1.0
                }
            ),
            2.0
        );
    }
    #[test]
    fn strong_efficiency_exact_values() {
        assert_eq!(strong_scaling_efficiency(1000.0, 10.0, 2.5, 4.0), 1.0);
        assert_eq!(strong_scaling_efficiency(1000.0, 10.0, 5.0, 4.0), 0.5);
        assert_eq!(strong_scaling_efficiency(1000.0, 8.0, 8.0, 1.0), 1.0);
    }
    #[test]
    fn measure_weak_constant_elapsed_gives_unit_efficiency() {
        let points = measure_weak_scaling(&[1, 2, 4, 8], 50.0, |_total| 2.0);
        assert_eq!(points.len(), 4);
        for point in &points {
            assert_eq!(point.work_per_rank, 50.0);
            assert_eq!(point.elapsed_s, 2.0);
            assert_eq!(weak_scaling_efficiency(&points[0], point), 1.0);
        }
    }
    #[test]
    fn measure_weak_passes_total_work_to_closure() {
        let points = measure_weak_scaling(&[1, 2, 4], 10.0, |total| total as f64);
        let elapsed: Vec<f64> = points.iter().map(|p| p.elapsed_s).collect();
        assert_eq!(elapsed, vec![10.0, 20.0, 40.0]);
    }
    #[test]
    fn measure_weak_scaling_process_tiny_sizes_reports_table() {
        // Tiny sizes only: spawning real processes on a shared machine
        // has jitter, so assert sanity (finite positive elapsed,
        // efficiency in (0, 2]) and print the measured table for the
        // report instead of claiming any threshold.
        let ranks_list = [1usize, 2, 4];
        crate::process::ensure_worker_binary_built_for_test();
        // Untimed warmup: the first exec of a freshly built worker
        // binary can pay OS first-launch scan cost (observed ~0.29s
        // on macOS vs ~0.01s warmed), which would otherwise inflate
        // the ranks=1 baseline and fake a huge efficiency.
        let _ = crate::process::run_parallel_stencil_process(vec![0.0, 1.0], 1, 1).unwrap();
        let points = measure_weak_scaling_process(64, &ranks_list, 20).unwrap();
        assert_eq!(points.len(), ranks_list.len());
        eprintln!("process weak scaling (localhost pipes, 64 cells/rank, 20 steps):");
        eprintln!("  ranks  work_per_rank  elapsed_s    weak_efficiency");
        for (idx, point) in points.iter().enumerate() {
            let efficiency = weak_scaling_efficiency(&points[0], point);
            eprintln!(
                "  {:>4}  {:>13.0}  {:.6}     {:.4}",
                ranks_list[idx], point.work_per_rank, point.elapsed_s, efficiency
            );
            assert_eq!(point.work_per_rank, 64.0);
            assert!(point.elapsed_s.is_finite() && point.elapsed_s > 0.0);
            assert!(
                efficiency > 0.0 && efficiency <= 2.0,
                "efficiency {efficiency} out of sanity range (0, 2]"
            );
        }
    }
    #[test]
    fn measure_weak_scaling_process_rejects_zero_per_rank() {
        assert!(matches!(
            measure_weak_scaling_process(0, &[1, 2], 5),
            Err(DistributedError::InvalidInput(_))
        ));
    }
}
