//! Pure scaling-efficiency formulas and a harness-agnostic
//! weak-scaling measurement helper.
//!
//! Nothing here runs timed work itself: callers (tests, benches, or a
//! real transport harness) supply elapsed times or a closure that
//! returns them, and this module only does the arithmetic.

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
}
