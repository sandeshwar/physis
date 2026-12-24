//! What a [`TiledDomain3D`](super::TiledDomain3D) run measured.

use std::fmt;
use std::time::Duration;

use physis_space::schedule::WorkReport;

use crate::tiled::{Bucket, BucketTally};

/// Summary of a 3D tiled run: totals, bucket usage and wall clock.
///
/// The bucket tally is the same [`BucketTally`] the 2D path reports: fine and
/// skipped entries are brick-substeps, coarse entries are brick-intervals.
#[derive(Clone, Debug)]
pub struct TiledRunReport3D {
    /// Interior cells in the parent grid.
    pub cells: usize,
    /// Bricks actually run.
    pub bricks: usize,
    /// Bricks along `x`, `y` and `z`.
    pub bricks_xyz: [usize; 3],
    /// Cells along one brick side.
    pub brick_side: usize,
    /// Hierarchy level of the bricks in `physis_space::Space3`.
    pub level: u8,
    /// Coarse intervals advanced.
    pub intervals: u32,
    /// Fine substep length.
    pub dt: f64,
    /// Number of time-step buckets (`2..=4`).
    pub bucket_levels: u8,
    /// Unweighted volume integral of the scalar at the start of the run.
    pub scalar_start: f64,
    /// Unweighted volume integral of the scalar at the end of the run.
    pub scalar_end: f64,
    pub energy_start: f64,
    pub energy_end: f64,
    /// Brick-steps taken per bucket.
    pub steps: BucketTally,
    /// Measured bucketed work versus the all-finest counterfactual.
    pub work: WorkReport,
    /// Largest number of bricks in the fine bucket in one interval.
    pub max_fine_bricks: usize,
    /// Largest number of bricks in the coarse bucket in one interval.
    pub max_coarse_bricks: usize,
    /// Largest number of bricks inert in one interval.
    pub max_asleep_bricks: usize,
    /// Transitions into sleep during the run.
    pub sleeps: u64,
    /// Wakes triggered by a boundary flux during the run.
    pub wakes: u64,
    /// Wall clock of the run.
    pub elapsed: Duration,
}

impl TiledRunReport3D {
    /// Absolute change in the scalar's unweighted volume integral.
    pub fn scalar_drift(&self) -> f64 {
        self.scalar_end - self.scalar_start
    }

    /// [`Self::scalar_drift`] relative to the initial total.
    pub fn scalar_drift_relative(&self) -> f64 {
        relative(self.scalar_drift(), self.scalar_start)
    }

    /// Absolute change in `sum(capacity * value * volume)`.
    pub fn energy_drift(&self) -> f64 {
        self.energy_end - self.energy_start
    }

    /// [`Self::energy_drift`] relative to the initial total.
    pub fn energy_drift_relative(&self) -> f64 {
        relative(self.energy_drift(), self.energy_start)
    }

    /// Fine brick-substeps plus coarse brick-intervals.
    pub fn awake_brick_steps(&self) -> u64 {
        self.steps.fine_brick_steps + self.steps.coarse_brick_steps
    }

    /// Steps in `bucket` averaged over the bricks.
    pub fn steps_per_brick(&self, bucket: Bucket) -> f64 {
        if self.bricks == 0 {
            0.0
        } else {
            self.steps.steps(bucket) as f64 / self.bricks as f64
        }
    }

    /// Share of the brick-substeps routed to each bucket, `[fine, coarse,
    /// asleep]`, with a coarse interval counted as two substeps.
    pub fn level_distribution(&self) -> [f64; 3] {
        let fine = self.steps.fine_brick_steps as f64;
        let coarse = (self.steps.coarse_brick_steps * 2) as f64;
        let skipped = self.steps.skipped_brick_steps as f64;
        let total = fine + coarse + skipped;
        if total == 0.0 {
            [0.0; 3]
        } else {
            [fine / total, coarse / total, skipped / total]
        }
    }

    /// The wall clock spent per brick-step.
    pub fn nanos_per_brick_step(&self) -> f64 {
        let steps = self.awake_brick_steps();
        if steps == 0 {
            0.0
        } else {
            self.elapsed.as_secs_f64() * 1e9 / steps as f64
        }
    }

    /// Brick-steps avoided by bucketing, against the all-finest run.
    pub fn saved_tile_steps(&self) -> u64 {
        self.work.saved_tile_steps()
    }

    /// Fraction of all-finest brick-steps that bucketing avoided.
    pub fn saved_fraction(&self) -> f64 {
        self.work.saved_fraction()
    }

    /// Share of the finest-equivalent brick-steps executed in each bucket.
    pub fn bucket_distribution(&self) -> Vec<f64> {
        let levels = usize::from(self.bucket_levels);
        let weighted: Vec<f64> = self.work.bucket_steps[..levels]
            .iter()
            .enumerate()
            .map(|(bucket, &steps)| (steps as f64) * (1u64 << bucket) as f64)
            .collect();
        let total: f64 = weighted.iter().sum();
        if total == 0.0 {
            vec![0.0; levels]
        } else {
            weighted.into_iter().map(|share| share / total).collect()
        }
    }
}

impl fmt::Display for TiledRunReport3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "tiled 3d run: {} bricks ({}x{}x{} of {}x{}x{} cells), {} cells, {} intervals, dt {:.3e}",
            self.bricks,
            self.bricks_xyz[0],
            self.bricks_xyz[1],
            self.bricks_xyz[2],
            self.brick_side,
            self.brick_side,
            self.brick_side,
            self.cells,
            self.intervals,
            self.dt
        )?;
        writeln!(
            f,
            "  scalar  start {:>16.9e}  end {:>16.9e}  drift {:>10.3e} (rel {:>9.2e})",
            self.scalar_start,
            self.scalar_end,
            self.scalar_drift(),
            self.scalar_drift_relative()
        )?;
        writeln!(
            f,
            "  energy  start {:>16.9e}  end {:>16.9e}  drift {:>10.3e} (rel {:>9.2e})",
            self.energy_start,
            self.energy_end,
            self.energy_drift(),
            self.energy_drift_relative()
        )?;
        writeln!(
            f,
            "  buckets fine {:>9} brick-substeps ({:.1}/brick), coarse {:>7} brick-intervals ({:.1}/brick), skipped {:>7} ({:.1}/brick)",
            self.steps.fine_brick_steps,
            self.steps_per_brick(Bucket::Fine),
            self.steps.coarse_brick_steps,
            self.steps_per_brick(Bucket::Coarse),
            self.steps.skipped_brick_steps,
            self.steps_per_brick(Bucket::Asleep)
        )?;
        let levels = self.level_distribution();
        writeln!(
            f,
            "  level distribution fine {:.1}% / coarse {:.1}% / asleep {:.1}%",
            levels[0] * 100.0,
            levels[1] * 100.0,
            levels[2] * 100.0
        )?;
        writeln!(
            f,
            "  peak fine/coarse/asleep bricks {}/{}/{}, sleeps {}, wakes {}",
            self.max_fine_bricks,
            self.max_coarse_bricks,
            self.max_asleep_bricks,
            self.sleeps,
            self.wakes
        )?;
        write!(
            f,
            "  buckets {} levels, work saved {:.1}% ({} of {} brick-steps)",
            self.bucket_levels,
            100.0 * self.saved_fraction(),
            self.saved_tile_steps(),
            self.work.all_finest_tile_steps
        )?;
        for (bucket, share) in self.bucket_distribution().iter().enumerate() {
            write!(f, ", b{bucket} {:.1}%", 100.0 * share)?;
        }
        writeln!(f)?;
        write!(f, "  wall clock {:.3} ms", self.elapsed.as_secs_f64() * 1e3)
    }
}

fn relative(drift: f64, initial: f64) -> f64 {
    let scale = initial.abs().max(f64::MIN_POSITIVE);
    drift.abs() / scale
}
