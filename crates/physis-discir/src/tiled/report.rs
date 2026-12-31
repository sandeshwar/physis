//! What a [`TiledDomain`](super::TiledDomain) run measured.

use std::fmt;
use std::time::Duration;

use physis_space::schedule::{MAX_BUCKETS, WorkReport};

/// One of the scheduler's buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bucket {
    /// Bricks advanced with a fine `dt` on every substep.
    Fine,
    /// Bricks advanced at any coarser step size.
    Coarse,
    /// Bricks frozen because they were asleep.
    Asleep,
}

/// Per-bucket brick-step counts accumulated over a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BucketTally {
    /// Fine brick-substeps executed.
    pub fine_brick_steps: u64,
    /// Coarse brick-intervals executed.
    pub coarse_brick_steps: u64,
    /// Brick-substeps skipped because the brick was asleep.
    pub skipped_brick_steps: u64,
}

impl BucketTally {
    /// Count the full resolution equivalent of the steps actually executed,
    /// including bricks woken after the schedule was planned.
    pub(crate) fn work(
        bucket_levels: u8,
        bucket_tiles: [u64; MAX_BUCKETS],
        bucket_steps: [u64; MAX_BUCKETS],
    ) -> WorkReport {
        WorkReport {
            bucket_levels,
            bucket_tiles,
            bucket_steps,
            actual_tile_steps: bucket_steps.iter().sum(),
            all_finest_tile_steps: bucket_steps
                .iter()
                .enumerate()
                .map(|(level, steps)| steps << level)
                .sum(),
        }
    }

    pub(crate) fn distribution(&self, work: &WorkReport) -> [f64; 3] {
        let fine = self.fine_brick_steps as f64;
        let active = work.all_finest_tile_steps as f64;
        let skipped = self.skipped_brick_steps as f64;
        let total = active + skipped;
        if total == 0.0 {
            [0.0; 3]
        } else {
            [fine / total, (active - fine) / total, skipped / total]
        }
    }

    pub fn steps(&self, bucket: Bucket) -> u64 {
        match bucket {
            Bucket::Fine => self.fine_brick_steps,
            Bucket::Coarse => self.coarse_brick_steps,
            Bucket::Asleep => self.skipped_brick_steps,
        }
    }
}

/// Summary of a tiled run: totals, bucket usage and wall clock.
#[derive(Clone, Debug)]
pub struct TiledRunReport {
    /// Interior cells in the parent grid.
    pub cells: usize,
    /// Bricks actually run.
    pub bricks: usize,
    /// Bricks along `x` and `y`.
    pub bricks_xy: [usize; 2],
    /// Cells along one brick side.
    pub brick_side: usize,
    /// Hierarchy level of the bricks in `physis_space::Space`.
    pub level: u8,
    /// Coarse intervals advanced.
    pub intervals: u32,
    /// Fine substep length.
    pub dt: f64,
    /// Unweighted volume integral of the scalar at the start of the run.
    ///
    /// This is the physical mass only when the scalar is a conserved species
    /// density and the capacity is uniform. In a thermal run the scalar is
    /// temperature, and this integral changes whenever heat moves between
    /// materials of different volumetric heat capacity; the conserved total
    /// there is the capacity-weighted [`Self::energy_start`].
    pub scalar_start: f64,
    /// Unweighted volume integral of the scalar at the end of the run.
    pub scalar_end: f64,
    pub energy_start: f64,
    pub energy_end: f64,
    /// Energy that entered through the domain boundary during the run.
    pub energy_in: f64,
    /// Energy that left through the domain boundary during the run.
    pub energy_out: f64,
    /// Work at each time-step level over this run.
    pub work: WorkReport,
    /// Brick-steps taken per bucket.
    pub steps: BucketTally,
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

impl TiledRunReport {
    /// Absolute change in the scalar's unweighted volume integral.
    ///
    /// Not the material mass drift of a thermal run: the thermal solve
    /// transports no mass, and a piecewise heat capacity lets this integral
    /// move while the capacity-weighted energy stays fixed.
    pub fn scalar_drift(&self) -> f64 {
        self.scalar_end - self.scalar_start
    }

    /// [`Self::scalar_drift`] relative to the initial total.
    pub fn scalar_drift_relative(&self) -> f64 {
        relative(self.scalar_drift(), self.scalar_start)
    }

    /// Change in `sum(capacity * value * volume)` that the boundary fluxes do
    /// not account for.
    pub fn energy_drift(&self) -> f64 {
        (self.energy_end - self.energy_start) - (self.energy_in - self.energy_out)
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
    ///
    /// Fine and skipped counts are brick-substeps; coarse counts are
    /// steps across all coarser buckets.
    pub fn steps_per_brick(&self, bucket: Bucket) -> f64 {
        if self.bricks == 0 {
            0.0
        } else {
            self.steps.steps(bucket) as f64 / self.bricks as f64
        }
    }

    /// Share of the brick-substeps routed to each bucket, `[fine, coarse,
    /// asleep]`, weighting each coarser step by its actual period.
    pub fn level_distribution(&self) -> [f64; 3] {
        self.steps.distribution(&self.work)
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
}

impl fmt::Display for TiledRunReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "tiled run: {} bricks ({}x{} of {}x{} cells), {} cells, {} intervals, dt {:.3e}",
            self.bricks,
            self.bricks_xy[0],
            self.bricks_xy[1],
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
        write!(f, "  wall clock {:.3} ms", self.elapsed.as_secs_f64() * 1e3)
    }
}

fn relative(drift: f64, initial: f64) -> f64 {
    let scale = initial.abs().max(f64::MIN_POSITIVE);
    drift.abs() / scale
}
