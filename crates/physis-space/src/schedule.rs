//! N-level local time-stepping with analytical sleep and wake, plus an
//! automatic refinement trigger.
//!
//! The schedule partitions the bricks into `N` power-of-two time buckets
//! (`2`..=`4`, default `2`). A brick in bucket `b` advances with
//! `2^b * dt`; one master interval spans the coarsest bucket's step,
//! `2^(N-1) * dt`, so bucket `b` takes `2^(N-1-b)` steps per interval and all
//! buckets synchronise at the interval boundary. Bucket choice is driven by a
//! local activity budget: the caller measures an activity (by default
//! [`max_gradient`], a per-cell change per step), and a brick is placed in the
//! largest bucket whose step keeps `activity * step` inside the budget that
//! `fine_activity` allows at `dt`. Concretely a brick with activity `a` may
//! take steps up to `dt * fine_activity / a`, so bucket
//! `b = clamp(floor(log2(fine_activity / a)), 0, N - 1)`. With `N = 2`
//! the coarse step is selected at or below half the fine-step budget.
//! Upwind advection independently limits this choice using the velocity,
//! cell spacing and time step. It subdivides the finest tick if necessary.
//!
//! Sleep and wake are unchanged: bricks quiet for
//! [`ScheduleConfig::sleep_after`] intervals go inert and take no steps until
//! a boundary flux wakes them.
//!
//! The second responsibility is the *refinement trigger*: given a projection
//! callback (or the default gradient measure) the schedule reports which bricks
//! exceeded a threshold and should be split. It never splits anything itself —
//! in the sparse space IR brick resolution is a storage choice, and the
//! schedule only states the recommendation so the caller can act on it.

use std::collections::BTreeMap;

use crate::key::{Cell, Key};
use crate::space::{Space, Tile};

/// Callback measuring a refinement indicator (gradient, projected residual,
/// ...) for one brick.
pub type RefineProbe<'a> = &'a mut dyn FnMut(&Key, &Tile) -> f64;

/// Buckets used by [`Schedule::new`], matching the original two-level design.
pub const DEFAULT_BUCKETS: u8 = 2;

/// Largest supported number of time-step buckets.
pub const MAX_BUCKETS: usize = 4;

/// A stability bound on a schedule. Subdivide the base tick only if even
/// bucket zero would violate the unsplit upwind CFL condition.
#[derive(Clone, Copy)]
pub(crate) struct StepLimit {
    pub(crate) max_bucket: usize,
    pub(crate) subdivisions: u32,
}

impl StepLimit {
    pub(crate) const UNRESTRICTED: Self = Self {
        max_bucket: usize::MAX,
        subdivisions: 1,
    };

    pub(crate) fn upwind(dt: f64, dx: f64, velocity: &[f64]) -> Self {
        assert!(dt.is_finite() && dt >= 0.0 && dx.is_finite() && dx > 0.0);
        let cfl = dt / dx * velocity.iter().map(|v| v.abs()).sum::<f64>();
        assert!(
            cfl.is_finite() && cfl <= f64::from(u32::MAX >> (MAX_BUCKETS - 1)),
            "invalid advection Courant number {cfl}"
        );
        Self {
            max_bucket: bucket_for_cfl(cfl),
            subdivisions: (cfl.ceil() as u32).max(1),
        }
    }
}

/// Tuning for the schedule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduleConfig {
    /// Fine time step. Bucket `b` advances with `2^b * dt`.
    pub dt: f64,
    /// Activity at or above this value puts a brick in the finest bucket; each
    /// halving of activity moves a brick one bucket coarser.
    pub fine_activity: f64,
    /// Activity below this value counts as quiet.
    pub sleep_activity: f64,
    /// Consecutive quiet intervals before a brick sleeps.
    pub sleep_after: u32,
    /// Boundary flux magnitude (per substep) that wakes a sleeping brick.
    /// Zero wakes on any non-zero flux. Faces into tiles that remain
    /// asleep carry no flux, so both sides account for the same transfer.
    pub wake_flux: f64,
}

impl Default for ScheduleConfig {
    fn default() -> Self {
        Self {
            dt: 0.2,
            fine_activity: 1e-3,
            sleep_activity: 1e-6,
            sleep_after: 3,
            wake_flux: 0.0,
        }
    }
}

/// Per-brick bookkeeping owned by the schedule.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct BrickState {
    quiet: u32,
    asleep: bool,
}

/// How a refinement indicator was measured.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RefineMeasure {
    /// Discrete max gradient between a brick's cells and their neighbours.
    #[default]
    Gradient,
    /// Value of a caller-supplied projection (for example a residual).
    Residual,
}

/// One brick the refinement trigger wants split.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefineCandidate {
    pub key: Key,
    /// Indicator value that crossed the threshold.
    pub measured: f64,
}

/// Refinement recommendation carried by every [`Plan`].
///
/// The schedule never splits bricks; it only reports which ones crossed the
/// threshold so the caller can plan the split (or ignore it).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RefineReport {
    pub measure: RefineMeasure,
    /// Threshold a candidate had to exceed; `None` when refinement is off.
    pub threshold: Option<f64>,
    /// Bricks inspected this interval.
    pub evaluated: usize,
    /// Bricks that should be refined, strongest indicator first.
    pub candidates: Vec<RefineCandidate>,
}

impl RefineReport {
    /// Whether a threshold is configured at all.
    pub fn enabled(&self) -> bool {
        self.threshold.is_some()
    }

    /// Whether any brick crossed the threshold this interval.
    pub fn recommends_refinement(&self) -> bool {
        !self.candidates.is_empty()
    }

    /// Bricks that should be refined, strongest first.
    pub fn keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.candidates.iter().map(|candidate| candidate.key)
    }

    /// Bricks that should be refined.
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    /// Strongest candidate, if any.
    pub fn strongest(&self) -> Option<&RefineCandidate> {
        self.candidates.first()
    }
}

/// Bricks partitioned into time-step buckets for one master interval.
///
/// [`fine`](Self::fine) and [`coarse`](Self::coarse) are buckets `0` and `1`
/// and stay public for the two-level callers; [`deeper`](Self::deeper) holds
/// buckets `2..N`. [`Self::buckets`] walks all of them in order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plan {
    /// Bucket 0: bricks advanced with `dt` on every substep.
    pub fine: Vec<Key>,
    /// Bucket 1: bricks advanced with `2dt` once per two substeps.
    pub coarse: Vec<Key>,
    /// Buckets `2..`: `deeper[b - 2]` advances with `2^b * dt`.
    pub deeper: Vec<Vec<Key>>,
    /// Bricks that were inert for this whole interval.
    pub asleep: usize,
    /// Refinement recommendation for this interval.
    pub refine: RefineReport,
}

impl Plan {
    pub fn is_empty(&self) -> bool {
        self.fine.is_empty() && self.coarse.is_empty() && self.deeper.iter().all(Vec::is_empty)
    }

    /// Buckets in order, starting with the finest.
    pub fn buckets(&self) -> impl Iterator<Item = &[Key]> {
        std::iter::once(self.fine.as_slice())
            .chain(std::iter::once(self.coarse.as_slice()))
            .chain(self.deeper.iter().map(Vec::as_slice))
    }

    /// Number of buckets in this plan.
    pub fn bucket_count(&self) -> usize {
        2 + self.deeper.len()
    }

    /// Bricks of bucket `b`; empty if the plan has no such bucket.
    pub fn bucket(&self, b: usize) -> &[Key] {
        match b {
            0 => &self.fine,
            1 => &self.coarse,
            _ => self.deeper.get(b - 2).map_or(&[], Vec::as_slice),
        }
    }

    /// Bricks advanced this interval, finest bucket first.
    pub fn awake_tiles(&self) -> impl Iterator<Item = &Key> {
        self.buckets().flatten()
    }
}

/// What the schedule measured, for reporting and for the work counterfactual.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScheduleStats {
    /// Master intervals advanced.
    pub intervals: u64,
    /// Bucket-0 brick-steps executed (kept for two-level callers).
    pub fine_tile_steps: u64,
    /// Bucket-1 brick-steps executed (kept for two-level callers).
    pub coarse_tile_steps: u64,
    /// Brick-substeps skipped because the brick was asleep.
    pub skipped_tile_steps: u64,
    /// Transitions into sleep.
    pub sleeps: u64,
    /// Wakes triggered by a boundary flux.
    pub wakes: u64,
    /// Bucket count the counters were produced with.
    pub bucket_levels: u8,
    /// Bricks per bucket in the most recent interval.
    pub bucket_tiles: [u64; MAX_BUCKETS],
    /// Brick-steps taken per bucket, cumulative.
    pub bucket_tile_steps: [u64; MAX_BUCKETS],
    /// Brick-steps every live brick would have taken at the finest `dt`.
    pub all_finest_tile_steps: u64,
    /// Bricks flagged for refinement, cumulative.
    pub refine_flags: u64,
}

impl ScheduleStats {
    /// Bucket count, falling back to the default before the first interval.
    pub fn bucket_levels(&self) -> u8 {
        if self.bucket_levels == 0 {
            DEFAULT_BUCKETS
        } else {
            self.bucket_levels
        }
    }

    pub fn total_tile_steps(&self) -> u64 {
        self.bucket_tile_steps.iter().sum()
    }

    /// Brick-steps skipped by sleeping bricks.
    pub fn skipped(&self) -> u64 {
        self.skipped_tile_steps
    }

    /// Bricks per bucket, most recent interval.
    pub fn tiles_per_bucket(&self) -> &[u64] {
        &self.bucket_tiles[..usize::from(self.bucket_levels())]
    }

    /// Number of buckets that have done any work.
    pub fn active_buckets(&self) -> usize {
        self.bucket_tile_steps.iter().filter(|&&s| s > 0).count()
    }

    /// Finest-`dt` brick-steps the executed steps replayed, i.e.
    /// `sum_b steps_b * 2^b`.
    pub fn finest_equivalent_steps(&self) -> u64 {
        self.bucket_tile_steps
            .iter()
            .enumerate()
            .map(|(b, &steps)| steps << b)
            .sum()
    }

    /// Measured work versus the all-finest counterfactual.
    pub fn work(&self) -> WorkReport {
        WorkReport {
            bucket_levels: self.bucket_levels(),
            bucket_tiles: self.bucket_tiles,
            bucket_steps: self.bucket_tile_steps,
            actual_tile_steps: self.total_tile_steps(),
            all_finest_tile_steps: self.all_finest_tile_steps,
        }
    }
}

/// Bucketed work measured against the same assignment run without bucketing.
///
/// Both counts come from the schedule's own bookkeeping: `actual` is the sum of
/// executed bucket steps, `all_finest` counts every live brick at every finest
/// substep of the same intervals. The saving is therefore measured, not
/// estimated from the bucket sizes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkReport {
    pub bucket_levels: u8,
    /// Bricks per bucket, most recent interval.
    pub bucket_tiles: [u64; MAX_BUCKETS],
    /// Brick-steps per bucket, cumulative.
    pub bucket_steps: [u64; MAX_BUCKETS],
    /// Brick-steps actually executed.
    pub actual_tile_steps: u64,
    /// Brick-steps the all-finest run would have executed.
    pub all_finest_tile_steps: u64,
}

impl WorkReport {
    pub fn saved_tile_steps(&self) -> u64 {
        self.all_finest_tile_steps
            .saturating_sub(self.actual_tile_steps)
    }

    /// Fraction of all-finest brick-steps that bucketing avoided.
    pub fn saved_fraction(&self) -> f64 {
        if self.all_finest_tile_steps == 0 {
            0.0
        } else {
            self.saved_tile_steps() as f64 / self.all_finest_tile_steps as f64
        }
    }

    /// Bricks per bucket, most recent interval.
    pub fn tiles_per_bucket(&self) -> &[u64] {
        &self.bucket_tiles[..usize::from(self.bucket_levels)]
    }

    /// Buckets that ever did work.
    pub fn active_buckets(&self) -> usize {
        self.bucket_steps.iter().filter(|&&steps| steps > 0).count()
    }
}

/// N-level time schedule over a sparse space.
#[derive(Debug, Clone)]
pub struct Schedule {
    config: ScheduleConfig,
    buckets: u8,
    refine_threshold: Option<f64>,
    plan: Plan,
    state: BTreeMap<Key, BrickState>,
    stats: ScheduleStats,
}

impl Schedule {
    /// Two-bucket schedule, as in the original design.
    pub fn new(config: ScheduleConfig) -> Self {
        Self::with_buckets(config, DEFAULT_BUCKETS)
    }

    /// Schedule with `buckets` time-step levels (`2..=4`).
    ///
    /// # Panics
    ///
    /// Panics if `buckets` is outside `2..=4`.
    pub fn with_buckets(config: ScheduleConfig, buckets: u8) -> Self {
        assert!(
            (2..=MAX_BUCKETS as u8).contains(&buckets),
            "the schedule supports 2..={MAX_BUCKETS} buckets, got {buckets}"
        );
        Self {
            config,
            buckets,
            refine_threshold: None,
            plan: Plan::default(),
            state: BTreeMap::new(),
            stats: ScheduleStats::default(),
        }
    }

    /// Turns on the refinement trigger with `threshold` on the indicator.
    pub fn with_refinement(mut self, threshold: f64) -> Self {
        self.refine_threshold = Some(threshold);
        self
    }

    /// Turns the refinement trigger on (`Some`) or off (`None`).
    pub fn set_refine_threshold(&mut self, threshold: Option<f64>) {
        self.refine_threshold = threshold;
    }

    pub fn config(&self) -> &ScheduleConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut ScheduleConfig {
        &mut self.config
    }

    pub fn stats(&self) -> &ScheduleStats {
        &self.stats
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Number of time-step buckets (2..=4).
    pub fn bucket_levels(&self) -> u8 {
        self.buckets
    }

    /// Step size of bucket `b`: `2^b * dt`.
    pub fn bucket_dt(&self, b: usize) -> f64 {
        self.config.dt * (1u32 << b) as f64
    }

    /// Finest substeps in one master interval: `2^(N-1)`.
    pub fn master_substeps(&self) -> u32 {
        1u32 << (self.buckets - 1)
    }

    /// Master substeps between two steps of bucket `b`: `2^b`.
    pub fn bucket_period(&self, b: usize) -> u32 {
        1u32 << b
    }

    /// Largest bucket a brick with this activity may use.
    ///
    /// The step budget is `dt * fine_activity`: a brick may stretch its step to
    /// `dt * fine_activity / activity`, and buckets are powers of two below
    /// that, which is the local CFL condition.
    pub fn bucket_for_activity(&self, activity: f64) -> usize {
        bucket_for_activity(self.config.fine_activity, activity, self.buckets)
    }

    pub fn is_asleep(&self, key: Key) -> bool {
        self.state.get(&key).is_some_and(|state| state.asleep)
    }

    /// Keys currently inert, in space-filling order.
    pub fn asleep(&self) -> Vec<Key> {
        self.state
            .iter()
            .filter_map(|(&key, state)| state.asleep.then_some(key))
            .collect()
    }

    /// Partitions the space for the next master interval and ages quiet
    /// bricks towards sleep. Called once per interval, before its substeps.
    ///
    /// When a refinement threshold is configured the plan also carries the
    /// gradient recommendation in [`Plan::refine`].
    pub fn plan_interval(
        &mut self,
        space: &Space,
        activity: &mut dyn FnMut(&Key, &Tile) -> f64,
    ) -> Plan {
        self.plan_interval_inner(
            space,
            activity,
            None,
            &mut |_| usize::MAX,
            StepLimit::UNRESTRICTED,
        )
    }

    /// Like [`Self::plan_interval`], with a per-brick bucket limit: `cap` returns
    /// the coarsest bucket a brick may use. A brick with a small gradient can
    /// still be near its stability limit, which the activity does not show.
    pub fn plan_interval_capped(
        &mut self,
        space: &Space,
        activity: &mut dyn FnMut(&Key, &Tile) -> f64,
        cap: &mut dyn FnMut(&Key) -> usize,
    ) -> Plan {
        self.plan_interval_inner(space, activity, None, cap, StepLimit::UNRESTRICTED)
    }

    /// Like [`Self::plan_interval`], but measures the refinement indicator with
    /// `projection` (e.g. a projected residual) instead of the max gradient.
    pub fn plan_interval_projected(
        &mut self,
        space: &Space,
        activity: &mut dyn FnMut(&Key, &Tile) -> f64,
        projection: &mut dyn FnMut(&Key, &Tile) -> f64,
    ) -> Plan {
        self.plan_interval_inner(
            space,
            activity,
            Some(projection),
            &mut |_| usize::MAX,
            StepLimit::UNRESTRICTED,
        )
    }

    pub(crate) fn plan_advection(
        &mut self,
        space: &Space,
        limit: StepLimit,
        velocity: [f64; 2],
    ) -> Plan {
        let awake = self.config.sleep_activity;
        self.plan_interval_inner(
            space,
            &mut |_, tile| transport_gradient(space, tile, velocity, awake),
            None,
            &mut |_| usize::MAX,
            limit,
        )
    }

    fn plan_interval_inner(
        &mut self,
        space: &Space,
        activity: &mut dyn FnMut(&Key, &Tile) -> f64,
        projection: Option<RefineProbe<'_>>,
        cap: &mut dyn FnMut(&Key) -> usize,
        limit: StepLimit,
    ) -> Plan {
        let mut plan = Plan {
            deeper: vec![Vec::new(); usize::from(self.buckets - 2)],
            refine: RefineReport {
                measure: if projection.is_some() {
                    RefineMeasure::Residual
                } else {
                    RefineMeasure::Gradient
                },
                threshold: self.refine_threshold,
                ..RefineReport::default()
            },
            ..Plan::default()
        };
        let mut projection = projection;
        let mut asleep = 0usize;
        for (key, tile) in space.iter_active_tiles() {
            let key = *key;
            if let Some(threshold) = self.refine_threshold {
                let measured = match projection.as_mut() {
                    Some(probe) => (**probe)(&key, tile),
                    None => max_gradient(space, key, tile),
                };
                plan.refine.evaluated += 1;
                if measured > threshold {
                    plan.refine
                        .candidates
                        .push(RefineCandidate { key, measured });
                }
            }
            if self.is_asleep(key) {
                asleep += 1;
                continue;
            }
            let activity = activity(&key, tile);
            let fell_asleep = {
                let state = self.state.entry(key).or_default();
                if activity < self.config.sleep_activity {
                    state.quiet += 1;
                    if state.quiet >= self.config.sleep_after {
                        state.asleep = true;
                    }
                } else {
                    state.quiet = 0;
                }
                state.asleep
            };
            if fell_asleep {
                self.stats.sleeps += 1;
                asleep += 1;
                continue;
            }
            let limit = limit.max_bucket.min(cap(&key));
            match self.bucket_for_activity(activity).min(limit) {
                0 => plan.fine.push(key),
                1 => plan.coarse.push(key),
                b => plan.deeper[b - 2].push(key),
            }
        }
        plan.asleep = asleep;
        plan.refine
            .candidates
            .sort_by(|a, b| b.measured.total_cmp(&a.measured));

        self.stats.intervals += 1;
        self.stats.bucket_levels = self.buckets;
        self.stats.refine_flags += plan.refine.candidates.len() as u64;
        let mut tiles = [0u64; MAX_BUCKETS];
        for (bucket, keys) in plan.buckets().enumerate() {
            tiles[bucket] = keys.len() as u64;
        }
        self.stats.bucket_tiles = tiles;
        let live: u64 = tiles.iter().sum();
        self.stats.all_finest_tile_steps +=
            live * u64::from(self.master_substeps() * limit.subdivisions);
        self.plan = plan.clone();
        plan
    }

    /// Clears sleep and quiet history after an external change to the field
    /// or its boundary conditions, preserving configuration and work counters.
    pub fn reset_activity(&mut self) {
        self.stats.wakes += self.state.values().filter(|state| state.asleep).count() as u64;
        self.state.clear();
    }

    /// Wakes a brick; returns `false` if it was already awake.
    pub fn wake(&mut self, key: Key) -> bool {
        let state = self.state.entry(key).or_default();
        if !state.asleep {
            return false;
        }
        state.asleep = false;
        state.quiet = 0;
        self.stats.wakes += 1;
        true
    }

    pub(crate) fn record_bucket_steps(&mut self, bucket: usize, bricks: usize) {
        if bucket >= MAX_BUCKETS {
            return;
        }
        self.stats.bucket_tile_steps[bucket] += bricks as u64;
        match bucket {
            0 => self.stats.fine_tile_steps += bricks as u64,
            1 => self.stats.coarse_tile_steps += bricks as u64,
            _ => {}
        }
    }

    pub(crate) fn record_sleep(&mut self, initial: usize, woken: usize) {
        // The plan accounted only for tiles awake at the interval start.
        self.stats.all_finest_tile_steps += woken as u64;
        self.stats.skipped_tile_steps += (initial - woken) as u64;
    }
}

/// Default activity measure: the largest value difference between a brick's
/// cells and their stored neighbours (a discrete max gradient).
pub fn max_gradient(space: &Space, _key: Key, tile: &Tile) -> f64 {
    transport_gradient(space, tile, [0.0; 2], 0.)
}

fn transport_gradient(space: &Space, tile: &Tile, velocity: [f64; 2], awake: f64) -> f64 {
    let mut activity = 0.0f64;
    for (cell, value) in tile.cells() {
        for (face, neighbour) in [
            Cell::new(cell.x + 1, cell.y),
            Cell::new(cell.x - 1, cell.y),
            Cell::new(cell.x, cell.y + 1),
            Cell::new(cell.x, cell.y - 1),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(other) = space.get(neighbour) {
                activity = activity.max((other - value).abs());
            } else if velocity[face / 2] != 0.0 {
                // The wall face has zero flux even when all interior values
                // agree. The normal transport still changes the edge cell.
                // Keep the tile awake without inflating its gradient for
                // bucket selection. The separate CFL limit bounds the step.
                activity = activity.max(value.abs().min(awake));
            }
        }
    }
    activity
}

/// Bucket a brick with `activity` uses under a `buckets`-level schedule.
///
/// This is the local CFL rule shared by the 2D and 3D schedules: activity at
/// or above `fine_activity` stays in bucket 0, and each halving of activity
/// moves the brick one bucket coarser, clamped to `buckets - 1`.
pub fn bucket_for_activity(fine_activity: f64, activity: f64, buckets: u8) -> usize {
    let levels = usize::from(buckets);
    if fine_activity <= 0.0 || activity >= fine_activity {
        return 0;
    }
    if activity.is_nan() || activity <= 0.0 {
        return levels - 1;
    }
    // Test the budget directly to avoid rounding up just below a power of two.
    let mut bucket = 0;
    let mut cost = activity;
    while bucket + 1 < levels && 2.0 * cost <= fine_activity {
        bucket += 1;
        cost *= 2.0;
    }
    bucket
}

/// Coarsest bucket whose step keeps a brick's Courant number at or below one,
/// given its Courant number `cfl` for the finest step.
pub fn bucket_for_cfl(cfl: f64) -> usize {
    (0..MAX_BUCKETS)
        .rev()
        .find(|bucket| cfl * f64::from(1u32 << bucket) <= 1.0)
        .unwrap_or(0)
}

/// Activity that ignores the values themselves and only reports motion, for
/// cases where a uniformly filled region should not stay awake.
pub fn sum_abs_deviation(tile: &Tile) -> f64 {
    let mean = if tile.values().is_empty() {
        0.0
    } else {
        tile.values().iter().sum::<f64>() / tile.values().len() as f64
    };
    tile.values()
        .iter()
        .map(|value| (value - mean).abs())
        .fold(0.0, f64::max)
}
