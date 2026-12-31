//! N-level local time-stepping over a sparse 3D space.
//!
//! The 3D schedule mirrors [`crate::schedule::Schedule`] and shares its
//! bucket rule ([`crate::schedule::bucket_for_activity`]): a brick's local
//! activity picks the coarsest bucket whose power-of-two step keeps
//! `activity * step` inside the activity budget, and quiet bricks sleep until a
//! boundary flux wakes them. Only the key and brick types differ, plus the
//! halo that the activity measure walks.

use std::collections::BTreeMap;

use crate::key3d::{Cell3, Key3};
use crate::schedule::{
    DEFAULT_BUCKETS, MAX_BUCKETS, ScheduleConfig, ScheduleStats, StepLimit, WorkReport,
    bucket_for_activity,
};
use crate::space3d::{Space3, Tile3};

/// Per-brick bookkeeping owned by the 3D schedule.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct BrickState3 {
    quiet: u32,
    asleep: bool,
}

/// Bricks partitioned into time-step buckets for one master interval.
///
/// Mirrors [`crate::schedule::Plan`] without the 2D refinement report.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plan3 {
    /// Bucket 0: bricks advanced with `dt` on every substep.
    pub fine: Vec<Key3>,
    /// Bucket 1: bricks advanced with `2dt` once per two substeps.
    pub coarse: Vec<Key3>,
    /// Buckets `2..`: `deeper[b - 2]` advances with `2^b * dt`.
    pub deeper: Vec<Vec<Key3>>,
    /// Bricks that were inert for this whole interval.
    pub asleep: usize,
}

impl Plan3 {
    pub fn is_empty(&self) -> bool {
        self.fine.is_empty() && self.coarse.is_empty() && self.deeper.iter().all(Vec::is_empty)
    }

    /// Buckets in order, starting with the finest.
    pub fn buckets(&self) -> impl Iterator<Item = &[Key3]> {
        std::iter::once(self.fine.as_slice())
            .chain(std::iter::once(self.coarse.as_slice()))
            .chain(self.deeper.iter().map(Vec::as_slice))
    }

    /// Number of buckets in this plan.
    pub fn bucket_count(&self) -> usize {
        2 + self.deeper.len()
    }

    /// Bricks of bucket `b`; empty if the plan has no such bucket.
    pub fn bucket(&self, b: usize) -> &[Key3] {
        match b {
            0 => &self.fine,
            1 => &self.coarse,
            _ => self.deeper.get(b - 2).map_or(&[], Vec::as_slice),
        }
    }

    /// Bricks advanced this interval, finest bucket first.
    pub fn awake_tiles(&self) -> impl Iterator<Item = &Key3> {
        self.buckets().flatten()
    }
}

/// N-level time schedule over a sparse 3D space.
#[derive(Debug, Clone)]
pub struct Schedule3 {
    config: ScheduleConfig,
    buckets: u8,
    plan: Plan3,
    state: BTreeMap<Key3, BrickState3>,
    stats: ScheduleStats,
}

impl Schedule3 {
    /// Two-bucket schedule, matching the original two-level design.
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
            plan: Plan3::default(),
            state: BTreeMap::new(),
            stats: ScheduleStats::default(),
        }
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

    pub fn plan(&self) -> &Plan3 {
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
    pub fn bucket_for_activity(&self, activity: f64) -> usize {
        bucket_for_activity(self.config.fine_activity, activity, self.buckets)
    }

    pub fn is_asleep(&self, key: Key3) -> bool {
        self.state.get(&key).is_some_and(|state| state.asleep)
    }

    /// Keys currently inert, in space-filling order.
    pub fn asleep(&self) -> Vec<Key3> {
        self.state
            .iter()
            .filter_map(|(&key, state)| state.asleep.then_some(key))
            .collect()
    }

    /// Partitions the space for the next master interval and ages quiet
    /// bricks towards sleep. Called once per interval, before its substeps.
    pub fn plan_interval(
        &mut self,
        space: &Space3,
        activity: &mut dyn FnMut(&Key3, &Tile3) -> f64,
    ) -> Plan3 {
        self.plan_interval_inner(
            space,
            activity,
            &mut |_| usize::MAX,
            StepLimit::UNRESTRICTED,
        )
    }

    /// Like [`Self::plan_interval`], with a per-brick bucket limit: `cap` returns
    /// the coarsest bucket a brick may use. A brick with a small gradient can
    /// still be near its stability limit, which the activity does not show.
    pub fn plan_interval_capped(
        &mut self,
        space: &Space3,
        activity: &mut dyn FnMut(&Key3, &Tile3) -> f64,
        cap: &mut dyn FnMut(&Key3) -> usize,
    ) -> Plan3 {
        self.plan_interval_inner(space, activity, cap, StepLimit::UNRESTRICTED)
    }

    pub(crate) fn plan_advection(
        &mut self,
        space: &Space3,
        limit: StepLimit,
        velocity: [f64; 3],
    ) -> Plan3 {
        let awake = self.config.sleep_activity;
        self.plan_interval_inner(
            space,
            &mut |_, tile| transport_gradient(space, tile, velocity, awake),
            &mut |_| usize::MAX,
            limit,
        )
    }

    fn plan_interval_inner(
        &mut self,
        space: &Space3,
        activity: &mut dyn FnMut(&Key3, &Tile3) -> f64,
        cap: &mut dyn FnMut(&Key3) -> usize,
        limit: StepLimit,
    ) -> Plan3 {
        let mut plan = Plan3 {
            deeper: vec![Vec::new(); usize::from(self.buckets - 2)],
            ..Plan3::default()
        };
        let mut asleep = 0usize;
        for (key, tile) in space.iter_active_tiles() {
            let key = *key;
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

        self.stats.intervals += 1;
        self.stats.bucket_levels = self.buckets;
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
    pub fn wake(&mut self, key: Key3) -> bool {
        let state = self.state.entry(key).or_default();
        if !state.asleep {
            return false;
        }
        state.asleep = false;
        state.quiet = 0;
        self.stats.wakes += 1;
        true
    }

    /// Measured work versus the all-finest counterfactual.
    pub fn work(&self) -> WorkReport {
        self.stats.work()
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
/// cells and their stored six-way neighbours (a discrete max gradient).
pub fn max_gradient(space: &Space3, _key: Key3, tile: &Tile3) -> f64 {
    transport_gradient(space, tile, [0.0; 3], 0.)
}

fn transport_gradient(space: &Space3, tile: &Tile3, velocity: [f64; 3], awake: f64) -> f64 {
    let mut activity = 0.0f64;
    for (cell, value) in tile.cells() {
        for (face, neighbour) in [
            Cell3::new(cell.x + 1, cell.y, cell.z),
            Cell3::new(cell.x - 1, cell.y, cell.z),
            Cell3::new(cell.x, cell.y + 1, cell.z),
            Cell3::new(cell.x, cell.y - 1, cell.z),
            Cell3::new(cell.x, cell.y, cell.z + 1),
            Cell3::new(cell.x, cell.y, cell.z - 1),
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

/// Activity that ignores the values themselves and only reports deviation,
/// for cases where a uniformly filled region should not stay awake.
pub fn sum_abs_deviation(tile: &Tile3) -> f64 {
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
