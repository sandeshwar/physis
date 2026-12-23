//! Two-level local time-stepping with analytical sleep and wake.
//!
//! Every coarse interval runs two fine substeps of `dt`. Bricks whose activity
//! (supplied by the caller, e.g. [`max_gradient`]) reaches
//! [`ScheduleConfig::fine_activity`] are advanced on every substep; the rest
//! are advanced once per coarse interval with `2dt`. Bricks that stay quiet
//! for [`ScheduleConfig::sleep_after`] intervals go inert: they are dropped
//! from both buckets, take no steps and keep their values frozen until a
//! boundary flux wakes them.

use std::collections::{BTreeMap, BTreeSet};

use crate::key::{Cell, Key};
use crate::space::{Space, Tile};

/// Tuning for the two-level schedule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduleConfig {
    /// Fine time step. Coarse bricks advance with `2 * dt`.
    pub dt: f64,
    /// Activity at or above this value puts a brick in the fine bucket.
    pub fine_activity: f64,
    /// Activity below this value counts as quiet.
    pub sleep_activity: f64,
    /// Consecutive quiet coarse intervals before a brick sleeps.
    pub sleep_after: u32,
    /// Boundary flux magnitude (per substep) that wakes a sleeping brick.
    /// Zero wakes on any non-zero flux, which keeps mass exact.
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

/// Tiles partitioned into the two time-step buckets for one coarse interval.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    /// Bricks advanced with `dt` on every substep.
    pub fine: Vec<Key>,
    /// Bricks advanced once with `2dt` at the coarse boundary.
    pub coarse: Vec<Key>,
    /// Bricks that were inert for this whole interval.
    pub asleep: usize,
}

impl Plan {
    pub fn is_empty(&self) -> bool {
        self.fine.is_empty() && self.coarse.is_empty()
    }
}

/// Counters for what the schedule actually did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScheduleStats {
    /// Coarse intervals advanced.
    pub intervals: u64,
    /// Fine brick-substeps executed.
    pub fine_tile_steps: u64,
    /// Coarse brick-steps executed (one per coarse interval per brick).
    pub coarse_tile_steps: u64,
    /// Brick-substeps skipped because the brick was asleep.
    pub skipped_tile_steps: u64,
    /// Transitions into sleep.
    pub sleeps: u64,
    /// Wakes triggered by a boundary flux.
    pub wakes: u64,
}

impl ScheduleStats {
    pub fn total_tile_steps(&self) -> u64 {
        self.fine_tile_steps + self.coarse_tile_steps
    }
}

/// Two-level time schedule over a sparse space.
#[derive(Debug, Clone)]
pub struct Schedule {
    config: ScheduleConfig,
    plan: Plan,
    state: BTreeMap<Key, BrickState>,
    stats: ScheduleStats,
}

impl Schedule {
    pub fn new(config: ScheduleConfig) -> Self {
        Self {
            config,
            plan: Plan::default(),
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

    pub fn plan(&self) -> &Plan {
        &self.plan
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

    /// Partitions the space for the next coarse interval and ages quiet
    /// bricks towards sleep. Called once per coarse interval, before the two
    /// fine substeps.
    pub fn plan_interval(
        &mut self,
        space: &Space,
        activity: &mut dyn FnMut(&Key, &Tile) -> f64,
    ) -> Plan {
        let mut plan = Plan::default();
        let mut asleep = BTreeSet::new();
        for (key, tile) in space.iter_active_tiles() {
            let key = *key;
            let asleep_now = self.state.get(&key).is_some_and(|state| state.asleep);
            if asleep_now {
                asleep.insert(key);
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
                asleep.insert(key);
                continue;
            }
            if activity >= self.config.fine_activity {
                plan.fine.push(key);
            } else {
                plan.coarse.push(key);
            }
        }
        plan.asleep = asleep.len();
        self.plan = plan.clone();
        self.stats.intervals += 1;
        plan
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

    pub(crate) fn record_fine_steps(&mut self, bricks: usize) {
        self.stats.fine_tile_steps += bricks as u64;
    }

    pub(crate) fn record_coarse_steps(&mut self, bricks: usize) {
        self.stats.coarse_tile_steps += bricks as u64;
    }

    pub(crate) fn record_skipped(&mut self, bricks: usize) {
        self.stats.skipped_tile_steps += bricks as u64;
    }
}

/// Default activity measure: the largest value difference between a brick's
/// cells and their stored neighbours (a discrete max gradient).
pub fn max_gradient(space: &Space, _key: Key, tile: &Tile) -> f64 {
    let mut activity = 0.0f64;
    for (cell, value) in tile.cells() {
        for neighbour in [
            Cell::new(cell.x + 1, cell.y),
            Cell::new(cell.x - 1, cell.y),
            Cell::new(cell.x, cell.y + 1),
            Cell::new(cell.x, cell.y - 1),
        ] {
            if let Some(other) = space.get(neighbour) {
                activity = activity.max((other - value).abs());
            }
        }
    }
    activity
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
