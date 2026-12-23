//! A moving front crossing a split region.
//!
//! The demo runs one physical time interval at three resolutions over the same
//! domain: an adaptive [`Patch`] that refines along the front and coarsens
//! behind it, a uniformly fine patch and a flat base-resolution patch. All
//! three use the same upwind sweep and the same coarse step `dt`, so the only
//! difference is the brick layout and the cell size, and the adaptive run's
//! error can be compared with the flat run against the uniformly fine
//! reference.
//!
//! Refinement is driven by [`Patch::gradients`]: a brick above
//! `refine_gradient` is split, and four children whose peak gradient falls
//! below `merge_gradient` are merged. The two thresholds are deliberately
//! different (hysteresis), and a brick merged in one interval is not split
//! again in the same interval, so the patch does not oscillate.

use std::collections::{BTreeMap, BTreeSet};

use crate::key::Key;

use super::{Flow, Patch, RefineError};

/// Tuning for the moving-front demonstration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrontConfig {
    /// Base (level-0) bricks covering the domain.
    pub bricks: [u32; 2],
    /// Deeper refinement is not allowed beyond this level.
    pub max_level: u8,
    /// Advection velocity in base cells per unit time.
    pub velocity: [f64; 2],
    /// Coarsest time step; level-`l` bricks take `dt / 2^l`.
    pub dt: f64,
    /// Master intervals to advance.
    pub intervals: u32,
    /// Split a brick whose gradient exceeds this (value per base cell).
    pub refine_gradient: f64,
    /// Merge four children whose peak gradient stays below this.
    pub merge_gradient: f64,
}

impl Default for FrontConfig {
    fn default() -> Self {
        Self {
            bricks: [8, 2],
            max_level: 2,
            velocity: [0.6, 0.0],
            dt: 1.0,
            intervals: 45,
            refine_gradient: 0.06,
            merge_gradient: 0.02,
        }
    }
}

/// One run and its ledger.
#[derive(Debug, Clone)]
pub struct Run {
    pub patch: Patch,
    pub splits: u64,
    pub merges: u64,
    /// Mass moved from pending registers into children at splits.
    pub split_reflux: f64,
    /// Mass moved from child registers into parents at merges.
    pub merge_reflux: f64,
    /// Cumulative absolute mass routed through coarse–fine registers.
    pub register_traffic: f64,
    /// Signed register mass in flight when the run ended.
    pub register_in_flight: f64,
    /// Absolute register mass the closing flush applied.
    pub register_closed: f64,
    /// Absolute register mass left after the closing flush (the residual).
    pub register_residual: f64,
    /// Largest absolute pending register mass seen at an interval boundary.
    pub peak_pending: f64,
    pub mass_start: f64,
    pub mass_end: f64,
    pub dt: f64,
    pub intervals: u32,
    /// Bricks in the final layout.
    pub bricks: usize,
    /// Count of cells at each level, indexed by level.
    pub cells_per_level: Vec<usize>,
}

impl Run {
    /// Relative change in total mass.
    pub fn mass_drift(&self) -> f64 {
        if self.mass_start == 0.0 {
            (self.mass_end - self.mass_start).abs()
        } else {
            (self.mass_end - self.mass_start).abs() / self.mass_start.abs()
        }
    }

    /// Register mass still unapplied after the closing flush, relative to the
    /// conserved total.
    pub fn register_residual_relative(&self) -> f64 {
        if self.mass_start == 0.0 {
            self.register_residual
        } else {
            self.register_residual / self.mass_start.abs()
        }
    }

    /// Physical time advanced.
    pub fn time(&self) -> f64 {
        self.dt * f64::from(self.intervals)
    }
}

/// Adaptive run: split where the field changes, merge where it is calm.
pub fn refined(cfg: &FrontConfig, initial: impl Fn(f64, f64) -> f64) -> Result<Run, RefineError> {
    let mut patch = Patch::uniform(cfg.max_level, 0, cfg.bricks, initial)?;
    let flow = Flow::new(cfg.velocity);
    let mass_start = patch.mass();
    for _ in 0..cfg.intervals {
        adapt(&mut patch, cfg);
        patch.advance(&flow, cfg.dt);
    }
    let in_flight = patch.pending_net();
    let closed = patch.flush_registers();
    let residual = patch.pending_mass();
    Ok(finish(
        patch,
        mass_start,
        in_flight,
        closed,
        residual,
        cfg.dt,
        cfg.intervals,
    ))
}

/// Fixed-resolution run at `level` over the whole domain.
pub fn uniform(
    cfg: &FrontConfig,
    level: u8,
    initial: impl Fn(f64, f64) -> f64,
) -> Result<Run, RefineError> {
    let mut patch = Patch::uniform(cfg.max_level.max(level), level, cfg.bricks, initial)?;
    let flow = Flow::new(cfg.velocity);
    let mass_start = patch.mass();
    for _ in 0..cfg.intervals {
        patch.advance(&flow, cfg.dt);
    }
    let in_flight = patch.pending_net();
    let closed = patch.flush_registers();
    let residual = patch.pending_mass();
    Ok(finish(
        patch,
        mass_start,
        in_flight,
        closed,
        residual,
        cfg.dt,
        cfg.intervals,
    ))
}

fn finish(
    patch: Patch,
    mass_start: f64,
    register_in_flight: f64,
    register_closed: f64,
    register_residual: f64,
    dt: f64,
    intervals: u32,
) -> Run {
    let stats = patch.stats();
    let mut cells_per_level = vec![0usize; usize::from(patch.used_max_level()) + 1];
    for (key, _) in patch.bricks() {
        cells_per_level[usize::from(key.level())] += super::BRICK_SIDE * super::BRICK_SIDE;
    }
    Run {
        splits: stats.splits,
        merges: stats.merges,
        split_reflux: stats.split_reflux,
        merge_reflux: stats.merge_reflux,
        register_traffic: stats.register_traffic,
        register_in_flight,
        register_closed,
        register_residual,
        peak_pending: stats.peak_pending,
        mass_start,
        mass_end: patch.mass(),
        dt,
        intervals,
        bricks: patch.bricks_len(),
        cells_per_level,
        patch,
    }
}

/// Splits and merges the patch according to the two gradient thresholds.
pub fn adapt(patch: &mut Patch, cfg: &FrontConfig) {
    let mut merged: BTreeSet<Key> = BTreeSet::new();
    let mut groups: BTreeMap<Key, (usize, f64)> = BTreeMap::new();
    for (key, gradient) in patch.gradients() {
        if let Some(parent) = Patch::parent_of(key) {
            let entry = groups.entry(parent).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 = entry.1.max(gradient);
        }
    }
    let calm: Vec<Key> = groups
        .into_iter()
        .filter(|(_, (count, peak))| *count == 4 && *peak < cfg.merge_gradient)
        .map(|(parent, _)| parent)
        .collect();
    for parent in calm {
        if patch.has_children(parent) && patch.merge(parent).is_ok() {
            merged.insert(parent);
        }
    }
    let flagged: Vec<Key> = patch
        .gradients()
        .into_iter()
        .filter(|(key, gradient)| {
            *gradient > cfg.refine_gradient && key.level() < cfg.max_level && !merged.contains(key)
        })
        .map(|(key, _)| key)
        .collect();
    for key in flagged {
        if patch.can_split(key) {
            let _ = patch.split(key);
        }
    }
}

/// Mean absolute difference between two patches on the base cell grid.
pub fn l1_error(reference: &Patch, other: &Patch) -> f64 {
    let cells = reference.base_extent();
    let expected = reference.restrict(0, cells);
    let actual = other.restrict(0, cells);
    let n = expected.len();
    if n == 0 {
        return 0.0;
    }
    expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / n as f64
}

/// Largest absolute difference between two patches on the base cell grid.
pub fn linf_error(reference: &Patch, other: &Patch) -> f64 {
    let cells = reference.base_extent();
    let expected = reference.restrict(0, cells);
    let actual = other.restrict(0, cells);
    expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}
