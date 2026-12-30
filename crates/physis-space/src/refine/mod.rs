//! Adaptive bricks: splitting, merging and a conservative coarse–fine
//! interface.
//!
//! [`crate::schedule::Plan::refine`] only *recommends* refinements. This
//! module acts on those recommendations for a patch of bricks that share one
//! physical domain, using a resolution convention in which a level-`l` brick
//! holds `8 x 8` cells of size `2^-l` base cells: level `0` is the coarse base
//! resolution and every split doubles the local resolution. A level-0 brick
//! therefore covers exactly four level-1 bricks, one per quadrant.
//!
//! # Split and merge
//!
//! [`Patch::split`] replaces a brick by its four quadrants and injects the
//! parent's piecewise-constant field into them (every child cell copies the
//! parent cell that contains it). [`Patch::merge`] retires four calm children
//! and carries their average back up. Splitting keeps the parent field in
//! [`Patch::retained`], and the merge writes `parent + mean(child - parent)`,
//! which is the area-weighted child average but returns the parent field
//! bitwise when the children were injected and never touched — so a
//! split/merge cycle is lossless.
//!
//! # Conservative interface
//!
//! Faces between cells of different levels share a flux register: the finer
//! side computes the upwind transfer and applies its own share immediately,
//! while the coarse share is accumulated per coarse cell and applied when that
//! coarse cell takes its next step. Every piece of a face contributes an
//! antisymmetric pair of transfers with the same magnitude, so mass is
//! conserved across a resolution change; `Patch::pending_mass` measures what
//! is still in flight and [`Patch::flush_registers`] drains it at the end of a
//! run. Splitting or merging a brick that still has pending register mass
//! moves that mass onto the surviving cells, which is the reflux required when
//! a resolution changes mid-run.
//!
//! The time integrator is a first-order upwind sweep: every cell at a given
//! level takes one step of `dt / 2^level` per interval, so all levels share
//! one Courant number. Coarser levels step first and the finer levels subcycle,
//! which leaves the coarse cell's boundary for the register to land on.
//!
//! ```
//! use physis_space::Key;
//! use physis_space::refine::Patch;
//!
//! let mut patch = Patch::uniform(1, 0, [1, 1], |x, y| 1.0 + 0.1 * x + 0.2 * y).unwrap();
//! let key = Key::new(0, [0, 0]);
//! let mass = patch.mass();
//! let parent = patch.brick(key).unwrap().values().to_vec();
//!
//! patch.split(key).unwrap();
//! assert!(patch.brick(key).is_none());
//! patch.merge(key).unwrap();
//!
//! // The child average lands back on the parent field bit for bit.
//! assert_eq!(patch.brick(key).unwrap().values(), parent.as_slice());
//! assert_eq!(patch.mass(), mass);
//! ```

pub mod front;

pub mod thermal;
use thermal::Transport;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use crate::key::Key;

/// Cells per brick side, at every refinement level.
pub const BRICK_SIDE: usize = 8;

/// Cell size of a level-`level` cell, in base cells.
pub fn cell_size(level: u8) -> f64 {
    1.0 / (1u64 << level) as f64
}

/// Uniform advection velocity in base cells per unit time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flow {
    pub velocity: [f64; 2],
}

impl Flow {
    pub fn new(velocity: [f64; 2]) -> Self {
        Self { velocity }
    }
}

/// Errors from refining or coarsening a patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefineError {
    /// The requested level cannot exist in this patch.
    LevelOutOfRange { level: u8, max_level: u8 },
    /// The patch must cover at least one base brick.
    EmptyDomain,
    /// The scaled brick extent overflows addressable coordinates.
    DomainOverflow,
    /// No brick exists at this key.
    MissingBrick { key: Key },
    /// A brick already exists at this key.
    Occupied { key: Key },
    /// The brick is already at the patch's finest level.
    AtFinestLevel { key: Key },
    /// One or more of the four children is missing.
    NoChildren { key: Key },
    /// The parent still exists, so its children cannot be merged into it.
    ParentPresent { key: Key },
}

impl fmt::Display for RefineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LevelOutOfRange { level, max_level } => {
                write!(f, "level {level} is outside 0..={max_level} for this patch")
            }
            Self::EmptyDomain => write!(f, "a patch needs at least one brick"),
            Self::DomainOverflow => write!(f, "patch brick extent overflows u32"),
            Self::MissingBrick { key } => write!(f, "no brick at {key:?}"),
            Self::Occupied { key } => write!(f, "a brick already exists at {key:?}"),
            Self::AtFinestLevel { key } => {
                write!(f, "brick {key:?} is already at the finest level")
            }
            Self::NoChildren { key } => write!(f, "brick {key:?} has no four children"),
            Self::ParentPresent { key } => write!(f, "brick {key:?} still exists"),
        }
    }
}

impl std::error::Error for RefineError {}

/// One dense brick of `BRICK_SIDE x BRICK_SIDE` cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Brick {
    level: u8,
    tile: [u32; 2],
    values: Vec<f64>,
}

impl Brick {
    fn filled(level: u8, tile: [u32; 2], f: impl Fn(f64, f64) -> f64) -> Self {
        let h = cell_size(level);
        let mut values = Vec::with_capacity(BRICK_SIDE * BRICK_SIDE);
        for j in 0..BRICK_SIDE {
            for i in 0..BRICK_SIDE {
                let gx = i64::from(tile[0]) * BRICK_SIDE as i64 + i as i64;
                let gy = i64::from(tile[1]) * BRICK_SIDE as i64 + j as i64;
                values.push(f((gx as f64 + 0.5) * h, (gy as f64 + 0.5) * h));
            }
        }
        Self {
            level,
            tile,
            values,
        }
    }

    pub fn level(&self) -> u8 {
        self.level
    }

    pub fn tile(&self) -> [u32; 2] {
        self.tile
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    pub fn value(&self, local_x: usize, local_y: usize) -> f64 {
        self.values[local_y * BRICK_SIDE + local_x]
    }
}

/// A physical cell at one level, identified by its global index on that level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CellId {
    level: u8,
    gx: i64,
    gy: i64,
}

/// Outcome of retiring four children into their parent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MergeOutcome {
    pub parent: Key,
    /// Net mass applied to the parent from registers the children still held
    /// (signed: inbound minus outbound across the retired faces).
    pub refluxed_mass: f64,
}

/// Counters and flux-register ledger for a patch.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RefineStats {
    /// Bricks split into four children.
    pub splits: u64,
    /// Groups of four children merged back into a parent.
    pub merges: u64,
    /// Mass moved from coarse registers into children at splits.
    pub split_reflux: f64,
    /// Mass moved from child registers into parents at merges.
    pub merge_reflux: f64,
    /// Cumulative absolute mass routed through the coarse–fine register.
    pub register_traffic: f64,
    /// Largest total pending register mass seen at an interval boundary.
    pub peak_pending: f64,
}

/// Sparse hierarchy of non-overlapping bricks over one physical domain.
#[derive(Debug, Clone)]
pub struct Patch {
    max_level: u8,
    bricks: BTreeMap<Key, Brick>,
    retained: BTreeMap<Key, Vec<f64>>,
    registers: BTreeMap<CellId, f64>,
    stats: RefineStats,
}

impl Patch {
    /// Empty patch with `bricks[0] x bricks[1]` level-0 bricks (zeroed).
    pub fn new(max_level: u8, bricks: [u32; 2]) -> Result<Self, RefineError> {
        Self::build(max_level, 0, bricks, |_, _| 0.0)
    }

    /// Patch covering `bricks[0] x bricks[1]` base bricks entirely at `level`.
    pub fn uniform(
        max_level: u8,
        level: u8,
        bricks: [u32; 2],
        f: impl Fn(f64, f64) -> f64,
    ) -> Result<Self, RefineError> {
        Self::build(max_level, level, bricks, f)
    }

    fn build(
        max_level: u8,
        level: u8,
        bricks: [u32; 2],
        f: impl Fn(f64, f64) -> f64,
    ) -> Result<Self, RefineError> {
        if max_level > crate::MAX_LEVEL {
            return Err(RefineError::LevelOutOfRange {
                level: max_level,
                max_level: crate::MAX_LEVEL,
            });
        }
        if level > max_level {
            return Err(RefineError::LevelOutOfRange { level, max_level });
        }
        if bricks[0] == 0 || bricks[1] == 0 {
            return Err(RefineError::EmptyDomain);
        }
        let scale = 1u32 << level;
        let nx = bricks[0]
            .checked_mul(scale)
            .ok_or(RefineError::DomainOverflow)?;
        let ny = bricks[1]
            .checked_mul(scale)
            .ok_or(RefineError::DomainOverflow)?;
        let mut patch = Self {
            max_level,
            bricks: BTreeMap::new(),
            retained: BTreeMap::new(),
            registers: BTreeMap::new(),
            stats: RefineStats::default(),
        };
        for ty in 0..ny {
            for tx in 0..nx {
                let brick = Brick::filled(level, [tx, ty], &f);
                patch.bricks.insert(Key::new(level, [tx, ty]), brick);
            }
        }
        Ok(patch)
    }

    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Base-cell extent of the domain (`x`, `y`).
    pub fn base_extent(&self) -> [i64; 2] {
        let mut extent = [0i64; 2];
        for brick in self.bricks.values() {
            let h = cell_size(brick.level());
            let side = BRICK_SIDE as f64;
            let x = (f64::from(brick.tile()[0]) + 1.0) * side * h;
            let y = (f64::from(brick.tile()[1]) + 1.0) * side * h;
            extent[0] = extent[0].max(x.round() as i64);
            extent[1] = extent[1].max(y.round() as i64);
        }
        extent
    }

    /// Bricks currently allocated, in level-major Morton order.
    pub fn bricks(&self) -> impl Iterator<Item = (&Key, &Brick)> {
        self.bricks.iter()
    }

    pub fn bricks_len(&self) -> usize {
        self.bricks.len()
    }

    pub fn brick(&self, key: Key) -> Option<&Brick> {
        self.bricks.get(&key)
    }

    /// Mutable access to one brick, used when a device step lands here.
    pub fn brick_mut(&mut self, key: Key) -> Option<&mut Brick> {
        self.bricks.get_mut(&key)
    }

    /// Finest level any brick currently uses.
    pub fn used_max_level(&self) -> u8 {
        self.bricks.keys().map(|key| key.level()).max().unwrap_or(0)
    }

    pub fn stats(&self) -> RefineStats {
        self.stats
    }

    /// Pending coarse–fine register mass as `(level, global cell, mass)`.
    pub fn register_entries(&self) -> Vec<(u8, [i64; 2], f64)> {
        self.registers
            .iter()
            .map(|(id, mass)| (id.level, [id.gx, id.gy], *mass))
            .collect()
    }

    /// Replaces the pending coarse–fine register from `(level, global cell, mass)`.
    pub fn replace_registers(&mut self, entries: &[(u8, [i64; 2], f64)]) {
        self.registers.clear();
        for &(level, [gx, gy], mass) in entries {
            if mass != 0.0 {
                *self
                    .registers
                    .entry(CellId { level, gx, gy })
                    .or_insert(0.0) += mass;
            }
        }
    }

    /// Adds `abs_mass` to the cumulative register traffic ledger.
    pub fn add_register_traffic(&mut self, abs_mass: f64) {
        self.stats.register_traffic += abs_mass;
    }

    /// Updates the peak pending register mass after an externally stepped interval.
    pub fn observe_pending(&mut self) {
        let pending = self.pending_mass();
        self.stats.peak_pending = self.stats.peak_pending.max(pending);
    }

    pub fn retained(&self, key: Key) -> Option<&[f64]> {
        self.retained.get(&key).map(Vec::as_slice)
    }

    /// Value of the cell at `level`, global index `(gx, gy)`.
    pub fn cell_value(&self, level: u8, gx: i64, gy: i64) -> Option<f64> {
        let (key, offset) = self.find_cell(CellId { level, gx, gy })?;
        self.bricks.get(&key).map(|brick| brick.values()[offset])
    }

    /// Mean value over the physical cell at `level`, `(gx, gy)`, averaged over
    /// whatever finer cells currently cover it.
    pub fn average_cell(&self, level: u8, gx: i64, gy: i64) -> Option<f64> {
        let h = cell_size(level);
        let (x0, y0) = (gx as f64 * h, gy as f64 * h);
        let x1 = x0 + h;
        let y1 = y0 + h;
        let mut mass = 0.0;
        let mut area = 0.0;
        for brick in self.bricks.values() {
            let hb = cell_size(brick.level());
            let side = BRICK_SIDE as i64;
            let bx0 = i64::from(brick.tile()[0]) * side;
            let by0 = i64::from(brick.tile()[1]) * side;
            for j in 0..BRICK_SIDE {
                for i in 0..BRICK_SIDE {
                    let cx0 = (bx0 + i as i64) as f64 * hb;
                    let cy0 = (by0 + j as i64) as f64 * hb;
                    let cx1 = cx0 + hb;
                    let cy1 = cy0 + hb;
                    let ox = (x1.min(cx1) - x0.max(cx0)).max(0.0);
                    let oy = (y1.min(cy1) - y0.max(cy0)).max(0.0);
                    if ox > 0.0 && oy > 0.0 {
                        mass += brick.values[j * BRICK_SIDE + i] * ox * oy;
                        area += ox * oy;
                    }
                }
            }
        }
        (area > 0.0).then(|| mass / area)
    }

    /// Area-weighted averages of the whole patch on a uniform `level` grid of
    /// `cells[0] x cells[1]` cells, in row-major order.
    pub fn restrict(&self, level: u8, cells: [i64; 2]) -> Vec<f64> {
        let width = cells[0].max(1) as usize;
        let n = width * cells[1].max(1) as usize;
        let mut mass = vec![0.0f64; n];
        let mut area = vec![0.0f64; n];
        let ht = cell_size(level);
        for brick in self.bricks.values() {
            let hb = cell_size(brick.level());
            let side = BRICK_SIDE as i64;
            let bx0 = i64::from(brick.tile()[0]) * side;
            let by0 = i64::from(brick.tile()[1]) * side;
            for j in 0..BRICK_SIDE {
                for i in 0..BRICK_SIDE {
                    let cx0 = (bx0 + i as i64) as f64 * hb;
                    let cy0 = (by0 + j as i64) as f64 * hb;
                    let cx1 = cx0 + hb;
                    let cy1 = cy0 + hb;
                    let tx0 = (cx0 / ht).floor().max(0.0) as i64;
                    let ty0 = (cy0 / ht).floor().max(0.0) as i64;
                    let tx1 = ((cx1 / ht).ceil() as i64 - 1).min(cells[0] - 1);
                    let ty1 = ((cy1 / ht).ceil() as i64 - 1).min(cells[1] - 1);
                    let value = brick.values[j * BRICK_SIDE + i];
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            let rx0 = tx as f64 * ht;
                            let ry0 = ty as f64 * ht;
                            let ox = ((rx0 + ht).min(cx1) - rx0.max(cx0)).max(0.0);
                            let oy = ((ry0 + ht).min(cy1) - ry0.max(cy0)).max(0.0);
                            if ox > 0.0 && oy > 0.0 {
                                let slot = ty as usize * width + tx as usize;
                                mass[slot] += value * ox * oy;
                                area[slot] += ox * oy;
                            }
                        }
                    }
                }
            }
        }
        mass.iter()
            .zip(&area)
            .map(|(&m, &a)| if a > 0.0 { m / a } else { 0.0 })
            .collect()
    }

    /// Total conserved quantity (every cell carries its own area).
    pub fn mass(&self) -> f64 {
        let mut total = 0.0;
        for brick in self.bricks.values() {
            let area = cell_size(brick.level()).powi(2);
            total += brick.values().iter().sum::<f64>() * area;
        }
        total
    }

    /// Mass currently accumulated in coarse–fine registers.
    pub fn pending_mass(&self) -> f64 {
        self.registers.values().map(|mass| mass.abs()).sum()
    }

    /// Signed mass held by coarse–fine registers: `mass + pending_net` is the
    /// invariant across splits, merges and steps.
    pub fn pending_net(&self) -> f64 {
        self.registers.values().sum()
    }

    /// Number of cells with pending register mass.
    pub fn pending_entries(&self) -> usize {
        self.registers.len()
    }

    fn key_of_cell(&self, level: u8, gx: i64, gy: i64) -> Key {
        let side = BRICK_SIDE as i64;
        Key::new(level, [(gx / side) as u32, (gy / side) as u32])
    }

    fn find_cell(&self, id: CellId) -> Option<(Key, usize)> {
        if id.gx < 0 || id.gy < 0 {
            return None;
        }
        let key = self.key_of_cell(id.level, id.gx, id.gy);
        if !self.bricks.contains_key(&key) {
            return None;
        }
        let side = BRICK_SIDE as i64;
        let (lx, ly) = ((id.gx % side) as usize, (id.gy % side) as usize);
        Some((key, ly * BRICK_SIDE + lx))
    }

    /// Adds `delta` to one cell; returns `false` when the patch does not own it.
    fn add_cell(&mut self, id: CellId, delta: f64) -> bool {
        let Some((key, offset)) = self.find_cell(id) else {
            return false;
        };
        if let Some(brick) = self.bricks.get_mut(&key) {
            brick.values_mut()[offset] += delta;
            return true;
        }
        false
    }

    fn snapshot(&self) -> HashMap<CellId, f64> {
        let mut view = HashMap::new();
        let side = BRICK_SIDE as i64;
        for (key, brick) in &self.bricks {
            let level = key.level();
            let tile = key.tile();
            for j in 0..BRICK_SIDE {
                for i in 0..BRICK_SIDE {
                    view.insert(
                        CellId {
                            level,
                            gx: i64::from(tile[0]) * side + i as i64,
                            gy: i64::from(tile[1]) * side + j as i64,
                        },
                        brick.values[j * BRICK_SIDE + i],
                    );
                }
            }
        }
        view
    }

    /// Offset of a level-`level` cell's lower corner, in base cells.
    fn corner(level: u8, gx: i64, gy: i64) -> (f64, f64) {
        let h = cell_size(level);
        (gx as f64 * h, gy as f64 * h)
    }

    /// Cell containing a point, searched finest level first.
    fn lookup(view: &HashMap<CellId, f64>, max_level: u8, x: f64, y: f64) -> Option<CellId> {
        for level in 0..=max_level {
            let h = cell_size(level);
            let id = CellId {
                level,
                gx: (x / h).floor() as i64,
                gy: (y / h).floor() as i64,
            };
            if view.contains_key(&id) {
                return Some(id);
            }
        }
        None
    }

    /// Largest physical gradient (value change per base cell) in each brick.
    pub fn gradients(&self) -> BTreeMap<Key, f64> {
        let view = self.snapshot();
        let side = BRICK_SIDE as i64;
        let mut out = BTreeMap::new();
        for (key, brick) in &self.bricks {
            let level = key.level();
            let h = cell_size(level);
            let tile = key.tile();
            let mut local = 0.0f64;
            for j in 0..BRICK_SIDE {
                for i in 0..BRICK_SIDE {
                    let gx = i64::from(tile[0]) * side + i as i64;
                    let gy = i64::from(tile[1]) * side + j as i64;
                    let value = brick.values[j * BRICK_SIDE + i];
                    let (x0, y0) = Self::corner(level, gx, gy);
                    let eps = h * 1e-6;
                    let probes = [
                        (x0 + h + eps, y0 + 0.5 * h),
                        (x0 - eps, y0 + 0.5 * h),
                        (x0 + 0.5 * h, y0 + h + eps),
                        (x0 + 0.5 * h, y0 - eps),
                    ];
                    for (px, py) in probes {
                        if let Some(nb) = Self::lookup(&view, self.max_level, px, py) {
                            let Some(&other) = view.get(&nb) else {
                                continue;
                            };
                            let distance = 0.5 * (h + cell_size(nb.level));
                            local = local.max((other - value).abs() / distance);
                        }
                    }
                }
            }
            out.insert(*key, local);
        }
        out
    }

    /// Splits `key` into four children one level finer, injecting the parent
    /// field and any pending register mass for the parent's cells.
    pub fn split(&mut self, key: Key) -> Result<[Key; 4], RefineError> {
        let Some(parent) = self.bricks.get(&key) else {
            return Err(RefineError::MissingBrick { key });
        };
        let level = key.level();
        if level >= self.max_level {
            return Err(RefineError::AtFinestLevel { key });
        }
        let tile = key.tile();
        let side = BRICK_SIDE as i64;
        let mut children = [Key::new(level + 1, [0, 0]); 4];
        for qy in 0..2u32 {
            for qx in 0..2u32 {
                let child_key = Key::new(level + 1, [tile[0] * 2 + qx, tile[1] * 2 + qy]);
                if self.bricks.contains_key(&child_key) {
                    return Err(RefineError::Occupied { key: child_key });
                }
                children[(qx + 2 * qy) as usize] = child_key;
            }
        }
        let parent_values = parent.values().to_vec();
        let mut pending: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        let mut reflux = 0.0;
        for pj in 0..BRICK_SIDE {
            for pi in 0..BRICK_SIDE {
                let id = CellId {
                    level,
                    gx: i64::from(tile[0]) * side + pi as i64,
                    gy: i64::from(tile[1]) * side + pj as i64,
                };
                if let Some(mass) = self.registers.remove(&id) {
                    reflux += mass.abs();
                    pending.insert((pi, pj), mass);
                }
            }
        }
        let parent_area = cell_size(level).powi(2);
        let mut built = Vec::with_capacity(4);
        for (slot, &child_key) in children.iter().enumerate() {
            let qx = slot % 2;
            let qy = slot / 2;
            let mut values = vec![0.0f64; BRICK_SIDE * BRICK_SIDE];
            for lj in 0..BRICK_SIDE {
                for li in 0..BRICK_SIDE {
                    let pi = qx * 4 + li / 2;
                    let pj = qy * 4 + lj / 2;
                    let value = parent_values[pj * BRICK_SIDE + pi];
                    let mass = pending.get(&(pi, pj)).copied().unwrap_or(0.0);
                    values[lj * BRICK_SIDE + li] = value + mass / parent_area;
                }
            }
            built.push((child_key, values));
        }
        self.retained.insert(key, parent_values);
        self.bricks.remove(&key);
        for (child_key, values) in built {
            self.bricks.insert(
                child_key,
                Brick {
                    level: level + 1,
                    tile: child_key.tile(),
                    values,
                },
            );
        }
        self.stats.splits += 1;
        self.stats.split_reflux += reflux;
        Ok(children)
    }

    /// Whether the four children of `key` all exist.
    pub fn has_children(&self, key: Key) -> bool {
        self.children_of(key)
            .is_some_and(|children| children.iter().all(|child| self.bricks.contains_key(child)))
    }

    pub fn can_split(&self, key: Key) -> bool {
        self.bricks.contains_key(&key) && key.level() < self.max_level
    }

    /// Keys of the four quadrants of `key`, whether or not they exist.
    pub fn children_of(&self, key: Key) -> Option<[Key; 4]> {
        if key.level() >= self.max_level {
            return None;
        }
        let tile = key.tile();
        let mut children = [Key::new(key.level(), [0, 0]); 4];
        for qy in 0..2u32 {
            for qx in 0..2u32 {
                children[(qx + 2 * qy) as usize] =
                    Key::new(key.level() + 1, [tile[0] * 2 + qx, tile[1] * 2 + qy]);
            }
        }
        Some(children)
    }

    /// Parent of a refined brick.
    pub fn parent_of(key: Key) -> Option<Key> {
        if key.level() == 0 {
            return None;
        }
        let tile = key.tile();
        Some(Key::new(key.level() - 1, [tile[0] / 2, tile[1] / 2]))
    }

    /// Merges the four children of `key` back into it, writing the area
    /// average and refluxing any register mass the children still hold.
    pub fn merge(&mut self, key: Key) -> Result<MergeOutcome, RefineError> {
        if key.level() >= self.max_level {
            return Err(RefineError::AtFinestLevel { key });
        }
        if self.bricks.contains_key(&key) {
            return Err(RefineError::ParentPresent { key });
        }
        let Some(children) = self.children_of(key) else {
            return Err(RefineError::AtFinestLevel { key });
        };
        let mut child_values = Vec::with_capacity(4);
        for child in &children {
            let Some(brick) = self.bricks.get(child) else {
                return Err(RefineError::NoChildren { key });
            };
            child_values.push(brick.values().to_vec());
        }
        let level = key.level();
        let side = BRICK_SIDE as i64;
        let tile = key.tile();
        let base = self.retained.remove(&key);
        let parent_area = cell_size(level).powi(2);
        let mut values = vec![0.0f64; BRICK_SIDE * BRICK_SIDE];
        for pj in 0..BRICK_SIDE {
            for pi in 0..BRICK_SIDE {
                let mut sum = 0.0;
                for (a, b) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
                    let child = (pi / 4) + 2 * (pj / 4);
                    let li = (pi % 4) * 2 + a;
                    let lj = (pj % 4) * 2 + b;
                    sum += child_values[child][lj * BRICK_SIDE + li];
                }
                let mean = sum / 4.0;
                values[pj * BRICK_SIDE + pi] = match base.as_ref() {
                    Some(parent) => {
                        parent[pj * BRICK_SIDE + pi] + (mean - parent[pj * BRICK_SIDE + pi])
                    }
                    None => mean,
                };
            }
        }
        let mut reflux = 0.0;
        let mut reflux_abs = 0.0;
        for (index, child) in children.iter().enumerate() {
            let child_tile = child.tile();
            let qx = index % 2;
            let qy = index / 2;
            for lj in 0..BRICK_SIDE {
                for li in 0..BRICK_SIDE {
                    let id = CellId {
                        level: level + 1,
                        gx: i64::from(child_tile[0]) * side + li as i64,
                        gy: i64::from(child_tile[1]) * side + lj as i64,
                    };
                    if let Some(mass) = self.registers.remove(&id) {
                        reflux_abs += mass.abs();
                        reflux += mass;
                        let pi = qx * 4 + li / 2;
                        let pj = qy * 4 + lj / 2;
                        values[pj * BRICK_SIDE + pi] += mass / parent_area;
                    }
                }
            }
        }
        for child in &children {
            self.bricks.remove(child);
        }
        self.bricks.insert(
            key,
            Brick {
                level,
                tile,
                values,
            },
        );
        self.stats.merges += 1;
        self.stats.merge_reflux += reflux_abs;
        Ok(MergeOutcome {
            parent: key,
            refluxed_mass: reflux,
        })
    }

    /// Applies every pending register entry to its coarse cell.
    ///
    /// Returns the absolute mass applied. In steady operation this is only
    /// needed after the final interval, because a coarse cell drains its
    /// register at the start of its own step.
    pub fn flush_registers(&mut self) -> f64 {
        let entries: Vec<(CellId, f64)> = self.registers.iter().map(|(id, m)| (*id, *m)).collect();
        let mut total = 0.0;
        for (id, mass) in entries {
            self.registers.remove(&id);
            let area = cell_size(id.level).powi(2);
            self.add_cell(id, mass / area);
            total += mass.abs();
        }
        total
    }

    /// Advances every brick by `dt` at the coarsest level, subcycling finer
    /// levels by `2^level`.
    pub fn advance(&mut self, flow: &Flow, dt: f64) {
        self.advance_with_diffusion(flow, dt, 0.0);
    }

    /// Advances advection and diffusion with a shared conservative face flux.
    /// Diffusivity is measured in base cells squared per unit time.
    pub fn advance_with_diffusion(&mut self, flow: &Flow, dt: f64, diffusivity: f64) {
        assert!(
            diffusivity.is_finite() && diffusivity >= 0.0,
            "diffusivity must be finite and non-negative, got {diffusivity}"
        );
        assert!(dt.is_finite(), "time step must be finite, got {dt}");
        assert!(
            flow.velocity.iter().all(|v| v.is_finite()),
            "advection velocity must be finite, got {:?}",
            flow.velocity
        );
        self.advance_transport(flow, dt, Transport::Uniform(diffusivity));
    }

    /// Subcycle a scalar or a temperature field with local heat capacities.
    /// Returns the net advected heat received through exterior faces in
    /// thermal mode. The generic scalar patch has impermeable walls.
    pub fn advance_transport(&mut self, flow: &Flow, dt: f64, transport: Transport<'_, 2>) -> f64 {
        if dt <= 0.0 {
            return 0.0;
        }
        if let Transport::Thermal(fields) = transport {
            assert_eq!(fields.dimensions(), self.base_extent().map(|d| d as usize));
        }
        let max_level = self.used_max_level();
        let cycles = transport.cycles(flow.velocity, dt, max_level);
        let mut deltas = Vec::new();
        let mut boundary_heat = 0.0;
        for _ in 0..cycles {
            boundary_heat += self.step_level(
                0,
                max_level,
                flow,
                dt / cycles as f64,
                transport,
                &mut deltas,
            );
            let pending = self.pending_mass();
            self.stats.peak_pending = self.stats.peak_pending.max(pending);
        }
        boundary_heat
    }

    fn step_level(
        &mut self,
        level: u8,
        max_level: u8,
        flow: &Flow,
        dt: f64,
        transport: Transport<'_, 2>,
        deltas: &mut Vec<f64>,
    ) -> f64 {
        let mut boundary_heat = 0.0;
        let diffusivity = transport.max_diffusivity();
        let entries: Vec<(CellId, f64)> = self
            .registers
            .iter()
            .filter(|(id, _)| id.level == level)
            .map(|(id, m)| (*id, *m))
            .collect();
        let area = cell_size(level).powi(2);
        for (id, mass) in entries {
            self.registers.remove(&id);
            self.add_cell(id, mass / area);
        }
        // Keep this level at the start of its time window while its children
        // compute both interface transfers. Updating only the same-level
        // faces first would give the children a partially advanced donor.
        if level < max_level {
            for _ in 0..2 {
                boundary_heat +=
                    self.step_level(level + 1, max_level, flow, dt * 0.5, transport, deltas);
            }
        }

        let view = self.snapshot();
        let keys: Vec<Key> = self
            .bricks
            .keys()
            .copied()
            .filter(|key| key.level() == level)
            .collect();
        let h = cell_size(level);
        let side = BRICK_SIDE as i64;
        let mut register: Vec<(CellId, f64)> = Vec::new();
        deltas.resize(BRICK_SIDE * BRICK_SIDE, 0.0);
        for key in keys {
            let tile = key.tile();
            for j in 0..BRICK_SIDE {
                for i in 0..BRICK_SIDE {
                    let gx = i64::from(tile[0]) * side + i as i64;
                    let gy = i64::from(tile[1]) * side + j as i64;
                    let id = CellId { level, gx, gy };
                    let Some(&value) = view.get(&id) else {
                        continue;
                    };
                    let (x0, y0) = Self::corner(level, gx, gy);
                    let local = transport.at(level, [gx, gy]);
                    let mut delta = 0.0f64;
                    for (axis, sign) in [(0u8, 1i8), (0, -1), (1, 1), (1, -1)] {
                        let velocity = if axis == 0 {
                            flow.velocity[0]
                        } else {
                            flow.velocity[1]
                        };
                        if velocity == 0.0 && diffusivity == 0.0 {
                            continue;
                        }
                        let (fx, fy) = if axis == 0 {
                            (if sign > 0 { x0 + h } else { x0 }, y0)
                        } else {
                            (x0, if sign > 0 { y0 + h } else { y0 })
                        };
                        let seg_lo = if axis == 0 { y0 } else { x0 };
                        let seg_hi = seg_lo + h;
                        let eps = h * 1e-9;
                        let mut offset = seg_lo;
                        while offset < seg_hi {
                            let probe = offset + eps;
                            let (px, py) = if axis == 0 {
                                (fx + f64::from(sign) * eps, probe)
                            } else {
                                (probe, fy + f64::from(sign) * eps)
                            };
                            let Some(neighbour) = Self::lookup(&view, max_level, px, py) else {
                                // A Neumann temperature ghost copies the adjacent
                                // material and state. Only advection crosses it.
                                if let Transport::Thermal(fields) = transport {
                                    let amount =
                                        f64::from(sign) * velocity * value * (seg_hi - offset) * dt;
                                    delta -= amount / area;
                                    boundary_heat -= amount * local.capacity * fields.volume(0);
                                }
                                break;
                            };
                            if neighbour.level > level {
                                // The finer neighbour computes this face itself.
                                break;
                            }
                            let edge = if axis == 0 {
                                (neighbour.gy + 1) as f64 * cell_size(neighbour.level)
                            } else {
                                (neighbour.gx + 1) as f64 * cell_size(neighbour.level)
                            };
                            let end = edge.min(seg_hi);
                            if end <= offset {
                                break;
                            }
                            let Some(&other) = view.get(&neighbour) else {
                                break;
                            };
                            let adjacent =
                                transport.at(neighbour.level, [neighbour.gx, neighbour.gy]);
                            let flux = local.flux(
                                adjacent,
                                h,
                                cell_size(neighbour.level),
                                f64::from(sign) * velocity,
                                value,
                                other,
                            );
                            let transfer = flux * (end - offset) * dt;
                            delta -= transfer / (area * local.capacity);
                            if neighbour.level < level {
                                // Registers store the receiving temperature integral.
                                register.push((neighbour, transfer / adjacent.capacity));
                            }
                            offset = end;
                        }
                    }
                    deltas[j * BRICK_SIDE + i] = delta;
                }
            }
            if let Some(brick) = self.bricks.get_mut(&key) {
                for (slot, delta) in brick.values_mut().iter_mut().zip(deltas.iter()) {
                    *slot += delta;
                }
            }
        }
        for (id, mass) in register {
            *self.registers.entry(id).or_insert(0.0) += mass;
            self.stats.register_traffic += mass.abs();
        }
        boundary_heat
    }

    /// Every brick in the patch as `(key, level, values)` for inspection.
    pub fn layout(&self) -> BTreeMap<Key, Vec<f64>> {
        self.bricks
            .iter()
            .map(|(key, brick)| (*key, brick.values().to_vec()))
            .collect()
    }

    /// Keys of every brick, in level-major Morton order.
    pub fn keys(&self) -> BTreeSet<Key> {
        self.bricks.keys().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_occupied_error_preserves_pending_registers() {
        let mut patch = Patch::uniform(1, 0, [1, 1], |_, _| 1.0).unwrap();
        let parent = Key::new(0, [0, 0]);
        let child = Key::new(1, [0, 0]);
        patch.bricks.insert(
            child,
            Brick {
                level: 1,
                tile: [0, 0],
                values: vec![0.0; BRICK_SIDE * BRICK_SIDE],
            },
        );
        patch.replace_registers(&[(0, [0, 0], 1.25)]);

        let err = patch.split(parent).unwrap_err();
        assert_eq!(err, RefineError::Occupied { key: child });
        assert_eq!(patch.register_entries(), vec![(0, [0, 0], 1.25)]);
    }
}
