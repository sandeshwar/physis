//! Adaptive refinement inside the 3D solver: split and merge cubic bricks
//! where a per-brick indicator asks for it, keeping the total exact through a
//! coarse–fine flux register.
//!
//! This is the 3D counterpart of [`crate::amr`]. [`AmrDomain3D`] owns a sparse
//! cubic patch hierarchy and, at the start of every interval, splits the
//! bricks whose indicator exceeds a threshold and merges groups of eight
//! children whose indicator has fallen below a lower threshold. A level-`l`
//! brick holds `8 x 8 x 8` cells of size `2^-l` base cells, so a split
//! replaces one brick with its eight octants and doubles the local resolution.
//!
//! # Indicators
//!
//! Two per-brick measures can trigger adaptation:
//!
//! - [`Indicator::Gradient`] is the largest physical gradient in the brick,
//!   in value per base cell. It is cheap and follows a moving front directly.
//! - [`Indicator::FluxResidual`] evaluates the actual
//!   [`AdvectionDiffusion3D`] flux stencil on the brick's own cells at the
//!   brick's own resolution and takes the largest flux divergence. A resolved
//!   solution has a small residual; an unresolved front has a large one.
//!
//! # Conservative interface
//!
//! Faces between cells of different levels share a flux register: the finer
//! side computes the upwind transfer and applies its own share immediately,
//! while the coarse share is accumulated per coarse cell and applied when that
//! coarse cell takes its next step. Every piece of a face contributes an
//! antisymmetric pair of transfers with the same magnitude, so mass is
//! conserved across a resolution change; [`Patch3D::pending_mass`] measures
//! what is still in flight and [`Patch3D::flush_registers`] drains it at the
//! end of a run. Splitting or merging a brick that still has pending register
//! mass moves that mass onto the surviving cells, which is the reflux required
//! when a resolution changes mid-run.
//!
//! The time integrator is a first-order upwind sweep: every cell at a given
//! level takes one step of `dt / 2^level` per interval, so all levels share
//! one Courant number. Coarser levels step first and the finer levels subcycle,
//! which leaves the coarse cell's boundary for the register to land on.
//!
//! # Example
//!
//! ```
//! use physis_discir::amr3d::{AmrConfig3D, AmrDomain3D};
//!
//! let cfg = AmrConfig3D {
//!     bricks: [4, 1, 1],
//!     ..AmrConfig3D::default()
//! };
//! let front = |x: f64, y: f64, z: f64| {
//!     let ramp = 0.5 * (1.0 + ((x - 16.0) / 1.2).tanh());
//!     let band = (-((y - 4.0) / 1.5).powi(2) - ((z - 4.0) / 1.5).powi(2)).exp();
//!     ramp * band
//! };
//! let mut domain = AmrDomain3D::adaptive(cfg, front).unwrap();
//! let report = domain.run(10);
//! assert_eq!(report.register_residual, 0.0);
//! assert!(report.mass_drift_relative() < 1e-12);
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::{Duration, Instant};

use physis_space::Key3;
use physis_space::refine::thermal::{ThermalGrid, Transport};

use crate::advection3d::{AdvectionDiffusion3D, face_fluxes3d};
use crate::field3d::{FaceVector3D, Scalar3D};
use crate::flux::AdvectionScheme;
use crate::grid3d::{Bounds3D, Grid3D, Location3D};

/// Which per-brick measure drives split and merge decisions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Indicator {
    /// Largest value difference per base cell inside the brick.
    #[default]
    Gradient,
    /// Largest flux divergence of the [`AdvectionDiffusion3D`] model inside the
    /// brick, evaluated at the brick's own resolution.
    FluxResidual,
}

/// Cells per brick side, at every refinement level.
pub const BRICK_SIDE: usize = 8;

/// Largest refinement level a patch may request.
pub const MAX_LEVEL: u8 = 3;

/// Cell size of a level-`level` cell, in base cells.
pub fn cell_size(level: u8) -> f64 {
    1.0 / (1u64 << level) as f64
}

/// Uniform advection velocity in base cells per unit time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flow3 {
    pub velocity: [f64; 3],
}

impl Flow3 {
    pub fn new(velocity: [f64; 3]) -> Self {
        Self { velocity }
    }
}

/// Errors from refining or coarsening a 3D patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefineError3D {
    /// The requested level cannot exist in this patch.
    LevelOutOfRange { level: u8, max_level: u8 },
    /// The patch must cover at least one base brick.
    EmptyDomain,
    /// No brick exists at this key.
    MissingBrick { key: Key3 },
    /// A brick already exists at this key.
    Occupied { key: Key3 },
    /// The brick is already at the patch's finest level.
    AtFinestLevel { key: Key3 },
    /// One or more of the eight children is missing.
    NoChildren { key: Key3 },
    /// The parent still exists, so its children cannot be merged into it.
    ParentPresent { key: Key3 },
}

impl fmt::Display for RefineError3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LevelOutOfRange { level, max_level } => {
                write!(f, "level {level} is outside 0..={max_level} for this patch")
            }
            Self::EmptyDomain => write!(f, "a patch needs at least one brick"),
            Self::MissingBrick { key } => write!(f, "no brick at {key:?}"),
            Self::Occupied { key } => write!(f, "a brick already exists at {key:?}"),
            Self::AtFinestLevel { key } => {
                write!(f, "brick {key:?} is already at the finest level")
            }
            Self::NoChildren { key } => write!(f, "brick {key:?} has no eight children"),
            Self::ParentPresent { key } => write!(f, "brick {key:?} still exists"),
        }
    }
}

impl std::error::Error for RefineError3D {}

/// One dense brick of `BRICK_SIDE^3` cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Brick3D {
    level: u8,
    tile: [u32; 3],
    values: Vec<f64>,
}

impl Brick3D {
    fn filled(level: u8, tile: [u32; 3], f: impl Fn(f64, f64, f64) -> f64) -> Self {
        let h = cell_size(level);
        let side = BRICK_SIDE as i64;
        let mut values = Vec::with_capacity(BRICK_SIDE * BRICK_SIDE * BRICK_SIDE);
        for k in 0..BRICK_SIDE {
            for j in 0..BRICK_SIDE {
                for i in 0..BRICK_SIDE {
                    let gx = i64::from(tile[0]) * side + i as i64;
                    let gy = i64::from(tile[1]) * side + j as i64;
                    let gz = i64::from(tile[2]) * side + k as i64;
                    values.push(f(
                        (gx as f64 + 0.5) * h,
                        (gy as f64 + 0.5) * h,
                        (gz as f64 + 0.5) * h,
                    ));
                }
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

    pub fn tile(&self) -> [u32; 3] {
        self.tile
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    pub fn value(&self, i: usize, j: usize, k: usize) -> f64 {
        self.values[(k * BRICK_SIDE + j) * BRICK_SIDE + i]
    }
}

/// A physical cell at one level, identified by its global index on that level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CellId3 {
    level: u8,
    gx: i64,
    gy: i64,
    gz: i64,
}

/// A read-only directory of live bricks. Use one pointer per brick slot up
/// to the finest *occupied* level, without copying any cell temperatures.
struct BrickView<'a> {
    max_level: u8,
    dims: Vec<[usize; 3]>,
    offset: Vec<usize>,
    bricks: Vec<Option<&'a Brick3D>>,
}

impl<'a> BrickView<'a> {
    fn of(patch: &'a Patch3D) -> Self {
        let extent = patch.base_extent();
        let max_level = patch.used_max_level();
        let mut dims = Vec::new();
        let mut offset = Vec::new();
        let mut total = 0usize;
        for level in 0..=max_level {
            let level_dims = extent.map(|n| (n as usize / BRICK_SIDE) << level);
            dims.push(level_dims);
            offset.push(total);
            total += level_dims.iter().product::<usize>();
        }
        let mut bricks = vec![None; total];
        for (key, brick) in &patch.bricks {
            let level = key.level() as usize;
            let [nx, ny, _] = dims[level];
            let [x, y, z] = key.tile().map(|v| v as usize);
            bricks[offset[level] + (z * ny + y) * nx + x] = Some(brick);
        }
        Self {
            max_level,
            dims,
            offset,
            bricks,
        }
    }

    fn brick(&self, id: CellId3) -> Option<&Brick3D> {
        let level = id.level as usize;
        let [nx, ny, nz] = *self.dims.get(level)?;
        let [x, y, z] = [id.gx, id.gy, id.gz].map(|v| v as usize / BRICK_SIDE);
        if x >= nx || y >= ny || z >= nz {
            return None;
        }
        self.bricks[self.offset[level] + (z * ny + y) * nx + x]
    }

    fn get(&self, id: CellId3) -> Option<f64> {
        let brick = self.brick(id)?;
        let [i, j, k] = [id.gx, id.gy, id.gz].map(|v| v as usize % BRICK_SIDE);
        Some(brick.value(i, j, k))
    }

    /// Cell containing a point, searched by level until the unique owner is
    /// found.
    fn lookup(&self, p: [f64; 3]) -> Option<CellId3> {
        for level in 0..=self.max_level {
            let h = cell_size(level);
            let id = CellId3 {
                level,
                gx: (p[0] / h).floor() as i64,
                gy: (p[1] / h).floor() as i64,
                gz: (p[2] / h).floor() as i64,
            };
            if self.brick(id).is_some() {
                return Some(id);
            }
        }
        None
    }
}

/// Outcome of retiring eight children into their parent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MergeOutcome3D {
    pub parent: Key3,
    /// Net mass applied to the parent from registers the children still held
    /// (signed: inbound minus outbound across the retired faces).
    pub refluxed_mass: f64,
}

/// Counters and flux-register ledger for a patch.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RefineStats3D {
    /// Bricks split into eight children.
    pub splits: u64,
    /// Groups of eight children merged back into a parent.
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

/// Sparse hierarchy of non-overlapping brick octree nodes over one physical
/// domain.
#[derive(Debug, Clone)]
pub struct Patch3D {
    max_level: u8,
    bricks: BTreeMap<Key3, Brick3D>,
    retained: BTreeMap<Key3, Vec<f64>>,
    registers: BTreeMap<CellId3, f64>,
    stats: RefineStats3D,
}

impl Patch3D {
    /// Empty patch with `bricks[0] x bricks[1] x bricks[2]` level-0 bricks
    /// (zeroed).
    pub fn new(max_level: u8, bricks: [u32; 3]) -> Result<Self, RefineError3D> {
        Self::build(max_level, 0, bricks, |_, _, _| 0.0)
    }

    /// Patch covering `bricks[0] x bricks[1] x bricks[2]` base bricks entirely
    /// at `level`.
    pub fn uniform(
        max_level: u8,
        level: u8,
        bricks: [u32; 3],
        f: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<Self, RefineError3D> {
        Self::build(max_level, level, bricks, f)
    }

    fn build(
        max_level: u8,
        level: u8,
        bricks: [u32; 3],
        f: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<Self, RefineError3D> {
        if max_level > MAX_LEVEL {
            return Err(RefineError3D::LevelOutOfRange {
                level: max_level,
                max_level: MAX_LEVEL,
            });
        }
        if level > max_level {
            return Err(RefineError3D::LevelOutOfRange { level, max_level });
        }
        if bricks[0] == 0 || bricks[1] == 0 || bricks[2] == 0 {
            return Err(RefineError3D::EmptyDomain);
        }
        let scale = 1u32 << level;
        let mut patch = Self {
            max_level,
            bricks: BTreeMap::new(),
            retained: BTreeMap::new(),
            registers: BTreeMap::new(),
            stats: RefineStats3D::default(),
        };
        for tz in 0..bricks[2] * scale {
            for ty in 0..bricks[1] * scale {
                for tx in 0..bricks[0] * scale {
                    patch.bricks.insert(
                        Key3::new(level, [tx, ty, tz]),
                        Brick3D::filled(level, [tx, ty, tz], &f),
                    );
                }
            }
        }
        Ok(patch)
    }

    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Base-cell extent of the domain (`x`, `y`, `z`).
    pub fn base_extent(&self) -> [i64; 3] {
        let mut extent = [0i64; 3];
        for brick in self.bricks.values() {
            let h = cell_size(brick.level());
            let side = BRICK_SIDE as f64;
            let tile = brick.tile();
            for axis in 0..3 {
                let e = ((f64::from(tile[axis]) + 1.0) * side * h).round() as i64;
                extent[axis] = extent[axis].max(e);
            }
        }
        extent
    }

    /// Bricks currently allocated, in level-major Morton order.
    pub fn bricks(&self) -> impl Iterator<Item = (&Key3, &Brick3D)> {
        self.bricks.iter()
    }

    pub fn bricks_len(&self) -> usize {
        self.bricks.len()
    }

    pub fn brick(&self, key: Key3) -> Option<&Brick3D> {
        self.bricks.get(&key)
    }

    /// Mutable access to one brick, used when a device step lands here.
    pub fn brick_mut(&mut self, key: Key3) -> Option<&mut Brick3D> {
        self.bricks.get_mut(&key)
    }

    /// Finest level any brick currently uses.
    pub fn used_max_level(&self) -> u8 {
        self.bricks.keys().map(|key| key.level()).max().unwrap_or(0)
    }

    pub fn stats(&self) -> RefineStats3D {
        self.stats
    }

    /// Pending coarse–fine register mass as `(level, global cell, mass)`.
    pub fn register_entries(&self) -> Vec<(u8, [i64; 3], f64)> {
        self.registers
            .iter()
            .map(|(id, mass)| (id.level, [id.gx, id.gy, id.gz], *mass))
            .collect()
    }

    /// Replaces the pending coarse–fine register from `(level, global cell, mass)`.
    pub fn replace_registers(&mut self, entries: &[(u8, [i64; 3], f64)]) {
        self.registers.clear();
        for &(level, [gx, gy, gz], mass) in entries {
            if mass != 0.0 {
                *self
                    .registers
                    .entry(CellId3 { level, gx, gy, gz })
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

    pub fn retained(&self, key: Key3) -> Option<&[f64]> {
        self.retained.get(&key).map(Vec::as_slice)
    }

    /// Value of the cell at `level`, global index `(gx, gy, gz)`.
    pub fn cell_value(&self, level: u8, gx: i64, gy: i64, gz: i64) -> Option<f64> {
        let (key, offset) = self.find_cell(CellId3 { level, gx, gy, gz })?;
        self.bricks.get(&key).map(|brick| brick.values()[offset])
    }

    /// Mean value over the physical cell at `level`, `(gx, gy, gz)`, averaged
    /// over whatever finer cells currently cover it.
    pub fn average_cell(&self, level: u8, gx: i64, gy: i64, gz: i64) -> Option<f64> {
        let h = cell_size(level);
        let (x0, y0, z0) = (gx as f64 * h, gy as f64 * h, gz as f64 * h);
        let (x1, y1, z1) = (x0 + h, y0 + h, z0 + h);
        let mut mass = 0.0;
        let mut volume = 0.0;
        for brick in self.bricks.values() {
            let hb = cell_size(brick.level());
            let side = BRICK_SIDE as i64;
            let tile = brick.tile();
            let bx0 = i64::from(tile[0]) * side;
            let by0 = i64::from(tile[1]) * side;
            let bz0 = i64::from(tile[2]) * side;
            for k in 0..BRICK_SIDE {
                for j in 0..BRICK_SIDE {
                    for i in 0..BRICK_SIDE {
                        let cx0 = (bx0 + i as i64) as f64 * hb;
                        let cy0 = (by0 + j as i64) as f64 * hb;
                        let cz0 = (bz0 + k as i64) as f64 * hb;
                        let cx1 = cx0 + hb;
                        let cy1 = cy0 + hb;
                        let cz1 = cz0 + hb;
                        let ox = (x1.min(cx1) - x0.max(cx0)).max(0.0);
                        let oy = (y1.min(cy1) - y0.max(cy0)).max(0.0);
                        let oz = (z1.min(cz1) - z0.max(cz0)).max(0.0);
                        if ox > 0.0 && oy > 0.0 && oz > 0.0 {
                            let v = ox * oy * oz;
                            mass += brick.value(i, j, k) * v;
                            volume += v;
                        }
                    }
                }
            }
        }
        (volume > 0.0).then(|| mass / volume)
    }

    /// Volume-weighted averages of the whole patch on a uniform `level` grid of
    /// `cells[0] x cells[1] x cells[2]` cells, in `z`, then `y`, then `x` order.
    pub fn restrict(&self, level: u8, cells: [i64; 3]) -> Vec<f64> {
        let (nx, ny, nz) = (
            cells[0].max(1) as usize,
            cells[1].max(1) as usize,
            cells[2].max(1) as usize,
        );
        let n = nx * ny * nz;
        let mut mass = vec![0.0f64; n];
        let mut volume = vec![0.0f64; n];
        let ht = cell_size(level);
        for brick in self.bricks.values() {
            let hb = cell_size(brick.level());
            let side = BRICK_SIDE as i64;
            let tile = brick.tile();
            let bx0 = i64::from(tile[0]) * side;
            let by0 = i64::from(tile[1]) * side;
            let bz0 = i64::from(tile[2]) * side;
            for k in 0..BRICK_SIDE {
                for j in 0..BRICK_SIDE {
                    for i in 0..BRICK_SIDE {
                        let cx0 = (bx0 + i as i64) as f64 * hb;
                        let cy0 = (by0 + j as i64) as f64 * hb;
                        let cz0 = (bz0 + k as i64) as f64 * hb;
                        let cx1 = cx0 + hb;
                        let cy1 = cy0 + hb;
                        let cz1 = cz0 + hb;
                        let tx0 = (cx0 / ht).floor().max(0.0) as i64;
                        let ty0 = (cy0 / ht).floor().max(0.0) as i64;
                        let tz0 = (cz0 / ht).floor().max(0.0) as i64;
                        let tx1 = ((cx1 / ht).ceil() as i64 - 1).min(cells[0] - 1);
                        let ty1 = ((cy1 / ht).ceil() as i64 - 1).min(cells[1] - 1);
                        let tz1 = ((cz1 / ht).ceil() as i64 - 1).min(cells[2] - 1);
                        let value = brick.value(i, j, k);
                        for tz in tz0..=tz1 {
                            let rz0 = tz as f64 * ht;
                            let oz = ((rz0 + ht).min(cz1) - rz0.max(cz0)).max(0.0);
                            if oz <= 0.0 {
                                continue;
                            }
                            for ty in ty0..=ty1 {
                                let ry0 = ty as f64 * ht;
                                let oy = ((ry0 + ht).min(cy1) - ry0.max(cy0)).max(0.0);
                                if oy <= 0.0 {
                                    continue;
                                }
                                for tx in tx0..=tx1 {
                                    let rx0 = tx as f64 * ht;
                                    let ox = ((rx0 + ht).min(cx1) - rx0.max(cx0)).max(0.0);
                                    if ox <= 0.0 {
                                        continue;
                                    }
                                    let v = ox * oy * oz;
                                    let slot = (tz as usize * ny + ty as usize) * nx + tx as usize;
                                    mass[slot] += value * v;
                                    volume[slot] += v;
                                }
                            }
                        }
                    }
                }
            }
        }
        mass.iter()
            .zip(&volume)
            .map(|(&m, &v)| if v > 0.0 { m / v } else { 0.0 })
            .collect()
    }

    /// Total conserved quantity (every cell carries its own volume).
    pub fn mass(&self) -> f64 {
        let mut total = 0.0;
        for brick in self.bricks.values() {
            let volume = cell_size(brick.level()).powi(3);
            total += brick.values().iter().sum::<f64>() * volume;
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

    fn key_of_cell(level: u8, gx: i64, gy: i64, gz: i64) -> Key3 {
        let side = BRICK_SIDE as i64;
        Key3::new(
            level,
            [(gx / side) as u32, (gy / side) as u32, (gz / side) as u32],
        )
    }

    fn find_cell(&self, id: CellId3) -> Option<(Key3, usize)> {
        if id.gx < 0 || id.gy < 0 || id.gz < 0 {
            return None;
        }
        let key = Self::key_of_cell(id.level, id.gx, id.gy, id.gz);
        if !self.bricks.contains_key(&key) {
            return None;
        }
        let side = BRICK_SIDE as i64;
        let lx = (id.gx % side) as usize;
        let ly = (id.gy % side) as usize;
        let lz = (id.gz % side) as usize;
        Some((key, (lz * BRICK_SIDE + ly) * BRICK_SIDE + lx))
    }

    /// Adds `delta` to one cell; returns `false` when the patch does not own it.
    fn add_cell(&mut self, id: CellId3, delta: f64) -> bool {
        let Some((key, offset)) = self.find_cell(id) else {
            return false;
        };
        if let Some(brick) = self.bricks.get_mut(&key) {
            brick.values_mut()[offset] += delta;
            return true;
        }
        false
    }

    /// Offset of a level-`level` cell's lower corner, in base cells.
    fn corner(level: u8, gx: i64, gy: i64, gz: i64) -> [f64; 3] {
        let h = cell_size(level);
        [gx as f64 * h, gy as f64 * h, gz as f64 * h]
    }

    /// Largest physical gradient (value change per base cell) in each brick.
    pub fn gradients(&self) -> BTreeMap<Key3, f64> {
        let view = BrickView::of(self);
        let side = BRICK_SIDE as i64;
        let mut out = BTreeMap::new();
        for (key, brick) in &self.bricks {
            let level = key.level();
            let h = cell_size(level);
            let tile = key.tile();
            let mut local = 0.0f64;
            for k in 0..BRICK_SIDE {
                for j in 0..BRICK_SIDE {
                    for i in 0..BRICK_SIDE {
                        let gx = i64::from(tile[0]) * side + i as i64;
                        let gy = i64::from(tile[1]) * side + j as i64;
                        let gz = i64::from(tile[2]) * side + k as i64;
                        let [x0, y0, z0] = Self::corner(level, gx, gy, gz);
                        let value = brick.value(i, j, k);
                        let eps = h * 1e-6;
                        let half = 0.5 * h;
                        let probes = [
                            [x0 + h + eps, y0 + half, z0 + half],
                            [x0 - eps, y0 + half, z0 + half],
                            [x0 + half, y0 + h + eps, z0 + half],
                            [x0 + half, y0 - eps, z0 + half],
                            [x0 + half, y0 + half, z0 + h + eps],
                            [x0 + half, y0 + half, z0 - eps],
                        ];
                        for p in probes {
                            let Some(nb) = view.lookup(p) else {
                                continue;
                            };
                            let distance = 0.5 * (h + cell_size(nb.level));
                            local = local.max((view.get(nb).unwrap() - value).abs() / distance);
                        }
                    }
                }
            }
            out.insert(*key, local);
        }
        out
    }

    /// Splits `key` into eight children one level finer, injecting the parent
    /// field and any pending register mass for the parent's cells.
    pub fn split(&mut self, key: Key3) -> Result<[Key3; 8], RefineError3D> {
        let Some(parent) = self.bricks.get(&key) else {
            return Err(RefineError3D::MissingBrick { key });
        };
        let level = key.level();
        if level >= self.max_level {
            return Err(RefineError3D::AtFinestLevel { key });
        }
        let tile = key.tile();
        let side = BRICK_SIDE as i64;
        let mut pending: BTreeMap<(usize, usize, usize), f64> = BTreeMap::new();
        let mut reflux = 0.0;
        for k in 0..BRICK_SIDE {
            for j in 0..BRICK_SIDE {
                for i in 0..BRICK_SIDE {
                    let id = CellId3 {
                        level,
                        gx: i64::from(tile[0]) * side + i as i64,
                        gy: i64::from(tile[1]) * side + j as i64,
                        gz: i64::from(tile[2]) * side + k as i64,
                    };
                    if let Some(mass) = self.registers.remove(&id) {
                        reflux += mass.abs();
                        pending.insert((i, j, k), mass);
                    }
                }
            }
        }
        let parent_values = parent.values().to_vec();
        let parent_volume = cell_size(level).powi(3);
        let mut children = [Key3::new(level, [0, 0, 0]); 8];
        let mut built = Vec::with_capacity(8);
        for oz in 0..2u32 {
            for oy in 0..2u32 {
                for ox in 0..2u32 {
                    let child_key = Key3::new(
                        level + 1,
                        [tile[0] * 2 + ox, tile[1] * 2 + oy, tile[2] * 2 + oz],
                    );
                    if self.bricks.contains_key(&child_key) {
                        return Err(RefineError3D::Occupied { key: child_key });
                    }
                    let mut values = vec![0.0f64; BRICK_SIDE * BRICK_SIDE * BRICK_SIDE];
                    for k in 0..BRICK_SIDE {
                        for j in 0..BRICK_SIDE {
                            for i in 0..BRICK_SIDE {
                                let pi = ox as usize * 4 + i / 2;
                                let pj = oy as usize * 4 + j / 2;
                                let pk = oz as usize * 4 + k / 2;
                                let value = parent_values[(pk * BRICK_SIDE + pj) * BRICK_SIDE + pi];
                                let mass = pending.get(&(pi, pj, pk)).copied().unwrap_or(0.0);
                                values[(k * BRICK_SIDE + j) * BRICK_SIDE + i] =
                                    value + mass / parent_volume;
                            }
                        }
                    }
                    children[(ox + 2 * oy + 4 * oz) as usize] = child_key;
                    built.push((child_key, values));
                }
            }
        }
        self.retained.insert(key, parent_values);
        self.bricks.remove(&key);
        for (child_key, values) in built {
            self.bricks.insert(
                child_key,
                Brick3D {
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

    /// Whether the eight children of `key` all exist.
    pub fn has_children(&self, key: Key3) -> bool {
        self.children_of(key)
            .is_some_and(|children| children.iter().all(|child| self.bricks.contains_key(child)))
    }

    pub fn can_split(&self, key: Key3) -> bool {
        self.bricks.contains_key(&key) && key.level() < self.max_level
    }

    /// Keys of the eight octants of `key`, whether or not they exist.
    pub fn children_of(&self, key: Key3) -> Option<[Key3; 8]> {
        if key.level() >= self.max_level {
            return None;
        }
        let tile = key.tile();
        let mut children = [Key3::new(key.level(), [0, 0, 0]); 8];
        for oz in 0..2u32 {
            for oy in 0..2u32 {
                for ox in 0..2u32 {
                    children[(ox + 2 * oy + 4 * oz) as usize] = Key3::new(
                        key.level() + 1,
                        [tile[0] * 2 + ox, tile[1] * 2 + oy, tile[2] * 2 + oz],
                    );
                }
            }
        }
        Some(children)
    }

    /// Parent of a refined brick.
    pub fn parent_of(key: Key3) -> Option<Key3> {
        if key.level() == 0 {
            return None;
        }
        let tile = key.tile();
        Some(Key3::new(
            key.level() - 1,
            [tile[0] / 2, tile[1] / 2, tile[2] / 2],
        ))
    }

    /// Merges the eight children of `key` back into it, writing the volume
    /// average and refluxing any register mass the children still hold.
    pub fn merge(&mut self, key: Key3) -> Result<MergeOutcome3D, RefineError3D> {
        if key.level() >= self.max_level {
            return Err(RefineError3D::AtFinestLevel { key });
        }
        if self.bricks.contains_key(&key) {
            return Err(RefineError3D::ParentPresent { key });
        }
        let Some(children) = self.children_of(key) else {
            return Err(RefineError3D::AtFinestLevel { key });
        };
        let mut child_values = Vec::with_capacity(8);
        for child in &children {
            let Some(brick) = self.bricks.get(child) else {
                return Err(RefineError3D::NoChildren { key });
            };
            child_values.push(brick.values().to_vec());
        }
        let level = key.level();
        let side = BRICK_SIDE as i64;
        let tile = key.tile();
        let base = self.retained.remove(&key);
        let parent_volume = cell_size(level).powi(3);
        let mut values = vec![0.0f64; BRICK_SIDE * BRICK_SIDE * BRICK_SIDE];
        for pk in 0..BRICK_SIDE {
            for pj in 0..BRICK_SIDE {
                for pi in 0..BRICK_SIDE {
                    let child = (pi / 4) + 2 * (pj / 4) + 4 * (pk / 4);
                    let mut sum = 0.0;
                    for c in 0..2usize {
                        for b in 0..2usize {
                            for a in 0..2usize {
                                let li = (pi % 4) * 2 + a;
                                let lj = (pj % 4) * 2 + b;
                                let lk = (pk % 4) * 2 + c;
                                sum +=
                                    child_values[child][(lk * BRICK_SIDE + lj) * BRICK_SIDE + li];
                            }
                        }
                    }
                    let mean = sum / 8.0;
                    let slot = (pk * BRICK_SIDE + pj) * BRICK_SIDE + pi;
                    values[slot] = match base.as_ref() {
                        Some(parent) => parent[slot] + (mean - parent[slot]),
                        None => mean,
                    };
                }
            }
        }
        let mut reflux = 0.0;
        let mut reflux_abs = 0.0;
        for (index, child) in children.iter().enumerate() {
            let child_tile = child.tile();
            let ox = index % 2;
            let oy = (index / 2) % 2;
            let oz = index / 4;
            for lk in 0..BRICK_SIDE {
                for lj in 0..BRICK_SIDE {
                    for li in 0..BRICK_SIDE {
                        let id = CellId3 {
                            level: level + 1,
                            gx: i64::from(child_tile[0]) * side + li as i64,
                            gy: i64::from(child_tile[1]) * side + lj as i64,
                            gz: i64::from(child_tile[2]) * side + lk as i64,
                        };
                        if let Some(mass) = self.registers.remove(&id) {
                            reflux_abs += mass.abs();
                            reflux += mass;
                            let pi = ox * 4 + li / 2;
                            let pj = oy * 4 + lj / 2;
                            let pk = oz * 4 + lk / 2;
                            values[(pk * BRICK_SIDE + pj) * BRICK_SIDE + pi] +=
                                mass / parent_volume;
                        }
                    }
                }
            }
        }
        for child in &children {
            self.bricks.remove(child);
        }
        self.bricks.insert(
            key,
            Brick3D {
                level,
                tile,
                values,
            },
        );
        self.stats.merges += 1;
        self.stats.merge_reflux += reflux_abs;
        Ok(MergeOutcome3D {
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
        let entries: Vec<(CellId3, f64)> = self.registers.iter().map(|(id, m)| (*id, *m)).collect();
        let mut total = 0.0;
        for (id, mass) in entries {
            self.registers.remove(&id);
            let volume = cell_size(id.level).powi(3);
            self.add_cell(id, mass / volume);
            total += mass.abs();
        }
        total
    }

    /// Advances every brick by `dt` at the coarsest level, subcycling finer
    /// levels by `2^level`.
    pub fn advance(&mut self, flow: &Flow3, dt: f64) {
        self.advance_with_diffusion(flow, dt, 0.0);
    }

    /// Advances advection and diffusion with a shared conservative face flux.
    /// Diffusivity is measured in base cells squared per unit time.
    pub fn advance_with_diffusion(&mut self, flow: &Flow3, dt: f64, diffusivity: f64) {
        if !dt.is_finite()
            || dt <= 0.0
            || !diffusivity.is_finite()
            || diffusivity < 0.0
            || !flow.velocity.iter().all(|v| v.is_finite())
        {
            return;
        }
        self.advance_transport(flow, dt, Transport::Uniform(diffusivity));
    }

    /// Subcycle a scalar or a temperature field with local heat capacities.
    /// Returns the net advected heat received through exterior faces in
    /// thermal mode. The generic scalar patch has impermeable walls.
    pub fn advance_transport(&mut self, flow: &Flow3, dt: f64, transport: Transport<'_, 3>) -> f64 {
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
        flow: &Flow3,
        dt: f64,
        transport: Transport<'_, 3>,
        deltas: &mut Vec<f64>,
    ) -> f64 {
        let mut boundary_heat = 0.0;
        let diffusivity = transport.max_diffusivity();
        let volume = cell_size(level).powi(3);
        let entries: Vec<(CellId3, f64)> = self
            .registers
            .iter()
            .filter(|(id, _)| id.level == level)
            .map(|(id, m)| (*id, *m))
            .collect();
        for (id, mass) in entries {
            self.registers.remove(&id);
            self.add_cell(id, mass / volume);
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

        let view = BrickView::of(self);
        let keys: Vec<Key3> = self
            .bricks
            .keys()
            .copied()
            .filter(|key| key.level() == level)
            .collect();
        let side = BRICK_SIDE as i64;
        let h = cell_size(level);
        let eps = h * 1e-9;
        let mut register: Vec<(CellId3, f64)> = Vec::new();
        deltas.clear();
        for key in &keys {
            let tile = key.tile();
            let brick = &self.bricks[key];
            for k in 0..BRICK_SIDE {
                for j in 0..BRICK_SIDE {
                    for i in 0..BRICK_SIDE {
                        let gx = i64::from(tile[0]) * side + i as i64;
                        let gy = i64::from(tile[1]) * side + j as i64;
                        let gz = i64::from(tile[2]) * side + k as i64;
                        let value = brick.value(i, j, k);
                        let local = transport.at(level, [gx, gy, gz]);
                        let centre = Self::corner(level, gx, gy, gz).map(|x| x + 0.5 * h);
                        let mut delta = 0.0;
                        for axis in 0..3usize {
                            let velocity = flow.velocity[axis];
                            if velocity == 0.0 && diffusivity == 0.0 {
                                continue;
                            }
                            for sign in [1.0, -1.0] {
                                let mut probe = centre;
                                probe[axis] += sign * (0.5 * h + eps);
                                let Some(nb) = view.lookup(probe) else {
                                    if let Transport::Thermal(fields) = transport {
                                        let amount = sign * velocity * value * h * h * dt;
                                        delta -= amount / volume;
                                        boundary_heat -= amount * local.capacity * fields.volume(0);
                                    }
                                    continue;
                                };
                                // Dyadic cells are aligned. A same-level or coarser
                                // neighbour covers the entire face. Otherwise every
                                // subface belongs to a finer cell and is handled there.
                                if nb.level > level {
                                    continue;
                                }
                                let adjacent = transport.at(nb.level, [nb.gx, nb.gy, nb.gz]);
                                let other = view.get(nb).unwrap();
                                let flux = local.flux(
                                    adjacent,
                                    h,
                                    cell_size(nb.level),
                                    sign * velocity,
                                    value,
                                    other,
                                );
                                let transfer = flux * h * h * dt;
                                delta -= transfer / (volume * local.capacity);
                                if nb.level < level {
                                    register.push((nb, transfer / adjacent.capacity));
                                }
                            }
                        }
                        deltas.push(delta);
                    }
                }
            }
        }
        // Keep one old-time view until the entire level has been evaluated.
        for (key, updates) in keys.iter().zip(deltas.chunks_exact(BRICK_SIDE.pow(3))) {
            let brick = self.bricks.get_mut(key).unwrap();
            for (slot, delta) in brick.values_mut().iter_mut().zip(updates) {
                *slot += delta;
            }
        }
        for (id, mass) in register {
            *self.registers.entry(id).or_insert(0.0) += mass;
            self.stats.register_traffic += mass.abs();
        }
        boundary_heat
    }

    /// Every brick in the patch as `(key, level, values)` for inspection.
    pub fn layout(&self) -> BTreeMap<Key3, Vec<f64>> {
        self.bricks
            .iter()
            .map(|(key, brick)| (*key, brick.values().to_vec()))
            .collect()
    }

    /// Keys of every brick, in level-major Morton order.
    pub fn keys(&self) -> BTreeSet<Key3> {
        self.bricks.keys().copied().collect()
    }
}

/// Tuning for the adaptive 3D run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmrConfig3D {
    /// Base (level-0) bricks covering the domain.
    pub bricks: [u32; 3],
    /// Finest level the driver may split to.
    pub max_level: u8,
    /// Advection velocity in base cells per unit time.
    pub velocity: [f64; 3],
    /// Diffusivity in base cells² per unit time, used for transport and the flux-residual indicator.
    pub diffusivity: f64,
    /// Coarse interval; levels subcycle by `2^l` with extra cycles for diffusion stability.
    pub dt: f64,
    /// Split a brick whose indicator exceeds this.
    pub refine_threshold: f64,
    /// Merge eight children whose peak indicator stays below this.
    pub merge_threshold: f64,
    /// Which indicator drives adaptation.
    pub indicator: Indicator,
    /// Constant volumetric capacity used for the reported energy total.
    pub capacity: f64,
}

impl Default for AmrConfig3D {
    fn default() -> Self {
        Self {
            bricks: [8, 2, 2],
            max_level: 1,
            velocity: [0.6, 0.0, 0.0],
            diffusivity: 0.0,
            dt: 1.0,
            refine_threshold: 0.06,
            merge_threshold: 0.02,
            indicator: Indicator::Gradient,
            capacity: 1.0,
        }
    }
}

/// An adaptive 3D patch and its conservation ledger for one run.
#[derive(Clone, Debug)]
pub struct AmrDomain3D {
    patch: Patch3D,
    config: AmrConfig3D,
    refining: bool,
    thermal: Option<ThermalGrid<3>>,
}

impl AmrDomain3D {
    /// A domain starting at level 0 that refines and coarsens as it runs.
    pub fn adaptive(
        config: AmrConfig3D,
        initial: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<Self, RefineError3D> {
        let patch = Patch3D::uniform(config.max_level, 0, config.bricks, initial)?;
        Ok(Self {
            patch,
            config,
            refining: true,
            thermal: None,
        })
    }

    /// A fixed-resolution domain at `level`; it never changes resolution.
    pub fn uniform(
        config: AmrConfig3D,
        level: u8,
        initial: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<Self, RefineError3D> {
        let patch = Patch3D::uniform(config.max_level.max(level), level, config.bricks, initial)?;
        Ok(Self {
            patch,
            config,
            refining: false,
            thermal: None,
        })
    }

    /// Attach cell-centred physical coefficients from the base grid. Children
    /// inherit the base material. The uniform capacity and diffusivity in the
    /// configuration no longer control the transport or energy ledger.
    pub fn with_thermal_fields(
        mut self,
        diffusivity: &Scalar3D,
        capacity: &Scalar3D,
    ) -> Result<Self, String> {
        let grid = diffusivity.grid();
        let dimensions = [grid.nx(), grid.ny(), grid.nz()];
        if diffusivity.location() != Location3D::Cell
            || capacity.location() != Location3D::Cell
            || !capacity.on_grid(grid)
            || dimensions != self.patch.base_extent().map(|v| v as usize)
            || (grid.dy() - grid.dx()).abs() > 1e-12 * grid.dx()
            || (grid.dz() - grid.dx()).abs() > 1e-12 * grid.dx()
        {
            return Err(
                "AMR thermal fields must share the isotropic base grid at cell centres".into(),
            );
        }
        self.thermal = Some(ThermalGrid::new(dimensions, grid.dx(), |[i, j, k]| {
            (
                diffusivity.value(i as isize, j as isize, k as isize),
                capacity.value(i as isize, j as isize, k as isize),
            )
        })?);
        Ok(self)
    }

    pub fn patch(&self) -> &Patch3D {
        &self.patch
    }

    pub fn config(&self) -> &AmrConfig3D {
        &self.config
    }

    pub fn is_refining(&self) -> bool {
        self.refining
    }

    /// Unweighted volume integral of the scalar.
    pub fn mass(&self) -> f64 {
        self.patch.mass()
    }

    /// Capacity-weighted volume integral in physical units for thermal fields.
    pub fn energy(&self) -> f64 {
        let Some(fields) = &self.thermal else {
            return self.config.capacity * self.patch.mass();
        };
        let mut sum = crate::KahanSum::new();
        for (key, brick) in self.patch.bricks() {
            let level = key.level();
            let volume = fields.volume(level);
            let origin = key.tile().map(|v| i64::from(v) * BRICK_SIDE as i64);
            for (mut offset, &temperature) in brick.values().iter().enumerate() {
                let cell = origin.map(|base| {
                    let global = base + (offset % BRICK_SIDE) as i64;
                    offset /= BRICK_SIDE;
                    global
                });
                sum.add(fields.at(level, cell).capacity * temperature * volume);
            }
        }
        sum.value()
    }

    /// Number of cells at each level, indexed by level.
    pub fn cells_per_level(&self) -> Vec<usize> {
        let mut counts = vec![0usize; usize::from(self.config.max_level) + 1];
        for (key, _) in self.patch.bricks() {
            let level = usize::from(key.level());
            if counts.len() <= level {
                counts.resize(level + 1, 0);
            }
            counts[level] += BRICK_SIDE * BRICK_SIDE * BRICK_SIDE;
        }
        counts
    }

    /// Per-brick indicators for the next adaptation decision.
    pub fn indicators(&self) -> BTreeMap<Key3, f64> {
        match self.config.indicator {
            Indicator::Gradient => self.patch.gradients(),
            Indicator::FluxResidual => {
                flux_residuals(&self.patch, &self.config, self.thermal.as_ref())
            }
        }
    }

    /// Splits bricks above `refine_threshold` and merges groups of eight
    /// children below `merge_threshold`, with hysteresis between the two.
    pub fn adapt(&mut self) {
        if !self.refining {
            return;
        }
        let config = self.config;
        let first = self.indicators();
        let mut groups: BTreeMap<Key3, (usize, f64)> = BTreeMap::new();
        for (key, indicator) in &first {
            if let Some(parent) = Patch3D::parent_of(*key) {
                let entry = groups.entry(parent).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 = entry.1.max(*indicator);
            }
        }
        let mut merged: BTreeSet<Key3> = BTreeSet::new();
        for (parent, (count, peak)) in groups {
            if count == 8
                && peak < config.merge_threshold
                && self.patch.has_children(parent)
                && self.patch.merge(parent).is_ok()
            {
                merged.insert(parent);
            }
        }
        let second = if merged.is_empty() {
            first
        } else {
            self.indicators()
        };
        for (key, indicator) in second {
            if indicator > config.refine_threshold
                && key.level() < config.max_level
                && !merged.contains(&key)
                && self.patch.can_split(key)
            {
                let _ = self.patch.split(key);
            }
        }
    }

    /// Advances the patch by one coarse interval.
    pub fn advance(&mut self) {
        self.advance_interval();
        if self.thermal.is_some() {
            // A caller may read the temperature field or regrid immediately.
            self.patch.flush_registers();
        }
    }

    fn advance_interval(&mut self) -> f64 {
        let flow = Flow3::new(self.config.velocity);
        let transport = match &self.thermal {
            Some(fields) => Transport::Thermal(fields),
            None => Transport::Uniform(self.config.diffusivity),
        };
        self.patch
            .advance_transport(&flow, self.config.dt, transport)
    }

    /// Runs `intervals` coarse intervals and measures the outcome.
    pub fn run(&mut self, intervals: u32) -> AmrRunReport3D {
        self.run_intervals(intervals, |domain| Ok(domain.advance_interval()))
            .expect("the CPU brick advance cannot fail")
    }

    /// Runs `intervals` coarse intervals, delegating the brick stepping of
    /// each interval to `advance` while keeping every split and merge on the
    /// host.
    ///
    /// `advance` receives the patch, the coarse interval length and the
    /// advection velocity (in base cells per unit time). It is called once per
    /// interval after `adapt`, and must leave the updated brick values
    /// and the pending coarse–fine register in the patch.
    ///
    /// External steppers must use the configured materials and closed boundaries.
    ///
    /// # Errors
    ///
    /// Returns whatever error `advance` reports.
    pub fn run_with<F>(&mut self, intervals: u32, mut advance: F) -> Result<AmrRunReport3D, String>
    where
        F: FnMut(&mut Patch3D, f64, [f64; 3]) -> Result<(), String>,
    {
        self.run_intervals(intervals, |domain| {
            advance(&mut domain.patch, domain.config.dt, domain.config.velocity)?;
            domain.patch.observe_pending();
            Ok(0.)
        })
    }

    fn run_intervals(
        &mut self,
        intervals: u32,
        mut advance: impl FnMut(&mut Self) -> Result<f64, String>,
    ) -> Result<AmrRunReport3D, String> {
        let clock = Instant::now();
        self.patch.flush_registers();
        let mut boundary_heat = crate::KahanSum::new();
        let mass_start = self.mass();
        let energy_start = self.energy();
        let before = self.patch.stats();
        for interval in 0..intervals {
            if interval != 0 && self.thermal.is_some() {
                self.patch.flush_registers();
            }
            if self.refining {
                self.adapt();
            }
            boundary_heat.add(advance(self)?);
        }
        let in_flight = self.patch.pending_net();
        let closed = self.patch.flush_registers();
        let residual = self.patch.pending_mass();
        let after = self.patch.stats();
        let mass_end = self.mass();
        let energy_end = self.energy();
        Ok(AmrRunReport3D {
            intervals,
            dt: self.config.dt,
            bricks: self.patch.bricks_len(),
            splits: after.splits - before.splits,
            merges: after.merges - before.merges,
            split_reflux: after.split_reflux - before.split_reflux,
            merge_reflux: after.merge_reflux - before.merge_reflux,
            register_traffic: after.register_traffic - before.register_traffic,
            peak_pending: after.peak_pending,
            register_in_flight: in_flight,
            register_closed: closed,
            register_residual: residual,
            mass_start,
            mass_end,
            energy_start,
            energy_end,
            boundary_heat: boundary_heat.value(),
            cells_per_level: self.cells_per_level(),
            elapsed: clock.elapsed(),
        })
    }

    /// Mean absolute difference against `reference` on the base cell grid.
    pub fn l1_error(&self, reference: &Patch3D) -> f64 {
        l1_error3d(reference, &self.patch)
    }

    /// Largest absolute difference against `reference` on the base cell grid.
    pub fn linf_error(&self, reference: &Patch3D) -> f64 {
        linf_error3d(reference, &self.patch)
    }
}

/// A run's conservation and adaptation ledger.
#[derive(Clone, Debug)]
pub struct AmrRunReport3D {
    pub intervals: u32,
    pub dt: f64,
    /// Bricks in the final layout.
    pub bricks: usize,
    /// Bricks split into eight children.
    pub splits: u64,
    /// Groups of eight children merged back into a parent.
    pub merges: u64,
    /// Mass moved from coarse registers into children at splits.
    pub split_reflux: f64,
    /// Mass moved from child registers into parents at merges.
    pub merge_reflux: f64,
    /// Cumulative absolute mass routed through the coarse–fine register.
    pub register_traffic: f64,
    /// Largest absolute pending register mass seen at an interval boundary.
    pub peak_pending: f64,
    /// Signed register mass in flight when the run ended.
    pub register_in_flight: f64,
    /// Absolute register mass the closing flush applied.
    pub register_closed: f64,
    /// Absolute register mass left after the closing flush.
    pub register_residual: f64,
    pub mass_start: f64,
    pub mass_end: f64,
    pub energy_start: f64,
    pub energy_end: f64,
    /// Net heat entering through the outer boundary, in joules.
    pub boundary_heat: f64,
    /// Cells at each level, indexed by level.
    pub cells_per_level: Vec<usize>,
    pub elapsed: Duration,
}

impl AmrRunReport3D {
    /// Absolute change in the scalar's volume integral.
    pub fn mass_drift(&self) -> f64 {
        self.mass_end - self.mass_start
    }

    /// [`Self::mass_drift`] relative to the initial total.
    pub fn mass_drift_relative(&self) -> f64 {
        relative(self.mass_drift(), self.mass_start)
    }

    /// Signed heat balance after accounting for boundary transport.
    pub fn energy_drift(&self) -> f64 {
        self.energy_end - self.energy_start - self.boundary_heat
    }

    /// [`Self::energy_drift`] relative to the initial total.
    pub fn energy_drift_relative(&self) -> f64 {
        relative(self.energy_drift(), self.energy_start)
    }

    /// Register mass still unapplied after the closing flush, relative to the
    /// conserved total.
    pub fn register_residual_relative(&self) -> f64 {
        relative(self.register_residual, self.mass_start)
    }
}

impl fmt::Display for AmrRunReport3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "amr3d run: {} bricks, {} intervals, dt {:.3e}, splits {}, merges {}",
            self.bricks, self.intervals, self.dt, self.splits, self.merges
        )?;
        writeln!(
            f,
            "  mass   start {:>16.9e}  end {:>16.9e}  drift {:>10.3e} (rel {:>9.2e})",
            self.mass_start,
            self.mass_end,
            self.mass_drift(),
            self.mass_drift_relative()
        )?;
        writeln!(
            f,
            "  energy start {:>16.9e}  end {:>16.9e}  drift {:>10.3e} (rel {:>9.2e})",
            self.energy_start,
            self.energy_end,
            self.energy_drift(),
            self.energy_drift_relative()
        )?;
        writeln!(
            f,
            "  register traffic {:.3e}, peak pending {:.3e}, in flight {:.3e}, residual {:.3e}",
            self.register_traffic,
            self.peak_pending,
            self.register_in_flight,
            self.register_residual
        )?;
        write!(
            f,
            "  cells per level {:?}, wall clock {:.3} ms",
            self.cells_per_level,
            self.elapsed.as_secs_f64() * 1e3
        )
    }
}

/// The refined run compared with an unrefined run against a uniformly fine
/// reference at the same time.
#[derive(Clone, Debug)]
pub struct FrontComparison3D {
    pub adaptive: AmrRunReport3D,
    pub unrefined: AmrRunReport3D,
    /// L1 error of the adaptive run against the uniformly fine reference.
    pub l1_adaptive: f64,
    /// L1 error of the unrefined run against the uniformly fine reference.
    pub l1_unrefined: f64,
    /// L∞ error of the adaptive run.
    pub linf_adaptive: f64,
    /// L∞ error of the unrefined run.
    pub linf_unrefined: f64,
}

impl FrontComparison3D {
    /// Whether the adaptive run is closer to the fine reference in L1.
    pub fn refinement_helps(&self) -> bool {
        self.l1_adaptive < self.l1_unrefined
    }

    /// Ratio of unrefined to refined L1 error (> 1 means refinement helps).
    pub fn l1_gain(&self) -> f64 {
        if self.l1_adaptive == 0.0 {
            f64::INFINITY
        } else {
            self.l1_unrefined / self.l1_adaptive
        }
    }
}

impl fmt::Display for FrontComparison3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "refined {} | unrefined {}\n  error vs uniform fine: adaptive L1 {:.6e} (Linf {:.3e}), unrefined L1 {:.6e} (Linf {:.3e}), gain {:.2}x",
            self.adaptive,
            self.unrefined,
            self.l1_adaptive,
            self.linf_adaptive,
            self.l1_unrefined,
            self.linf_unrefined,
            self.l1_gain()
        )
    }
}

/// Runs the adaptive, unrefined and uniformly fine patches to the same time
/// and reports both errors against the fine reference.
pub fn compare_front3d(
    config: &AmrConfig3D,
    intervals: u32,
    initial: impl Fn(f64, f64, f64) -> f64,
) -> Result<FrontComparison3D, RefineError3D> {
    let mut adaptive = AmrDomain3D::adaptive(*config, &initial)?;
    let mut unrefined = AmrDomain3D::uniform(*config, 0, &initial)?;
    let mut reference = AmrDomain3D::uniform(*config, config.max_level, &initial)?;
    let adaptive_report = adaptive.run(intervals);
    let unrefined_report = unrefined.run(intervals);
    let _ = reference.run(intervals);
    Ok(FrontComparison3D {
        l1_adaptive: adaptive.l1_error(reference.patch()),
        l1_unrefined: unrefined.l1_error(reference.patch()),
        linf_adaptive: adaptive.linf_error(reference.patch()),
        linf_unrefined: unrefined.linf_error(reference.patch()),
        adaptive: adaptive_report,
        unrefined: unrefined_report,
    })
}

/// Mean absolute difference between two patches on the base cell grid.
pub fn l1_error3d(reference: &Patch3D, other: &Patch3D) -> f64 {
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
pub fn linf_error3d(reference: &Patch3D, other: &Patch3D) -> f64 {
    let cells = reference.base_extent();
    let expected = reference.restrict(0, cells);
    let actual = other.restrict(0, cells);
    expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn relative(drift: f64, initial: f64) -> f64 {
    let scale = initial.abs().max(f64::MIN_POSITIVE);
    drift.abs() / scale
}

/// Largest flux divergence of the `AdvectionDiffusion3D` model in each brick.
fn flux_residuals(
    patch: &Patch3D,
    config: &AmrConfig3D,
    thermal: Option<&ThermalGrid<3>>,
) -> BTreeMap<Key3, f64> {
    let side = BRICK_SIDE;
    let padded = side + 2;
    let view = BrickView::of(patch);
    let extent = patch.base_extent();
    let mut out = BTreeMap::new();
    for (key, _) in patch.bricks() {
        let level = key.level();
        let h = cell_size(level);
        // The brick halo is inside the padded grid. Extend boundary cells
        // there for Neumann walls, sampling neighbours at internal faces.
        let last = extent.map(|n| (n << level) - 1);
        let tile = key.tile();
        let base_x = i64::from(tile[0]) * side as i64;
        let base_y = i64::from(tile[1]) * side as i64;
        let base_z = i64::from(tile[2]) * side as i64;
        let x0 = (base_x - 1) as f64 * h;
        let y0 = (base_y - 1) as f64 * h;
        let z0 = (base_z - 1) as f64 * h;
        let Ok(grid) = Grid3D::new(
            x0,
            y0,
            z0,
            x0 + padded as f64 * h,
            y0 + padded as f64 * h,
            z0 + padded as f64 * h,
            padded,
            padded,
            padded,
        ) else {
            continue;
        };
        let mut state = Scalar3D::cell(grid.clone());
        let mut diffusivity =
            Scalar3D::constant(grid.clone(), Location3D::Cell, config.diffusivity);
        let mut capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, config.capacity);
        for pz in 0..padded {
            for py in 0..padded {
                for px in 0..padded {
                    let cell = [
                        (base_x + px as i64 - 1).clamp(0, last[0]),
                        (base_y + py as i64 - 1).clamp(0, last[1]),
                        (base_z + pz as i64 - 1).clamp(0, last[2]),
                    ];
                    let point = cell.map(|i| (i as f64 + 0.5) * h);
                    let value = view
                        .lookup(point)
                        .and_then(|id| view.get(id))
                        .unwrap_or(0.0);
                    state.set_value(px, py, pz, value);
                    if let Some(fields) = thermal {
                        let m = fields.at(level, cell);
                        diffusivity.set_value(px, py, pz, m.conductivity / m.capacity);
                        capacity.set_value(px, py, pz, m.capacity);
                    }
                }
            }
        }
        state.set_bounds(Bounds3D::neumann());
        let model = AdvectionDiffusion3D::from_fields(
            FaceVector3D::uniform(&grid, config.velocity),
            diffusivity,
        )
        .with_capacity(capacity)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::neumann());
        let fluxes = face_fluxes3d(&state, &model);
        let mut peak = 0.0f64;
        for k in 0..side {
            for j in 0..side {
                for i in 0..side {
                    let ix = i + 1;
                    let iy = j + 1;
                    let iz = k + 1;
                    let divergence = (fluxes.x_at(ix + 1, iy, iz) - fluxes.x_at(ix, iy, iz)) / h
                        + (fluxes.y_at(ix, iy + 1, iz) - fluxes.y_at(ix, iy, iz)) / h
                        + (fluxes.z_at(ix, iy, iz + 1) - fluxes.z_at(ix, iy, iz)) / h;
                    peak = peak.max(divergence.abs());
                }
            }
        }
        out.insert(*key, peak);
    }
    out
}

#[cfg(test)]
mod review_fix_tests {
    use super::*;

    #[test]
    fn flux_residual_is_zero_on_constant_field_and_advance_rejects_invalid_inputs() {
        let cfg = AmrConfig3D {
            bricks: [2, 2, 1],
            indicator: Indicator::FluxResidual,
            velocity: [1.0, -0.5, 0.25],
            diffusivity: 0.1,
            ..AmrConfig3D::default()
        };
        let mut domain = AmrDomain3D::adaptive(cfg, |_, _, _| 5.0).unwrap();
        let indicators = domain.indicators();
        assert!(!indicators.is_empty());
        for (key, value) in indicators {
            assert!(
                value.abs() < 1.0e-12,
                "brick {key:?} had spurious residual {value:e}"
            );
        }

        let mass_before = domain.mass();
        domain
            .patch
            .advance_with_diffusion(&Flow3::new([1.0, 0.0, 0.0]), f64::NAN, 0.1);
        domain
            .patch
            .advance_with_diffusion(&Flow3::new([1.0, 0.0, 0.0]), 0.1, -1.0);
        domain
            .patch
            .advance_with_diffusion(&Flow3::new([1.0, 0.0, 0.0]), 0.1, f64::INFINITY);
        domain
            .patch
            .advance_with_diffusion(&Flow3::new([f64::NAN, 0.0, 0.0]), 0.1, 0.0);
        assert_eq!(domain.mass(), mass_before);
    }
}

#[test]
fn brick_directory_tracks_occupied_levels() {
    let mut patch = Patch3D::new(3, [2, 1, 1]).unwrap();
    let view = BrickView::of(&patch);
    assert_eq!(view.bricks.len(), 2);
    assert_eq!(view.max_level, 0);
    let first = Key3::new(0, [0; 3]);
    patch.split(first).unwrap();
    let view = BrickView::of(&patch);
    assert_eq!(view.bricks.len(), 2 + 2 * 8);
    assert_eq!(view.lookup([7.9, 0.1, 2.0]).unwrap().level, 1);
    assert_eq!(view.lookup([8.0, 0.1, 2.0]).unwrap().level, 0);
    assert!(view.lookup([-0.01, 0.1, 2.0]).is_none());
    patch.merge(first).unwrap();
    assert_eq!(BrickView::of(&patch).bricks.len(), 2);
}
