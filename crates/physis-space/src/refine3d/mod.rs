//! Adaptive 3D bricks: octree splitting, merging and a conservative coarse–fine
//! interface.
//!
//! The 3D analogue of [`crate::refine`]. A level-`l` brick holds `8 x 8 x 8`
//! cells of physical size `2^-l` base cells: level `0` is the coarse base
//! resolution and every split doubles the local resolution, so a level-0 brick
//! covers exactly eight level-1 bricks, one per octant.
//!
//! # Split and merge
//!
//! [`Patch3::split`] replaces a brick by its eight octants and injects the
//! parent's piecewise-constant field into them (every child cell copies the
//! parent cell that contains it). [`Patch3::merge`] retires eight calm children
//! and carries their average back up. Splitting keeps the parent field in
//! [`Patch3::retained`], and the merge writes `parent + mean(child - parent)`,
//! which is the volume-weighted child average but returns the parent field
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
//! conserved across a resolution change; [`Patch3::pending_mass`] measures what
//! is still in flight and [`Patch3::flush_registers`] drains it at the end of a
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
//! use physis_space::Key3;
//! use physis_space::refine3d::Patch3;
//!
//! let mut patch =
//!     Patch3::uniform(1, 0, [1, 1, 1], |x, y, z| 1.0 + 0.1 * x + 0.2 * y + 0.3 * z)
//!         .unwrap();
//! let key = Key3::new(0, [0, 0, 0]);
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

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use crate::key3d::{Key3, MAX_COORD};

/// Cells per brick side, at every refinement level.
pub const BRICK_SIDE: usize = 8;

/// Cells in one brick: `BRICK_SIDE^3`.
const BRICK_CELLS: usize = BRICK_SIDE * BRICK_SIDE * BRICK_SIDE;

/// Cell size of a level-`level` cell, in base cells.
pub fn cell_size(level: u8) -> f64 {
    1.0 / (1u64 << level) as f64
}

/// Offset of a brick-local cell in `z`, `y`, `x` order.
fn index(lx: usize, ly: usize, lz: usize) -> usize {
    (lz * BRICK_SIDE + ly) * BRICK_SIDE + lx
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefineError3 {
    /// The requested level cannot exist in this patch.
    LevelOutOfRange { level: u8, max_level: u8 },
    /// The patch must cover at least one base brick.
    EmptyDomain,
    /// The scaled brick extent overflows addressable coordinates.
    DomainOverflow,
    /// A tile coordinate exceeds [`MAX_COORD`].
    TileOutOfRange { tile: [u32; 3] },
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

impl fmt::Display for RefineError3 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LevelOutOfRange { level, max_level } => {
                write!(f, "level {level} is outside 0..={max_level} for this patch")
            }
            Self::EmptyDomain => write!(f, "a patch needs at least one brick"),
            Self::DomainOverflow => write!(f, "patch brick extent overflows u32"),
            Self::TileOutOfRange { tile } => write!(
                f,
                "tile ({}, {}, {}) exceeds MAX_COORD ({MAX_COORD})",
                tile[0], tile[1], tile[2]
            ),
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

impl std::error::Error for RefineError3 {}

/// One dense brick of `BRICK_SIDE x BRICK_SIDE x BRICK_SIDE` cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Brick3 {
    level: u8,
    tile: [u32; 3],
    values: Vec<f64>,
}

impl Brick3 {
    fn filled(level: u8, tile: [u32; 3], f: impl Fn(f64, f64, f64) -> f64) -> Self {
        let h = cell_size(level);
        let mut values = Vec::with_capacity(BRICK_CELLS);
        for lz in 0..BRICK_SIDE {
            for ly in 0..BRICK_SIDE {
                for lx in 0..BRICK_SIDE {
                    let gx = i64::from(tile[0]) * BRICK_SIDE as i64 + lx as i64;
                    let gy = i64::from(tile[1]) * BRICK_SIDE as i64 + ly as i64;
                    let gz = i64::from(tile[2]) * BRICK_SIDE as i64 + lz as i64;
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

    fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Value at a brick-local cell, in `x`, `y`, `z` order.
    pub fn value(&self, local_x: usize, local_y: usize, local_z: usize) -> f64 {
        self.values[index(local_x, local_y, local_z)]
    }
}

/// A physical cell at one level, identified by its global index on that level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CellId3 {
    level: u8,
    x: i64,
    y: i64,
    z: i64,
}

/// A brick's level and tile coordinates, the key of the lookup index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TileSlot {
    level: u8,
    tile: [u32; 3],
}

/// Outcome of retiring eight children into their parent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MergeOutcome3 {
    pub parent: Key3,
    /// Net mass applied to the parent from registers the children still held
    /// (signed: inbound minus outbound across the retired faces).
    pub refluxed_mass: f64,
}

/// Counters and flux-register ledger for a 3D patch.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RefineStats3 {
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

/// Sparse octree of non-overlapping cubic bricks over one physical domain.
#[derive(Debug, Clone)]
pub struct Patch3 {
    max_level: u8,
    bricks: BTreeMap<Key3, Brick3>,
    index: HashMap<TileSlot, Key3>,
    retained: BTreeMap<Key3, Vec<f64>>,
    registers: BTreeMap<CellId3, f64>,
    stats: RefineStats3,
}

impl Patch3 {
    /// Empty patch with `bricks[0] x bricks[1] x bricks[2]` level-0 bricks
    /// (zeroed).
    pub fn new(max_level: u8, bricks: [u32; 3]) -> Result<Self, RefineError3> {
        Self::build(max_level, 0, bricks, |_, _, _| 0.0)
    }

    /// Patch covering `bricks[0] x bricks[1] x bricks[2]` base bricks entirely
    /// at `level`.
    pub fn uniform(
        max_level: u8,
        level: u8,
        bricks: [u32; 3],
        f: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<Self, RefineError3> {
        Self::build(max_level, level, bricks, f)
    }

    fn build(
        max_level: u8,
        level: u8,
        bricks: [u32; 3],
        f: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<Self, RefineError3> {
        if max_level > crate::MAX_LEVEL_3D {
            return Err(RefineError3::LevelOutOfRange {
                level: max_level,
                max_level: crate::MAX_LEVEL_3D,
            });
        }
        if level > max_level {
            return Err(RefineError3::LevelOutOfRange { level, max_level });
        }
        if bricks[0] == 0 || bricks[1] == 0 || bricks[2] == 0 {
            return Err(RefineError3::EmptyDomain);
        }
        let scale = 1u32 << level;
        let nx = bricks[0]
            .checked_mul(scale)
            .ok_or(RefineError3::DomainOverflow)?;
        let ny = bricks[1]
            .checked_mul(scale)
            .ok_or(RefineError3::DomainOverflow)?;
        let nz = bricks[2]
            .checked_mul(scale)
            .ok_or(RefineError3::DomainOverflow)?;
        if nx > MAX_COORD + 1 || ny > MAX_COORD + 1 || nz > MAX_COORD + 1 {
            return Err(RefineError3::TileOutOfRange {
                tile: [
                    nx.saturating_sub(1),
                    ny.saturating_sub(1),
                    nz.saturating_sub(1),
                ],
            });
        }
        let mut patch = Self {
            max_level,
            bricks: BTreeMap::new(),
            index: HashMap::new(),
            retained: BTreeMap::new(),
            registers: BTreeMap::new(),
            stats: RefineStats3::default(),
        };
        for tz in 0..nz {
            for ty in 0..ny {
                for tx in 0..nx {
                    let brick = Brick3::filled(level, [tx, ty, tz], &f);
                    patch.insert_brick(level, [tx, ty, tz], brick.values);
                }
            }
        }
        Ok(patch)
    }

    fn insert_brick(&mut self, level: u8, tile: [u32; 3], values: Vec<f64>) -> Key3 {
        let key = Key3::new(level, tile);
        self.index.insert(TileSlot { level, tile }, key);
        self.bricks.insert(
            key,
            Brick3 {
                level,
                tile,
                values,
            },
        );
        key
    }

    fn remove_brick(&mut self, level: u8, tile: [u32; 3]) -> Option<Brick3> {
        let slot = TileSlot { level, tile };
        let key = self.index.remove(&slot)?;
        self.bricks.remove(&key)
    }

    pub fn max_level(&self) -> u8 {
        self.max_level
    }

    /// Base-cell extent of the domain (`x`, `y`, `z`).
    pub fn base_extent(&self) -> [i64; 3] {
        let mut extent = [0i64; 3];
        for brick in self.bricks.values() {
            let h = cell_size(brick.level);
            let side = BRICK_SIDE as f64;
            for (axis, tile_axis) in brick.tile.iter().enumerate() {
                let bound = (f64::from(*tile_axis) + 1.0) * side * h;
                extent[axis] = extent[axis].max(bound.round() as i64);
            }
        }
        extent
    }

    /// Bricks currently allocated, in level-major Morton order.
    pub fn bricks(&self) -> impl Iterator<Item = (&Key3, &Brick3)> {
        self.bricks.iter()
    }

    pub fn bricks_len(&self) -> usize {
        self.bricks.len()
    }

    pub fn brick(&self, key: Key3) -> Option<&Brick3> {
        self.bricks.get(&key)
    }

    /// Finest level any brick currently uses.
    pub fn used_max_level(&self) -> u8 {
        self.bricks.keys().map(|key| key.level()).max().unwrap_or(0)
    }

    pub fn stats(&self) -> RefineStats3 {
        self.stats
    }

    pub fn retained(&self, key: Key3) -> Option<&[f64]> {
        self.retained.get(&key).map(Vec::as_slice)
    }

    /// Value of the cell at `level`, global index `(x, y, z)`.
    pub fn cell_value(&self, level: u8, x: i64, y: i64, z: i64) -> Option<f64> {
        let (brick, offset) = self.find_cell(CellId3 { level, x, y, z })?;
        Some(brick.values[offset])
    }

    /// Mean value over the physical cell at `level`, `(x, y, z)`, averaged over
    /// whatever finer cells currently cover it.
    pub fn average_cell(&self, level: u8, x: i64, y: i64, z: i64) -> Option<f64> {
        let h = cell_size(level);
        let (x0, y0, z0) = (x as f64 * h, y as f64 * h, z as f64 * h);
        let (x1, y1, z1) = (x0 + h, y0 + h, z0 + h);
        let mut mass = 0.0;
        let mut volume = 0.0;
        for brick in self.bricks.values() {
            let hb = cell_size(brick.level);
            let side = BRICK_SIDE as i64;
            let bx0 = i64::from(brick.tile[0]) * side;
            let by0 = i64::from(brick.tile[1]) * side;
            let bz0 = i64::from(brick.tile[2]) * side;
            for lz in 0..BRICK_SIDE {
                for ly in 0..BRICK_SIDE {
                    for lx in 0..BRICK_SIDE {
                        let cx0 = (bx0 + lx as i64) as f64 * hb;
                        let cy0 = (by0 + ly as i64) as f64 * hb;
                        let cz0 = (bz0 + lz as i64) as f64 * hb;
                        let cx1 = cx0 + hb;
                        let cy1 = cy0 + hb;
                        let cz1 = cz0 + hb;
                        let ox = (x1.min(cx1) - x0.max(cx0)).max(0.0);
                        let oy = (y1.min(cy1) - y0.max(cy0)).max(0.0);
                        let oz = (z1.min(cz1) - z0.max(cz0)).max(0.0);
                        if ox > 0.0 && oy > 0.0 && oz > 0.0 {
                            let cell_volume = ox * oy * oz;
                            mass += brick.values[index(lx, ly, lz)] * cell_volume;
                            volume += cell_volume;
                        }
                    }
                }
            }
        }
        (volume > 0.0).then(|| mass / volume)
    }

    /// Volume-weighted averages of the whole patch on a uniform `level` grid of
    /// `cells[0] x cells[1] x cells[2]` cells, in `z`, `y`, `x` order.
    pub fn restrict(&self, level: u8, cells: [i64; 3]) -> Vec<f64> {
        let wx = cells[0].max(1) as usize;
        let wy = cells[1].max(1) as usize;
        let wz = cells[2].max(1) as usize;
        let n = wx * wy * wz;
        let mut mass = vec![0.0f64; n];
        let mut volume = vec![0.0f64; n];
        let ht = cell_size(level);
        for brick in self.bricks.values() {
            let hb = cell_size(brick.level);
            let side = BRICK_SIDE as i64;
            let bx0 = i64::from(brick.tile[0]) * side;
            let by0 = i64::from(brick.tile[1]) * side;
            let bz0 = i64::from(brick.tile[2]) * side;
            for lz in 0..BRICK_SIDE {
                for ly in 0..BRICK_SIDE {
                    for lx in 0..BRICK_SIDE {
                        let cx0 = (bx0 + lx as i64) as f64 * hb;
                        let cy0 = (by0 + ly as i64) as f64 * hb;
                        let cz0 = (bz0 + lz as i64) as f64 * hb;
                        let cx1 = cx0 + hb;
                        let cy1 = cy0 + hb;
                        let cz1 = cz0 + hb;
                        let tx0 = (cx0 / ht).floor().max(0.0) as i64;
                        let ty0 = (cy0 / ht).floor().max(0.0) as i64;
                        let tz0 = (cz0 / ht).floor().max(0.0) as i64;
                        let tx1 = ((cx1 / ht).ceil() as i64 - 1).min(cells[0] - 1);
                        let ty1 = ((cy1 / ht).ceil() as i64 - 1).min(cells[1] - 1);
                        let tz1 = ((cz1 / ht).ceil() as i64 - 1).min(cells[2] - 1);
                        let value = brick.values[index(lx, ly, lz)];
                        for tz in tz0..=tz1 {
                            for ty in ty0..=ty1 {
                                for tx in tx0..=tx1 {
                                    let rx0 = tx as f64 * ht;
                                    let ry0 = ty as f64 * ht;
                                    let rz0 = tz as f64 * ht;
                                    let ox = ((rx0 + ht).min(cx1) - rx0.max(cx0)).max(0.0);
                                    let oy = ((ry0 + ht).min(cy1) - ry0.max(cy0)).max(0.0);
                                    let oz = ((rz0 + ht).min(cz1) - rz0.max(cz0)).max(0.0);
                                    if ox > 0.0 && oy > 0.0 && oz > 0.0 {
                                        let slot =
                                            (tz as usize * wy + ty as usize) * wx + tx as usize;
                                        let cell_volume = ox * oy * oz;
                                        mass[slot] += value * cell_volume;
                                        volume[slot] += cell_volume;
                                    }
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
            total += brick.values.iter().sum::<f64>() * volume;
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

    fn locate(&self, id: CellId3) -> Option<(Key3, usize)> {
        if id.x < 0 || id.y < 0 || id.z < 0 {
            return None;
        }
        let side = BRICK_SIDE as i64;
        let tile = [
            u32::try_from(id.x / side).ok()?,
            u32::try_from(id.y / side).ok()?,
            u32::try_from(id.z / side).ok()?,
        ];
        if tile.iter().any(|&coord| coord > MAX_COORD) {
            return None;
        }
        let key = *self.index.get(&TileSlot {
            level: id.level,
            tile,
        })?;
        if !self.bricks.contains_key(&key) {
            return None;
        }
        let (lx, ly, lz) = (
            (id.x % side) as usize,
            (id.y % side) as usize,
            (id.z % side) as usize,
        );
        Some((key, index(lx, ly, lz)))
    }

    fn find_cell(&self, id: CellId3) -> Option<(&Brick3, usize)> {
        let (key, offset) = self.locate(id)?;
        let brick = self.bricks.get(&key)?;
        Some((brick, offset))
    }

    /// Adds `delta` to one cell; returns `false` when the patch does not own it.
    fn add_cell(&mut self, id: CellId3, delta: f64) -> bool {
        let Some((key, offset)) = self.locate(id) else {
            return false;
        };
        if let Some(brick) = self.bricks.get_mut(&key) {
            brick.values_mut()[offset] += delta;
            return true;
        }
        false
    }

    /// Offset of a level-`level` cell's lower corner, in base cells.
    fn corner(level: u8, x: i64, y: i64, z: i64) -> (f64, f64, f64) {
        let h = cell_size(level);
        (x as f64 * h, y as f64 * h, z as f64 * h)
    }

    /// The stored cell that contains a point, searched coarsest level first.
    ///
    /// Bricks never overlap, so at most one level holds a cell at the point.
    fn lookup_at(&self, x: f64, y: f64, z: f64) -> Option<(CellId3, f64)> {
        for level in 0..=self.max_level {
            let h = cell_size(level);
            let id = CellId3 {
                level,
                x: (x / h).floor() as i64,
                y: (y / h).floor() as i64,
                z: (z / h).floor() as i64,
            };
            if let Some((brick, offset)) = self.find_cell(id) {
                return Some((id, brick.values[offset]));
            }
        }
        None
    }

    /// Largest physical gradient (value change per base cell) in each brick.
    pub fn gradients(&self) -> BTreeMap<Key3, f64> {
        let side = BRICK_SIDE as i64;
        let mut out = BTreeMap::new();
        for (key, brick) in &self.bricks {
            let level = key.level();
            let h = cell_size(level);
            let tile = brick.tile;
            let mut local = 0.0f64;
            for lz in 0..BRICK_SIDE {
                for ly in 0..BRICK_SIDE {
                    for lx in 0..BRICK_SIDE {
                        let gx = i64::from(tile[0]) * side + lx as i64;
                        let gy = i64::from(tile[1]) * side + ly as i64;
                        let gz = i64::from(tile[2]) * side + lz as i64;
                        let value = brick.values[index(lx, ly, lz)];
                        let (x0, y0, z0) = Self::corner(level, gx, gy, gz);
                        let eps = h * 1e-6;
                        let half = 0.5 * h;
                        let probes = [
                            (x0 + h + eps, y0 + half, z0 + half),
                            (x0 - eps, y0 + half, z0 + half),
                            (x0 + half, y0 + h + eps, z0 + half),
                            (x0 + half, y0 - eps, z0 + half),
                            (x0 + half, y0 + half, z0 + h + eps),
                            (x0 + half, y0 + half, z0 - eps),
                        ];
                        for (px, py, pz) in probes {
                            if let Some((neighbour, other)) = self.lookup_at(px, py, pz) {
                                let distance = 0.5 * (h + cell_size(neighbour.level));
                                local = local.max((other - value).abs() / distance);
                            }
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
    pub fn split(&mut self, key: Key3) -> Result<[Key3; 8], RefineError3> {
        let Some(parent) = self.bricks.get(&key) else {
            return Err(RefineError3::MissingBrick { key });
        };
        let level = key.level();
        if level >= self.max_level {
            return Err(RefineError3::AtFinestLevel { key });
        }
        let tile = parent.tile;
        let mut child_tiles = [[0u32; 3]; 8];
        let mut children = [Key3::new(level, [0, 0, 0]); 8];
        for qz in 0..2u32 {
            for qy in 0..2u32 {
                for qx in 0..2u32 {
                    let cx = tile[0]
                        .checked_mul(2)
                        .and_then(|v| v.checked_add(qx))
                        .ok_or(RefineError3::DomainOverflow)?;
                    let cy = tile[1]
                        .checked_mul(2)
                        .and_then(|v| v.checked_add(qy))
                        .ok_or(RefineError3::DomainOverflow)?;
                    let cz = tile[2]
                        .checked_mul(2)
                        .and_then(|v| v.checked_add(qz))
                        .ok_or(RefineError3::DomainOverflow)?;
                    let child_tile = [cx, cy, cz];
                    if child_tile.iter().any(|&coord| coord > MAX_COORD) {
                        return Err(RefineError3::TileOutOfRange { tile: child_tile });
                    }
                    let child_key = Key3::new(level + 1, child_tile);
                    if self.index.contains_key(&TileSlot {
                        level: level + 1,
                        tile: child_tile,
                    }) {
                        return Err(RefineError3::Occupied { key: child_key });
                    }
                    let slot = (qx + 2 * qy + 4 * qz) as usize;
                    child_tiles[slot] = child_tile;
                    children[slot] = child_key;
                }
            }
        }

        let side = BRICK_SIDE as i64;
        let mut pending: BTreeMap<(usize, usize, usize), f64> = BTreeMap::new();
        let mut reflux = 0.0;
        for pk in 0..BRICK_SIDE {
            for pj in 0..BRICK_SIDE {
                for pi in 0..BRICK_SIDE {
                    let id = CellId3 {
                        level,
                        x: i64::from(tile[0]) * side + pi as i64,
                        y: i64::from(tile[1]) * side + pj as i64,
                        z: i64::from(tile[2]) * side + pk as i64,
                    };
                    if let Some(mass) = self.registers.remove(&id) {
                        reflux += mass.abs();
                        pending.insert((pi, pj, pk), mass);
                    }
                }
            }
        }

        let parent_values = parent.values.clone();
        let parent_volume = cell_size(level).powi(3);
        let mut built = Vec::with_capacity(8);
        for (slot, child_tile) in child_tiles.iter().enumerate() {
            let qx = slot % 2;
            let qy = (slot / 2) % 2;
            let qz = slot / 4;
            let mut values = vec![0.0f64; BRICK_CELLS];
            for lk in 0..BRICK_SIDE {
                for lj in 0..BRICK_SIDE {
                    for li in 0..BRICK_SIDE {
                        let pi = qx * 4 + li / 2;
                        let pj = qy * 4 + lj / 2;
                        let pk = qz * 4 + lk / 2;
                        let value = parent_values[index(pi, pj, pk)];
                        let mass = pending.get(&(pi, pj, pk)).copied().unwrap_or(0.0);
                        values[index(li, lj, lk)] = value + mass / parent_volume;
                    }
                }
            }
            built.push((*child_tile, values));
        }

        self.retained.insert(key, parent_values);
        self.remove_brick(level, tile);
        for (child_tile, values) in built {
            self.insert_brick(level + 1, child_tile, values);
        }
        self.stats.splits += 1;
        self.stats.split_reflux += reflux;
        Ok(children)
    }

    /// Whether all eight children of `key` exist.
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
        let mut children = [Key3::new(key.level() + 1, [0, 0, 0]); 8];
        for qz in 0..2u32 {
            for qy in 0..2u32 {
                for qx in 0..2u32 {
                    let child_tile = [
                        tile[0].checked_mul(2)?.checked_add(qx)?,
                        tile[1].checked_mul(2)?.checked_add(qy)?,
                        tile[2].checked_mul(2)?.checked_add(qz)?,
                    ];
                    if child_tile.iter().any(|&coord| coord > MAX_COORD) {
                        return None;
                    }
                    children[(qx + 2 * qy + 4 * qz) as usize] =
                        Key3::new(key.level() + 1, child_tile);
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
    pub fn merge(&mut self, key: Key3) -> Result<MergeOutcome3, RefineError3> {
        if key.level() >= self.max_level {
            return Err(RefineError3::AtFinestLevel { key });
        }
        if self.bricks.contains_key(&key) {
            return Err(RefineError3::ParentPresent { key });
        }
        let Some(children) = self.children_of(key) else {
            return Err(RefineError3::AtFinestLevel { key });
        };
        let mut child_tiles = Vec::with_capacity(8);
        let mut child_values = Vec::with_capacity(8);
        for child in &children {
            let Some(brick) = self.bricks.get(child) else {
                return Err(RefineError3::NoChildren { key });
            };
            child_tiles.push(brick.tile);
            child_values.push(brick.values.clone());
        }
        let level = key.level();
        let side = BRICK_SIDE as i64;
        let tile = key.tile();
        let base = self.retained.remove(&key);
        let parent_volume = cell_size(level).powi(3);
        let mut values = vec![0.0f64; BRICK_CELLS];
        for pk in 0..BRICK_SIDE {
            for pj in 0..BRICK_SIDE {
                for pi in 0..BRICK_SIDE {
                    let child = (pi / 4) + 2 * (pj / 4) + 4 * (pk / 4);
                    let li = (pi % 4) * 2;
                    let lj = (pj % 4) * 2;
                    let lk = (pk % 4) * 2;
                    let octant = &child_values[child];
                    let corner =
                        |ci: usize, cj: usize, ck: usize| octant[index(li + ci, lj + cj, lk + ck)];
                    // Pairwise sum so eight identical children average back to
                    // the parent cell bit for bit.
                    let pair_x = [
                        corner(0, 0, 0) + corner(1, 0, 0),
                        corner(0, 1, 0) + corner(1, 1, 0),
                        corner(0, 0, 1) + corner(1, 0, 1),
                        corner(0, 1, 1) + corner(1, 1, 1),
                    ];
                    let sum = (pair_x[0] + pair_x[1]) + (pair_x[2] + pair_x[3]);
                    let mean = sum / 8.0;
                    values[index(pi, pj, pk)] = match base.as_ref() {
                        Some(parent) => {
                            let cell = index(pi, pj, pk);
                            parent[cell] + (mean - parent[cell])
                        }
                        None => mean,
                    };
                }
            }
        }
        let mut reflux = 0.0;
        let mut reflux_abs = 0.0;
        for (slot, child_tile) in child_tiles.iter().enumerate() {
            let qx = slot % 2;
            let qy = (slot / 2) % 2;
            let qz = slot / 4;
            for lk in 0..BRICK_SIDE {
                for lj in 0..BRICK_SIDE {
                    for li in 0..BRICK_SIDE {
                        let id = CellId3 {
                            level: level + 1,
                            x: i64::from(child_tile[0]) * side + li as i64,
                            y: i64::from(child_tile[1]) * side + lj as i64,
                            z: i64::from(child_tile[2]) * side + lk as i64,
                        };
                        if let Some(mass) = self.registers.remove(&id) {
                            reflux_abs += mass.abs();
                            reflux += mass;
                            let pi = qx * 4 + li / 2;
                            let pj = qy * 4 + lj / 2;
                            let pk = qz * 4 + lk / 2;
                            values[index(pi, pj, pk)] += mass / parent_volume;
                        }
                    }
                }
            }
        }
        for child_tile in &child_tiles {
            self.remove_brick(level + 1, *child_tile);
        }
        self.insert_brick(level, tile, values);
        self.stats.merges += 1;
        self.stats.merge_reflux += reflux_abs;
        Ok(MergeOutcome3 {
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
        if dt <= 0.0 {
            return;
        }
        let max_level = self.used_max_level();
        let cycles =
            crate::refine::thermal::Transport::Uniform(0.0).cycles(flow.velocity, dt, max_level);
        for _ in 0..cycles {
            self.step_level(0, max_level, flow, dt / cycles as f64);
            self.stats.peak_pending = self.stats.peak_pending.max(self.pending_mass());
        }
    }

    fn step_level(&mut self, level: u8, max_level: u8, flow: &Flow3, dt: f64) {
        let entries: Vec<(CellId3, f64)> = self
            .registers
            .iter()
            .filter(|(id, _)| id.level == level)
            .map(|(id, m)| (*id, *m))
            .collect();
        let h = cell_size(level);
        let volume = h * h * h;
        for (id, mass) in entries {
            self.registers.remove(&id);
            self.add_cell(id, mass / volume);
        }

        // Both fine ticks must read the same old coarse state, including
        // transfers from the previous window but none from this one.
        if level < max_level {
            for _ in 0..2 {
                self.step_level(level + 1, max_level, flow, dt * 0.5);
            }
        }

        let keys: Vec<Key3> = self
            .bricks
            .keys()
            .copied()
            .filter(|key| key.level() == level)
            .collect();
        let side = BRICK_SIDE as i64;
        let mut register: Vec<(CellId3, f64)> = Vec::new();
        let mut updates: Vec<(Key3, Vec<f64>)> = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(brick) = self.bricks.get(&key) else {
                continue;
            };
            let tile = brick.tile;
            let mut deltas = vec![0.0f64; BRICK_CELLS];
            for lz in 0..BRICK_SIDE {
                for ly in 0..BRICK_SIDE {
                    for lx in 0..BRICK_SIDE {
                        let value = brick.values[index(lx, ly, lz)];
                        let gx = i64::from(tile[0]) * side + lx as i64;
                        let gy = i64::from(tile[1]) * side + ly as i64;
                        let gz = i64::from(tile[2]) * side + lz as i64;
                        let (x0, y0, z0) = Self::corner(level, gx, gy, gz);
                        let mut delta = 0.0f64;
                        for (axis, sign) in
                            [(0usize, 1i8), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]
                        {
                            let velocity = flow.velocity[axis];
                            if velocity == 0.0 {
                                continue;
                            }
                            let interior = match (axis, sign) {
                                (0, 1) if lx + 1 < BRICK_SIDE => Some(index(lx + 1, ly, lz)),
                                (0, -1) if lx > 0 => Some(index(lx - 1, ly, lz)),
                                (1, 1) if ly + 1 < BRICK_SIDE => Some(index(lx, ly + 1, lz)),
                                (1, -1) if ly > 0 => Some(index(lx, ly - 1, lz)),
                                (2, 1) if lz + 1 < BRICK_SIDE => Some(index(lx, ly, lz + 1)),
                                (2, -1) if lz > 0 => Some(index(lx, ly, lz - 1)),
                                _ => None,
                            };
                            let other = if let Some(offset) = interior {
                                brick.values[offset]
                            } else {
                                let eps = h * 1e-9;
                                let mut probe = [x0 + 0.5 * h, y0 + 0.5 * h, z0 + 0.5 * h];
                                probe[axis] += f64::from(sign) * (0.5 * h + eps);
                                let Some((neighbour, other)) =
                                    self.lookup_at(probe[0], probe[1], probe[2])
                                else {
                                    continue;
                                };
                                if neighbour.level > level {
                                    // The finer neighbour computes this face itself.
                                    continue;
                                }
                                if neighbour.level < level {
                                    let self_upwind = (velocity > 0.0) == (sign > 0);
                                    let upwind = if self_upwind { value } else { other };
                                    let transfer =
                                        f64::from(sign) * velocity * upwind * (h * h) * dt;
                                    register.push((neighbour, transfer));
                                }
                                other
                            };
                            let self_upwind = (velocity > 0.0) == (sign > 0);
                            let upwind = if self_upwind { value } else { other };
                            let transfer = f64::from(sign) * velocity * upwind * (h * h) * dt;
                            delta -= transfer / volume;
                        }
                        deltas[index(lx, ly, lz)] = delta;
                    }
                }
            }
            updates.push((key, deltas));
        }
        for (key, deltas) in updates {
            if let Some(brick) = self.bricks.get_mut(&key) {
                for (slot, delta) in brick.values.iter_mut().zip(&deltas) {
                    *slot += delta;
                }
            }
        }
        for (id, mass) in register {
            *self.registers.entry(id).or_insert(0.0) += mass;
            self.stats.register_traffic += mass.abs();
        }
    }

    /// Every brick in the patch as `(key, values)` for inspection.
    pub fn layout(&self) -> BTreeMap<Key3, Vec<f64>> {
        self.bricks
            .iter()
            .map(|(key, brick)| (*key, brick.values.clone()))
            .collect()
    }

    /// Keys of every brick, in level-major Morton order.
    pub fn keys(&self) -> BTreeSet<Key3> {
        self.bricks.keys().copied().collect()
    }
}
