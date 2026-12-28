//! Sparse hierarchical 3D tile store.
//!
//! The 3D analogue of [`crate::space`]: a [`Space3`] holds at most
//! [`MAX_LEVEL_3D`] + 1 levels of cubic bricks. A brick at level `l` is a
//! dense `(8 << l)^3` cube of finest-resolution cells; bricks never overlap,
//! so every cell has exactly one owner. Bricks are allocated on demand and
//! keyed in Morton order (see [`Key3`]).

use std::collections::BTreeMap;
use std::fmt;

use crate::key3d::{Cell3, Key3, MAX_COORD};
use crate::space::TILE_SIDE;

/// Cells per brick side at level 0 in 3D.
pub const TILE_SIDE_3D: i64 = TILE_SIDE;

/// Highest supported hierarchy level (bricks are `8 << level` cells wide).
pub const MAX_LEVEL_3D: u8 = 3;

/// Errors from allocating or indexing the sparse 3D store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceError3 {
    /// At least one level is required.
    NoLevels,
    /// More levels than [`MAX_LEVEL_3D`] + 1 were requested.
    TooManyLevels { levels: u8 },
    /// The level does not exist in this space.
    LevelOutOfRange { level: u8, levels: u8 },
    /// The cell lies outside the addressable (non-negative) domain.
    CellOutOfRange { cell: Cell3 },
    /// The tile coordinate exceeds [`MAX_COORD`].
    TileOutOfRange { tile: [u32; 3] },
    /// The new brick intersects a brick that is already allocated.
    TileOverlap { existing: Key3 },
}

impl fmt::Display for SpaceError3 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoLevels => write!(f, "a 3D space needs at least one level"),
            Self::TooManyLevels { levels } => {
                write!(f, "{levels} levels requested, at most {}", MAX_LEVEL_3D + 1)
            }
            Self::LevelOutOfRange { level, levels } => {
                write!(f, "level {level} does not exist in a {levels}-level space")
            }
            Self::CellOutOfRange { cell } => write!(
                f,
                "cell ({}, {}, {}) is outside the addressable domain",
                cell.x, cell.y, cell.z
            ),
            Self::TileOutOfRange { tile } => write!(
                f,
                "tile ({}, {}, {}) exceeds MAX_COORD ({MAX_COORD})",
                tile[0], tile[1], tile[2]
            ),
            Self::TileOverlap { existing } => {
                write!(f, "brick overlaps allocated brick {existing:?}")
            }
        }
    }
}

impl std::error::Error for SpaceError3 {}

/// A dense cubic brick of cells at one hierarchy level.
#[derive(Debug, Clone)]
pub struct Tile3 {
    level: u8,
    origin: Cell3,
    values: Vec<f64>,
}

impl Tile3 {
    fn zeroed(level: u8, origin: Cell3) -> Self {
        let side = (TILE_SIDE << level) as usize;
        Self {
            level,
            origin,
            values: vec![0.0; side * side * side],
        }
    }

    pub fn level(&self) -> u8 {
        self.level
    }

    /// Finest-resolution cell at the brick's lower corner.
    pub fn origin(&self) -> Cell3 {
        self.origin
    }

    /// Cells per brick side.
    pub fn side(&self) -> i64 {
        TILE_SIDE << self.level
    }

    fn offset(&self, local_x: usize, local_y: usize, local_z: usize) -> usize {
        let side = self.side() as usize;
        (local_z * side + local_y) * side + local_x
    }

    /// Value at a brick-local cell index.
    pub fn value(&self, local_x: usize, local_y: usize, local_z: usize) -> f64 {
        self.values[self.offset(local_x, local_y, local_z)]
    }

    /// Value at a brick-local cell index.
    pub fn value_mut(&mut self, local_x: usize, local_y: usize, local_z: usize) -> &mut f64 {
        let offset = self.offset(local_x, local_y, local_z);
        &mut self.values[offset]
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Iterates the brick's cells in `z`, then `y`, then `x` order with global
    /// coordinates.
    pub fn cells(&self) -> impl Iterator<Item = (Cell3, f64)> + '_ {
        let side = self.side();
        let origin = self.origin;
        self.values.iter().enumerate().map(move |(index, &value)| {
            let index = index as i64;
            let x = index % side;
            let y = (index / side) % side;
            let z = index / (side * side);
            (Cell3::new(origin.x + x, origin.y + y, origin.z + z), value)
        })
    }

    /// Faces on this tile's six sides, given as the outside cell and axis.
    pub(crate) fn border_faces(
        &self,
    ) -> impl Iterator<Item = (Cell3, crate::advect3d::Axis3)> + '_ {
        let side = self.side();
        let origin = self.origin;
        (0..side).flat_map(move |i| {
            (0..side).flat_map(move |j| {
                [
                    (
                        Cell3::new(origin.x - 1, origin.y + i, origin.z + j),
                        crate::advect3d::Axis3::X,
                    ),
                    (
                        Cell3::new(origin.x + side - 1, origin.y + i, origin.z + j),
                        crate::advect3d::Axis3::X,
                    ),
                    (
                        Cell3::new(origin.x + i, origin.y - 1, origin.z + j),
                        crate::advect3d::Axis3::Y,
                    ),
                    (
                        Cell3::new(origin.x + i, origin.y + side - 1, origin.z + j),
                        crate::advect3d::Axis3::Y,
                    ),
                    (
                        Cell3::new(origin.x + i, origin.y + j, origin.z - 1),
                        crate::advect3d::Axis3::Z,
                    ),
                    (
                        Cell3::new(origin.x + i, origin.y + j, origin.z + side - 1),
                        crate::advect3d::Axis3::Z,
                    ),
                ]
            })
        })
    }
}

/// Memory occupied by a sparse store, for budgeting and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryReport3 {
    /// Number of allocated bricks.
    pub tiles: usize,
    /// Number of stored cells.
    pub cells: usize,
    /// Bytes for values plus per-brick key and header overhead.
    pub bytes: usize,
}

impl MemoryReport3 {
    pub fn bytes_per_cell(&self) -> f64 {
        if self.cells == 0 {
            0.0
        } else {
            self.bytes as f64 / self.cells as f64
        }
    }
}

/// Sparse hierarchy of non-overlapping cubic bricks.
#[derive(Debug, Clone)]
pub struct Space3 {
    levels: u8,
    tiles: BTreeMap<Key3, Tile3>,
}

impl Space3 {
    /// Creates an empty 3D store with `levels` hierarchy levels.
    pub fn new(levels: u8) -> Result<Self, SpaceError3> {
        if levels == 0 {
            return Err(SpaceError3::NoLevels);
        }
        if levels > MAX_LEVEL_3D + 1 {
            return Err(SpaceError3::TooManyLevels { levels });
        }
        Ok(Self {
            levels,
            tiles: BTreeMap::new(),
        })
    }

    pub fn levels(&self) -> u8 {
        self.levels
    }

    /// Cells per brick side at `level`.
    pub fn side(&self, level: u8) -> Result<i64, SpaceError3> {
        if level >= self.levels {
            return Err(SpaceError3::LevelOutOfRange {
                level,
                levels: self.levels,
            });
        }
        Ok(TILE_SIDE << level)
    }

    /// Brick that owns `cell` when the domain is partitioned at `level`.
    pub fn key_of(&self, level: u8, cell: Cell3) -> Result<Key3, SpaceError3> {
        let side = self.side(level)?;
        if cell.x < 0 || cell.y < 0 || cell.z < 0 {
            return Err(SpaceError3::CellOutOfRange { cell });
        }
        let tile = [
            u32::try_from(cell.x / side).map_err(|_| SpaceError3::CellOutOfRange { cell })?,
            u32::try_from(cell.y / side).map_err(|_| SpaceError3::CellOutOfRange { cell })?,
            u32::try_from(cell.z / side).map_err(|_| SpaceError3::CellOutOfRange { cell })?,
        ];
        if tile.iter().any(|&coord| coord > MAX_COORD) {
            return Err(SpaceError3::CellOutOfRange { cell });
        }
        Ok(Key3::new(level, tile))
    }

    /// Brick-local coordinate of `cell` inside its brick at `level`.
    pub fn local(&self, level: u8, cell: Cell3) -> Result<(usize, usize, usize), SpaceError3> {
        let side = self.side(level)?;
        if cell.x < 0 || cell.y < 0 || cell.z < 0 {
            return Err(SpaceError3::CellOutOfRange { cell });
        }
        Ok((
            (cell.x % side) as usize,
            (cell.y % side) as usize,
            (cell.z % side) as usize,
        ))
    }

    /// Allocates (or reuses) the zeroed brick at `tile` coordinates on `level`.
    pub fn alloc(&mut self, level: u8, tile: [u32; 3]) -> Result<Key3, SpaceError3> {
        let side = self.side(level)?;
        if tile.iter().any(|&coord| coord > MAX_COORD) {
            return Err(SpaceError3::TileOutOfRange { tile });
        }
        let key = Key3::new(level, tile);
        if self.tiles.contains_key(&key) {
            return Ok(key);
        }
        let origin = Cell3::new(
            i64::from(tile[0]) * side,
            i64::from(tile[1]) * side,
            i64::from(tile[2]) * side,
        );
        if let Some(existing) = self.overlapping(origin, side) {
            return Err(SpaceError3::TileOverlap { existing });
        }
        self.tiles.insert(key, Tile3::zeroed(level, origin));
        Ok(key)
    }

    /// Allocates an inclusive box of bricks on one level.
    pub fn alloc_rect(
        &mut self,
        level: u8,
        from: [u32; 3],
        to: [u32; 3],
    ) -> Result<(), SpaceError3> {
        for tz in from[2]..=to[2] {
            for ty in from[1]..=to[1] {
                for tx in from[0]..=to[0] {
                    self.alloc(level, [tx, ty, tz])?;
                }
            }
        }
        Ok(())
    }

    fn overlapping(&self, origin: Cell3, side: i64) -> Option<Key3> {
        self.tiles.iter().find_map(|(&key, tile)| {
            let other = tile.origin();
            let other_side = tile.side();
            let disjoint = origin.x + side <= other.x
                || other.x + other_side <= origin.x
                || origin.y + side <= other.y
                || other.y + other_side <= origin.y
                || origin.z + side <= other.z
                || other.z + other_side <= origin.z;
            (!disjoint).then_some(key)
        })
    }

    pub fn tile(&self, key: Key3) -> Option<&Tile3> {
        self.tiles.get(&key)
    }

    pub fn tile_mut(&mut self, key: Key3) -> Option<&mut Tile3> {
        self.tiles.get_mut(&key)
    }

    pub fn tiles_len(&self) -> usize {
        self.tiles.len()
    }

    pub fn cells(&self) -> usize {
        self.tiles.values().map(|tile| tile.values.len()).sum()
    }

    /// Value at `cell`, resolved by walking levels from finest to coarsest.
    pub fn get(&self, cell: Cell3) -> Option<f64> {
        let (key, lx, ly, lz) = self.locate(cell)?;
        self.tiles.get(&key).map(|tile| tile.value(lx, ly, lz))
    }

    /// Mutable access to `cell`, resolved by walking levels finest first.
    pub fn get_mut(&mut self, cell: Cell3) -> Option<&mut f64> {
        let (key, lx, ly, lz) = self.locate(cell)?;
        let tile = self.tiles.get_mut(&key)?;
        Some(tile.value_mut(lx, ly, lz))
    }

    /// Finds the brick owning `cell` and the cell's offset inside it.
    fn locate(&self, cell: Cell3) -> Option<(Key3, usize, usize, usize)> {
        if cell.x < 0 || cell.y < 0 || cell.z < 0 {
            return None;
        }
        for level in 0..self.levels {
            let side = TILE_SIDE << level;
            let tile = [
                u32::try_from(cell.x / side).ok()?,
                u32::try_from(cell.y / side).ok()?,
                u32::try_from(cell.z / side).ok()?,
            ];
            if tile.iter().any(|&coord| coord > MAX_COORD) {
                return None;
            }
            let key = Key3::new(level, tile);
            if self.tiles.contains_key(&key) {
                return Some((
                    key,
                    (cell.x % side) as usize,
                    (cell.y % side) as usize,
                    (cell.z % side) as usize,
                ));
            }
        }
        None
    }

    /// Writes `value` at `cell`; returns `false` if no brick covers the cell.
    pub fn set(&mut self, cell: Cell3, value: f64) -> bool {
        match self.get_mut(cell) {
            Some(slot) => {
                *slot = value;
                true
            }
            None => false,
        }
    }

    /// Adds `delta` to the value at `cell`; returns `false` if it is not stored.
    pub fn add(&mut self, cell: Cell3, delta: f64) -> bool {
        match self.get_mut(cell) {
            Some(slot) => {
                *slot += delta;
                true
            }
            None => false,
        }
    }

    /// Total conserved quantity; every cell has unit volume.
    pub fn total(&self) -> f64 {
        self.tiles
            .values()
            .flat_map(|tile| tile.values.iter().copied())
            .sum()
    }

    pub fn memory(&self) -> MemoryReport3 {
        let tiles = self.tiles.len();
        let cells = self.cells();
        let bytes = tiles * (std::mem::size_of::<Key3>() + std::mem::size_of::<Tile3>())
            + cells * std::mem::size_of::<f64>();
        MemoryReport3 {
            tiles,
            cells,
            bytes,
        }
    }

    /// Active bricks in space-filling order: level-major, then Morton order
    /// within each level.
    pub fn iter_active_tiles(&self) -> impl Iterator<Item = (&Key3, &Tile3)> {
        self.tiles.iter()
    }

    pub fn for_each_active_tile(&self, mut f: impl FnMut(&Key3, &Tile3)) {
        for (key, tile) in self.iter_active_tiles() {
            f(key, tile);
        }
    }

    /// Active cells in the same order as [`Self::iter_active_tiles`].
    pub fn for_each_active_cell(&self, mut f: impl FnMut(Cell3, f64)) {
        for tile in self.tiles.values() {
            for (cell, value) in tile.cells() {
                f(cell, value);
            }
        }
    }

    /// Face-adjacent (six-way) siblings of `key` that are allocated.
    pub fn tile_neighbours(&self, key: Key3) -> Vec<Key3> {
        self.tile_offsets(key, &FACE_OFFSETS)
    }

    /// All allocated bricks within one brick of `key` (the 26-brick halo).
    pub fn tile_halo(&self, key: Key3) -> Vec<Key3> {
        self.tile_offsets(key, &HALO_OFFSETS)
    }

    fn tile_offsets<const N: usize>(&self, key: Key3, offsets: &[[i64; 3]; N]) -> Vec<Key3> {
        let tile = key.tile();
        let mut out = Vec::new();
        for [dx, dy, dz] in offsets {
            let tx = i64::from(tile[0]) + dx;
            let ty = i64::from(tile[1]) + dy;
            let tz = i64::from(tile[2]) + dz;
            if tx < 0 || ty < 0 || tz < 0 {
                continue;
            }
            let (Ok(tx), Ok(ty), Ok(tz)) =
                (u32::try_from(tx), u32::try_from(ty), u32::try_from(tz))
            else {
                continue;
            };
            if tx > MAX_COORD || ty > MAX_COORD || tz > MAX_COORD {
                continue;
            }
            let neighbour = Key3::new(key.level(), [tx, ty, tz]);
            if self.tiles.contains_key(&neighbour) {
                out.push(neighbour);
            }
        }
        out
    }

    /// Stored face neighbours of `cell`, in `+x, -x, +y, -y, +z, -z` order.
    pub fn cell_neighbours(&self, cell: Cell3) -> [Option<(Cell3, f64)>; 6] {
        [
            cell.offset(1, 0, 0),
            cell.offset(-1, 0, 0),
            cell.offset(0, 1, 0),
            cell.offset(0, -1, 0),
            cell.offset(0, 0, 1),
            cell.offset(0, 0, -1),
        ]
        .map(|neighbour| self.get(neighbour).map(|value| (neighbour, value)))
    }

    /// All stored neighbours of `cell` in the 26-cell halo, in `z`, `y`, `x`
    /// offset order.
    pub fn cell_halo(&self, cell: Cell3) -> Vec<(Cell3, f64)> {
        let mut out = Vec::new();
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let neighbour = cell.offset(dx, dy, dz);
                    if let Some(value) = self.get(neighbour) {
                        out.push((neighbour, value));
                    }
                }
            }
        }
        out
    }

    /// Face cells of a brick's outer halo, used by the sleep/wake check.
    pub(crate) fn border_faces(&self, key: Key3) -> Vec<(Cell3, crate::advect3d::Axis3)> {
        match self.tiles.get(&key) {
            Some(tile) => tile.border_faces().collect(),
            None => Vec::new(),
        }
    }
}

const FACE_OFFSETS: [[i64; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

const HALO_OFFSETS: [[i64; 3]; 26] = [
    [-1, -1, -1],
    [0, -1, -1],
    [1, -1, -1],
    [-1, 0, -1],
    [0, 0, -1],
    [1, 0, -1],
    [-1, 1, -1],
    [0, 1, -1],
    [1, 1, -1],
    [-1, -1, 0],
    [0, -1, 0],
    [1, -1, 0],
    [-1, 0, 0],
    [1, 0, 0],
    [-1, 1, 0],
    [0, 1, 0],
    [1, 1, 0],
    [-1, -1, 1],
    [0, -1, 1],
    [1, -1, 1],
    [-1, 0, 1],
    [0, 0, 1],
    [1, 0, 1],
    [-1, 1, 1],
    [0, 1, 1],
    [1, 1, 1],
];
