//! Sparse hierarchical tile store.
//!
//! A [`Space`] holds at most [`MAX_LEVEL`] + 1 levels of bricks. A brick at
//! level `l` is a dense `8 << l` square of finest-resolution cells; bricks
//! never overlap, so every cell has exactly one owner. Bricks are allocated
//! on demand and keyed in Morton order (see [`Key`]).

use std::collections::BTreeMap;
use std::fmt;

use crate::key::{Cell, Key};

/// Cells per brick side at level 0.
pub const TILE_SIDE: i64 = 8;

/// Highest supported hierarchy level (bricks are `8 << level` cells wide).
pub const MAX_LEVEL: u8 = 3;

/// Errors from allocating or indexing the sparse store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceError {
    /// At least one level is required.
    NoLevels,
    /// More levels than [`MAX_LEVEL`] + 1 were requested.
    TooManyLevels { levels: u8 },
    /// The level does not exist in this space.
    LevelOutOfRange { level: u8, levels: u8 },
    /// The cell lies outside the addressable (non-negative) domain.
    CellOutOfRange { cell: Cell },
    /// The new brick intersects a brick that is already allocated.
    TileOverlap { existing: Key },
}

impl fmt::Display for SpaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoLevels => write!(f, "a space needs at least one level"),
            Self::TooManyLevels { levels } => {
                write!(f, "{levels} levels requested, at most {}", MAX_LEVEL + 1)
            }
            Self::LevelOutOfRange { level, levels } => {
                write!(f, "level {level} does not exist in a {levels}-level space")
            }
            Self::CellOutOfRange { cell } => write!(
                f,
                "cell ({}, {}) is outside the non-negative domain",
                cell.x, cell.y
            ),
            Self::TileOverlap { existing } => {
                write!(f, "brick overlaps allocated brick {existing:?}")
            }
        }
    }
}

impl std::error::Error for SpaceError {}

/// A dense brick of cells at one hierarchy level.
#[derive(Debug, Clone)]
pub struct Tile {
    level: u8,
    origin: Cell,
    values: Vec<f64>,
}

impl Tile {
    fn zeroed(level: u8, origin: Cell) -> Self {
        let side = TILE_SIDE << level;
        Self {
            level,
            origin,
            values: vec![0.0; (side * side) as usize],
        }
    }

    pub fn level(&self) -> u8 {
        self.level
    }

    /// Finest-resolution cell at the brick's lower corner.
    pub fn origin(&self) -> Cell {
        self.origin
    }

    /// Cells per brick side.
    pub fn side(&self) -> i64 {
        TILE_SIDE << self.level
    }

    /// Value at a brick-local cell index.
    pub fn value(&self, local_x: usize, local_y: usize) -> f64 {
        self.values[local_y * self.side() as usize + local_x]
    }

    /// Value at a brick-local cell index.
    pub fn value_mut(&mut self, local_x: usize, local_y: usize) -> &mut f64 {
        let side = self.side() as usize;
        &mut self.values[local_y * side + local_x]
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Iterates bricks cells in row-major order with global coordinates.
    pub fn cells(&self) -> impl Iterator<Item = (Cell, f64)> + '_ {
        let side = self.side();
        let origin = self.origin;
        self.values.iter().enumerate().map(move |(index, &value)| {
            let index = index as i64;
            (
                Cell::new(origin.x + index % side, origin.y + index / side),
                value,
            )
        })
    }

    /// Bricks on this tile's four sides that are inside the brick index grid.
    fn border_faces(&self) -> impl Iterator<Item = (Cell, crate::advect::Axis)> + '_ {
        let side = self.side();
        let origin = self.origin;
        (0..side).flat_map(move |i| {
            [
                (
                    Cell::new(origin.x - 1, origin.y + i),
                    crate::advect::Axis::X,
                ),
                (
                    Cell::new(origin.x + side - 1, origin.y + i),
                    crate::advect::Axis::X,
                ),
                (
                    Cell::new(origin.x + i, origin.y - 1),
                    crate::advect::Axis::Y,
                ),
                (
                    Cell::new(origin.x + i, origin.y + side - 1),
                    crate::advect::Axis::Y,
                ),
            ]
        })
    }
}

/// Memory occupied by a sparse store, for budgeting and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryReport {
    /// Number of allocated bricks.
    pub tiles: usize,
    /// Number of stored cells.
    pub cells: usize,
    /// Bytes for values plus per-brick key and header overhead.
    pub bytes: usize,
}

impl MemoryReport {
    pub fn bytes_per_cell(&self) -> f64 {
        if self.cells == 0 {
            0.0
        } else {
            self.bytes as f64 / self.cells as f64
        }
    }
}

/// Sparse hierarchy of non-overlapping bricks.
#[derive(Debug, Clone)]
pub struct Space {
    levels: u8,
    tiles: BTreeMap<Key, Tile>,
}

impl Space {
    /// Creates an empty store with `levels` hierarchy levels.
    pub fn new(levels: u8) -> Result<Self, SpaceError> {
        if levels == 0 {
            return Err(SpaceError::NoLevels);
        }
        if levels > MAX_LEVEL + 1 {
            return Err(SpaceError::TooManyLevels { levels });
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
    pub fn side(&self, level: u8) -> Result<i64, SpaceError> {
        if level >= self.levels {
            return Err(SpaceError::LevelOutOfRange {
                level,
                levels: self.levels,
            });
        }
        Ok(TILE_SIDE << level)
    }

    /// Brick that owns `cell` when the domain is partitioned at `level`.
    pub fn key_of(&self, level: u8, cell: Cell) -> Result<Key, SpaceError> {
        let side = self.side(level)?;
        if cell.x < 0 || cell.y < 0 {
            return Err(SpaceError::CellOutOfRange { cell });
        }
        let tile = [
            u32::try_from(cell.x / side).map_err(|_| SpaceError::CellOutOfRange { cell })?,
            u32::try_from(cell.y / side).map_err(|_| SpaceError::CellOutOfRange { cell })?,
        ];
        Ok(Key::new(level, tile))
    }

    /// Brick-local coordinate of `cell` inside its brick at `level`.
    pub fn local(&self, level: u8, cell: Cell) -> Result<(usize, usize), SpaceError> {
        let side = self.side(level)?;
        if cell.x < 0 || cell.y < 0 {
            return Err(SpaceError::CellOutOfRange { cell });
        }
        Ok(((cell.x % side) as usize, (cell.y % side) as usize))
    }

    /// Allocates (or reuses) the zeroed brick at `tile` coordinates on `level`.
    pub fn alloc(&mut self, level: u8, tile: [u32; 2]) -> Result<Key, SpaceError> {
        let side = self.side(level)?;
        let key = Key::new(level, tile);
        if self.tiles.contains_key(&key) {
            return Ok(key);
        }
        let origin = Cell::new(i64::from(tile[0]) * side, i64::from(tile[1]) * side);
        if let Some(existing) = self.overlapping(origin, side) {
            return Err(SpaceError::TileOverlap { existing });
        }
        self.tiles.insert(key, Tile::zeroed(level, origin));
        Ok(key)
    }

    /// Allocates an inclusive rectangle of bricks on one level.
    pub fn alloc_rect(
        &mut self,
        level: u8,
        from: [u32; 2],
        to: [u32; 2],
    ) -> Result<(), SpaceError> {
        for ty in from[1]..=to[1] {
            for tx in from[0]..=to[0] {
                self.alloc(level, [tx, ty])?;
            }
        }
        Ok(())
    }

    fn overlapping(&self, origin: Cell, side: i64) -> Option<Key> {
        self.tiles.iter().find_map(|(&key, tile)| {
            let other = tile.origin();
            let other_side = tile.side();
            let disjoint = origin.x + side <= other.x
                || other.x + other_side <= origin.x
                || origin.y + side <= other.y
                || other.y + other_side <= origin.y;
            (!disjoint).then_some(key)
        })
    }

    pub fn tile(&self, key: Key) -> Option<&Tile> {
        self.tiles.get(&key)
    }

    pub fn tile_mut(&mut self, key: Key) -> Option<&mut Tile> {
        self.tiles.get_mut(&key)
    }

    pub fn tiles_len(&self) -> usize {
        self.tiles.len()
    }

    pub fn cells(&self) -> usize {
        self.tiles.values().map(|tile| tile.values.len()).sum()
    }

    /// Value at `cell`, resolved by walking levels from finest to coarsest.
    pub fn get(&self, cell: Cell) -> Option<f64> {
        let (key, lx, ly) = self.locate(cell)?;
        self.tiles.get(&key).map(|tile| tile.value(lx, ly))
    }

    /// Mutable access to `cell`, resolved by walking levels finest first.
    pub fn get_mut(&mut self, cell: Cell) -> Option<&mut f64> {
        let (key, lx, ly) = self.locate(cell)?;
        let tile = self.tiles.get_mut(&key)?;
        Some(tile.value_mut(lx, ly))
    }

    /// Finds the brick owning `cell` and the cell's offset inside it.
    fn locate(&self, cell: Cell) -> Option<(Key, usize, usize)> {
        if cell.x < 0 || cell.y < 0 {
            return None;
        }
        for level in 0..self.levels {
            let side = TILE_SIDE << level;
            let tile = [
                u32::try_from(cell.x / side).ok()?,
                u32::try_from(cell.y / side).ok()?,
            ];
            let key = Key::new(level, tile);
            if self.tiles.contains_key(&key) {
                return Some(((key), (cell.x % side) as usize, (cell.y % side) as usize));
            }
        }
        None
    }

    /// Writes `value` at `cell`; returns `false` if no brick covers the cell.
    pub fn set(&mut self, cell: Cell, value: f64) -> bool {
        match self.get_mut(cell) {
            Some(slot) => {
                *slot = value;
                true
            }
            None => false,
        }
    }

    /// Adds `delta` to the value at `cell`; returns `false` if it is not stored.
    pub fn add(&mut self, cell: Cell, delta: f64) -> bool {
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

    pub fn memory(&self) -> MemoryReport {
        let tiles = self.tiles.len();
        let cells = self.cells();
        let bytes = tiles * (std::mem::size_of::<Key>() + std::mem::size_of::<Tile>())
            + cells * std::mem::size_of::<f64>();
        MemoryReport {
            tiles,
            cells,
            bytes,
        }
    }

    /// Active bricks in space-filling order: level-major, then Morton order
    /// within each level.
    pub fn iter_active_tiles(&self) -> impl Iterator<Item = (&Key, &Tile)> {
        self.tiles.iter()
    }

    pub fn for_each_active_tile(&self, mut f: impl FnMut(&Key, &Tile)) {
        for (key, tile) in self.iter_active_tiles() {
            f(key, tile);
        }
    }

    /// Active cells in the same order as [`Self::iter_active_tiles`].
    pub fn for_each_active_cell(&self, mut f: impl FnMut(Cell, f64)) {
        for tile in self.tiles.values() {
            for (cell, value) in tile.cells() {
                f(cell, value);
            }
        }
    }

    /// Existing neighbours of `key` on the same level's tile grid.
    pub fn tile_neighbours(&self, key: Key) -> Vec<Key> {
        let tile = key.tile();
        let mut out = Vec::new();
        for [dx, dy] in [[-1i64, 0], [1, 0], [0, -1], [0, 1]] {
            let tx = i64::from(tile[0]) + dx;
            let ty = i64::from(tile[1]) + dy;
            if tx < 0 || ty < 0 {
                continue;
            }
            let (Ok(tx), Ok(ty)) = (u32::try_from(tx), u32::try_from(ty)) else {
                continue;
            };
            let neighbour = Key::new(key.level(), [tx, ty]);
            if self.tiles.contains_key(&neighbour) {
                out.push(neighbour);
            }
        }
        out
    }

    /// Stored von Neumann neighbours of `cell`, in `+x, -x, +y, -y` order.
    pub fn cell_neighbours(&self, cell: Cell) -> [Option<(Cell, f64)>; 4] {
        [
            Cell::new(cell.x + 1, cell.y),
            Cell::new(cell.x - 1, cell.y),
            Cell::new(cell.x, cell.y + 1),
            Cell::new(cell.x, cell.y - 1),
        ]
        .map(|neighbour| self.get(neighbour).map(|value| (neighbour, value)))
    }

    /// Face cells of a brick's outer halo, used by the sleep/wake check.
    pub(crate) fn border_faces(&self, key: Key) -> Vec<(Cell, crate::advect::Axis)> {
        match self.tiles.get(&key) {
            Some(tile) => tile.border_faces().collect(),
            None => Vec::new(),
        }
    }
}
