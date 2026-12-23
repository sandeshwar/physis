//! Cell coordinates and Morton (Z-order) tile keys.
//!
//! Every brick in the hierarchy is indexed by a [`Key`]: the hierarchy
//! `level` plus the Morton index of the brick inside that level's tile grid.
//! Interleaving the tile coordinates bit by bit makes neighbouring bricks
//! share high-order key bits, so a sorted key map walks the domain in
//! space-filling order and stays cache friendly.

/// A finest-resolution cell in the global integer cell grid.
///
/// Coordinates are non-negative; the domain is assumed to start at the
/// origin of the finest cell lattice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cell {
    pub x: i64,
    pub y: i64,
}

impl Cell {
    pub const fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }

    pub const fn offset(self, dx: i64, dy: i64) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
        }
    }
}

/// Key of a hierarchy brick: level plus Morton index of the brick's tile
/// coordinates within that level.
///
/// Level `0` is the finest level. A level-`level` brick covers
/// `8 << level` cells per side, so a level-1 brick covers four level-0
/// bricks and a level-2 brick covers sixteen.
///
/// Ordering is level-major and then Morton-ordered, which is the order the
/// tile store iterates in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key {
    level: u8,
    morton: u64,
}

impl Key {
    /// Builds a key from a level and the brick's tile coordinates.
    pub fn new(level: u8, tile: [u32; 2]) -> Self {
        Self {
            level,
            morton: encode(tile),
        }
    }

    pub fn level(self) -> u8 {
        self.level
    }

    /// Morton (Z-order) index of the brick within its level.
    pub fn morton(self) -> u64 {
        self.morton
    }

    /// Tile coordinates of the brick within its level's tile grid.
    pub fn tile(self) -> [u32; 2] {
        decode(self.morton)
    }
}

/// Interleaves the bits of two 32-bit tile coordinates into one 64-bit
/// Morton index (`x` in even bits, `y` in odd bits).
pub fn encode([x, y]: [u32; 2]) -> u64 {
    spread(x) | (spread(y) << 1)
}

/// Inverts [`encode`], recovering the tile coordinates bit by bit.
pub fn decode(morton: u64) -> [u32; 2] {
    [squash(morton), squash(morton >> 1)]
}

/// Spreads the low 32 bits of `v` so each bit lands in every second position.
const fn spread(v: u32) -> u64 {
    let mut x = v as u64;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x
}

/// Compacts every second bit of `x` back into the low 32 bits.
const fn squash(mut x: u64) -> u32 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    x as u32
}
