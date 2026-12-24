//! 3D cell coordinates and Morton (Z-order) tile keys.
//!
//! The 3D analogue of [`crate::key`]: a [`Key3`] names a brick by its
//! hierarchy `level` and the 3D Morton index of the brick's tile coordinates.
//! Three coordinates share 63 of the key's 64 bits (21 per axis), so the
//! interleaved order still gives neighbouring bricks in `x`, `y` and `z`
//! shared high-order bits.

/// A finest-resolution cell in the 3D integer cell grid.
///
/// Coordinates are non-negative; the domain is assumed to start at the origin
/// of the finest cell lattice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cell3 {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

impl Cell3 {
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }

    pub const fn offset(self, dx: i64, dy: i64, dz: i64) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            z: self.z + dz,
        }
    }
}

/// Key of a 3D hierarchy brick: level plus Morton index of the brick's tile
/// coordinates within that level.
///
/// Level `0` is the finest level. A level-`level` brick covers
/// `(8 << level)^3` cells, so a level-1 brick covers eight level-0 bricks.
///
/// Ordering is level-major and then Morton-ordered, which is the order the
/// tile store iterates in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key3 {
    level: u8,
    morton: u64,
}

impl Key3 {
    /// Builds a key from a level and the brick's tile coordinates.
    pub fn new(level: u8, tile: [u32; 3]) -> Self {
        Self {
            level,
            morton: encode3(tile),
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
    pub fn tile(self) -> [u32; 3] {
        decode3(self.morton)
    }
}

/// Largest coordinate representable in one axis of a 64-bit Morton key
/// (21 bits; three axes interleaved leave one bit unused).
pub const MAX_COORD: u32 = 0x1F_FFFF;

/// Interleaves the bits of three 32-bit tile coordinates into one 64-bit
/// Morton index (`x` in bits 0,3,6,…, `y` in bits 1,4,7,…, `z` in bits
/// 2,5,8,…). Bits above [`MAX_COORD`] are ignored.
pub fn encode3([x, y, z]: [u32; 3]) -> u64 {
    spread3(x) | (spread3(y) << 1) | (spread3(z) << 2)
}

/// Inverts [`encode3`], recovering the tile coordinates bit by bit.
pub fn decode3(morton: u64) -> [u32; 3] {
    [squash3(morton), squash3(morton >> 1), squash3(morton >> 2)]
}

/// Spreads the low 21 bits of `v` so each bit lands in every third position.
const fn spread3(v: u32) -> u64 {
    let v = (v & MAX_COORD) as u64;
    let mut out = 0u64;
    let mut bit = 0;
    while bit < 21 {
        out |= ((v >> bit) & 1) << (bit * 3);
        bit += 1;
    }
    out
}

/// Compacts every third bit of `x` back into the low 21 bits.
const fn squash3(x: u64) -> u32 {
    let mut out = 0u32;
    let mut bit = 0;
    while bit < 21 {
        out |= (((x >> (bit * 3)) & 1) as u32) << bit;
        bit += 1;
    }
    out
}
