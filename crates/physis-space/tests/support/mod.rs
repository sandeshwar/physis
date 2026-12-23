#![allow(dead_code)]

//! Shared fixtures: a deterministic PRNG, random quadtree covers and smooth
//! fields over the resulting sparse domain.

use std::collections::BTreeMap;

use physis_space::{Cell, Space};

/// Side of the square domains built by [`random_cover`], in finest cells.
pub const DOMAIN: i64 = 64;

/// SplitMix64 PRNG so tests are deterministic without extra dependencies.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u32) -> u32 {
        (self.next_u64() % u64::from(n)) as u32
    }
}

/// Covers [`DOMAIN`]² with a random quadtree whose leaves are level-0..level-2
/// bricks. Splitting is random, so the cover mixes brick sizes while staying
/// aligned and disjoint on the finest cell lattice.
pub fn random_cover(space: &mut Space, rng: &mut Rng) {
    for ty in 0..2 {
        for tx in 0..2 {
            cover(space, 2, [tx, ty], rng);
        }
    }
}

fn cover(space: &mut Space, level: u8, tile: [u32; 2], rng: &mut Rng) {
    if level == 0 || rng.below(100) < 55 {
        space
            .alloc(level, tile)
            .expect("quadtree leaves are disjoint");
        return;
    }
    let child = [tile[0] * 2, tile[1] * 2];
    for dy in 0..2 {
        for dx in 0..2 {
            cover(space, level - 1, [child[0] + dx, child[1] + dy], rng);
        }
    }
}

/// A dense cover of the whole domain with level-0 bricks only.
pub fn dense_cover(space: &mut Space) {
    let tiles = (DOMAIN / 8) as u32;
    space
        .alloc_rect(0, [0, 0], [tiles - 1, tiles - 1])
        .expect("dense grid is disjoint");
}

/// Deterministic, mildly discontinuous field used to make neighbouring cells
/// distinguishable.
pub fn field(cell: Cell) -> f64 {
    1.0 + (((cell.x * 7 + cell.y * 13) % 17) as f64) * 0.125
}

/// Smooth blob centred at `(cx, cy)`.
pub fn blob(cell: Cell, center: (f64, f64), width: f64) -> f64 {
    let dx = cell.x as f64 - center.0;
    let dy = cell.y as f64 - center.1;
    (-(dx * dx + dy * dy) / (2.0 * width * width)).exp()
}

/// Writes `value(cell)` at every stored cell.
pub fn fill(space: &mut Space, value: impl Fn(Cell) -> f64) {
    let mut cells = Vec::new();
    space.for_each_active_cell(|cell, _| cells.push(cell));
    for cell in cells {
        space.set(cell, value(cell));
    }
}

/// Brute-force cell table built by walking the store's bricks.
pub fn snapshot(space: &Space) -> BTreeMap<(i64, i64), f64> {
    let mut table = BTreeMap::new();
    space.for_each_active_cell(|cell, value| {
        table.insert((cell.x, cell.y), value);
    });
    table
}
