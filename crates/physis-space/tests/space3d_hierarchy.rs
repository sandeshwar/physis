//! 3D key algebra, space-filling iteration order, cross-brick neighbour and
//! halo queries against brute force, and exact memory accounting.

use std::collections::{BTreeMap, BTreeSet};

use physis_space::key3d::{Cell3, Key3, decode3, encode3};
use physis_space::{Space3, Tile3};

const DOMAIN: i64 = 32;
const SEEDS: [u64; 5] = [1, 42, 7, 0xDEAD_BEEF, 123_456];

/// SplitMix64 PRNG so the property test is deterministic.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next_u64() % u64::from(n)) as u32
    }
}

/// Covers the `DOMAIN`³ cube with a random octree whose leaves are
/// level-0..level-2 bricks. The root always splits once and one level-1 brick
/// is always kept, so every seed mixes brick sizes while staying disjoint.
fn random_cover(space: &mut Space3, rng: &mut Rng) {
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let forced = match (dx, dy, dz) {
                    (0, 0, 0) => Some(true),
                    (1, 1, 1) => Some(false),
                    _ => None,
                };
                cover(space, 1, [dx, dy, dz], rng, forced);
            }
        }
    }
}

fn cover(space: &mut Space3, level: u8, tile: [u32; 3], rng: &mut Rng, split: Option<bool>) {
    let split = split.unwrap_or_else(|| rng.below(100) < 45);
    if level == 0 || !split {
        space
            .alloc(level, tile)
            .expect("octree leaves are disjoint");
        return;
    }
    let child = [tile[0] * 2, tile[1] * 2, tile[2] * 2];
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                cover(
                    space,
                    level - 1,
                    [child[0] + dx, child[1] + dy, child[2] + dz],
                    rng,
                    None,
                );
            }
        }
    }
}

fn dense_cover(space: &mut Space3) {
    let tiles = (DOMAIN / 8) as u32;
    space
        .alloc_rect(0, [0, 0, 0], [tiles - 1, tiles - 1, tiles - 1])
        .expect("dense grid is disjoint");
}

fn field(cell: Cell3) -> f64 {
    1.0 + (((cell.x * 7 + cell.y * 13 + cell.z * 5).rem_euclid(17)) as f64) * 0.125
}

fn fill(space: &mut Space3, value: impl Fn(Cell3) -> f64) {
    let mut cells = Vec::new();
    space.for_each_active_cell(|cell, _| cells.push(cell));
    for cell in cells {
        space.set(cell, value(cell));
    }
}

fn snapshot(space: &Space3) -> BTreeMap<(i64, i64, i64), f64> {
    let mut table = BTreeMap::new();
    space.for_each_active_cell(|cell, value| {
        table.insert((cell.x, cell.y, cell.z), value);
    });
    table
}

#[test]
fn keys_round_trip_coordinates_on_every_level() {
    let space = Space3::new(3).unwrap();
    let tiles = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [3, 5, 7],
        [255, 255, 255],
        [1_000_000, 250_000, 77],
    ];
    for level in 0..space.levels() {
        for tile in tiles {
            let key = Key3::new(level, tile);
            assert_eq!(key.level(), level);
            assert_eq!(key.tile(), tile, "level {level} tile {tile:?}");
            assert_eq!(encode3(tile), key.morton());
            assert_eq!(decode3(key.morton()), tile);
        }
    }
}

#[test]
fn cell_coordinates_round_trip_through_keys_on_every_level() {
    let space = Space3::new(3).unwrap();
    for level in 0..space.levels() {
        let side = space.side(level).unwrap();
        let probes = [
            Cell3::new(0, 0, 0),
            Cell3::new(side - 1, 0, 0),
            Cell3::new(0, side - 1, 0),
            Cell3::new(0, 0, side - 1),
            Cell3::new(3 * side + 5, 2 * side + 7, side + 1),
            Cell3::new(DOMAIN - 1, DOMAIN - 1, DOMAIN - 1),
        ];
        for cell in probes {
            let key = space.key_of(level, cell).unwrap();
            let (lx, ly, lz) = space.local(level, cell).unwrap();
            let origin = [
                i64::from(key.tile()[0]) * side,
                i64::from(key.tile()[1]) * side,
                i64::from(key.tile()[2]) * side,
            ];
            assert_eq!(
                (
                    origin[0] + lx as i64,
                    origin[1] + ly as i64,
                    origin[2] + lz as i64
                ),
                (cell.x, cell.y, cell.z),
                "level {level} cell {cell:?}"
            );
            assert!(lx < side as usize && ly < side as usize && lz < side as usize);
        }
    }
}

#[test]
fn keys_iterate_in_morton_order_within_each_level() {
    let mut rng = Rng::new(0xC0FF_EE01);
    let mut space = Space3::new(3).unwrap();
    random_cover(&mut space, &mut rng);
    fill(&mut space, field);

    let mut levels = Vec::new();
    let mut last: Option<Key3> = None;
    let mut sequence = Vec::new();
    space.for_each_active_tile(|key, _| sequence.push(*key));
    for key in &sequence {
        levels.push(key.level());
        if let Some(previous) = last {
            assert!(*key > previous, "iteration left key order at {key:?}");
            if previous.level() == key.level() {
                assert!(previous.morton() < key.morton());
            } else {
                assert!(previous.level() < key.level());
            }
        }
        last = Some(*key);
    }
    assert!(sequence.len() > 8);
    assert!(levels.contains(&0) && levels.contains(&1));
}

#[test]
fn random_hierarchy_neighbours_and_halo_match_brute_force() {
    let mut all_levels = BTreeSet::new();
    for seed in SEEDS {
        let mut rng = Rng::new(seed);
        let mut space = Space3::new(3).unwrap();
        random_cover(&mut space, &mut rng);
        fill(&mut space, field);

        let table = snapshot(&space);
        assert_eq!(
            table.len(),
            (DOMAIN * DOMAIN * DOMAIN) as usize,
            "seed {seed}: cover does not fill the cube"
        );

        let mut levels = BTreeSet::new();
        space.for_each_active_tile(|key, _| {
            levels.insert(key.level());
        });
        assert!(
            levels.iter().all(|level| *level <= 1),
            "seed {seed}: {levels:?}"
        );
        assert!(space.tiles_len() >= 8, "seed {seed}: incomplete cover");
        all_levels.extend(levels.iter().copied());

        for (&(x, y, z), &value) in &table {
            let cell = Cell3::new(x, y, z);
            assert_eq!(space.get(cell), Some(value), "seed {seed} cell {cell:?}");

            let expected = [
                Cell3::new(x + 1, y, z),
                Cell3::new(x - 1, y, z),
                Cell3::new(x, y + 1, z),
                Cell3::new(x, y - 1, z),
                Cell3::new(x, y, z + 1),
                Cell3::new(x, y, z - 1),
            ]
            .map(|neighbour| {
                table
                    .get(&(neighbour.x, neighbour.y, neighbour.z))
                    .map(|&value| (neighbour, value))
            });
            assert_eq!(
                space.cell_neighbours(cell),
                expected,
                "seed {seed} faces of {cell:?}"
            );

            // Exercise the full 26-cell halo on a deterministic subset; the
            // brute-force scan walks the same z, y, x offset order.
            if (x * 31 + y * 17 + z * 7).rem_euclid(23) == 0 {
                let mut halo = Vec::new();
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let neighbour = Cell3::new(x + dx, y + dy, z + dz);
                            if let Some(&value) =
                                table.get(&(neighbour.x, neighbour.y, neighbour.z))
                            {
                                halo.push((neighbour, value));
                            }
                        }
                    }
                }
                assert_eq!(space.cell_halo(cell), halo, "seed {seed} halo of {cell:?}");
            }
        }
    }
    assert_eq!(all_levels, BTreeSet::from([0, 1]));
}

#[test]
fn tile_neighbours_and_halo_are_the_allocated_siblings() {
    let mut space = Space3::new(3).unwrap();
    space.alloc(0, [0, 0, 0]).unwrap();
    space.alloc(0, [1, 0, 0]).unwrap();
    space.alloc(0, [2, 0, 0]).unwrap();
    space.alloc(0, [1, 0, 1]).unwrap();
    space.alloc(1, [0, 2, 0]).unwrap();

    let neighbours = space.tile_neighbours(Key3::new(0, [1, 0, 0]));
    assert_eq!(
        neighbours,
        vec![
            Key3::new(0, [0, 0, 0]),
            Key3::new(0, [2, 0, 0]),
            Key3::new(0, [1, 0, 1]),
        ]
    );
    let halo = space.tile_halo(Key3::new(0, [1, 0, 0]));
    assert_eq!(
        halo,
        vec![
            Key3::new(0, [0, 0, 0]),
            Key3::new(0, [2, 0, 0]),
            Key3::new(0, [1, 0, 1]),
        ]
    );
    assert!(space.tile_neighbours(Key3::new(1, [0, 2, 0])).is_empty());
}

#[test]
fn memory_accounting_matches_a_known_allocation_pattern() {
    let mut space = Space3::new(3).unwrap();
    space.alloc(2, [0, 0, 0]).unwrap();
    space.alloc(0, [0, 4, 0]).unwrap();
    space.alloc(0, [1, 4, 0]).unwrap();
    space.alloc(0, [0, 5, 0]).unwrap();
    space.alloc(0, [1, 5, 0]).unwrap();

    let report = space.memory();
    assert_eq!(report.tiles, 5);
    assert_eq!(report.cells, 32usize.pow(3) + 4 * 8usize.pow(3));
    assert_eq!(
        report.bytes,
        report.tiles * (std::mem::size_of::<Key3>() + std::mem::size_of::<Tile3>())
            + report.cells * std::mem::size_of::<f64>()
    );
    assert!(report.bytes < report.cells * 16);
    assert!(report.bytes_per_cell() > std::mem::size_of::<f64>() as f64);

    space.alloc(1, [1, 2, 0]).unwrap();
    let grown = space.memory();
    assert_eq!(grown.tiles, 6);
    assert_eq!(grown.cells, report.cells + 16usize.pow(3));
    assert!(grown.bytes > report.bytes);
}

#[test]
fn dense_level_zero_report_counts_every_cell_once() {
    let mut space = Space3::new(3).unwrap();
    dense_cover(&mut space);
    let report = space.memory();
    assert_eq!(report.tiles, 64);
    assert_eq!(report.cells, (DOMAIN * DOMAIN * DOMAIN) as usize);
    assert_eq!(space.total(), 0.0);
}
