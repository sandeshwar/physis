//! Key/coordinate algebra, space-filling iteration order, cross-level halo
//! queries and memory accounting.

mod support;

use std::collections::BTreeSet;

use physis_space::{Cell, Key, Space};
use support::{DOMAIN, Rng, dense_cover, field, fill, random_cover, snapshot};

const SEEDS: [u64; 5] = [1, 42, 7, 0xDEAD_BEEF, 123_456];

#[test]
fn keys_round_trip_coordinates_on_every_level() {
    let space = Space::new(3).unwrap();
    let tiles = [[0, 0], [1, 0], [0, 1], [3, 5], [255, 255], [1000, 77]];
    for level in 0..space.levels() {
        for tile in tiles {
            let key = Key::new(level, tile);
            assert_eq!(key.level(), level);
            assert_eq!(key.tile(), tile, "level {level} tile {tile:?}");
        }
    }
}

#[test]
fn cell_coordinates_round_trip_through_keys_on_every_level() {
    let space = Space::new(3).unwrap();
    for level in 0..space.levels() {
        let side = space.side(level).unwrap();
        let probes = [
            Cell::new(0, 0),
            Cell::new(side - 1, 0),
            Cell::new(0, side - 1),
            Cell::new(3 * side + 5, 2 * side + 7),
            Cell::new(DOMAIN - 1, DOMAIN - 1),
        ];
        for cell in probes {
            let key = space.key_of(level, cell).unwrap();
            let (lx, ly) = space.local(level, cell).unwrap();
            let origin = [
                i64::from(key.tile()[0]) * side,
                i64::from(key.tile()[1]) * side,
            ];
            assert_eq!(
                (origin[0] + lx as i64, origin[1] + ly as i64),
                (cell.x, cell.y),
                "level {level} cell {cell:?}"
            );
            assert!(lx < side as usize && ly < side as usize);
        }
    }
}

#[test]
fn keys_iterate_in_morton_order_within_each_level() {
    let mut rng = Rng::new(0xC0FF_EE01);
    let mut space = Space::new(3).unwrap();
    random_cover(&mut space, &mut rng);
    fill(&mut space, field);

    let mut levels = Vec::new();
    let mut last: Option<Key> = None;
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
    assert!(sequence.len() > 4);
    assert!(levels.contains(&0) && levels.contains(&1) && levels.contains(&2));
}

#[test]
fn random_three_level_neighbours_match_a_brute_force_scan() {
    let mut all_levels = BTreeSet::new();
    for seed in SEEDS {
        let mut rng = Rng::new(seed);
        let mut space = Space::new(3).unwrap();
        random_cover(&mut space, &mut rng);
        fill(&mut space, field);

        let table = snapshot(&space);
        assert_eq!(table.len(), (DOMAIN * DOMAIN) as usize);

        let mut levels = BTreeSet::new();
        space.for_each_active_tile(|key, _| {
            levels.insert(key.level());
        });
        assert!(
            levels.iter().all(|level| *level <= 2),
            "seed {seed}: {levels:?}"
        );
        assert!(space.tiles_len() >= 4, "seed {seed}: incomplete cover");
        all_levels.extend(levels.iter().copied());

        for (&(x, y), &value) in &table {
            let cell = Cell::new(x, y);
            assert_eq!(space.get(cell), Some(value), "seed {seed} cell {cell:?}");
            let expected = [
                Cell::new(x + 1, y),
                Cell::new(x - 1, y),
                Cell::new(x, y + 1),
                Cell::new(x, y - 1),
            ]
            .map(|neighbour| {
                table
                    .get(&(neighbour.x, neighbour.y))
                    .map(|&value| (neighbour, value))
            });
            assert_eq!(
                space.cell_neighbours(cell),
                expected,
                "seed {seed} halo of {cell:?}"
            );
        }
    }
    assert_eq!(all_levels, BTreeSet::from([0, 1, 2]));
}

#[test]
fn tile_neighbours_are_the_allocated_siblings() {
    let mut space = Space::new(3).unwrap();
    space.alloc(0, [0, 0]).unwrap();
    space.alloc(0, [1, 0]).unwrap();
    space.alloc(0, [2, 0]).unwrap();
    space.alloc(1, [0, 2]).unwrap();

    let neighbours = space.tile_neighbours(Key::new(0, [1, 0]));
    assert_eq!(neighbours, vec![Key::new(0, [0, 0]), Key::new(0, [2, 0])]);
    assert!(space.tile_neighbours(Key::new(1, [0, 2])).is_empty());
}

#[test]
fn memory_accounting_matches_a_known_allocation_pattern() {
    let mut space = Space::new(3).unwrap();
    space.alloc(2, [0, 0]).unwrap();
    space.alloc(0, [0, 4]).unwrap();
    space.alloc(0, [1, 4]).unwrap();
    space.alloc(0, [0, 5]).unwrap();
    space.alloc(0, [1, 5]).unwrap();

    let report = space.memory();
    assert_eq!(report.tiles, 5);
    assert_eq!(report.cells, 32 * 32 + 4 * 8 * 8);
    assert_eq!(
        report.bytes,
        report.tiles * (std::mem::size_of::<Key>() + std::mem::size_of::<physis_space::Tile>())
            + report.cells * std::mem::size_of::<f64>()
    );
    // Sparse accounting scales with stored cells only, plus per-brick headers.
    assert!(report.bytes < report.cells * 16);
    assert!(report.bytes_per_cell() > std::mem::size_of::<f64>() as f64);

    space.alloc(1, [1, 2]).unwrap();
    let grown = space.memory();
    assert_eq!(grown.tiles, 6);
    assert_eq!(grown.cells, report.cells + 16 * 16);
    assert!(grown.bytes > report.bytes);
}

#[test]
fn dense_level_zero_report_counts_every_cell_once() {
    let mut space = Space::new(3).unwrap();
    dense_cover(&mut space);
    let report = space.memory();
    assert_eq!(report.tiles, 64);
    assert_eq!(report.cells, (DOMAIN * DOMAIN) as usize);
    assert_eq!(space.total(), 0.0);

    // Three level-2 quadrants, three level-1 bricks and four level-0 bricks
    // cover the same domain with 10 tiles instead of 64.
    let mut hierarchical = Space::new(3).unwrap();
    for tile in [[0, 0], [1, 0], [0, 1]] {
        hierarchical.alloc(2, tile).unwrap();
    }
    for tile in [[2, 2], [3, 2], [2, 3]] {
        hierarchical.alloc(1, tile).unwrap();
    }
    for tile in [[6, 6], [7, 6], [6, 7], [7, 7]] {
        hierarchical.alloc(0, tile).unwrap();
    }
    let sparse = hierarchical.memory();
    println!(
        "memory accounting: {} tiles / {} KB hierarchical vs {} tiles / {} KB flat \
         for the same {}x{} domain",
        sparse.tiles,
        (sparse.bytes + 500) / 1000,
        report.tiles,
        (report.bytes + 500) / 1000,
        DOMAIN,
        DOMAIN
    );
    assert_eq!(sparse.tiles, 10);
    assert_eq!(sparse.cells, (DOMAIN * DOMAIN) as usize);
    assert!(sparse.bytes < report.bytes);
    assert_eq!((sparse.bytes + 500) / 1000, 33);
    assert_eq!((report.bytes + 500) / 1000, 37);
}
