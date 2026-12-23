//! Conservative scalar advection driven by the two-level schedule.
//!
//! The scheme is first-order upwind in flux form. Every substep builds one
//! [`FluxBuffer`] holding the mass flux through each cell face; both cells on
//! either side of a face read the *same* entry, so exchange is antisymmetric
//! by construction and total mass is conserved to rounding regardless of which
//! bricks sit in which time bucket.
//!
//! At a coarse interval the fine bucket takes two `dt` substeps while the
//! coarse bucket keeps its values fixed and accumulates the flux balance of
//! every face over both substeps. The flush applies
//! `2dt * (balance_A + balance_B) / 2`, which is exactly the exchange the fine
//! side performed (`dt * balance_A + dt * balance_B`).

use std::collections::{BTreeMap, BTreeSet};

use crate::key::{Cell, Key};
use crate::schedule::{Plan, Schedule, ScheduleStats};
use crate::space::Space;

/// Fine substeps per coarse interval.
pub const SUBSTEPS: u32 = 2;

/// Face orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Axis {
    X,
    Y,
}

/// A face on the high side of a cell: `(cell, X)` lies between `cell` and its
/// `+x` neighbour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Face {
    pub cell: Cell,
    pub axis: Axis,
}

/// Mass flux through every face touched by the bricks built this substep,
/// in units of value per time.
#[derive(Debug, Clone, Default)]
pub struct FluxBuffer {
    faces: BTreeMap<Face, f64>,
}

impl FluxBuffer {
    pub fn len(&self) -> usize {
        self.faces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }

    /// Flux through `face`; faces not built this substep carry no flux.
    pub fn rate(&self, face: Face) -> f64 {
        self.faces.get(&face).copied().unwrap_or(0.0)
    }

    /// Net outflow of `cell`: positive means the cell is losing mass.
    pub fn balance(&self, cell: Cell) -> f64 {
        let lower_x = Face {
            cell: Cell::new(cell.x - 1, cell.y),
            axis: Axis::X,
        };
        let lower_y = Face {
            cell: Cell::new(cell.x, cell.y - 1),
            axis: Axis::Y,
        };
        self.rate(Face {
            cell,
            axis: Axis::X,
        }) - self.rate(lower_x)
            + self.rate(Face {
                cell,
                axis: Axis::Y,
            })
            - self.rate(lower_y)
    }

    fn insert(&mut self, space: &Space, face: Face, velocity: f64) {
        let (left, right) = match face.axis {
            Axis::X => (
                space.get(face.cell),
                space.get(Cell::new(face.cell.x + 1, face.cell.y)),
            ),
            Axis::Y => (
                space.get(face.cell),
                space.get(Cell::new(face.cell.x, face.cell.y + 1)),
            ),
        };
        let flux = match (left, right) {
            (Some(left), Some(right)) => {
                if velocity > 0.0 {
                    velocity * left
                } else {
                    velocity * right
                }
            }
            // No-flux wall: the domain is closed and the outside stores
            // nothing to advect in.
            _ => 0.0,
        };
        self.faces.entry(face).or_insert(flux);
    }

    /// Adds every face of `key`'s cells. Faces are computed from stored values
    /// only, so the same face yields the same flux whichever brick inserts it.
    pub fn add_tile(&mut self, space: &Space, key: Key, velocity: [f64; 2]) {
        let Some(tile) = space.tile(key) else {
            return;
        };
        for (cell, _) in tile.cells() {
            self.insert(
                space,
                Face {
                    cell,
                    axis: Axis::X,
                },
                velocity[0],
            );
            self.insert(
                space,
                Face {
                    cell: Cell::new(cell.x - 1, cell.y),
                    axis: Axis::X,
                },
                velocity[0],
            );
            self.insert(
                space,
                Face {
                    cell,
                    axis: Axis::Y,
                },
                velocity[1],
            );
            self.insert(
                space,
                Face {
                    cell: Cell::new(cell.x, cell.y - 1),
                    axis: Axis::Y,
                },
                velocity[1],
            );
        }
    }

    fn max_border_flux(&self, space: &Space, key: Key) -> f64 {
        space
            .border_faces(key)
            .into_iter()
            .map(|(cell, axis)| self.rate(Face { cell, axis }).abs())
            .fold(0.0, f64::max)
    }
}

/// Flux-form upwind advection with a uniform velocity and cell size.
#[derive(Debug, Clone, Copy)]
pub struct Advection {
    pub velocity: [f64; 2],
    pub dx: f64,
}

impl Advection {
    pub fn new(velocity: [f64; 2], dx: f64) -> Self {
        Self { velocity, dx }
    }
}

/// Result of a full run.
#[derive(Debug, Clone)]
pub struct RunReport {
    /// Coarse intervals advanced.
    pub intervals: u32,
    pub mass_start: f64,
    pub mass_end: f64,
    pub stats: ScheduleStats,
}

impl RunReport {
    /// Relative change in total mass.
    pub fn mass_drift(&self) -> f64 {
        if self.mass_start == 0.0 {
            (self.mass_end - self.mass_start).abs()
        } else {
            (self.mass_end - self.mass_start).abs() / self.mass_start.abs()
        }
    }

    pub fn awake_tile_steps(&self) -> u64 {
        self.stats.total_tile_steps()
    }
}

/// Advances `intervals` coarse intervals.
pub fn run(
    space: &mut Space,
    schedule: &mut Schedule,
    scheme: &Advection,
    intervals: u32,
) -> RunReport {
    let mass_start = space.total();
    for _ in 0..intervals {
        step_interval(space, schedule, scheme);
    }
    RunReport {
        intervals,
        mass_start,
        mass_end: space.total(),
        stats: *schedule.stats(),
    }
}

/// Plans one coarse interval and runs its two fine substeps plus the flush.
///
/// Waking is part of the substep: a sleeping brick whose boundary flux is
/// non-zero is woken *before* any update, so the flux it receives is applied
/// to it in the same substep and nothing leaks. The flux build is repeated
/// until no further brick wakes, which handles a front crossing a chain of
/// sleeping bricks.
pub fn step_interval(space: &mut Space, schedule: &mut Schedule, scheme: &Advection) -> Plan {
    let plan = {
        let space_ref: &Space = space;
        schedule.plan_interval(space_ref, &mut |key, tile| {
            crate::schedule::max_gradient(space_ref, *key, tile)
        })
    };
    let dt = schedule.config().dt;
    let dx = scheme.dx;
    let mut accumulated: BTreeMap<Cell, f64> = BTreeMap::new();
    let mut woken: BTreeSet<Key> = BTreeSet::new();

    for _ in 0..SUBSTEPS {
        let buffer = build_with_wake(space, schedule, scheme, &plan, &mut woken);
        for key in plan.fine.iter().chain(woken.iter()) {
            apply_tile(space, *key, &buffer, dt, dx);
        }
        for key in &plan.coarse {
            if let Some(tile) = space.tile(*key) {
                for (cell, _) in tile.cells() {
                    *accumulated.entry(cell).or_insert(0.0) += buffer.balance(cell);
                }
            }
        }
        schedule.record_fine_steps(plan.fine.len() + woken.len());
        schedule.record_skipped(plan.asleep.saturating_sub(woken.len()));
    }

    schedule.record_coarse_steps(plan.coarse.len());
    for (cell, balance) in accumulated {
        space.add(cell, -dt / dx * balance);
    }
    plan
}

fn build_with_wake(
    space: &Space,
    schedule: &mut Schedule,
    scheme: &Advection,
    plan: &Plan,
    woken: &mut BTreeSet<Key>,
) -> FluxBuffer {
    loop {
        let mut buffer = FluxBuffer::default();
        for key in plan
            .fine
            .iter()
            .chain(plan.coarse.iter())
            .chain(woken.iter())
        {
            buffer.add_tile(space, *key, scheme.velocity);
        }
        let newly: Vec<Key> = schedule
            .asleep()
            .into_iter()
            .filter(|key| !woken.contains(key))
            .filter(|key| buffer.max_border_flux(space, *key) > schedule.config().wake_flux)
            .collect();
        if newly.is_empty() {
            return buffer;
        }
        for key in newly {
            schedule.wake(key);
            woken.insert(key);
        }
    }
}

fn apply_tile(space: &mut Space, key: Key, buffer: &FluxBuffer, dt: f64, dx: f64) {
    let Some(tile) = space.tile_mut(key) else {
        return;
    };
    let origin = tile.origin();
    let side = tile.side();
    let factor = dt / dx;
    for ly in 0..side {
        for lx in 0..side {
            let cell = Cell::new(origin.x + lx, origin.y + ly);
            let balance = buffer.balance(cell);
            *tile.value_mut(lx as usize, ly as usize) -= factor * balance;
        }
    }
}
