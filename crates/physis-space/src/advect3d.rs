//! Conservative scalar advection on the sparse 3D store.
//!
//! The 3D analogue of [`crate::advect`]: first-order upwind in flux form with
//! one [`FluxBuffer3`] per substep holding the mass flux through every cell
//! face. Both cells on either side of a face read the same entry, so the
//! exchange is antisymmetric by construction and mass is conserved to
//! rounding under any mix of time buckets.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use crate::key3d::{Cell3, Key3};
use crate::schedule3d::{Plan3, Schedule3};
use crate::space3d::Space3;

/// Face orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Axis3 {
    X,
    Y,
    Z,
}

/// A face on the high side of a cell: `(cell, X)` lies between `cell` and its
/// `+x` neighbour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Face3 {
    pub cell: Cell3,
    pub axis: Axis3,
}

/// Mass flux through every face touched by the bricks built this substep,
/// in units of value per time.
#[derive(Debug, Clone, Default)]
pub struct FluxBuffer3 {
    faces: BTreeMap<Face3, f64>,
}

impl FluxBuffer3 {
    pub fn len(&self) -> usize {
        self.faces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }

    /// Flux through `face`; faces not built this substep carry no flux.
    pub fn rate(&self, face: Face3) -> f64 {
        self.faces.get(&face).copied().unwrap_or(0.0)
    }

    /// Net outflow of `cell`: positive means the cell is losing mass.
    pub fn balance(&self, cell: Cell3) -> f64 {
        let lower_x = Face3 {
            cell: Cell3::new(cell.x - 1, cell.y, cell.z),
            axis: Axis3::X,
        };
        let lower_y = Face3 {
            cell: Cell3::new(cell.x, cell.y - 1, cell.z),
            axis: Axis3::Y,
        };
        let lower_z = Face3 {
            cell: Cell3::new(cell.x, cell.y, cell.z - 1),
            axis: Axis3::Z,
        };
        self.rate(Face3 {
            cell,
            axis: Axis3::X,
        }) - self.rate(lower_x)
            + self.rate(Face3 {
                cell,
                axis: Axis3::Y,
            })
            - self.rate(lower_y)
            + self.rate(Face3 {
                cell,
                axis: Axis3::Z,
            })
            - self.rate(lower_z)
    }

    /// Stores `flux` at `face`; returns whether the stored value changed.
    fn insert(&mut self, space: &Space3, face: Face3, velocity: f64) -> bool {
        let (left, right) = match face.axis {
            Axis3::X => (
                space.get(face.cell),
                space.get(Cell3::new(face.cell.x + 1, face.cell.y, face.cell.z)),
            ),
            Axis3::Y => (
                space.get(face.cell),
                space.get(Cell3::new(face.cell.x, face.cell.y + 1, face.cell.z)),
            ),
            Axis3::Z => (
                space.get(face.cell),
                space.get(Cell3::new(face.cell.x, face.cell.y, face.cell.z + 1)),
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
        match self.faces.entry(face) {
            Entry::Vacant(slot) => {
                slot.insert(flux);
                true
            }
            Entry::Occupied(mut slot) => {
                if slot.get() == &flux {
                    false
                } else {
                    slot.insert(flux);
                    true
                }
            }
        }
    }

    /// Adds every face of `key`'s cells. Faces are computed from stored values
    /// only, so the same face yields the same flux whichever brick inserts it.
    pub fn add_tile(&mut self, space: &Space3, key: Key3, velocity: [f64; 3]) {
        self.add_tile_tracked(space, key, velocity, &mut Vec::new());
    }

    /// Like [`Self::add_tile`], reporting the faces whose stored flux changed
    /// so the caller can refresh exactly the cells they touch.
    pub fn add_tile_tracked(
        &mut self,
        space: &Space3,
        key: Key3,
        velocity: [f64; 3],
        changed: &mut Vec<Face3>,
    ) {
        let Some(tile) = space.tile(key) else {
            return;
        };
        let faces = tile.cells().flat_map(|(cell, _)| {
            [
                (
                    Face3 {
                        cell,
                        axis: Axis3::X,
                    },
                    velocity[0],
                ),
                (
                    Face3 {
                        cell: Cell3::new(cell.x - 1, cell.y, cell.z),
                        axis: Axis3::X,
                    },
                    velocity[0],
                ),
                (
                    Face3 {
                        cell,
                        axis: Axis3::Y,
                    },
                    velocity[1],
                ),
                (
                    Face3 {
                        cell: Cell3::new(cell.x, cell.y - 1, cell.z),
                        axis: Axis3::Y,
                    },
                    velocity[1],
                ),
                (
                    Face3 {
                        cell,
                        axis: Axis3::Z,
                    },
                    velocity[2],
                ),
                (
                    Face3 {
                        cell: Cell3::new(cell.x, cell.y, cell.z - 1),
                        axis: Axis3::Z,
                    },
                    velocity[2],
                ),
            ]
        });
        for (face, face_velocity) in faces {
            if self.insert(space, face, face_velocity) {
                changed.push(face);
            }
        }
    }

    fn max_border_flux(&self, space: &Space3, key: Key3) -> f64 {
        space
            .border_faces(key)
            .into_iter()
            .map(|(cell, axis)| self.rate(Face3 { cell, axis }).abs())
            .fold(0.0, f64::max)
    }
}

/// Flux-form upwind advection with a uniform 3D velocity and cell size.
#[derive(Debug, Clone, Copy)]
pub struct Advection3 {
    pub velocity: [f64; 3],
    pub dx: f64,
}

impl Advection3 {
    pub fn new(velocity: [f64; 3], dx: f64) -> Self {
        Self { velocity, dx }
    }
}

/// Result of a full 3D run.
#[derive(Debug, Clone)]
pub struct RunReport3 {
    /// Coarse intervals advanced.
    pub intervals: u32,
    pub mass_start: f64,
    pub mass_end: f64,
    pub stats: crate::schedule::ScheduleStats,
}

impl RunReport3 {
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

/// Advances `intervals` coarse intervals on a 3D space.
pub fn run3(
    space: &mut Space3,
    schedule: &mut Schedule3,
    scheme: &Advection3,
    intervals: u32,
) -> RunReport3 {
    let mass_start = space.total();
    for _ in 0..intervals {
        step_interval3(space, schedule, scheme);
    }
    RunReport3 {
        intervals,
        mass_start,
        mass_end: space.total(),
        stats: *schedule.stats(),
    }
}

/// Plans one master interval and subcycles every bucket, flushing each bucket
/// at its own boundary. Mirrors [`crate::advect::step_interval`] in 3D.
///
/// Activity can only coarsen a step up to the upwind CFL limit. If necessary,
/// the finest tick is subdivided to preserve the requested interval duration.
pub fn step_interval3(space: &mut Space3, schedule: &mut Schedule3, scheme: &Advection3) -> Plan3 {
    assert!(
        scheme.dx.is_finite() && scheme.dx > 0.0,
        "cell size dx must be finite and positive, got {}",
        scheme.dx
    );
    let dt = schedule.config().dt;
    assert!(
        dt.is_finite() && dt >= 0.0,
        "time step dt must be finite and non-negative, got {dt}"
    );
    assert!(
        scheme.velocity.iter().all(|v| v.is_finite()),
        "advection velocity must be finite, got {:?}",
        scheme.velocity
    );
    let dx = scheme.dx;
    let limit = crate::schedule::StepLimit::upwind(schedule.config().dt, dx, &scheme.velocity);
    let plan = schedule.plan_advection(space, limit, scheme.velocity);
    let dt = schedule.config().dt / f64::from(limit.subdivisions);
    let levels = usize::from(schedule.bucket_levels());
    let master = schedule.master_substeps() * limit.subdivisions;

    let mut index: BTreeMap<Cell3, usize> = BTreeMap::new();
    let mut cells: Vec<Cell3> = Vec::new();
    space.for_each_active_cell(|cell, _| {
        index.insert(cell, cells.len());
        cells.push(cell);
    });
    let slots = cells.len();
    let mut carried = FluxBuffer3::default();
    let mut balance = vec![0.0f64; slots];
    let mut accumulated = vec![0.0f64; slots];
    let mut since = vec![0u32; slots];
    let mut queued = vec![false; slots];
    let mut dirty: Vec<usize> = Vec::new();
    let mut changed: Vec<Face3> = Vec::new();
    let mut woken: BTreeSet<Key3> = BTreeSet::new();
    let mut keys: Vec<Key3> = Vec::new();
    let mut totals: Vec<f64> = Vec::new();

    for substep in 0..master {
        changed.clear();
        for bucket in 0..levels {
            // Bucket 0 restarts every substep; bucket `b` every `2^b`.
            if bucket > 0 && substep % schedule.bucket_period(bucket) != 0 {
                continue;
            }
            for key in plan.bucket(bucket) {
                carried.add_tile_tracked(space, *key, scheme.velocity, &mut changed);
            }
        }
        // A tile that wakes joins bucket zero until the next replan. Its
        // interior fluxes change after each update just like any fine tile.
        for &key in &woken {
            carried.add_tile_tracked(space, key, scheme.velocity, &mut changed);
        }
        loop {
            let newly: Vec<Key3> = schedule
                .asleep()
                .into_iter()
                .filter(|key| !woken.contains(key))
                .filter(|key| carried.max_border_flux(space, *key) > schedule.config().wake_flux)
                .collect();
            if newly.is_empty() {
                // The receiver applies no balance while it sleeps. Close
                // sub-threshold faces on the donor side too. Added faces
                // are already in `changed`, so both balances refresh below.
                if schedule.config().wake_flux > 0.0 {
                    for key in schedule.asleep() {
                        for (cell, axis) in space.border_faces(key) {
                            carried.faces.remove(&Face3 { cell, axis });
                        }
                    }
                }
                break;
            }
            for key in newly {
                schedule.wake(key);
                woken.insert(key);
                // A woken brick starts a fresh window: it receives nothing
                // from the substeps it slept through.
                if let Some(tile) = space.tile(key) {
                    for (cell, _) in tile.cells() {
                        if let Some(&id) = index.get(&cell) {
                            accumulated[id] = 0.0;
                            balance[id] = 0.0;
                            since[id] = substep;
                        }
                    }
                }
                carried.add_tile_tracked(space, key, scheme.velocity, &mut changed);
            }
        }

        for &face in &changed {
            for cell in [face.cell, high_cell(face)] {
                if let Some(&id) = index.get(&cell)
                    && !queued[id]
                {
                    queued[id] = true;
                    dirty.push(id);
                }
            }
        }
        for &id in &dirty {
            queued[id] = false;
            accumulated[id] += balance[id] * f64::from(substep - since[id]);
            balance[id] = carried.balance(cells[id]);
            since[id] = substep;
        }
        dirty.clear();

        let factor = dt / dx;
        for bucket in 0..levels {
            if (substep + 1) % schedule.bucket_period(bucket) != 0 {
                continue;
            }
            keys.clear();
            keys.extend_from_slice(plan.bucket(bucket));
            if bucket == 0 {
                keys.extend(woken.iter().copied());
            }
            for &key in &keys {
                let Some(tile) = space.tile(key) else {
                    continue;
                };
                let side = tile.side() as usize;
                totals.clear();
                totals.reserve(side * side * side);
                for (cell, _) in tile.cells() {
                    let id = index[&cell];
                    let total = accumulated[id] + balance[id] * f64::from(substep + 1 - since[id]);
                    accumulated[id] = 0.0;
                    since[id] = substep + 1;
                    totals.push(factor * total);
                }
                if let Some(tile) = space.tile_mut(key) {
                    for (offset, total) in totals.iter().enumerate() {
                        let x = offset % side;
                        let y = (offset / side) % side;
                        let z = offset / (side * side);
                        *tile.value_mut(x, y, z) -= total;
                    }
                }
            }
            schedule.record_bucket_steps(bucket, keys.len());
        }
        schedule.record_sleep(plan.asleep, woken.len());
    }
    plan
}

/// Cell on the high side of a face.
fn high_cell(face: Face3) -> Cell3 {
    match face.axis {
        Axis3::X => Cell3::new(face.cell.x + 1, face.cell.y, face.cell.z),
        Axis3::Y => Cell3::new(face.cell.x, face.cell.y + 1, face.cell.z),
        Axis3::Z => Cell3::new(face.cell.x, face.cell.y, face.cell.z + 1),
    }
}
