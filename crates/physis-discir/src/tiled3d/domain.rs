//! Cubic brick decomposition, ghost gather and the 3D tiled substep.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::Instant;

use physis_space::Key3;
use physis_space::advect3d::Face3;
use physis_space::key3d::Cell3;
use physis_space::schedule::{MAX_BUCKETS, ScheduleConfig, bucket_for_cfl};
use physis_space::schedule3d::{Plan3, Schedule3, max_gradient};
use physis_space::space3d::{MAX_LEVEL_3D, Space3, SpaceError3, TILE_SIDE_3D, Tile3};

use crate::advection3d::{
    AdvectionDiffusion3D, FaceFluxes3D, coefficient_value3d, face_fluxes3d_with_inlets,
};
use crate::field3d::{FaceVector3D, Scalar3D};
use crate::flux::{AdvectionScheme, Inlet, StepError};
use crate::grid::{Bc, GridError};
use crate::grid3d::{Bounds3D, Grid3D, Location3D};
use crate::kahan::KahanSum;
use crate::tiled::{Activity, BucketTally};

use super::exchange::{FaceExchange3, x_face, y_face, z_face};
use super::report::TiledRunReport3D;

/// Halo cells the padded field carries on every side.
///
/// One layer is enough for the supported first-order [`AdvectionScheme::Upwind`]
/// stencil: a face reads only its adjacent upstream cell.
const HALO: usize = 1;

/// Why a [`TiledDomain3D`] could not be built or updated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TiledError3D {
    /// A brick count of zero.
    EmptyBricks,
    /// The brick counts do not divide the grid.
    UnevenDecomposition {
        cells: [usize; 3],
        bricks: [usize; 3],
    },
    /// Non-cubic bricks are not supported by the cubic brick store.
    NonCubicBrick { side: [usize; 3] },
    /// The brick side is not a supported `8 << level`.
    BrickSideNotSupported { side: usize },
    /// The sparse store rejected the decomposition.
    Space(SpaceError3),
    /// The grid rejected the brick geometry.
    Grid(GridError),
    /// The transport model does not match the grid or its coefficients.
    Model(StepError),
    /// The field is sampled on a different grid than the domain.
    GridMismatch,
    /// The tiled path only carries a nearest-neighbour stencil.
    UnsupportedScheme,
}

impl fmt::Display for TiledError3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBricks => write!(f, "a 3D tiled domain needs at least one brick per axis"),
            Self::UnevenDecomposition { cells, bricks } => write!(
                f,
                "{}x{}x{} bricks do not tile a {}x{}x{} grid",
                bricks[0], bricks[1], bricks[2], cells[0], cells[1], cells[2]
            ),
            Self::NonCubicBrick { side } => write!(
                f,
                "brick extents {}x{}x{} must be cubic",
                side[0], side[1], side[2]
            ),
            Self::BrickSideNotSupported { side } => write!(
                f,
                "brick side {side} must be {} times a power of two up to {}",
                TILE_SIDE_3D,
                TILE_SIDE_3D << MAX_LEVEL_3D
            ),
            Self::Space(error) => write!(f, "brick store: {error}"),
            Self::Grid(error) => write!(f, "brick geometry: {error}"),
            Self::Model(error) => write!(f, "transport model: {error}"),
            Self::GridMismatch => write!(f, "the field and the domain are on different grids"),
            Self::UnsupportedScheme => write!(
                f,
                "the tiled path only supports the nearest-neighbour upwind reconstruction"
            ),
        }
    }
}

impl std::error::Error for TiledError3D {}

impl From<SpaceError3> for TiledError3D {
    fn from(error: SpaceError3) -> Self {
        Self::Space(error)
    }
}

/// What the schedule did in one interval.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TiledInterval3D {
    /// Bricks planned into the fine bucket.
    pub fine: usize,
    /// Bricks planned into any coarser bucket.
    pub coarse: usize,
    /// Bricks inert at plan time.
    pub asleep: usize,
    /// Of the inert bricks, the ones a boundary flux woke this interval.
    pub woken: usize,
}

impl TiledInterval3D {
    /// Bricks advanced this interval (fine, coarse and woken).
    pub fn active(&self) -> usize {
        self.fine + self.coarse + self.woken
    }

    /// Brick-substeps that were not taken because the brick was asleep.
    pub fn skipped(&self) -> usize {
        self.asleep.saturating_sub(self.woken)
    }
}

/// One brick: its padded field geometry and transport model.
#[derive(Clone, Debug)]
struct Brick3D {
    key: Key3,
    /// Global cell index of the brick's lower corner.
    origin: [usize; 3],
    side: usize,
    /// Grid covering the brick plus a [`HALO`]-cell halo on every side.
    padded: Grid3D,
    /// The dense model on `padded`, sliced out of the domain-wide model.
    model: AdvectionDiffusion3D,
    /// Capacity of each real brick cell, `x` fastest.
    capacity: Vec<f64>,
}

impl Brick3D {
    fn touches_wall(&self, grid: &Grid3D, bounds: Bounds3D) -> bool {
        (self.origin[0] == 0 && matches!(bounds.left, Bc::Dirichlet(_)))
            || (self.origin[0] + self.side == grid.nx() && matches!(bounds.right, Bc::Dirichlet(_)))
            || (self.origin[1] == 0 && matches!(bounds.bottom, Bc::Dirichlet(_)))
            || (self.origin[1] + self.side == grid.ny() && matches!(bounds.top, Bc::Dirichlet(_)))
            || (self.origin[2] == 0 && matches!(bounds.back, Bc::Dirichlet(_)))
            || (self.origin[2] + self.side == grid.nz() && matches!(bounds.front, Bc::Dirichlet(_)))
    }

    /// The domain's prescribed-value sides this brick touches, as faces of its
    /// padded grid.
    fn inlets(&self, grid: &Grid3D, bounds: Bounds3D) -> [Inlet; 6] {
        let sides = [
            [bounds.left, bounds.right],
            [bounds.bottom, bounds.top],
            [bounds.back, bounds.front],
        ];
        let cells = [grid.nx(), grid.ny(), grid.nz()];
        std::array::from_fn(|side| {
            let (axis, high) = (side / 2, side % 2);
            let touches = if high == 1 {
                self.origin[axis] + self.side == cells[axis]
            } else {
                self.origin[axis] == 0
            };
            if touches {
                Inlet::new(sides[axis][high], HALO + high * self.side)
            } else {
                Inlet::NONE
            }
        })
    }

    /// Global key of the x-face at `local` `[face, y, z]`.
    fn x_face(&self, local: [usize; 3]) -> Face3 {
        x_face(self.origin, self.side, local)
    }

    /// Global key of the y-face at `local` `[x, face, z]`.
    fn y_face(&self, local: [usize; 3]) -> Face3 {
        y_face(self.origin, self.side, local)
    }

    /// Global key of the z-face at `local` `[x, y, face]`.
    fn z_face(&self, local: [usize; 3]) -> Face3 {
        z_face(self.origin, self.side, local)
    }

    /// Global faces on the six sides of the brick.
    fn border_faces(&self) -> Vec<Face3> {
        let side = self.side;
        let mut faces = Vec::with_capacity(6 * side * side);
        for lz in 0..side {
            for ly in 0..side {
                faces.push(self.x_face([0, ly, lz]));
                faces.push(self.x_face([side, ly, lz]));
            }
        }
        for lz in 0..side {
            for lx in 0..side {
                faces.push(self.y_face([lx, 0, lz]));
                faces.push(self.y_face([lx, side, lz]));
            }
        }
        for ly in 0..side {
            for lx in 0..side {
                faces.push(self.z_face([lx, ly, 0]));
                faces.push(self.z_face([lx, ly, side]));
            }
        }
        faces
    }

    /// Largest local CFL number of the brick's cells for a fine step of `dt`.
    fn max_cfl(&self, dt: f64) -> f64 {
        let (dx, dy, dz) = (self.padded.dx(), self.padded.dy(), self.padded.dz());
        let model = &self.model;
        let mut max: f64 = 0.0;
        for lz in 0..self.side {
            for ly in 0..self.side {
                for lx in 0..self.side {
                    let (i, j, k) = (
                        (lx + HALO) as isize,
                        (ly + HALO) as isize,
                        (lz + HALO) as isize,
                    );
                    let speed = (model.velocity.x_at(i, j, k).abs()
                        + model.velocity.x_at(i + 1, j, k).abs())
                        / dx
                        + (model.velocity.y_at(i, j, k).abs()
                            + model.velocity.y_at(i, j + 1, k).abs())
                            / dy
                        + (model.velocity.z_at(i, j, k).abs()
                            + model.velocity.z_at(i, j, k + 1).abs())
                            / dz;
                    let alpha = model.diffusivity.value(i, j, k);
                    let diffusive =
                        2.0 * alpha * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz));
                    max = max.max((speed + diffusive) * dt);
                }
            }
        }
        max
    }
}

/// Fluxes built for one substep plus the exchange between bricks.
struct BuiltFluxes3 {
    by_brick: BTreeMap<Key3, FaceFluxes3D>,
    exchange: FaceExchange3,
}

/// A cubic brick decomposition that runs the dense 3D stencil per brick.
///
/// The brick side is `8 << level` cells, so a `32x32x32` grid can be held as
/// one `32`-cell brick (level 2), eight `16`-cell bricks (level 1) or sixty-four
/// `8`-cell bricks (level 0). All bricks share the parent grid's cell size and
/// origin.
#[derive(Clone, Debug)]
pub struct TiledDomain3D {
    grid: Grid3D,
    bricks_xyz: [usize; 3],
    brick_side: usize,
    level: u8,
    space: Space3,
    schedule: Schedule3,
    bricks: Vec<Brick3D>,
    index: BTreeMap<Key3, usize>,
    activity: Activity,
    state_bounds: Bounds3D,
    capacity_field: Scalar3D,
    tally: BucketTally,
    bucket_steps: [u64; MAX_BUCKETS],
    /// Energy in and out through the domain boundary in the current run.
    boundary: [KahanSum; 2],
}

impl TiledDomain3D {
    /// Tiles `grid` with `bricks = [nx, ny, nz]` cubic bricks and no initial
    /// data.
    ///
    /// The model must be sampled on the same grid and must use
    /// [`AdvectionScheme::Upwind`]; its velocity, diffusivity and capacity are
    /// sliced into one padded model per brick. The tiled stepper always takes
    /// explicit forward-Euler substeps and ignores `model.time` (including
    /// [`crate::flux::TimeScheme::Heun`]).
    ///
    /// # Errors
    ///
    /// Returns [`TiledError3D`] for a decomposition that is not cubic bricks
    /// of a supported side, a model on another grid, or an unsupported scheme.
    pub fn new(
        grid: Grid3D,
        bricks: [usize; 3],
        model: AdvectionDiffusion3D,
    ) -> Result<Self, TiledError3D> {
        if bricks[0] == 0 || bricks[1] == 0 || bricks[2] == 0 {
            return Err(TiledError3D::EmptyBricks);
        }
        let cells = [grid.nx(), grid.ny(), grid.nz()];
        if !cells[0].is_multiple_of(bricks[0])
            || !cells[1].is_multiple_of(bricks[1])
            || !cells[2].is_multiple_of(bricks[2])
        {
            return Err(TiledError3D::UnevenDecomposition { cells, bricks });
        }
        let side = [
            cells[0] / bricks[0],
            cells[1] / bricks[1],
            cells[2] / bricks[2],
        ];
        if side[0] != side[1] || side[1] != side[2] {
            return Err(TiledError3D::NonCubicBrick { side });
        }
        let brick_side = side[0];
        let level = brick_level(brick_side)
            .ok_or(TiledError3D::BrickSideNotSupported { side: brick_side })?;

        let probe = Scalar3D::cell(grid.clone());
        model.validate(&probe).map_err(TiledError3D::Model)?;
        if model.scheme != AdvectionScheme::Upwind {
            return Err(TiledError3D::UnsupportedScheme);
        }

        let mut space = Space3::new(level + 1)?;
        space.alloc_rect(
            level,
            [0, 0, 0],
            [
                (bricks[0] - 1) as u32,
                (bricks[1] - 1) as u32,
                (bricks[2] - 1) as u32,
            ],
        )?;

        let mut tiled = Vec::with_capacity(bricks[0] * bricks[1] * bricks[2]);
        let mut index = BTreeMap::new();
        for tz in 0..bricks[2] {
            for ty in 0..bricks[1] {
                for tx in 0..bricks[0] {
                    let key = Key3::new(level, [tx as u32, ty as u32, tz as u32]);
                    let origin = [tx * brick_side, ty * brick_side, tz * brick_side];
                    let brick = build_brick(&grid, &model, key, origin, brick_side)?;
                    index.insert(key, tiled.len());
                    tiled.push(brick);
                }
            }
        }

        Ok(Self {
            capacity_field: model.capacity.clone(),
            grid,
            bricks_xyz: bricks,
            brick_side,
            level,
            space,
            schedule: Schedule3::new(ScheduleConfig::default()),
            bricks: tiled,
            index,
            activity: Activity::default(),
            state_bounds: Bounds3D::default(),
            tally: BucketTally::default(),
            bucket_steps: [0; MAX_BUCKETS],
            boundary: [KahanSum::new(), KahanSum::new()],
        })
    }

    /// Builds the domain and copies `field` into its bricks.
    ///
    /// The field's boundary conditions become the domain's.
    ///
    /// # Errors
    ///
    /// As [`TiledDomain3D::new`], plus [`TiledError3D::GridMismatch`] when the
    /// field is not sampled on the domain's grid.
    pub fn from_field(
        field: &Scalar3D,
        bricks: [usize; 3],
        model: AdvectionDiffusion3D,
    ) -> Result<Self, TiledError3D> {
        let mut domain = Self::new(field.grid().clone(), bricks, model)?;
        domain.state_bounds = field.bounds();
        domain.set_field(field)?;
        Ok(domain)
    }

    /// Selects the activity measure that drives the schedule.
    pub fn with_activity(mut self, activity: Activity) -> Self {
        self.activity = activity;
        self
    }

    /// Replaces the schedule configuration, keeping the brick state.
    pub fn with_schedule(mut self, config: ScheduleConfig) -> Self {
        self.schedule = Schedule3::new(config);
        self
    }

    /// Replaces the schedule with a `buckets`-level one (`2..=4`).
    ///
    /// # Panics
    ///
    /// Panics if `buckets` is outside `2..=4`.
    pub fn with_buckets(mut self, config: ScheduleConfig, buckets: u8) -> Self {
        self.schedule = Schedule3::with_buckets(config, buckets);
        self
    }

    /// Number of time-step buckets (`2..=4`).
    pub fn bucket_levels(&self) -> u8 {
        self.schedule.bucket_levels()
    }

    /// The parent grid.
    pub fn grid(&self) -> &Grid3D {
        &self.grid
    }

    /// Bricks along `x`, `y` and `z`.
    pub fn bricks(&self) -> [usize; 3] {
        self.bricks_xyz
    }

    /// Cells along one brick side.
    pub fn brick_side(&self) -> usize {
        self.brick_side
    }

    /// Hierarchy level of the bricks.
    pub fn level(&self) -> u8 {
        self.level
    }

    /// The brick store holding the state.
    pub fn space(&self) -> &Space3 {
        &self.space
    }

    pub fn schedule(&self) -> &Schedule3 {
        &self.schedule
    }

    pub fn schedule_mut(&mut self) -> &mut Schedule3 {
        &mut self.schedule
    }

    /// Replaces the state's boundary conditions.
    pub fn set_bounds(&mut self, bounds: Bounds3D) {
        if self.state_bounds != bounds {
            self.state_bounds = bounds;
            self.schedule.reset_activity();
        }
    }

    /// Overwrites the brick state from a field on the same grid.
    ///
    /// # Errors
    ///
    /// Returns [`TiledError3D::GridMismatch`] if `field` has a different shape.
    pub fn set_field(&mut self, field: &Scalar3D) -> Result<(), TiledError3D> {
        if field.grid() != &self.grid || field.location() != Location3D::Cell {
            return Err(TiledError3D::GridMismatch);
        }
        if !field.max_abs().is_finite() {
            return Err(TiledError3D::Model(StepError::InvalidProperty(
                "state must be finite",
            )));
        }
        for brick in &self.bricks {
            let tile = self
                .space
                .tile_mut(brick.key)
                .ok_or(TiledError3D::GridMismatch)?;
            for lz in 0..brick.side {
                for ly in 0..brick.side {
                    for lx in 0..brick.side {
                        let value = field.value(
                            (brick.origin[0] + lx) as isize,
                            (brick.origin[1] + ly) as isize,
                            (brick.origin[2] + lz) as isize,
                        );
                        *tile.value_mut(lx, ly, lz) = value;
                    }
                }
            }
        }
        self.schedule.reset_activity();
        Ok(())
    }

    /// Copies the brick state back into a dense field.
    pub fn to_field(&self) -> Scalar3D {
        let mut field = Scalar3D::cell(self.grid.clone());
        for brick in &self.bricks {
            let Some(tile) = self.space.tile(brick.key) else {
                continue;
            };
            for lz in 0..brick.side {
                for ly in 0..brick.side {
                    for lx in 0..brick.side {
                        field.set_value(
                            brick.origin[0] + lx,
                            brick.origin[1] + ly,
                            brick.origin[2] + lz,
                            tile.value(lx, ly, lz),
                        );
                    }
                }
            }
        }
        field.set_bounds(self.state_bounds);
        field
    }

    /// The scalar's volume integral and its capacity-weighted integral.
    pub fn totals(&self) -> (f64, f64) {
        let mut mass = KahanSum::new();
        let mut energy = KahanSum::new();
        let volume = self.grid.volume();
        for (_, tile) in self.space.iter_active_tiles() {
            for (cell, value) in tile.cells() {
                mass.add(value * volume);
                let capacity =
                    self.capacity_field
                        .value(cell.x as isize, cell.y as isize, cell.z as isize);
                energy.add(capacity * value * volume);
            }
        }
        (mass.value(), energy.value())
    }

    /// Runs `intervals` coarse intervals and measures the outcome.
    pub fn run(&mut self, intervals: u32) -> TiledRunReport3D {
        let clock = Instant::now();
        let (scalar_start, energy_start) = self.totals();
        let stats_before = *self.schedule.stats();
        let tally_before = self.tally;
        let bucket_steps_before = self.bucket_steps;
        self.boundary = [KahanSum::new(), KahanSum::new()];

        let mut max_fine_bricks = 0;
        let mut max_coarse_bricks = 0;
        let mut max_asleep_bricks = 0;
        for _ in 0..intervals {
            let interval = self.step_interval();
            max_fine_bricks = max_fine_bricks.max(interval.fine + interval.woken);
            max_coarse_bricks = max_coarse_bricks.max(interval.coarse);
            max_asleep_bricks = max_asleep_bricks.max(interval.skipped());
        }

        let (scalar_end, energy_end) = self.totals();
        let stats = *self.schedule.stats();
        let work = BucketTally::work(
            self.schedule.bucket_levels(),
            stats.bucket_tiles,
            std::array::from_fn(|bucket| self.bucket_steps[bucket] - bucket_steps_before[bucket]),
        );
        TiledRunReport3D {
            cells: self.grid.cell_count(),
            bricks: self.bricks.len(),
            bricks_xyz: self.bricks_xyz,
            brick_side: self.brick_side,
            level: self.level,
            intervals,
            dt: self.schedule.config().dt,
            bucket_levels: self.schedule.bucket_levels(),
            scalar_start,
            scalar_end,
            energy_start,
            energy_end,
            energy_in: self.boundary[0].value(),
            energy_out: self.boundary[1].value(),
            steps: BucketTally {
                fine_brick_steps: self.tally.fine_brick_steps - tally_before.fine_brick_steps,
                coarse_brick_steps: self.tally.coarse_brick_steps - tally_before.coarse_brick_steps,
                skipped_brick_steps: self.tally.skipped_brick_steps
                    - tally_before.skipped_brick_steps,
            },
            work,
            max_fine_bricks,
            max_coarse_bricks,
            max_asleep_bricks,
            sleeps: stats.sleeps - stats_before.sleeps,
            wakes: stats.wakes - stats_before.wakes,
            elapsed: clock.elapsed(),
        }
    }

    /// Plans one coarse interval, runs its substeps and flushes each bucket at
    /// its own boundary.
    pub fn step_interval(&mut self) -> TiledInterval3D {
        let dt = self.schedule.config().dt;
        let plan = {
            let (space, bricks, index) = (&self.space, &self.bricks, &self.index);
            let activity = self.activity;
            let mut measure = |key: &Key3, tile: &Tile3| {
                // The gradient inside the store cannot see a prescribed
                // wall outside it. Keep those bricks responsive to forcing.
                if bricks[index[key]].touches_wall(&self.grid, self.state_bounds) {
                    return f64::MAX;
                }
                activity_of(activity, space, bricks, index, *key, tile, dt)
            };
            // A quiet brick may still be near its stability limit, so the
            // bucket is also held to the brick's own Courant number.
            let mut cap = |key: &Key3| bucket_for_cfl(bricks[index[key]].max_cfl(dt));
            self.schedule
                .plan_interval_capped(space, &mut measure, &mut cap)
        };

        let side = self.brick_side;
        let cells = side * side * side;
        let levels = usize::from(self.schedule.bucket_levels());
        let master = self.schedule.master_substeps();
        let mut woken: BTreeSet<Key3> = BTreeSet::new();
        let mut accumulators: Vec<BTreeMap<Key3, Vec<f64>>> = (0..levels)
            .map(|bucket| {
                plan.bucket(bucket)
                    .iter()
                    .filter(|_| bucket != 0)
                    .map(|key| (*key, vec![0.0; cells]))
                    .collect()
            })
            .collect();

        for substep in 0..master {
            let built = loop {
                let mut candidate = self.build_fluxes(&plan, &woken);
                let newly: Vec<Key3> = self
                    .schedule
                    .asleep()
                    .into_iter()
                    .filter(|key| !woken.contains(key))
                    .filter(|key| {
                        self.border_flux(*key, &candidate.exchange)
                            > self.schedule.config().wake_flux
                    })
                    .collect();
                if newly.is_empty() {
                    // A sleeping neighbor applies no balance. Do not debit the
                    // active owner for a sub-threshold transfer either.
                    if self.schedule.config().wake_flux > 0.0 {
                        for key in self.schedule.asleep() {
                            candidate
                                .exchange
                                .close(self.bricks[self.index[&key]].border_faces());
                        }
                    }
                    break candidate;
                }
                for key in newly {
                    self.schedule.wake(key);
                    woken.insert(key);
                }
            };

            // Every brick applies these fluxes for `dt`, now or when its
            // bucket closes, so the ledger can take them all here.
            self.record_boundary(&built.exchange, dt);

            // Bucket 0 and woken bricks advance on every finest substep.
            for key in plan.fine.iter().chain(woken.iter()) {
                let brick = &self.bricks[self.index[key]];
                let balances = self.balances(brick, &built.by_brick[key], &built.exchange);
                self.apply_balances(*key, &balances, dt);
            }

            // Coarser buckets accumulate their balance over their period.
            for (bucket, sums) in accumulators.iter_mut().enumerate().skip(1) {
                for key in plan.bucket(bucket) {
                    let brick = &self.bricks[self.index[key]];
                    let balances = self.balances(brick, &built.by_brick[key], &built.exchange);
                    if let Some(sum) = sums.get_mut(key) {
                        for (total, balance) in sum.iter_mut().zip(balances) {
                            *total += balance;
                        }
                    }
                }
            }

            // Flush each coarser bucket when its period closes.
            for (bucket, sums) in accumulators.iter_mut().enumerate().skip(1) {
                if (substep + 1) % self.schedule.bucket_period(bucket) != 0 {
                    continue;
                }
                for key in plan.bucket(bucket) {
                    if let Some(sum) = sums.get_mut(key) {
                        self.apply_balances(*key, sum, dt);
                        sum.fill(0.0);
                    }
                }
                let steps = plan.bucket(bucket).len() as u64;
                self.bucket_steps[bucket] += steps;
                self.tally.coarse_brick_steps += steps;
            }

            let fine_steps = (plan.fine.len() + woken.len()) as u64;
            self.bucket_steps[0] += fine_steps;
            self.tally.fine_brick_steps += fine_steps;
            self.tally.skipped_brick_steps += plan.asleep.saturating_sub(woken.len()) as u64;
        }

        TiledInterval3D {
            fine: plan.fine.len(),
            coarse: plan.buckets().skip(1).map(<[_]>::len).sum(),
            asleep: plan.asleep,
            woken: woken.len(),
        }
    }

    /// Builds a padded field per active brick and publishes border fluxes.
    fn build_fluxes(&self, plan: &Plan3, woken: &BTreeSet<Key3>) -> BuiltFluxes3 {
        let side = self.brick_side;
        let mut by_brick = BTreeMap::new();
        let mut exchange = FaceExchange3::new(&self.grid, self.state_bounds);
        for key in plan.buckets().flatten().chain(woken.iter()) {
            let brick = &self.bricks[self.index[key]];
            let padded = self.gather(brick);
            let fluxes = face_fluxes3d_with_inlets(
                &padded,
                &brick.model,
                &brick.inlets(&self.grid, self.state_bounds),
            );
            for lz in 0..side {
                for ly in 0..side {
                    for face in [HALO, HALO + side] {
                        exchange.publish(
                            brick.x_face([face - HALO, ly, lz]),
                            fluxes.x_at(face, ly + HALO, lz + HALO),
                        );
                    }
                }
            }
            for lz in 0..side {
                for lx in 0..side {
                    for face in [HALO, HALO + side] {
                        exchange.publish(
                            brick.y_face([lx, face - HALO, lz]),
                            fluxes.y_at(lx + HALO, face, lz + HALO),
                        );
                    }
                }
            }
            for ly in 0..side {
                for lx in 0..side {
                    for face in [HALO, HALO + side] {
                        exchange.publish(
                            brick.z_face([lx, ly, face - HALO]),
                            fluxes.z_at(lx + HALO, ly + HALO, face),
                        );
                    }
                }
            }
            by_brick.insert(*key, fluxes);
        }
        BuiltFluxes3 { by_brick, exchange }
    }

    /// Copies the brick and its halo into a padded field.
    fn gather(&self, brick: &Brick3D) -> Scalar3D {
        let mut field = Scalar3D::cell(brick.padded.clone());
        field.set_bounds(Bounds3D::neumann());
        let (width, height, depth) = field.extents();
        let side = brick.side as i64;
        let origin = [
            brick.origin[0] as i64,
            brick.origin[1] as i64,
            brick.origin[2] as i64,
        ];
        let tile = self.space.tile(brick.key);
        for pz in 0..depth {
            for py in 0..height {
                for px in 0..width {
                    let x = origin[0] + px as i64 - HALO as i64;
                    let y = origin[1] + py as i64 - HALO as i64;
                    let z = origin[2] + pz as i64 - HALO as i64;
                    let inside = x >= origin[0]
                        && y >= origin[1]
                        && z >= origin[2]
                        && x < origin[0] + side
                        && y < origin[1] + side
                        && z < origin[2] + side;
                    let value = match tile {
                        Some(tile) if inside => tile.value(
                            (x - origin[0]) as usize,
                            (y - origin[1]) as usize,
                            (z - origin[2]) as usize,
                        ),
                        _ => self.sample(Cell3::new(x, y, z)),
                    };
                    field.set_value(px, py, pz, value);
                }
            }
        }
        field
    }

    /// Value at a global cell, resolving the domain boundary condition.
    fn sample(&self, cell: Cell3) -> f64 {
        let (nx, ny, nz) = (
            self.grid.nx() as i64,
            self.grid.ny() as i64,
            self.grid.nz() as i64,
        );
        let (x, wall_x) = ghost_axis(cell.x, nx, self.state_bounds.left, self.state_bounds.right);
        let (y, wall_y) = ghost_axis(cell.y, ny, self.state_bounds.bottom, self.state_bounds.top);
        let (z, wall_z) = ghost_axis(cell.z, nz, self.state_bounds.back, self.state_bounds.front);
        let mut value = self.space.get(Cell3::new(x, y, z)).unwrap_or(0.0);
        if let Some(wall) = wall_x {
            value = 2.0 * wall - value;
        }
        if let Some(wall) = wall_y {
            value = 2.0 * wall - value;
        }
        if let Some(wall) = wall_z {
            value = 2.0 * wall - value;
        }
        value
    }

    /// Adds the energy that crosses the domain boundary in one substep.
    fn record_boundary(&mut self, exchange: &FaceExchange3, dt: f64) {
        let bounds = self.state_bounds;
        let (dx, dy, dz) = (self.grid.dx(), self.grid.dy(), self.grid.dz());
        let side = self.brick_side;
        let ends = [self.grid.nx(), self.grid.ny(), self.grid.nz()];
        // A periodic axis has no boundary: both its ends are the same faces.
        let open = [bounds.left, bounds.bottom, bounds.back].map(|low| low != Bc::Periodic);
        for brick in &self.bricks {
            for (local, end) in [(0, 0), (side, 1)] {
                let at_end =
                    |axis: usize| open[axis] && brick.origin[axis] + local == end * ends[axis];
                for (a, b) in (0..side).flat_map(|a| (0..side).map(move |b| (a, b))) {
                    let mut record = |face: Face3, area: f64| {
                        let inward = if end == 0 { 1.0 } else { -1.0 };
                        let amount = inward * exchange.rate(face) * area * dt;
                        self.boundary[usize::from(amount < 0.0)].add(amount.abs());
                    };
                    if at_end(0) {
                        record(brick.x_face([local, a, b]), dy * dz);
                    }
                    if at_end(1) {
                        record(brick.y_face([a, local, b]), dx * dz);
                    }
                    if at_end(2) {
                        record(brick.z_face([a, b, local]), dx * dy);
                    }
                }
            }
        }
    }

    /// Largest absolute exchange flux on a sleeping brick's six sides.
    fn border_flux(&self, key: Key3, exchange: &FaceExchange3) -> f64 {
        exchange.max_abs(self.bricks[self.index[&key]].border_faces())
    }

    /// Applies a per-cell flux balance to a brick with time step `dt`.
    fn apply_balances(&mut self, key: Key3, balances: &[f64], dt: f64) {
        let side = self.brick_side;
        let Some(&position) = self.index.get(&key) else {
            return;
        };
        let Some(tile) = self.space.tile_mut(key) else {
            return;
        };
        let capacity = &self.bricks[position].capacity;
        for (slot, (balance, capacity)) in balances.iter().zip(capacity).enumerate() {
            let lx = slot % side;
            let ly = (slot / side) % side;
            let lz = slot / (side * side);
            *tile.value_mut(lx, ly, lz) -= dt * balance / capacity;
        }
    }

    /// Net flux balance of every cell of `brick` for this substep.
    fn balances(
        &self,
        brick: &Brick3D,
        fluxes: &FaceFluxes3D,
        exchange: &FaceExchange3,
    ) -> Vec<f64> {
        let side = self.brick_side;
        let (dx, dy, dz) = (self.grid.dx(), self.grid.dy(), self.grid.dz());
        let mut out = vec![0.0; side * side * side];
        for lz in 0..side {
            for ly in 0..side {
                for lx in 0..side {
                    let east = face_x(fluxes, exchange, brick, lx + 1, ly, lz, side);
                    let west = face_x(fluxes, exchange, brick, lx, ly, lz, side);
                    let north = face_y(fluxes, exchange, brick, lx, ly + 1, lz, side);
                    let south = face_y(fluxes, exchange, brick, lx, ly, lz, side);
                    let front = face_z(fluxes, exchange, brick, lx, ly, lz + 1, side);
                    let back = face_z(fluxes, exchange, brick, lx, ly, lz, side);
                    let flux_x = (east - west) / dx;
                    let flux_y = (north - south) / dy;
                    let flux_z = (front - back) / dz;
                    out[(lz * side + ly) * side + lx] = flux_x + flux_y + flux_z;
                }
            }
        }
        out
    }
}

/// Flux through a brick's x-face, from the exchange buffer when it is shared.
fn face_x(
    fluxes: &FaceFluxes3D,
    exchange: &FaceExchange3,
    brick: &Brick3D,
    local_x: usize,
    local_y: usize,
    local_z: usize,
    side: usize,
) -> f64 {
    if local_x == 0 || local_x == side {
        exchange.rate(brick.x_face([local_x, local_y, local_z]))
    } else {
        fluxes.x_at(local_x + HALO, local_y + HALO, local_z + HALO)
    }
}

/// Flux through a brick's y-face, from the exchange buffer when it is shared.
fn face_y(
    fluxes: &FaceFluxes3D,
    exchange: &FaceExchange3,
    brick: &Brick3D,
    local_x: usize,
    local_y: usize,
    local_z: usize,
    side: usize,
) -> f64 {
    if local_y == 0 || local_y == side {
        exchange.rate(brick.y_face([local_x, local_y, local_z]))
    } else {
        fluxes.y_at(local_x + HALO, local_y + HALO, local_z + HALO)
    }
}

/// Flux through a brick's z-face, from the exchange buffer when it is shared.
fn face_z(
    fluxes: &FaceFluxes3D,
    exchange: &FaceExchange3,
    brick: &Brick3D,
    local_x: usize,
    local_y: usize,
    local_z: usize,
    side: usize,
) -> f64 {
    if local_z == 0 || local_z == side {
        exchange.rate(brick.z_face([local_x, local_y, local_z]))
    } else {
        fluxes.z_at(local_x + HALO, local_y + HALO, local_z + HALO)
    }
}

fn activity_of(
    activity: Activity,
    space: &Space3,
    bricks: &[Brick3D],
    index: &BTreeMap<Key3, usize>,
    key: Key3,
    tile: &Tile3,
    dt: f64,
) -> f64 {
    match activity {
        Activity::MaxGradient => max_gradient(space, key, tile),
        Activity::LocalCfl => match index.get(&key) {
            Some(&position) => bricks[position].max_cfl(dt),
            None => 0.0,
        },
    }
}

/// Level of a cubic brick side, if the store supports it.
fn brick_level(side: usize) -> Option<u8> {
    if side < TILE_SIDE_3D as usize || !side.is_multiple_of(TILE_SIDE_3D as usize) {
        return None;
    }
    let ratio = side / TILE_SIDE_3D as usize;
    if !ratio.is_power_of_two() {
        return None;
    }
    let level = ratio.trailing_zeros() as u8;
    (level <= MAX_LEVEL_3D).then_some(level)
}

/// Builds one brick's padded grid and sliced model.
fn build_brick(
    grid: &Grid3D,
    model: &AdvectionDiffusion3D,
    key: Key3,
    origin: [usize; 3],
    side: usize,
) -> Result<Brick3D, TiledError3D> {
    let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
    let padded_side = side + 2 * HALO;
    let origin_xyz = grid.origin();
    let x0 = origin_xyz[0] + (origin[0] as f64 - HALO as f64) * dx;
    let y0 = origin_xyz[1] + (origin[1] as f64 - HALO as f64) * dy;
    let z0 = origin_xyz[2] + (origin[2] as f64 - HALO as f64) * dz;
    let padded = grid
        .padded_brick([x0, y0, z0], padded_side)
        .map_err(TiledError3D::Grid)?;

    let mut velocity = FaceVector3D::zero(&padded);
    for pz in 0..padded_side {
        for py in 0..padded_side {
            for pf in 0..=padded_side {
                let global_x = origin[0] as isize + pf as isize - HALO as isize;
                let global_y = origin[1] as isize + py as isize - HALO as isize;
                let global_z = origin[2] as isize + pz as isize - HALO as isize;
                velocity.x.set(
                    pf,
                    py,
                    pz,
                    [model.velocity.x.value(global_x, global_y, global_z)],
                );
            }
        }
    }
    for pz in 0..padded_side {
        for pfy in 0..=padded_side {
            for px in 0..padded_side {
                let global_x = origin[0] as isize + px as isize - HALO as isize;
                let global_y = origin[1] as isize + pfy as isize - HALO as isize;
                let global_z = origin[2] as isize + pz as isize - HALO as isize;
                velocity.y.set(
                    px,
                    pfy,
                    pz,
                    [model.velocity.y.value(global_x, global_y, global_z)],
                );
            }
        }
    }
    for pfz in 0..=padded_side {
        for py in 0..padded_side {
            for px in 0..padded_side {
                let global_x = origin[0] as isize + px as isize - HALO as isize;
                let global_y = origin[1] as isize + py as isize - HALO as isize;
                let global_z = origin[2] as isize + pfz as isize - HALO as isize;
                velocity.z.set(
                    px,
                    py,
                    pfz,
                    [model.velocity.z.value(global_x, global_y, global_z)],
                );
            }
        }
    }
    velocity.set_bounds(Bounds3D::neumann());

    let mut diffusivity = Scalar3D::cell(padded.clone());
    let mut capacity = Scalar3D::cell(padded.clone());
    for pz in 0..padded_side {
        for py in 0..padded_side {
            for px in 0..padded_side {
                let global_x = origin[0] as isize + px as isize - HALO as isize;
                let global_y = origin[1] as isize + py as isize - HALO as isize;
                let global_z = origin[2] as isize + pz as isize - HALO as isize;
                diffusivity.set_value(
                    px,
                    py,
                    pz,
                    coefficient_value3d(&model.diffusivity, global_x, global_y, global_z),
                );
                capacity.set_value(
                    px,
                    py,
                    pz,
                    coefficient_value3d(&model.capacity, global_x, global_y, global_z),
                );
            }
        }
    }
    diffusivity.set_bounds(Bounds3D::neumann());
    capacity.set_bounds(Bounds3D::neumann());

    let mut real_capacity = vec![0.0; side * side * side];
    for lz in 0..side {
        for ly in 0..side {
            for lx in 0..side {
                real_capacity[(lz * side + ly) * side + lx] = capacity.value(
                    (lx + HALO) as isize,
                    (ly + HALO) as isize,
                    (lz + HALO) as isize,
                );
            }
        }
    }

    Ok(Brick3D {
        key,
        origin,
        side,
        padded,
        model: AdvectionDiffusion3D {
            velocity,
            diffusivity,
            capacity,
            scheme: AdvectionScheme::Upwind,
            time: model.time,
        },
        capacity: real_capacity,
    })
}

/// Resolves one axis of a ghost coordinate to a stored cell plus a Dirichlet
/// wall, mirroring `Field3D::apply_boundary`.
fn ghost_axis(coordinate: i64, cells: i64, low: Bc, high: Bc) -> (i64, Option<f64>) {
    if coordinate < 0 {
        match low {
            Bc::Neumann => (0, None),
            Bc::Periodic => (coordinate.rem_euclid(cells), None),
            Bc::Dirichlet(wall) => (0, Some(wall)),
        }
    } else if coordinate >= cells {
        match high {
            Bc::Neumann => (cells - 1, None),
            Bc::Periodic => (coordinate.rem_euclid(cells), None),
            Bc::Dirichlet(wall) => (cells - 1, Some(wall)),
        }
    } else {
        (coordinate, None)
    }
}
