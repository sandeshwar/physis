//! The compartment Gillespie solver and its hybrid seam.

use std::collections::HashMap;

use physis_space::{Cell, Key, Space};

use crate::bridge::Wall;
use crate::network::{NetworkError, ReactionNetwork};
use crate::rng::Rng;
use crate::sampling::exponential;

use super::fenwick::Fenwick;

/// The four von Neumann neighbour directions, in the order the hop channels are
/// laid out: `+x, -x, +y, -y`.
const DIRECTIONS: [(i64, i64); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// A domain edge that can carry a permeable wall.
///
/// The wall sits on the outer face of every boundary cell on that edge, so
/// [`WallSide::Left`] is the −x face of column `x = 0`, [`WallSide::Right`] the
/// +x face of the last column, and likewise for bottom (−y) and top (+y).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WallSide {
    /// The −x edge, `x = 0`.
    Left,
    /// The +x edge, `x = cells_x − 1`.
    Right,
    /// The −y edge, `y = 0`.
    Bottom,
    /// The +y edge, `y = cells_y − 1`.
    Top,
}

impl WallSide {
    /// Every side, in index order.
    const ALL: [Self; 4] = [Self::Left, Self::Right, Self::Bottom, Self::Top];

    /// The side at index `0..4` of [`Self::ALL`].
    fn from_index(index: usize) -> Self {
        Self::ALL[index]
    }

    /// This side's index in [`Self::ALL`].
    fn index(self) -> usize {
        match self {
            Self::Left => 0,
            Self::Right => 1,
            Self::Bottom => 2,
            Self::Top => 3,
        }
    }

    /// Whether `cell` lies on this edge of the domain, i.e. whether it owns a
    /// face on this side.
    fn owns_face(self, cell: Cell, grid: &SpatialGrid) -> bool {
        match self {
            Self::Left => cell.x == 0,
            Self::Right => cell.x as usize + 1 == grid.cells_x(),
            Self::Bottom => cell.y == 0,
            Self::Top => cell.y as usize + 1 == grid.cells_y(),
        }
    }

    /// Whether two sides share at least one corner cell, i.e. whether they
    /// would both claim a face of the same cell. Only opposite sides of the
    /// same axis avoid each other, and even they coincide on a one-cell-wide
    /// grid.
    fn cells_overlap(self, other: Self, grid: &SpatialGrid) -> bool {
        match (self, other) {
            (Self::Left, Self::Right) | (Self::Right, Self::Left) => grid.cells_x() == 1,
            (Self::Bottom, Self::Top) | (Self::Top, Self::Bottom) => grid.cells_y() == 1,
            _ => true,
        }
    }
}

/// Diffusivity of every species, `m²/s`.
#[derive(Debug, Clone, PartialEq)]
pub enum Diffusivity {
    /// One value for every species.
    Uniform(f64),
    /// One value per species, in network declaration order.
    PerSpecies(Vec<f64>),
}

/// Cell geometry and transport parameters for a 2D compartment lattice.
///
/// Cells are `spacing × spacing` squares with a constant cross-section
/// `section` into the third dimension, so a cell volume is
/// `spacing · section`. Diffusion through each of the four faces is the
/// lattice form of `D ∇²m`: a molecule hops at `D / spacing²` per second.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialGrid {
    cells_x: usize,
    cells_y: usize,
    spacing: f64,
    section: f64,
    diffusivity: Diffusivity,
}

impl SpatialGrid {
    /// Builds a grid from a diffusivity description.
    pub fn new(
        cells_x: usize,
        cells_y: usize,
        spacing: f64,
        section: f64,
        diffusivity: Diffusivity,
    ) -> Result<Self, SpatialError> {
        let grid = Self {
            cells_x,
            cells_y,
            spacing,
            section,
            diffusivity,
        };
        grid.validate()?;
        Ok(grid)
    }

    /// Builds a grid on which every species has the same diffusivity.
    pub fn uniform(
        cells_x: usize,
        cells_y: usize,
        spacing: f64,
        section: f64,
        diffusivity: f64,
    ) -> Result<Self, SpatialError> {
        Self::new(
            cells_x,
            cells_y,
            spacing,
            section,
            Diffusivity::Uniform(diffusivity),
        )
    }

    fn validate(&self) -> Result<(), SpatialError> {
        if self.cells_x == 0 || self.cells_y == 0 {
            return Err(SpatialError::InvalidGrid("at least one cell is required"));
        }
        if self.cells_x.checked_mul(self.cells_y).is_none()
            || [self.cells_x, self.cells_y]
                .into_iter()
                .any(|n| i64::try_from(n).is_err())
        {
            return Err(SpatialError::InvalidGrid(
                "grid dimensions exceed the cell index range",
            ));
        }
        if !(self.spacing.is_finite() && self.spacing > 0.0) {
            return Err(SpatialError::InvalidGrid("spacing must be positive"));
        }
        if !(self.section.is_finite() && self.section > 0.0) {
            return Err(SpatialError::InvalidGrid("section must be positive"));
        }
        if !(self.cell_volume().is_finite() && self.cell_volume() > 0.0) {
            return Err(SpatialError::InvalidGrid(
                "cell volume must be finite and positive",
            ));
        }
        let values = match &self.diffusivity {
            Diffusivity::Uniform(d) => std::slice::from_ref(d),
            Diffusivity::PerSpecies(values) => values,
        };
        if values.is_empty() || values.iter().any(|d| !(d.is_finite() && *d >= 0.0)) {
            return Err(SpatialError::InvalidGrid(
                "diffusivity must be finite and non-negative",
            ));
        }
        Ok(())
    }

    /// Cells along `x`.
    #[must_use]
    pub fn cells_x(&self) -> usize {
        self.cells_x
    }

    /// Cells along `y`.
    #[must_use]
    pub fn cells_y(&self) -> usize {
        self.cells_y
    }

    /// Total number of cells.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cells_x * self.cells_y
    }

    /// Cell width, `m`.
    #[must_use]
    pub fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Cell cross-section, `m²`.
    #[must_use]
    pub fn section(&self) -> f64 {
        self.section
    }

    /// Volume of one cell, `m³`.
    #[must_use]
    pub fn cell_volume(&self) -> f64 {
        self.spacing * self.section
    }

    /// Whether `cell` lies inside the domain.
    #[must_use]
    pub fn contains(&self, cell: Cell) -> bool {
        cell.x >= 0
            && cell.y >= 0
            && (cell.x as u64) < self.cells_x as u64
            && (cell.y as u64) < self.cells_y as u64
    }

    /// Cell at a row-major index.
    #[must_use]
    pub fn cell_of(&self, index: usize) -> Cell {
        Cell::new((index % self.cells_x) as i64, (index / self.cells_x) as i64)
    }

    /// Row-major index of `cell`, if it is inside the domain.
    #[must_use]
    pub fn index_of(&self, cell: Cell) -> Option<usize> {
        self.contains(cell)
            .then(|| cell.y as usize * self.cells_x + cell.x as usize)
    }

    /// Per-species hopping rate constant `Dₛ · A / h`, in `m³/s`.
    ///
    /// Multiplying by a cell concentration gives the `1/s` propensity of one
    /// face; on molecule counts it is `Dₛ · m / h²`.
    pub fn hop_rates(&self, species: usize) -> Result<Vec<f64>, SpatialError> {
        match &self.diffusivity {
            Diffusivity::Uniform(d) => Ok(vec![*d * self.section / self.spacing; species]),
            Diffusivity::PerSpecies(values) if values.len() == species => Ok(values
                .iter()
                .map(|d| d * self.section / self.spacing)
                .collect()),
            Diffusivity::PerSpecies(values) => Err(SpatialError::DiffusivityLength {
                species,
                found: values.len(),
            }),
        }
    }

    /// Per-species diffusivity, `m²/s`.
    pub fn diffusivities(&self, species: usize) -> Result<Vec<f64>, SpatialError> {
        match &self.diffusivity {
            Diffusivity::Uniform(d) => Ok(vec![*d; species]),
            Diffusivity::PerSpecies(values) if values.len() == species => Ok(values.clone()),
            Diffusivity::PerSpecies(values) => Err(SpatialError::DiffusivityLength {
                species,
                found: values.len(),
            }),
        }
    }

    /// Largest step stable for the explicit continuum flux, `h² / (4·max D)`.
    #[must_use]
    pub fn max_stable_dt(&self) -> f64 {
        let values = match &self.diffusivity {
            Diffusivity::Uniform(d) => std::slice::from_ref(d),
            Diffusivity::PerSpecies(values) => values,
        };
        let max = values.iter().copied().fold(0.0_f64, f64::max);
        if max > 0.0 {
            self.spacing * self.spacing / (4.0 * max)
        } else {
            f64::INFINITY
        }
    }
}

/// Errors from the spatial solver.
#[derive(Debug, Clone, PartialEq)]
pub enum SpatialError {
    /// The reaction network rejected a state.
    Network(NetworkError),
    /// The tile store rejected an allocation.
    Space(physis_space::SpaceError),
    /// Grid parameters are not usable.
    InvalidGrid(&'static str),
    /// A per-species diffusivity vector does not match the network.
    DiffusivityLength {
        /// Species in the network.
        species: usize,
        /// Diffusivities supplied.
        found: usize,
    },
    /// The cell is outside the domain.
    CellOutOfRange {
        /// The rejected cell.
        cell: Cell,
    },
    /// The initial population does not fit the integer ledger.
    CountOverflow,
    /// A count vector does not match the species count.
    ShapeMismatch {
        /// Species in the network.
        species: usize,
        /// Counts supplied.
        found: usize,
    },
    /// A step size or end time is not a finite positive number.
    InvalidTime(f64),
    /// The hybrid threshold must be at least one molecule.
    InvalidThreshold(u64),
    /// A permeable wall does not match the network or the grid.
    InvalidWall(&'static str),
    /// The network declares no species.
    EmptyNetwork,
    /// A step is too large for the explicit continuum flux.
    CflViolated {
        /// Requested step.
        dt: f64,
        /// Largest stable step.
        max_dt: f64,
    },
}

impl std::fmt::Display for SpatialError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Network(err) => write!(f, "network evaluation failed: {err}"),
            Self::Space(err) => write!(f, "tile store rejected an allocation: {err}"),
            Self::InvalidGrid(why) => write!(f, "invalid grid: {why}"),
            Self::DiffusivityLength { species, found } => write!(
                f,
                "{found} diffusivities supplied for a {species}-species network"
            ),
            Self::CellOutOfRange { cell } => {
                write!(f, "cell ({}, {}) is outside the domain", cell.x, cell.y)
            }
            Self::CountOverflow => write!(f, "the initial molecule count exceeds u64"),
            Self::ShapeMismatch { species, found } => {
                write!(f, "count vector has length {found}, expected {species}")
            }
            Self::InvalidTime(time) => write!(f, "time step {time} must be finite and positive"),
            Self::InvalidThreshold(threshold) => {
                write!(f, "hybrid threshold {threshold} must be at least 1")
            }
            Self::InvalidWall(why) => write!(f, "invalid permeable wall: {why}"),
            Self::EmptyNetwork => write!(f, "the network declares no species"),
            Self::CflViolated { dt, max_dt } => {
                write!(f, "CFL violated: dt={dt:e} > max_dt={max_dt:e}")
            }
        }
    }
}

impl std::error::Error for SpatialError {}

impl From<NetworkError> for SpatialError {
    fn from(err: NetworkError) -> Self {
        Self::Network(err)
    }
}

impl From<physis_space::SpaceError> for SpatialError {
    fn from(err: physis_space::SpaceError) -> Self {
        Self::Space(err)
    }
}

/// One occupied or halo cell.
#[derive(Debug, Clone, PartialEq)]
struct Slot {
    cell: Cell,
    counts: Vec<u64>,
    total: u64,
    pinned: bool,
    /// Time integral of the counts since the last statistics reset.
    integral: Vec<f64>,
    /// Time the integral was last advanced to.
    last: f64,
}

/// What one step did, including the exact molecule totals around it.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialStep {
    /// Simulation time at the start of the step.
    pub start_time: f64,
    /// Simulation time at the end of the step.
    pub end_time: f64,
    /// Cells holding at least one molecule at the start of the step.
    pub active_cells: usize,
    /// Level-0 tiles containing an active cell at the start of the step.
    pub active_tiles: usize,
    /// Active cells below the hybrid threshold (all of them without one).
    pub stochastic_cells: usize,
    /// Active cells at or above the hybrid threshold.
    pub continuum_cells: usize,
    /// Cells that changed side of the hybrid threshold since the last step.
    pub region_flips: usize,
    /// Exact Gillespie reaction events fired, by reaction index.
    pub events_by_reaction: Vec<u64>,
    /// Stochastic diffusion jumps, by species index.
    pub hops_by_species: Vec<u64>,
    /// Integer firings materialised for continuum cells, by reaction index.
    pub continuum_by_reaction: Vec<u64>,
    /// Species totals at the start of the step.
    pub totals_before: Vec<u64>,
    /// Species totals at the end of the step.
    pub totals_after: Vec<u64>,
    /// Molecules that crossed a permeable wall into the domain, by species.
    pub wall_inflow: Vec<u64>,
    /// Molecules that crossed a permeable wall out of the domain, by species.
    pub wall_outflow: Vec<u64>,
}

impl SpatialStep {
    /// Stochastic reaction events fired in this step.
    #[must_use]
    pub fn reaction_events(&self) -> u64 {
        self.events_by_reaction.iter().sum()
    }

    /// Diffusion hops taken in this step.
    #[must_use]
    pub fn hop_events(&self) -> u64 {
        self.hops_by_species.iter().sum()
    }

    /// Integer firings materialised for continuum cells in this step.
    #[must_use]
    pub fn continuum_firings(&self) -> u64 {
        self.continuum_by_reaction.iter().sum()
    }

    /// Molecules that entered through a permeable wall in this step.
    #[must_use]
    pub fn wall_inflow_total(&self) -> u64 {
        self.wall_inflow.iter().sum()
    }

    /// Molecules that left through a permeable wall in this step.
    #[must_use]
    pub fn wall_outflow_total(&self) -> u64 {
        self.wall_outflow.iter().sum()
    }

    /// Signed number of molecules that entered through a permeable wall:
    /// `inflow − outflow`.
    #[must_use]
    pub fn wall_net(&self) -> i64 {
        self.wall_inflow_total() as i64 - self.wall_outflow_total() as i64
    }

    /// Whether the molecule balance is exact for this step:
    /// `after + outflow == before + inflow`, in integers.
    ///
    /// This is the ledger identity of a permeable wall. It holds for networks
    /// that preserve the molecule count; a network that changes it (for example
    /// `A → B + C`) adds its own production term.
    #[must_use]
    pub fn balance_holds(&self) -> bool {
        self.total_molecules_after() + self.wall_outflow_total()
            == self.total_molecules_before() + self.wall_inflow_total()
    }

    /// Whether the total molecule count is unchanged by the step.
    ///
    /// Reactions may convert one species into another, so conservation is
    /// checked on the sum over species, exactly and in integers.
    #[must_use]
    pub fn conserved(&self) -> bool {
        self.total_molecules_before() == self.total_molecules_after()
    }

    /// Total molecules before the step.
    #[must_use]
    pub fn total_molecules_before(&self) -> u64 {
        self.totals_before.iter().sum()
    }

    /// Total molecules after the step.
    #[must_use]
    pub fn total_molecules_after(&self) -> u64 {
        self.totals_after.iter().sum()
    }
}

/// Summary of a run.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialRunReport {
    /// Every step, in order.
    pub steps: Vec<SpatialStep>,
    /// Species totals before the first step.
    pub totals_start: Vec<u64>,
    /// Species totals after the last step.
    pub totals_end: Vec<u64>,
}

impl SpatialRunReport {
    /// Stochastic reaction events over the run.
    #[must_use]
    pub fn reaction_events(&self) -> u64 {
        self.steps.iter().map(SpatialStep::reaction_events).sum()
    }

    /// Diffusion hops over the run.
    #[must_use]
    pub fn hop_events(&self) -> u64 {
        self.steps.iter().map(SpatialStep::hop_events).sum()
    }

    /// Continuum firings over the run.
    #[must_use]
    pub fn continuum_firings(&self) -> u64 {
        self.steps.iter().map(SpatialStep::continuum_firings).sum()
    }

    /// Reaction events over the run, by reaction index.
    #[must_use]
    pub fn events_by_reaction(&self) -> Vec<u64> {
        let mut totals = self
            .steps
            .first()
            .map_or(Vec::new(), |step| vec![0; step.events_by_reaction.len()]);
        for step in &self.steps {
            for (total, count) in totals.iter_mut().zip(&step.events_by_reaction) {
                *total += count;
            }
        }
        totals
    }

    /// Largest number of active cells in any step.
    #[must_use]
    pub fn peak_active_cells(&self) -> usize {
        self.steps
            .iter()
            .map(|step| step.active_cells)
            .max()
            .unwrap_or(0)
    }

    /// Mean number of active cells per step.
    #[must_use]
    pub fn mean_active_cells(&self) -> f64 {
        if self.steps.is_empty() {
            return 0.0;
        }
        let sum: usize = self.steps.iter().map(|step| step.active_cells).sum();
        sum as f64 / self.steps.len() as f64
    }

    /// Mean number of active level-0 tiles per step.
    #[must_use]
    pub fn mean_active_tiles(&self) -> f64 {
        if self.steps.is_empty() {
            return 0.0;
        }
        let sum: usize = self.steps.iter().map(|step| step.active_tiles).sum();
        sum as f64 / self.steps.len() as f64
    }

    /// Region switches across the run.
    #[must_use]
    pub fn region_flips(&self) -> usize {
        self.steps.iter().map(|step| step.region_flips).sum()
    }

    /// Whether every step conserved the total molecule count exactly.
    #[must_use]
    pub fn conserved(&self) -> bool {
        let start: u64 = self.totals_start.iter().sum();
        let end: u64 = self.totals_end.iter().sum();
        start == end && self.steps.iter().all(SpatialStep::conserved)
    }

    /// Molecules that entered through permeable walls over the run, by species.
    #[must_use]
    pub fn wall_inflow(&self) -> Vec<u64> {
        let mut totals = vec![0_u64; self.totals_start.len()];
        for step in &self.steps {
            for (total, count) in totals.iter_mut().zip(&step.wall_inflow) {
                *total += count;
            }
        }
        totals
    }

    /// Molecules that left through permeable walls over the run, by species.
    #[must_use]
    pub fn wall_outflow(&self) -> Vec<u64> {
        let mut totals = vec![0_u64; self.totals_start.len()];
        for step in &self.steps {
            for (total, count) in totals.iter_mut().zip(&step.wall_outflow) {
                *total += count;
            }
        }
        totals
    }

    /// Whether every step's wall ledger balances exactly and the run's totals
    /// close: `end + outflow == start + inflow`, in integers.
    ///
    /// As with [`SpatialStep::balance_holds`], this is the identity for
    /// molecule-count-preserving networks.
    #[must_use]
    pub fn molecule_balance_holds(&self) -> bool {
        if !self.steps.iter().all(SpatialStep::balance_holds) {
            return false;
        }
        let inflow: u64 = self.wall_inflow().iter().sum();
        let outflow: u64 = self.wall_outflow().iter().sum();
        let start: u64 = self.totals_start.iter().sum();
        let end: u64 = self.totals_end.iter().sum();
        end + outflow == start + inflow
    }

    /// Duration the run averaged over, `s`.
    #[must_use]
    pub fn duration(&self) -> f64 {
        match (self.steps.first(), self.steps.last()) {
            (Some(first), Some(last)) => last.end_time - first.start_time,
            _ => 0.0,
        }
    }

    /// Time-averaged signed flux through the permeable walls, per species, in
    /// `molecules / (m² s)` with `face_area` the area of the wetted face.
    ///
    /// Each wall transfer is an integer molecule move, so this is the run's
    /// exact `(inflow − outflow) / (duration · area)` and not an estimate of it.
    #[must_use]
    pub fn mean_wall_flux(&self, face_area: f64) -> Vec<f64> {
        let inflow = self.wall_inflow();
        let outflow = self.wall_outflow();
        let duration = self.duration();
        let scale = if duration > 0.0 && face_area > 0.0 {
            1.0 / (duration * face_area)
        } else {
            0.0
        };
        inflow
            .iter()
            .zip(&outflow)
            .map(|(in_, out)| (*in_ as f64 - *out as f64) * scale)
            .collect()
    }
}

/// Exact compartment Gillespie on sparse spatial tiles.
#[derive(Debug, Clone)]
pub struct SpatialSsa {
    net: ReactionNetwork,
    grid: SpatialGrid,
    space: Space,
    slots: Vec<Slot>,
    index: HashMap<Cell, usize>,
    neighbours: Vec<[Option<usize>; 4]>,
    stochastic: Vec<bool>,
    hop_rates: Vec<f64>,
    diffusivities: Vec<f64>,
    propensities: Vec<f64>,
    tree: Fenwick,
    threshold: Option<u64>,
    rng: Rng,
    time: f64,
    integrated: f64,
    reaction_residual: Vec<f64>,
    edge_residual: Vec<f64>,
    /// Walls by side index, see [`WallSide::ALL`].
    walls: [Option<Wall>; 4],
    /// The side index of the wall owning each slot's outer face, if any.
    slot_walls: Vec<Option<usize>>,
    /// Fractional wall transfer not yet materialised, `[slot][species]`.
    wall_residual: Vec<f64>,
    scratch: Vec<f64>,
}

impl SpatialSsa {
    /// Builds an empty spatial solver.
    pub fn new(net: ReactionNetwork, grid: SpatialGrid, seed: u64) -> Result<Self, SpatialError> {
        Self::build(net, grid, seed, None)
    }

    /// Builds a spatial solver whose cells at or above `threshold` molecules use
    /// the deterministic continuum description from [`crate::bridge`].
    pub fn with_threshold(
        net: ReactionNetwork,
        grid: SpatialGrid,
        seed: u64,
        threshold: u64,
    ) -> Result<Self, SpatialError> {
        if threshold == 0 {
            return Err(SpatialError::InvalidThreshold(threshold));
        }
        Self::build(net, grid, seed, Some(threshold))
    }

    fn build(
        net: ReactionNetwork,
        grid: SpatialGrid,
        seed: u64,
        threshold: Option<u64>,
    ) -> Result<Self, SpatialError> {
        let species = net.species_count();
        if species == 0 {
            return Err(SpatialError::EmptyNetwork);
        }
        let hop_rates = grid.hop_rates(species)?;
        let diffusivities = grid.diffusivities(species)?;
        let space = Space::new(1)?;
        Ok(Self {
            net,
            grid,
            space,
            slots: Vec::new(),
            index: HashMap::new(),
            neighbours: Vec::new(),
            stochastic: Vec::new(),
            hop_rates,
            diffusivities,
            propensities: Vec::new(),
            tree: Fenwick::new(0),
            threshold,
            rng: Rng::from_seed(seed),
            time: 0.0,
            integrated: 0.0,
            reaction_residual: Vec::new(),
            edge_residual: Vec::new(),
            walls: [None, None, None, None],
            slot_walls: Vec::new(),
            wall_residual: Vec::new(),
            scratch: Vec::new(),
        })
    }

    /// The network.
    #[must_use]
    pub fn network(&self) -> &ReactionNetwork {
        &self.net
    }

    /// The grid.
    #[must_use]
    pub fn grid(&self) -> &SpatialGrid {
        &self.grid
    }

    /// The sparse tile store backing the occupancy.
    #[must_use]
    pub fn space(&self) -> &Space {
        &self.space
    }

    /// Simulation time reached.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Sets the molecule counts of `cell`, allocating its tile and halo.
    pub fn seed(&mut self, cell: Cell, counts: &[u64]) -> Result<(), SpatialError> {
        self.seed_cells(&[cell], counts)
    }

    fn seed_total(&self, counts: &[u64]) -> Result<u64, SpatialError> {
        let species = self.net.species_count();
        if counts.len() != species {
            return Err(SpatialError::ShapeMismatch {
                species,
                found: counts.len(),
            });
        }
        counts
            .iter()
            .try_fold(0u64, |sum, &count| sum.checked_add(count))
            .ok_or(SpatialError::CountOverflow)
    }

    fn write_seed(&mut self, cell: Cell, counts: &[u64], total: u64) -> Result<(), SpatialError> {
        let slot = self.ensure_slot(cell)?;
        self.slots[slot].counts.copy_from_slice(counts);
        self.slots[slot].total = total;
        Ok(())
    }

    /// Sets the same molecule counts in every cell of `cells`, syncing once.
    pub fn seed_cells(&mut self, cells: &[Cell], counts: &[u64]) -> Result<(), SpatialError> {
        let total = self.seed_total(counts)?;
        for &cell in cells {
            self.check_cell(cell)?;
        }
        if !crate::spatial::population_fits(
            self.slots.iter().map(|slot| (slot.cell, slot.total)),
            cells,
            total,
        ) {
            return Err(SpatialError::CountOverflow);
        }
        for &cell in cells {
            self.write_seed(cell, counts, total)?;
        }
        self.sync()
    }

    /// Holds `cell` fixed at its current counts.
    ///
    /// A pinned cell never reacts and its counts never change: stochastic hops
    /// out of it are emitted from the fixed reservoir, hops into it are
    /// absorbed, and a continuum edge touching it only moves the other side.
    /// This gives a Dirichlet boundary for a fixed source plane — the
    /// `p → ∞` limit of [`Self::set_wall`]. A pinned cell ignores any wall on
    /// its outer face.
    pub fn pin(&mut self, cell: Cell) -> Result<(), SpatialError> {
        self.check_cell(cell)?;
        let slot = self.ensure_slot(cell)?;
        self.slots[slot].pinned = true;
        self.sync()
    }

    /// Attaches a permeable wall to the outer face of every cell on `side`.
    ///
    /// Blueprint 5.4's `couple CapillaryWall` gives the net rate through the
    /// wetted face `A` of a boundary cell as
    ///
    /// ```text
    /// p_s · A · (c_outside,s − c_inside,s)     molecules / s
    /// ```
    ///
    /// with `c_inside = n / V` the cell's own count concentration and
    /// `c_outside` the reservoir outside the wall (see [`Wall::flux`], the same
    /// law the 1D [`crate::bridge::ContinuumBridge`] uses). The signed rate is
    /// split into two non-negative channels, `p·A·c_outside` inward and
    /// `p·A·n/V` outward ([`Wall::split_flux`]), so a stochastic cell samples
    /// both directions exactly as Gillespie events and a continuum cell
    /// materialises them through a carried fractional residual. Every transfer
    /// moves whole molecules across the face and is counted in
    /// [`SpatialStep::wall_inflow`] / [`SpatialStep::wall_outflow`], so
    /// `after + outflow == before + inflow` holds in integers.
    ///
    /// Setting a side again replaces its wall. [`Wall::Sealed`] removes it.
    /// Walls on different sides may not share a boundary cell.
    pub fn set_wall(&mut self, side: WallSide, wall: Wall) -> Result<(), SpatialError> {
        let species = self.net.species_count();
        if let Err(err) = wall.validate(species) {
            return Err(SpatialError::InvalidWall(match err {
                crate::bridge::BridgeError::InvalidGrid(why) => why,
                _ => "wall rejected",
            }));
        }
        if !matches!(wall, Wall::Sealed) {
            for (index, existing) in self.walls.iter().enumerate() {
                let other = WallSide::from_index(index);
                if index != side.index()
                    && existing.is_some()
                    && other.cells_overlap(side, &self.grid)
                {
                    return Err(SpatialError::InvalidWall(
                        "walls on two sides that share a boundary cell are ambiguous",
                    ));
                }
            }
        }
        // An unoccupied boundary cell still has an inward channel. Walk
        // just the source face, keeping the rest of the domain sparse.
        if (0..species).any(|kind| wall.split_flux(kind, 0.0).0 > 0.0) {
            let [mut x, mut y] = [0..self.grid.cells_x(), 0..self.grid.cells_y()];
            match side {
                WallSide::Left => x = 0..1,
                WallSide::Right => x.start = x.end - 1,
                WallSide::Bottom => y = 0..1,
                WallSide::Top => y.start = y.end - 1,
            }
            for j in y {
                for i in x.clone() {
                    self.ensure_slot(Cell::new(i as i64, j as i64))?;
                }
            }
        }
        let replacement = match wall {
            Wall::Sealed => None,
            wall => Some(wall),
        };
        if self.walls[side.index()] == replacement {
            return Ok(());
        }
        // Discard only the old reservoir's unfinished transfer. A change
        // here cannot erase fractions on other walls, reactions or edges.
        for (slot, owner) in self.slot_walls.iter().enumerate() {
            if *owner == Some(side.index()) {
                self.wall_residual[slot * species..(slot + 1) * species].fill(0.0);
            }
        }
        self.walls[side.index()] = replacement;
        self.sync()
    }

    /// The wall on `side`, if one is configured.
    #[must_use]
    pub fn wall(&self, side: WallSide) -> Option<&Wall> {
        self.walls[side.index()].as_ref()
    }

    /// Largest step stable for the explicit continuum wall flux, `h / (2·p_max)`
    /// for the strongest permeability (`p → ∞` never reaches it: sealed and
    /// wall-free configurations return `inf`).
    ///
    /// A wall injects at rate `p·A/V = p/h` into the boundary cell, exactly the
    /// 1D bound [`crate::bridge::ContinuumBridge::max_stable_dt`] applies.
    #[must_use]
    pub fn wall_max_dt(&self) -> f64 {
        let mut max_permeability: f64 = 0.0;
        for wall in self.walls.iter().flatten() {
            if let Wall::Permeable { permeability, .. } = wall {
                for p in permeability {
                    max_permeability = max_permeability.max(*p);
                }
            }
        }
        if max_permeability > 0.0 {
            self.grid.spacing() / (2.0 * max_permeability)
        } else {
            f64::INFINITY
        }
    }

    /// Counts of `cell`, if it exists in the store.
    #[must_use]
    pub fn counts(&self, cell: Cell) -> Option<&[u64]> {
        self.index
            .get(&cell)
            .map(|&slot| self.slots[slot].counts.as_slice())
    }

    /// Total molecules in `cell`.
    #[must_use]
    pub fn total(&self, cell: Cell) -> u64 {
        self.index
            .get(&cell)
            .map_or(0, |&slot| self.slots[slot].total)
    }

    /// Whether `cell` is pinned.
    #[must_use]
    pub fn is_pinned(&self, cell: Cell) -> bool {
        self.index
            .get(&cell)
            .is_some_and(|&slot| self.slots[slot].pinned)
    }

    /// Number of cells holding at least one molecule.
    #[must_use]
    pub fn occupied_cells(&self) -> usize {
        self.slots.iter().filter(|slot| slot.total > 0).count()
    }

    /// Number of level-0 tiles containing an occupied cell.
    #[must_use]
    pub fn active_tiles(&self) -> usize {
        let mut keys = std::collections::BTreeSet::<Key>::new();
        for slot in &self.slots {
            if slot.total > 0
                && let Ok(key) = self.space.key_of(0, slot.cell)
            {
                keys.insert(key);
            }
        }
        keys.len()
    }

    /// Slots present in the store, occupied or halo.
    #[must_use]
    pub fn allocated_slots(&self) -> usize {
        self.slots.len()
    }

    /// Molecules of every species across the domain.
    #[must_use]
    pub fn species_totals(&self) -> Vec<u64> {
        let species = self.net.species_count();
        let mut totals = vec![0_u64; species];
        for slot in &self.slots {
            for (total, count) in totals.iter_mut().zip(&slot.counts) {
                *total += count;
            }
        }
        totals
    }

    /// Total molecules across every species and cell.
    #[must_use]
    pub fn total_molecules(&self) -> u64 {
        self.species_totals().iter().sum()
    }

    /// Time-averaged counts of `cell` since the last [`Self::reset_statistics`].
    #[must_use]
    pub fn mean_counts(&self, cell: Cell) -> Option<Vec<f64>> {
        let slot = *self.index.get(&cell)?;
        if self.integrated <= 0.0 {
            return Some(vec![0.0; self.net.species_count()]);
        }
        Some(
            self.slots[slot]
                .integral
                .iter()
                .map(|value| value / self.integrated)
                .collect(),
        )
    }

    /// Length of the averaging window.
    #[must_use]
    pub fn averaging_window(&self) -> f64 {
        self.integrated
    }

    /// Restarts the time-averaged statistics at the current state.
    pub fn reset_statistics(&mut self) {
        let now = self.time;
        for slot in &mut self.slots {
            slot.integral.fill(0.0);
            slot.last = now;
        }
        self.integrated = 0.0;
    }

    fn continuum_max_dt(&self) -> f64 {
        let diff_dt = self.grid.max_stable_dt();
        let wall_dt = self.wall_max_dt();
        if diff_dt.is_finite() && wall_dt.is_finite() {
            1.0 / (1.0 / diff_dt + 1.0 / wall_dt)
        } else {
            diff_dt.min(wall_dt)
        }
    }

    /// Advances one step of size `dt` and reports what happened.
    pub fn step(&mut self, dt: f64) -> Result<SpatialStep, SpatialError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SpatialError::InvalidTime(dt));
        }
        let species = self.net.species_count();
        let reactions = self.net.reactions().len();
        let start = self.time;
        let end = start + dt;
        if !end.is_finite() || end <= start {
            return Err(SpatialError::InvalidTime(dt));
        }
        let has_continuum = self
            .slots
            .iter()
            .enumerate()
            .any(|(slot, state)| state.total > 0 && !self.stochastic[slot]);
        if has_continuum {
            let max_dt = self.continuum_max_dt();
            if dt > max_dt {
                return Err(SpatialError::CflViolated { dt, max_dt });
            }
        }
        self.expand_frontier()?;
        let region_flips = if self.threshold.is_some() {
            self.reclassify()?
        } else {
            0
        };
        let totals_before = self.species_totals();
        let active_cells = self.occupied_cells();
        let active_tiles = self.active_tiles();
        let mut events_by_reaction = vec![0_u64; reactions];
        let mut hops_by_species = vec![0_u64; species];
        let mut continuum_by_reaction = vec![0_u64; reactions];
        let mut wall_inflow = vec![0_u64; species];
        let mut wall_outflow = vec![0_u64; species];
        let mut stochastic_cells = 0;
        let mut continuum_cells = 0;
        for (slot, state) in self.slots.iter().enumerate() {
            if state.total == 0 {
                continue;
            }
            if self.stochastic[slot] {
                stochastic_cells += 1;
            } else {
                continuum_cells += 1;
            }
        }

        if continuum_cells > 0 || self.continuum_wall() {
            let max_dt = self.continuum_max_dt();
            if dt > max_dt {
                return Err(SpatialError::CflViolated { dt, max_dt });
            }
            let mut touched = Vec::new();
            self.flush_all(start);
            self.advance_continuum(
                dt,
                &mut continuum_by_reaction,
                &mut wall_inflow,
                &mut wall_outflow,
                &mut touched,
            )?;
            touched.sort_unstable();
            touched.dedup();
            for slot in touched {
                self.refresh_slot(slot)?;
            }
        }

        loop {
            let total = self.tree.total();
            if total <= 0.0 || !total.is_finite() {
                break;
            }
            let wait = exponential(&mut self.rng, total);
            let next = self.time + wait;
            if next >= end || !next.is_finite() {
                break;
            }
            self.time = next;
            let channels = self.channels_per_slot();
            let Some(channel) = self.tree.locate(self.rng.next_f64() * total) else {
                break;
            };
            let slot = channel / channels;
            let offset = channel % channels;
            if offset < reactions {
                self.flush_slot(slot, next);
                self.fire_reaction(slot, offset)?;
                events_by_reaction[offset] += 1;
                self.refresh_slot(slot)?;
            } else if offset < reactions + 4 * species {
                let dir = (offset - reactions) / species;
                let kind = (offset - reactions) % species;
                let Some(target) = self.neighbours[slot][dir] else {
                    break;
                };
                self.flush_slot(slot, next);
                self.flush_slot(target, next);
                self.hop(slot, target, kind);
                hops_by_species[kind] += 1;
                self.refresh_slot(slot)?;
                self.refresh_slot(target)?;
            } else {
                // A boundary-face channel: the inward channel adds one
                // molecule from the reservoir, the outward channel removes one
                // into it.
                let wall = offset - (reactions + 4 * species);
                let kind = wall % species;
                let inward = wall < species;
                if self.propensities[channel] <= 0.0 || !self.propensities[channel].is_finite() {
                    continue;
                }
                self.flush_slot(slot, next);
                let state = &mut self.slots[slot];
                if inward {
                    state.counts[kind] += 1;
                    state.total += 1;
                    wall_inflow[kind] += 1;
                } else if state.counts[kind] > 0 {
                    state.counts[kind] -= 1;
                    state.total -= 1;
                    wall_outflow[kind] += 1;
                }
                self.refresh_slot(slot)?;
            }
        }
        self.time = end;
        self.flush_all(end);
        self.integrated += dt;

        Ok(SpatialStep {
            start_time: start,
            end_time: end,
            active_cells,
            active_tiles,
            stochastic_cells,
            continuum_cells,
            region_flips,
            events_by_reaction,
            hops_by_species,
            continuum_by_reaction,
            totals_before,
            totals_after: self.species_totals(),
            wall_inflow,
            wall_outflow,
        })
    }

    /// Advances to `t_end` in steps no larger than `dt`.
    pub fn run(&mut self, t_end: f64, dt: f64) -> Result<SpatialRunReport, SpatialError> {
        if !(t_end.is_finite() && t_end > self.time) {
            return Err(SpatialError::InvalidTime(t_end));
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(SpatialError::InvalidTime(dt));
        }
        let totals_start = self.species_totals();
        let mut steps = Vec::new();
        while self.time < t_end {
            let step = dt.min(t_end - self.time);
            steps.push(self.step(step)?);
        }
        Ok(SpatialRunReport {
            steps,
            totals_start,
            totals_end: self.species_totals(),
        })
    }

    fn check_cell(&self, cell: Cell) -> Result<(), SpatialError> {
        if self.grid.contains(cell) {
            Ok(())
        } else {
            Err(SpatialError::CellOutOfRange { cell })
        }
    }

    fn channels_per_slot(&self) -> usize {
        self.net.reactions().len() + 4 * self.net.species_count() + self.wall_channels()
    }

    /// Wall channels per slot: an inward and an outward face channel per
    /// species, present only when at least one wall is configured.
    fn wall_channels(&self) -> usize {
        if self.walls.iter().any(Option::is_some) {
            2 * self.net.species_count()
        } else {
            0
        }
    }

    fn is_stochastic(&self, total: u64) -> bool {
        // Threshold one is the continuum limit. An empty slot may receive
        // a macroscopic wall flux before the next reclassification.
        self.threshold
            .is_none_or(|threshold| threshold > 1 && total < threshold)
    }

    fn continuum_wall(&self) -> bool {
        self.threshold == Some(1) && self.wall_channels() > 0
    }

    /// Creates the slot for `cell` if needed, plus a one-cell halo so that every
    /// hop target already has a slot and no allocation can happen mid-step.
    fn ensure_slot(&mut self, cell: Cell) -> Result<usize, SpatialError> {
        if let Some(&slot) = self.index.get(&cell) {
            return Ok(slot);
        }
        let slot = self.push_slot(cell)?;
        for (dx, dy) in DIRECTIONS {
            let neighbour = cell.offset(dx, dy);
            if self.grid.contains(neighbour) && !self.index.contains_key(&neighbour) {
                self.push_slot(neighbour)?;
            }
        }
        Ok(slot)
    }

    fn push_slot(&mut self, cell: Cell) -> Result<usize, SpatialError> {
        let key = self.space.key_of(0, cell)?;
        self.space.alloc(key.level(), key.tile())?;
        let species = self.net.species_count();
        let slot = self.slots.len();
        self.slots.push(Slot {
            cell,
            counts: vec![0; species],
            total: 0,
            pinned: false,
            integral: vec![0.0; species],
            last: self.time,
        });
        self.index.insert(cell, slot);
        Ok(slot)
    }

    /// Rebuilds channel ids, classification, propensities and the Fenwick tree.
    /// Frontier growth only appends slots. Keep the fractions accumulated
    /// by every existing channel and initialise just the new slots.
    fn sync(&mut self) -> Result<(), SpatialError> {
        let species = self.net.species_count();
        let channels = self.channels_per_slot();
        let slots = self.slots.len();
        self.neighbours = self
            .slots
            .iter()
            .map(|state| {
                DIRECTIONS.map(|(dx, dy)| self.index.get(&state.cell.offset(dx, dy)).copied())
            })
            .collect();
        let classification: Vec<bool> = self
            .slots
            .iter()
            .map(|state| self.is_stochastic(state.total))
            .collect();
        self.stochastic = classification;
        self.slot_walls = self
            .slots
            .iter()
            .map(|state| {
                WallSide::ALL.into_iter().position(|side| {
                    self.walls[side.index()].is_some() && side.owns_face(state.cell, &self.grid)
                })
            })
            .collect();
        let mut values = vec![0.0; slots * channels];
        let mut scratch = vec![0.0; channels];
        for (slot, block) in values.chunks_mut(channels).enumerate() {
            self.slot_values(slot, &mut scratch)?;
            block.copy_from_slice(&scratch);
        }
        self.tree = Fenwick::from_slice(&values);
        self.propensities = values;
        self.scratch = scratch;
        self.reaction_residual
            .resize(slots * self.net.reactions().len(), 0.0);
        self.edge_residual.resize(slots * 4 * species, 0.0);
        self.wall_residual.resize(slots * species, 0.0);
        Ok(())
    }

    /// Propensities of every channel owned by `slot`.
    fn slot_values(&self, slot: usize, out: &mut [f64]) -> Result<(), SpatialError> {
        let reactions = self.net.reactions().len();
        let species = self.net.species_count();
        let state = &self.slots[slot];
        let reacts = self.stochastic[slot] && !state.pinned;
        if reacts {
            let propensities = self
                .net
                .propensities(&state.counts, self.grid.cell_volume())?;
            out[..reactions].copy_from_slice(&propensities);
        } else {
            out[..reactions].fill(0.0);
        }
        let volume = self.grid.cell_volume();
        let hops = self.stochastic[slot];
        for (dir, target) in self.neighbours[slot].iter().enumerate() {
            let allows = hops && target.is_some_and(|to| self.stochastic[to]);
            for kind in 0..species {
                out[reactions + dir * species + kind] = if allows {
                    self.hop_rates[kind] * state.counts[kind] as f64 / volume
                } else {
                    0.0
                };
            }
        }
        let wall_base = reactions + 4 * species;
        if out.len() > wall_base {
            out[wall_base..].fill(0.0);
            if let Some(side) = self.slot_walls.get(slot).copied().flatten()
                && hops
                && !state.pinned
            {
                let wall = self.walls[side]
                    .as_ref()
                    .expect("slot_walls only names configured walls");
                let area = self.grid.section();
                for kind in 0..species {
                    let inside = state.counts[kind] as f64 / volume;
                    let (inward, outward) = wall.split_flux(kind, inside);
                    out[wall_base + kind] = inward * area;
                    out[wall_base + species + kind] = outward * area;
                }
            }
        }
        Ok(())
    }

    fn refresh_slot(&mut self, slot: usize) -> Result<(), SpatialError> {
        let channels = self.channels_per_slot();
        let base = slot * channels;
        let mut scratch = std::mem::take(&mut self.scratch);
        self.slot_values(slot, &mut scratch)?;
        for (offset, value) in scratch.iter().enumerate() {
            let channel = base + offset;
            let delta = *value - self.propensities[channel];
            if delta != 0.0 {
                self.propensities[channel] = *value;
                self.tree.add(channel, delta);
            }
        }
        self.scratch = scratch;
        Ok(())
    }

    fn fire_reaction(&mut self, slot: usize, reaction: usize) -> Result<(), SpatialError> {
        self.net
            .apply_event(&mut self.slots[slot].counts, reaction)?;
        self.slots[slot].total = self.slots[slot].counts.iter().sum();
        Ok(())
    }

    /// Moves one molecule, or exchanges with a pinned reservoir/sink.
    fn hop(&mut self, from: usize, to: usize, species: usize) {
        if !self.slots[from].pinned {
            self.slots[from].counts[species] -= 1;
            self.slots[from].total -= 1;
        }
        if !self.slots[to].pinned {
            self.slots[to].counts[species] += 1;
            self.slots[to].total += 1;
        }
    }

    fn flush_slot(&mut self, slot: usize, now: f64) {
        let state = &mut self.slots[slot];
        let dt = now - state.last;
        if dt <= 0.0 {
            return;
        }
        state.last = now;
        if state.total == 0 && !state.pinned {
            return;
        }
        for (average, count) in state.integral.iter_mut().zip(&state.counts) {
            *average += *count as f64 * dt;
        }
    }

    fn flush_all(&mut self, now: f64) {
        for slot in 0..self.slots.len() {
            self.flush_slot(slot, now);
        }
    }

    /// Makes sure every cell one hop and one halo beyond the occupied frontier
    /// has a slot, so no allocation can happen inside the event loop.
    ///
    /// A step can therefore carry a molecule at most two cells, which is
    /// negligible whenever `dt` is short relative to the hopping time `1/γ`;
    /// in exchange the store stays proportional to the occupied region.
    fn expand_frontier(&mut self) -> Result<(), SpatialError> {
        let mut wanted: Vec<Cell> = Vec::new();
        for state in &self.slots {
            if state.total == 0 {
                continue;
            }
            for (dx, dy) in DIRECTIONS {
                let neighbour = state.cell.offset(dx, dy);
                if self.grid.contains(neighbour) && !self.index.contains_key(&neighbour) {
                    wanted.push(neighbour);
                }
            }
        }
        if wanted.is_empty() {
            return Ok(());
        }
        for cell in wanted {
            self.ensure_slot(cell)?;
        }
        self.sync()
    }

    /// Recomputes the stochastic/continuum split and refreshes every channel
    /// when a cell changed side of the threshold.
    fn reclassify(&mut self) -> Result<usize, SpatialError> {
        let mut flips = 0;
        for (slot, state) in self.slots.iter().enumerate() {
            if self.is_stochastic(state.total) != self.stochastic[slot] {
                flips += 1;
            }
        }
        if flips > 0 {
            let classification: Vec<bool> = self
                .slots
                .iter()
                .map(|state| self.is_stochastic(state.total))
                .collect();
            self.stochastic = classification;
            for slot in 0..self.slots.len() {
                self.refresh_slot(slot)?;
            }
        }
        Ok(flips)
    }

    /// Deterministic update of the continuum cells, of every edge that touches
    /// one, and of the wall on a continuum boundary cell.
    fn advance_continuum(
        &mut self,
        dt: f64,
        firings: &mut [u64],
        wall_inflow: &mut [u64],
        wall_outflow: &mut [u64],
        touched: &mut Vec<usize>,
    ) -> Result<(), SpatialError> {
        let species = self.net.species_count();
        let reactions = self.net.reactions().len();
        let volume = self.grid.cell_volume();

        for slot in 0..self.slots.len() {
            if self.slots[slot].total == 0 || self.stochastic[slot] || self.slots[slot].pinned {
                continue;
            }
            let concentrations: Vec<f64> = self.slots[slot]
                .counts
                .iter()
                .map(|count| *count as f64 / volume)
                .collect();
            let rates = self.net.reaction_rates(&concentrations);
            for (index, rate) in rates.iter().enumerate() {
                let residual = &mut self.reaction_residual[slot * reactions + index];
                *residual += volume * rate * dt;
                let reaction = &self.net.reactions()[index];
                let fired =
                    (residual.floor() as u64).min(reaction.firing_limit(&self.slots[slot].counts));
                // Keep rounding remainder only, never inaccessible events.
                *residual = residual.fract();
                if fired == 0 {
                    continue;
                }
                for &(kind, delta) in reaction.net() {
                    if delta >= 0 {
                        self.slots[slot].counts[kind] += delta as u64 * fired;
                    } else {
                        self.slots[slot].counts[kind] -= delta.unsigned_abs() * fired;
                    }
                }
                firings[index] += fired;
                touched.push(slot);
            }
            self.slots[slot].total = self.slots[slot].counts.iter().sum();
        }

        // A wall on a continuum cell moves whole molecules at the net rate
        // `p·A·(c_out − c_in)`, carrying the fractional part so the wall's
        // time-averaged flux is exact and no molecule is invented or lost.
        if self.wall_channels() > 0 {
            let area = self.grid.section();
            for slot in 0..self.slots.len() {
                let Some(side) = self.slot_walls[slot] else {
                    continue;
                };
                if self.stochastic[slot] || self.slots[slot].pinned {
                    continue;
                }
                let wall = self.walls[side]
                    .as_ref()
                    .expect("slot_walls only names configured walls");
                for kind in 0..species {
                    let inside = self.slots[slot].counts[kind] as f64 / volume;
                    let rate = wall.flux(kind, inside) * area;
                    let residual = &mut self.wall_residual[slot * species + kind];
                    *residual += rate * dt;
                    let mut moved = residual.trunc();
                    if moved < 0.0 {
                        moved = -(-moved).min(self.slots[slot].counts[kind] as f64);
                    }
                    *residual -= moved;
                    let moved = moved as i64;
                    if moved == 0 {
                        continue;
                    }
                    let amount = moved.unsigned_abs();
                    if moved > 0 {
                        self.slots[slot].counts[kind] += amount;
                        wall_inflow[kind] += amount;
                    } else {
                        self.slots[slot].counts[kind] -= amount;
                        wall_outflow[kind] += amount;
                    }
                    touched.push(slot);
                }
                self.slots[slot].total = self.slots[slot].counts.iter().sum();
            }
        }

        // Residual-carrying rounded flux on every edge touching a continuum
        // cell, exactly as `HybridBridge` treats its non-stochastic edges. A
        // pinned endpoint keeps its count and only the other side moves.
        //
        // Only the `+x` and `+y` directions are visited so that every interior
        // edge is integrated once: walking the negative directions as well
        // would apply the same diffusive transfer twice.
        let spacing = self.grid.spacing();
        let area = self.grid.section();
        for slot in 0..self.slots.len() {
            for axis in [0, 2] {
                let Some(target) = self.neighbours[slot][axis] else {
                    continue;
                };
                let left_pinned = self.slots[slot].pinned;
                let right_pinned = self.slots[target].pinned;
                if (left_pinned && right_pinned)
                    || (self.stochastic[slot] && self.stochastic[target])
                {
                    continue;
                }
                for kind in 0..species {
                    let source = self.slots[slot].counts[kind];
                    let sink = self.slots[target].counts[kind];
                    if source == 0 && sink == 0 {
                        continue;
                    }
                    let left = source as f64 / volume;
                    let right = sink as f64 / volume;
                    let flux = self.diffusivities[kind] * (left - right) / spacing;
                    let residual = &mut self.edge_residual[(slot * 4 + axis) * species + kind];
                    *residual += flux * area * dt;
                    let mut moved = residual.trunc();
                    if moved > 0.0 {
                        moved = moved.min(source as f64);
                    } else if moved < 0.0 {
                        moved = -(-moved).min(sink as f64);
                    }
                    *residual -= moved;
                    let moved = moved as i64;
                    if moved == 0 {
                        continue;
                    }
                    let amount = moved.unsigned_abs();
                    if moved > 0 {
                        if !left_pinned {
                            self.slots[slot].counts[kind] -= amount;
                        }
                        if !right_pinned {
                            self.slots[target].counts[kind] += amount;
                        }
                    } else {
                        if !right_pinned {
                            self.slots[target].counts[kind] -= amount;
                        }
                        if !left_pinned {
                            self.slots[slot].counts[kind] += amount;
                        }
                    }
                    touched.push(slot);
                    touched.push(target);
                }
            }
        }
        for state in &mut self.slots {
            state.total = state.counts.iter().sum();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{ReactionSpec, reversible_pair};
    use crate::rate::MassAction;

    #[test]
    fn invalid_seeds_leave_the_initial_population_intact() {
        let net = ReactionNetwork::new(["A", "B"]).unwrap();
        let grid = SpatialGrid::uniform(2, 1, 1.0, 1.0, 0.0).unwrap();
        let mut solver = SpatialSsa::new(net, grid, 1).unwrap();
        let origin = Cell::new(0, 0);
        solver.seed(origin, &[1, 2]).unwrap();
        assert!(matches!(
            solver.seed(origin, &[u64::MAX, 1]),
            Err(SpatialError::CountOverflow)
        ));
        assert!(
            solver
                .seed_cells(&[origin, Cell::new(0, -1)], &[3, 4])
                .is_err()
        );
        assert!(matches!(
            solver.seed(Cell::new(1, 0), &[u64::MAX, 0]),
            Err(SpatialError::CountOverflow)
        ));
        assert_eq!(solver.species_totals(), vec![1, 2]);
    }

    #[test]
    fn a_step_must_advance_the_clock() {
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid::uniform(2, 1, 1., 1., 0.).unwrap();
        let mut solver = SpatialSsa::new(net, grid, 1).unwrap();
        assert!(solver.run(1., f64::NAN).is_err());
        solver.step(1.).unwrap();
        assert!(solver.step(1e-30).is_err());

        assert_eq!(solver.time(), 1.);
    }

    #[test]
    fn grid_checks_dimensions_and_ignores_exterior_indices() {
        assert!(SpatialGrid::uniform(4, usize::MAX / 3, 1.0, 1.0, 0.0).is_err());
        assert!(SpatialGrid::uniform(1, 1, 1e200, 1e200, 0.0).is_err());
        let grid = SpatialGrid::uniform(2, 2, 1.0, 1.0, 0.0).unwrap();
        assert_eq!(grid.index_of(Cell::new(0, -1)), None);
    }

    #[test]
    fn hop_propensity_is_diffusivity_over_spacing_squared_per_molecule() {
        // D = 0.5, A = 2, h = 2: D A / h = 0.5 per unit concentration, so a cell
        // holding 10 molecules with volume 4 has 1.25/s on its single interior face.
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid::uniform(2, 1, 2.0, 2.0, 0.5).unwrap();
        let mut solver = SpatialSsa::new(net, grid, 1).unwrap();
        solver.seed(Cell::new(0, 0), &[10]).unwrap();
        let channels = solver.channels_per_slot();
        let slot = solver.index[&Cell::new(0, 0)];
        let directions = &solver.neighbours[slot];
        assert!(directions[0].is_some(), "+x face must exist");
        assert!(directions[1].is_none(), "-x face is outside the domain");
        assert_eq!(solver.propensities[slot * channels], 1.25);
        assert_eq!(solver.propensities[slot * channels + 1], 0.0);
        assert_eq!(solver.propensities[slot * channels + 2], 0.0);
    }

    #[test]
    fn empty_domain_has_no_propensity_and_no_active_cells() {
        let net = reversible_pair(1.0, 0.5).unwrap();
        let grid = SpatialGrid::uniform(6, 6, 1.0, 1.0, 1.0).unwrap();
        let mut solver = SpatialSsa::new(net, grid, 3).unwrap();
        let report = solver.run(4.0, 0.5).unwrap();
        assert_eq!(report.peak_active_cells(), 0);
        assert_eq!(report.reaction_events(), 0);
        assert_eq!(report.hop_events(), 0);
        assert_eq!(solver.allocated_slots(), 0);
    }

    #[test]
    fn hop_moves_one_molecule_and_keeps_totals_integer() {
        let net = reversible_pair(1.0, 0.5).unwrap();
        let grid = SpatialGrid::uniform(4, 1, 1.0, 1.0, 0.25).unwrap();
        let mut solver = SpatialSsa::new(net, grid, 5).unwrap();
        solver.seed(Cell::new(0, 0), &[50, 0]).unwrap();
        let before = solver.total_molecules();
        let report = solver.run(2.0, 0.05).unwrap();
        assert!(report.hop_events() > 0);
        assert_eq!(solver.total_molecules(), before);
        for step in &report.steps {
            assert!(
                step.conserved(),
                "step {:?} lost molecules",
                step.start_time
            );
        }
        // Diffusion only spreads: every cell stays non-negative by construction.
        assert!(solver.species_totals().iter().sum::<u64>() == before);
    }

    #[test]
    fn wall_channels_are_the_two_directions_of_p_area_delta_c() {
        // p = 0.5, A = 1, c_out = 4: inward p·A·c_out = 2/s, outward p·A·c_in
        // with c_in = 2 molecules in a unit-volume cell = 1/s.
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid::uniform(2, 1, 1.0, 1.0, 1.0).unwrap();
        let mut solver = SpatialSsa::new(net, grid, 1).unwrap();
        solver.seed(Cell::new(0, 0), &[2]).unwrap();
        solver
            .set_wall(WallSide::Left, Wall::permeable(1, 4.0, 0.5))
            .unwrap();
        let channels = solver.channels_per_slot();
        let reactions = solver.net.reactions().len();
        let wall_base = reactions + 4;
        let left = solver.index[&Cell::new(0, 0)];
        let right = solver.index[&Cell::new(1, 0)];
        assert_eq!(solver.propensities[left * channels + wall_base], 2.0);
        assert_eq!(solver.propensities[left * channels + wall_base + 1], 1.0);
        // Only the cell that owns the outer face has a wall channel.
        assert_eq!(solver.propensities[right * channels + wall_base], 0.0);
        assert_eq!(solver.propensities[right * channels + wall_base + 1], 0.0);
        assert_eq!(
            solver.wall(WallSide::Left).unwrap().flux(0, 2.0),
            0.5 * (4.0 - 2.0)
        );
        assert!(solver.wall(WallSide::Right).is_none());
    }

    #[test]
    fn wall_rejects_bad_species_counts_and_overlapping_sides() {
        let net = ReactionNetwork::new(["A", "B"]).unwrap();
        let grid = SpatialGrid::uniform(4, 4, 1.0, 1.0, 1.0).unwrap();
        let mut solver = SpatialSsa::new(net, grid, 1).unwrap();
        assert!(matches!(
            solver.set_wall(WallSide::Left, Wall::permeable(1, 1.0, 1.0)),
            Err(SpatialError::InvalidWall(_))
        ));
        solver
            .set_wall(WallSide::Left, Wall::permeable(2, 1.0, 1.0))
            .unwrap();
        assert!(matches!(
            solver.set_wall(WallSide::Bottom, Wall::permeable(2, 1.0, 1.0)),
            Err(SpatialError::InvalidWall(_))
        ));
        solver
            .set_wall(WallSide::Right, Wall::permeable(2, 1.0, 1.0))
            .unwrap();
        solver.set_wall(WallSide::Left, Wall::Sealed).unwrap();
        assert!(solver.wall(WallSide::Left).is_none());
    }

    #[test]
    fn wall_moves_whole_molecules_and_balances_the_ledger() {
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid::uniform(3, 1, 1.0, 1.0, 0.5).unwrap();
        let mut solver = SpatialSsa::new(net, grid, 7).unwrap();
        solver.seed(Cell::new(1, 0), &[40]).unwrap();
        solver
            .set_wall(WallSide::Left, Wall::permeable(1, 200.0, 2.0))
            .unwrap();
        let report = solver.run(4.0, 0.05).unwrap();
        let inflow: u64 = report.wall_inflow().iter().sum();
        let outflow: u64 = report.wall_outflow().iter().sum();
        eprintln!("wall ledger: +{inflow} -{outflow}");
        assert!(inflow > 0 && outflow > 0, "both directions must run");
        assert!(report.steps.iter().all(SpatialStep::balance_holds));
        assert!(report.molecule_balance_holds());
    }

    #[test]
    fn continuum_materialisation_conserves_and_follows_the_rate_law() {
        let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
        net.add_reaction(
            ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(0.5)),
        )
        .unwrap();
        let grid = SpatialGrid::uniform(1, 1, 1.0, 1.0, 0.0).unwrap();
        let mut solver = SpatialSsa::with_threshold(net, grid, 9, 32).unwrap();
        solver.seed(Cell::new(0, 0), &[400, 0]).unwrap();
        let report = solver.run(0.5, 0.01).unwrap();
        assert!(report.continuum_firings() > 0);
        assert!(report.conserved());
        let a = solver.counts(Cell::new(0, 0)).unwrap()[0] as f64;
        let analytic = 400.0 * (-0.25_f64).exp();
        assert!(
            (a - analytic).abs() / analytic < 0.01,
            "continuum A={a} analytic={analytic}"
        );
    }

    #[test]
    fn cfl_uses_2d_bound_and_sync_preserves_residuals() {
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid::uniform(4, 4, 1.0, 1.0, 2.0).unwrap();
        assert!((grid.max_stable_dt() - 1.0 / 8.0).abs() < 1e-15);

        let mut solver = SpatialSsa::with_threshold(net, grid, 1, 1).unwrap();
        solver.seed(Cell::new(0, 0), &[10]).unwrap();
        let slot = solver.index[&Cell::new(0, 0)];
        let edge_idx = slot * 4;
        solver.edge_residual[edge_idx] = 0.75;
        solver.wall_residual[slot] = 0.25;
        // Allocating a new cell calls sync(), which must retain existing residuals.
        solver.ensure_slot(Cell::new(3, 3)).unwrap();
        solver.sync().unwrap();
        assert_eq!(solver.edge_residual[edge_idx], 0.75);
        assert_eq!(solver.wall_residual[slot], 0.25);
    }
}
