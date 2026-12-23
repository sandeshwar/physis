//! The compartment Gillespie solver and its hybrid seam.

use std::collections::HashMap;

use physis_space::{Cell, Key, Space};

use crate::network::{NetworkError, ReactionNetwork};
use crate::rng::Rng;
use crate::sampling::exponential;

use super::fenwick::Fenwick;

/// The four von Neumann neighbour directions, in the order the hop channels are
/// laid out: `+x, -x, +y, -y`.
const DIRECTIONS: [(i64, i64); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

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
        if !(self.spacing.is_finite() && self.spacing > 0.0) {
            return Err(SpatialError::InvalidGrid("spacing must be positive"));
        }
        if !(self.section.is_finite() && self.section > 0.0) {
            return Err(SpatialError::InvalidGrid("section must be positive"));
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
            .then_some(cell.y as usize * self.cells_x + cell.x as usize)
    }

    /// Per-species hopping rate constant `Dₛ · A / h²`, in `m³/s`.
    ///
    /// Multiplying by a cell concentration gives the `1/s` propensity of one
    /// face; on molecule counts it is `Dₛ · m / h²`.
    pub fn hop_rates(&self, species: usize) -> Result<Vec<f64>, SpatialError> {
        match &self.diffusivity {
            Diffusivity::Uniform(d) => Ok(vec![
                *d * self.section / (self.spacing * self.spacing);
                species
            ]),
            Diffusivity::PerSpecies(values) if values.len() == species => Ok(values
                .iter()
                .map(|d| d * self.section / (self.spacing * self.spacing))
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

    /// Largest step stable for the explicit continuum flux, `h² / (2·max D)`.
    #[must_use]
    pub fn max_stable_dt(&self) -> f64 {
        let values = match &self.diffusivity {
            Diffusivity::Uniform(d) => std::slice::from_ref(d),
            Diffusivity::PerSpecies(values) => values,
        };
        let max = values.iter().copied().fold(0.0_f64, f64::max);
        if max > 0.0 {
            self.spacing * self.spacing / (2.0 * max)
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
            Self::ShapeMismatch { species, found } => {
                write!(f, "count vector has length {found}, expected {species}")
            }
            Self::InvalidTime(time) => write!(f, "time step {time} must be finite and positive"),
            Self::InvalidThreshold(threshold) => {
                write!(f, "hybrid threshold {threshold} must be at least 1")
            }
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
        let species = self.net.species_count();
        if counts.len() != species {
            return Err(SpatialError::ShapeMismatch {
                species,
                found: counts.len(),
            });
        }
        self.check_cell(cell)?;
        let slot = self.ensure_slot(cell)?;
        self.slots[slot].counts.copy_from_slice(counts);
        self.slots[slot].total = counts.iter().sum();
        self.sync()
    }

    /// Sets the same molecule counts in every cell of `cells`, syncing once.
    pub fn seed_cells(&mut self, cells: &[Cell], counts: &[u64]) -> Result<(), SpatialError> {
        let species = self.net.species_count();
        if counts.len() != species {
            return Err(SpatialError::ShapeMismatch {
                species,
                found: counts.len(),
            });
        }
        for &cell in cells {
            self.check_cell(cell)?;
            let slot = self.ensure_slot(cell)?;
            self.slots[slot].counts.copy_from_slice(counts);
            self.slots[slot].total = counts.iter().sum();
        }
        self.sync()
    }

    /// Holds `cell` fixed at its current counts.
    ///
    /// A pinned cell never reacts and its counts never change: stochastic hops
    /// out of it are emitted from the fixed reservoir, hops into it are
    /// absorbed, and a continuum edge touching it only moves the other side.
    /// This gives a Dirichlet boundary for a fixed source plane.
    pub fn pin(&mut self, cell: Cell) -> Result<(), SpatialError> {
        self.check_cell(cell)?;
        let slot = self.ensure_slot(cell)?;
        self.slots[slot].pinned = true;
        self.sync()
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

    /// Advances one step of size `dt` and reports what happened.
    pub fn step(&mut self, dt: f64) -> Result<SpatialStep, SpatialError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SpatialError::InvalidTime(dt));
        }
        let species = self.net.species_count();
        let reactions = self.net.reactions().len();
        let start = self.time;
        let end = start + dt;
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

        if continuum_cells > 0 {
            let max_dt = self.grid.max_stable_dt();
            if dt > max_dt {
                return Err(SpatialError::CflViolated { dt, max_dt });
            }
            let mut touched = Vec::new();
            self.flush_all(start);
            self.advance_continuum(dt, &mut continuum_by_reaction, &mut touched)?;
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
            } else {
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
        })
    }

    /// Advances to `t_end` in steps no larger than `dt`.
    pub fn run(&mut self, t_end: f64, dt: f64) -> Result<SpatialRunReport, SpatialError> {
        if !(t_end.is_finite() && t_end > self.time) {
            return Err(SpatialError::InvalidTime(t_end));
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
        self.net.reactions().len() + 4 * self.net.species_count()
    }

    fn is_stochastic(&self, total: u64) -> bool {
        self.threshold.is_none_or(|threshold| total < threshold)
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
        let mut values = vec![0.0; slots * channels];
        let mut scratch = vec![0.0; channels];
        for (slot, block) in values.chunks_mut(channels).enumerate() {
            self.slot_values(slot, &mut scratch)?;
            block.copy_from_slice(&scratch);
        }
        self.tree = Fenwick::from_slice(&values);
        self.propensities = values;
        self.scratch = scratch;
        self.reaction_residual = vec![0.0; slots * self.net.reactions().len()];
        self.edge_residual = vec![0.0; slots * 2 * species];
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

    /// Deterministic update of the continuum cells and of every edge that
    /// touches one.
    fn advance_continuum(
        &mut self,
        dt: f64,
        firings: &mut [u64],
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
                let mut fired = residual.floor().max(0.0) as u64;
                let reaction = &self.net.reactions()[index];
                for &(kind, delta) in reaction.net() {
                    if delta < 0 {
                        fired = fired.min(self.slots[slot].counts[kind] / delta.unsigned_abs());
                    }
                }
                *residual -= fired as f64;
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

        // Residual-carrying rounded flux on every edge touching a continuum
        // cell, exactly as `HybridBridge` treats its non-stochastic edges. A
        // pinned endpoint keeps its count and only the other side moves.
        let spacing = self.grid.spacing();
        let area = self.grid.section();
        for slot in 0..self.slots.len() {
            for axis in 0..2 {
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
                    let residual = &mut self.edge_residual[(slot * 2 + axis) * species + kind];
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
    fn hop_propensity_is_diffusivity_area_over_spacing_squared() {
        // D = 0.5, A = 2, h = 1: D A / h² = 1 per unit concentration, so a cell
        // holding 10 molecules with volume 2 has 5/s on its single interior face.
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid::uniform(2, 1, 1.0, 2.0, 0.5).unwrap();
        let mut solver = SpatialSsa::new(net, grid, 1).unwrap();
        solver.seed(Cell::new(0, 0), &[10]).unwrap();
        let channels = solver.channels_per_slot();
        let slot = solver.index[&Cell::new(0, 0)];
        let directions = &solver.neighbours[slot];
        assert!(directions[0].is_some(), "+x face must exist");
        assert!(directions[1].is_none(), "-x face is outside the domain");
        assert_eq!(solver.propensities[slot * channels], 5.0);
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
}
