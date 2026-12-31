//! The stochastic-to-continuum bridge: 1D diffusion, the capillary-wall
//! permeability condition, and a hybrid solver that switches per cell.
//!
//! ## Continuum side
//!
//! A cell-centred 1D grid of `n` cells, spacing `dx`, cross-section `area`,
//! diffusivity `D`. Concentration vectors are `[cell][species]` and the network
//! is evaluated cell by cell:
//!
//! ```text
//! ∂cᵢ/∂t = D ∂²cᵢ/∂x² + Rᵢ(c)   with   D (cᵢ₊₁ − 2cᵢ + cᵢ₋₁) / dx²
//! ```
//!
//! Time stepping is explicit (RK4) and checked against the diffusive bound
//! `dt ≤ dx² / (2D)`, the wall and the speed of the kinetics at the current
//! state; violating it is an error, not a warning.
//!
//! ## Capillary wall (blueprint 5.4)
//!
//! `couple CapillaryWall { flux(O2)|_M == permeability * (O2_blood - O2_tissue) }`
//! becomes a wall flux in `mol/(m² s)` on the boundary cell, `J = p (c_out − c_in)`,
//! entering the cell as `J / dx` in `mol/(m³ s)`. [`ContinuumBridge::wall_flux`]
//! reports the exact `J` used by the last step.
//!
//! [`Wall::flux`] is the one definition of `J`; the spatial solver's boundary
//! face channel ([`crate::spatial::SpatialSsa::set_wall`]) splits the same flux
//! into its two non-negative directions ([`Wall::split_flux`]) and multiplies by
//! the face area, so the stochastic wall and this deterministic one carry the
//! same law `p·A·(c_out − c_in)` in molecules per second.
//!
//! ## Hybrid switch
//!
//! [`HybridBridge`] keeps an integer molecule count per cell and species. A cell
//! is *stochastic* when its total molecule count is below a threshold and
//! *continuum* otherwise. Reactions in stochastic cells are simulated exactly
//! with the Gillespie method over the step; reactions in continuum cells use the
//! ODE rate, materialised into integer firings through a fractional residual.
//! Diffusion is exact binomial hopping between two stochastic cells and a
//! rounded deterministic flux on every other edge (the residual is carried, so
//! no molecules are created or destroyed). Every update moves an integer number
//! of molecules between two cells, so the total molecule count is conserved
//! exactly across any sequence of region switches.

use crate::kinetics::Kinetics;
use crate::network::{NetworkError, ReactionNetwork};
use crate::rng::Rng;
use crate::sampling::{binomial, exponential};

/// Default molecule-count threshold below which a cell is treated stochastically.
pub const DEFAULT_SWITCH_THRESHOLD: u64 = 64;

/// Errors from the bridge.
#[derive(Debug, Clone, PartialEq)]
pub enum BridgeError {
    /// The network rejected a state.
    Network(NetworkError),
    /// Grid parameters are not usable.
    InvalidGrid(&'static str),
    /// State shape does not match the grid and network.
    ShapeMismatch {
        /// Cells in the grid.
        cells: usize,
        /// Species in the network.
        species: usize,
    },
    /// The requested step violates an explicit stability bound.
    CflViolated {
        /// Requested step.
        dt: f64,
        /// Largest stable step.
        max_dt: f64,
    },
    /// The step ended in a negative or non-finite concentration. The state is
    /// left as it was.
    Unphysical {
        /// Requested step.
        dt: f64,
    },
}

impl std::fmt::Display for BridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Network(err) => write!(f, "network evaluation failed: {err}"),
            Self::InvalidGrid(why) => write!(f, "invalid grid: {why}"),
            Self::ShapeMismatch { cells, species } => {
                write!(
                    f,
                    "state shape does not match {cells} cells x {species} species"
                )
            }
            Self::CflViolated { dt, max_dt } => {
                write!(f, "CFL violated: dt={dt:e} > max_dt={max_dt:e}")
            }
            Self::Unphysical { dt } => write!(
                f,
                "a step of {dt:e} s gives a negative or non-finite concentration; take a smaller one"
            ),
        }
    }
}

impl std::error::Error for BridgeError {}

impl From<NetworkError> for BridgeError {
    fn from(err: NetworkError) -> Self {
        Self::Network(err)
    }
}

/// Which wall of the 1D domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Cell `0`.
    Left,
    /// Last cell.
    Right,
}

impl Side {
    fn index(self, cells: usize) -> usize {
        match self {
            Self::Left => 0,
            Self::Right => cells - 1,
        }
    }
}

/// Boundary condition on one wall.
///
/// The permeable variant is blueprint 5.4's `CapillaryWall`, and
/// [`Wall::flux`] / [`Wall::split_flux`] are the single definition of the wall
/// law that both this 1D solver and the spatial solver's boundary-face channel
/// use.
#[derive(Debug, Clone, PartialEq)]
pub enum Wall {
    /// Zero flux: nothing crosses.
    Sealed,
    /// Permeability-driven flux `p (outside − inside)` for every species,
    /// blueprint 5.4's `CapillaryWall`.
    Permeable {
        /// Reservoir concentration outside the wall, per species, `mol/m³`.
        outside: Vec<f64>,
        /// Wall permeability per species, `m/s`.
        permeability: Vec<f64>,
    },
}

impl Wall {
    /// Permeable wall with one outside concentration and one permeability for
    /// all species.
    #[must_use]
    pub fn permeable(species: usize, outside: f64, permeability: f64) -> Self {
        Self::Permeable {
            outside: vec![outside; species],
            permeability: vec![permeability; species],
        }
    }

    /// Checks that a permeable wall is usable for a network of `species`
    /// species: one finite, non-negative outside concentration and permeability
    /// per species.
    pub fn validate(&self, species: usize) -> Result<(), BridgeError> {
        if let Self::Permeable {
            outside,
            permeability,
        } = self
        {
            let ok = outside.len() == species
                && permeability.len() == species
                && outside.iter().all(|c| c.is_finite() && *c >= 0.0)
                && permeability.iter().all(|p| p.is_finite() && *p >= 0.0);
            if !ok {
                return Err(BridgeError::InvalidGrid(
                    "wall vectors must match the species count and be non-negative",
                ));
            }
        }
        Ok(())
    }

    /// Net inward flux `J = p (outside − inside)` for one species, in
    /// `mol/(m² s)`.
    ///
    /// A positive value carries material into the domain. This is blueprint
    /// 5.4's `flux(O2)|_M == permeability * (O2_blood|_M − O2_tissue|_M)`,
    /// signed so that inflow is positive.
    #[must_use]
    pub fn flux(&self, species: usize, inside: f64) -> f64 {
        match self {
            Self::Sealed => 0.0,
            Self::Permeable {
                outside,
                permeability,
            } => permeability[species] * (outside[species] - inside),
        }
    }

    /// The wall as a cell-centre value sees it, in series with the half-cell
    /// diffusive conductance `conductance(species) = 2 D / dx`.
    ///
    /// Its permeabilities are `g p / (g + p)`, so [`Self::flux`] and
    /// [`Self::split_flux`] at the cell value give [`Self::face_flux`].
    #[must_use]
    pub fn behind_half_cell(&self, conductance: impl Fn(usize) -> f64) -> Self {
        match self {
            Self::Sealed => Self::Sealed,
            Self::Permeable {
                outside,
                permeability,
            } => Self::Permeable {
                outside: outside.clone(),
                permeability: permeability
                    .iter()
                    .enumerate()
                    .map(|(species, &p)| {
                        let g = conductance(species);
                        if p == 0.0 || g == 0.0 {
                            0.0
                        } else {
                            1.0 / (1.0 / g + 1.0 / p)
                        }
                    })
                    .collect(),
            },
        }
    }

    /// The two non-negative directional fluxes whose difference is
    /// [`Self::flux`], in `mol/(m² s)`: `(p·outside, p·inside)`.
    ///
    /// Splitting the signed flux this way makes each direction a first-order
    /// channel whose rate depends on one side only, so a stochastic wall can
    /// sample both directions exactly instead of clamping a signed rate.
    #[must_use]
    pub fn split_flux(&self, species: usize, inside: f64) -> (f64, f64) {
        match self {
            Self::Sealed => (0.0, 0.0),
            Self::Permeable {
                outside,
                permeability,
            } => (
                permeability[species] * outside[species],
                permeability[species] * inside,
            ),
        }
    }

    /// Net inward flux through a wall face whose inner side is separated from
    /// the cell centre by the half-cell diffusive conductance
    /// `cell_conductance = 2 D / dx`, in `mol/(m² s)`.
    ///
    /// The wall law [`Self::flux`] is in series with the half-cell conductance,
    /// so the flux-continuous face concentration is
    /// `(g·inside + p·outside) / (g + p)` and [`Self::flux`] evaluated there
    /// gives `J`. As `p → ∞` this reduces to the fixed-concentration face
    /// condition `g (outside − inside)`; as `p → 0` it is a sealed wall.
    #[must_use]
    pub fn face_flux(&self, species: usize, inside: f64, cell_conductance: f64) -> f64 {
        match self {
            Self::Sealed => 0.0,
            Self::Permeable {
                outside,
                permeability,
            } => {
                let p = permeability[species];
                if p == 0.0 {
                    return 0.0;
                }
                if p.is_infinite() {
                    return cell_conductance * (outside[species] - inside);
                }
                let face =
                    (cell_conductance * inside + p * outside[species]) / (cell_conductance + p);
                self.flux(species, face)
            }
        }
    }
}

/// 1D cell geometry and transport parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid1D {
    /// Number of cells, at least one.
    pub cells: usize,
    /// Cell width, `m`.
    pub dx: f64,
    /// Cross-sectional area, `m²`.
    pub area: f64,
    /// Diffusivity, `m²/s`.
    pub diffusivity: f64,
}

impl Grid1D {
    /// Builds a grid, validating the parameters.
    pub fn new(cells: usize, dx: f64, area: f64, diffusivity: f64) -> Result<Self, BridgeError> {
        let grid = Self {
            cells,
            dx,
            area,
            diffusivity,
        };
        grid.validate()?;
        Ok(grid)
    }

    fn validate(&self) -> Result<(), BridgeError> {
        if self.cells == 0 {
            return Err(BridgeError::InvalidGrid("at least one cell is required"));
        }
        if !(self.dx.is_finite()
            && self.dx > 0.0
            && self.area.is_finite()
            && self.area > 0.0
            && self.diffusivity.is_finite()
            && self.diffusivity >= 0.0)
        {
            return Err(BridgeError::InvalidGrid(
                "dx and area must be positive and diffusivity non-negative",
            ));
        }
        Ok(())
    }

    /// Volume of a cell, `m³`.
    #[must_use]
    pub fn cell_volume(&self) -> f64 {
        self.dx * self.area
    }

    /// Largest explicit stable step, `dx² / (2D)`.
    #[must_use]
    pub fn max_stable_dt(&self) -> f64 {
        if self.diffusivity > 0.0 {
            self.dx * self.dx / (2.0 * self.diffusivity)
        } else {
            f64::INFINITY
        }
    }

    /// Checks `dt` against [`Self::max_stable_dt`].
    pub fn check_dt(&self, dt: f64) -> Result<(), BridgeError> {
        let max_dt = self.max_stable_dt();
        if !(dt.is_finite() && dt > 0.0) || dt > max_dt {
            return Err(BridgeError::CflViolated { dt, max_dt });
        }
        Ok(())
    }
}

/// Continuum reaction–diffusion on a 1D grid.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuumBridge {
    net: ReactionNetwork,
    grid: Grid1D,
    /// Flat `[cell * species + s]` concentrations.
    state: Vec<f64>,
    walls: [Wall; 2],
}

impl ContinuumBridge {
    /// Builds a bridge from `[cell][species]` initial concentrations.
    pub fn new(
        net: ReactionNetwork,
        grid: Grid1D,
        initial: &[Vec<f64>],
        left: Wall,
        right: Wall,
    ) -> Result<Self, BridgeError> {
        grid.validate()?;
        if initial.len() != grid.cells {
            return Err(BridgeError::ShapeMismatch {
                cells: grid.cells,
                species: net.species_count(),
            });
        }
        let species = net.species_count();
        left.validate(species)?;
        right.validate(species)?;
        let mut state = Vec::with_capacity(grid.cells * species);
        for cell in initial {
            if cell.len() != species {
                return Err(BridgeError::ShapeMismatch {
                    cells: grid.cells,
                    species,
                });
            }
            net.check_state(cell)?;
            state.extend_from_slice(cell);
        }
        Ok(Self {
            net,
            grid,
            state,
            walls: [left, right],
        })
    }

    /// The grid.
    #[must_use]
    pub fn grid(&self) -> Grid1D {
        self.grid
    }

    /// The network.
    #[must_use]
    pub fn network(&self) -> &ReactionNetwork {
        &self.net
    }

    /// Concentration of one species in one cell.
    #[must_use]
    pub fn concentration(&self, cell: usize, species: usize) -> f64 {
        self.state[cell * self.net.species_count() + species]
    }

    /// Concentrations as `[cell][species]`.
    #[must_use]
    pub fn concentrations(&self) -> Vec<Vec<f64>> {
        let species = self.net.species_count();
        self.state.chunks(species).map(<[f64]>::to_vec).collect()
    }

    /// Total amount of each species in the domain, `mol`.
    #[must_use]
    pub fn species_totals(&self) -> Vec<f64> {
        let species = self.net.species_count();
        let volume = self.grid.cell_volume();
        let mut totals = vec![0.0; species];
        for cell in 0..self.grid.cells {
            for (s, total) in totals.iter_mut().enumerate() {
                *total += self.concentration(cell, s) * volume;
            }
        }
        totals
    }

    /// Permeability flux `p (outside − inside)` at a wall for the current state,
    /// in `mol/(m² s)`. Zero for a sealed wall.
    #[must_use]
    pub fn wall_flux(&self, side: Side, species: usize) -> f64 {
        let wall = &self.walls[match side {
            Side::Left => 0,
            Side::Right => 1,
        }];
        wall.flux(
            species,
            self.concentration(side.index(self.grid.cells), species),
        )
    }

    /// Largest step stable for diffusion, the explicit wall coupling and the
    /// kinetics at the current concentrations.
    ///
    /// Diffusion needs `dx²/(2D)`; a permeable wall injects at rate `p/dx`, so
    /// the explicit stability limit for it is `dx/(2p)`. RK4 is stable while
    /// `dt` times the sum of all rates stays below 2.78; with reactions that
    /// sum is kept below 2.5, and the reactions' own share below 1.25, where
    /// every stage of a decay is still positive.
    #[must_use]
    pub fn max_stable_dt(&self) -> f64 {
        let mut max_dt = self.grid.max_stable_dt();
        let mut max_wall_rate: f64 = 0.0;
        for wall in &self.walls {
            if let Wall::Permeable { permeability, .. } = wall {
                for p in permeability {
                    max_wall_rate = max_wall_rate.max(*p);
                }
            }
        }
        if max_wall_rate > 0.0 {
            max_dt = max_dt.min(self.grid.dx / (2.0 * max_wall_rate));
        }
        let mut kinetics = Kinetics::new(&self.net);
        let mut cell_values = vec![0.0; self.net.species_count()];
        let mut fastest: f64 = 0.0;
        for cell in self.state.chunks_exact(cell_values.len()) {
            cell_values.copy_from_slice(cell);
            fastest = fastest.max(kinetics.speed(&mut cell_values, 0.0));
        }
        if fastest > 0.0 {
            let dx = self.grid.dx;
            let transport = 4.0 * self.grid.diffusivity / (dx * dx) + max_wall_rate / dx;
            max_dt = max_dt.min(1.25 / fastest).min(2.5 / (transport + fastest));
        }
        max_dt
    }

    fn check_dt(&self, dt: f64) -> Result<(), BridgeError> {
        let max_dt = self.max_stable_dt();
        if !(dt.is_finite() && dt > 0.0) || dt > max_dt {
            return Err(BridgeError::CflViolated { dt, max_dt });
        }
        Ok(())
    }

    fn derivative(&self, state: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        let species = self.net.species_count();
        let cells = self.grid.cells;
        let mut cell_values = vec![0.0; species];
        for cell in 0..cells {
            let base = cell * species;
            // Diffusion can take a stage, unlike a finished step, below zero.
            for (value, &stage) in cell_values.iter_mut().zip(&state[base..]) {
                *value = stage.max(0.0);
            }
            let rates = self.net.reaction_rates(&cell_values);
            for (reaction, rate) in self.net.reactions().iter().zip(rates) {
                for &(s, delta) in reaction.net() {
                    out[base + s] += delta as f64 * rate;
                }
            }
        }
        for s in 0..species {
            for cell in 0..cells.saturating_sub(1) {
                let left = state[cell * species + s];
                let right = state[(cell + 1) * species + s];
                let flux = self.grid.diffusivity * (left - right) / self.grid.dx;
                out[cell * species + s] -= flux / self.grid.dx;
                out[(cell + 1) * species + s] += flux / self.grid.dx;
            }
        }
        // Wall fluxes enter the boundary cell as J / dx.
        for (side, wall) in [(Side::Left, &self.walls[0]), (Side::Right, &self.walls[1])] {
            let index = side.index(cells);
            for s in 0..species {
                let j = wall.flux(s, state[index * species + s]);
                out[index * species + s] += j / self.grid.dx;
            }
        }
    }

    /// Advances one explicit RK4 step of size `dt`, checking
    /// [`Self::max_stable_dt`] first.
    ///
    /// # Errors
    ///
    /// Rejects a step above the bound, and one that ends in a negative or
    /// non-finite concentration. The state is unchanged on error.
    pub fn step(&mut self, dt: f64) -> Result<(), BridgeError> {
        self.check_dt(dt)?;
        let n = self.state.len();
        let mut k1 = vec![0.0; n];
        let mut k2 = vec![0.0; n];
        let mut k3 = vec![0.0; n];
        let mut k4 = vec![0.0; n];
        self.derivative(&self.state, &mut k1);
        let stage = |base: &[f64], k: &[f64], factor: f64| -> Vec<f64> {
            base.iter()
                .zip(k)
                .map(|(x, kx)| x + factor * dt * kx)
                .collect()
        };
        let s2 = stage(&self.state, &k1, 0.5);
        self.derivative(&s2, &mut k2);
        let s3 = stage(&self.state, &k2, 0.5);
        self.derivative(&s3, &mut k3);
        let s4 = stage(&self.state, &k3, 1.0);
        self.derivative(&s4, &mut k4);
        let mut next = self.state.clone();
        for i in 0..n {
            next[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        // Rounding may leave a spent reactant just below zero.
        let rounding = 1e-12 * self.state.iter().copied().fold(0.0, f64::max);
        for value in &mut next {
            if !value.is_finite() || *value < -rounding {
                return Err(BridgeError::Unphysical { dt });
            }
            *value = value.max(0.0);
        }
        self.state = next;
        Ok(())
    }

    /// Advances to `t_end` in steps no larger than `dt`, or than the stable
    /// step where the reactions become faster on the way.
    pub fn integrate(&mut self, t_end: f64, dt: f64) -> Result<(), BridgeError> {
        if !(t_end.is_finite() && t_end >= 0.0) {
            return Err(BridgeError::InvalidGrid(
                "t_end must be finite and non-negative",
            ));
        }
        self.check_dt(dt)?;
        let mut time = 0.0;
        while time < t_end {
            let step = dt.min(self.max_stable_dt()).min(t_end - time);
            self.step(step)?;
            time += step;
        }
        Ok(())
    }
}

/// Outcome of one hybrid step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridStep {
    /// Total molecules before the step.
    pub total_before: u64,
    /// Total molecules after the step.
    pub total_after: u64,
    /// Cells treated stochastically during this step.
    pub stochastic_cells: usize,
    /// Cell classifications that changed relative to the previous step.
    pub region_flips: usize,
}

/// Integer-count reaction–diffusion with per-cell stochastic/continuum switching.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridBridge {
    net: ReactionNetwork,
    grid: Grid1D,
    /// `[cell][species]` integer counts.
    counts: Vec<Vec<u64>>,
    threshold: u64,
    rng: Rng,
    /// Fractional reaction events not yet materialised, `[cell][reaction]`.
    reaction_residual: Vec<Vec<f64>>,
    /// Fractional diffusive transfer per edge and species.
    edge_residual: Vec<Vec<f64>>,
    previous_regions: Vec<bool>,
    flips: usize,
    stochastic_events: usize,
}

impl HybridBridge {
    /// Builds a hybrid bridge. `threshold` is the molecule count below which a
    /// cell is stochastic; `seed` fixes the RNG stream.
    pub fn new(
        net: ReactionNetwork,
        grid: Grid1D,
        initial: &[Vec<u64>],
        threshold: u64,
        seed: u64,
    ) -> Result<Self, BridgeError> {
        grid.validate()?;
        let species = net.species_count();
        if initial.len() != grid.cells || initial.iter().any(|cell| cell.len() != species) {
            return Err(BridgeError::ShapeMismatch {
                cells: grid.cells,
                species,
            });
        }
        let reactions = net.reactions().len();
        let previous_regions = initial
            .iter()
            .map(|cell| cell.iter().sum::<u64>() < threshold)
            .collect();
        Ok(Self {
            counts: initial.to_vec(),
            reaction_residual: vec![vec![0.0; reactions]; grid.cells],
            edge_residual: vec![vec![0.0; species]; grid.cells.saturating_sub(1)],
            previous_regions,
            net,
            grid,
            threshold,
            rng: Rng::from_seed(seed),
            flips: 0,
            stochastic_events: 0,
        })
    }

    /// Counts as `[cell][species]`.
    #[must_use]
    pub fn counts(&self) -> &[Vec<u64>] {
        &self.counts
    }

    /// Total molecules of every species across the domain.
    #[must_use]
    pub fn species_totals(&self) -> Vec<u64> {
        let species = self.net.species_count();
        let mut totals = vec![0_u64; species];
        for cell in &self.counts {
            for (s, count) in cell.iter().enumerate() {
                totals[s] += count;
            }
        }
        totals
    }

    /// Total molecules across all cells and species.
    #[must_use]
    pub fn total_molecules(&self) -> u64 {
        self.species_totals().iter().sum()
    }

    /// How many region switches have happened so far.
    #[must_use]
    pub fn region_flips(&self) -> usize {
        self.flips
    }

    /// Gillespie events fired inside stochastic cells so far.
    #[must_use]
    pub fn stochastic_events(&self) -> usize {
        self.stochastic_events
    }

    fn is_stochastic(&self, cell: usize) -> bool {
        self.counts[cell].iter().sum::<u64>() < self.threshold
    }

    fn react_stochastic(&mut self, cell: usize, dt: f64) -> Result<(), BridgeError> {
        let volume = self.grid.cell_volume();
        let mut remaining = dt;
        loop {
            let propensities = self.net.propensities(&self.counts[cell], volume)?;
            let total: f64 = propensities.iter().sum();
            if !(total.is_finite() && total > 0.0) {
                return Ok(());
            }
            let wait = exponential(&mut self.rng, total);
            if wait > remaining {
                return Ok(());
            }
            remaining -= wait;
            let Some(last_positive) = propensities.iter().rposition(|a| *a > 0.0) else {
                return Ok(());
            };
            let mut threshold = self.rng.next_f64() * total;
            let mut choice = last_positive;
            for (index, a) in propensities.iter().enumerate() {
                if *a > 0.0 {
                    if threshold < *a {
                        choice = index;
                        break;
                    }
                    threshold -= *a;
                }
            }
            let mut updated = self.counts[cell].clone();
            self.net.apply_event(&mut updated, choice)?;
            self.counts[cell] = updated;
            self.stochastic_events += 1;
        }
    }

    fn diffuse(&mut self, dt: f64) {
        let cells = self.grid.cells;
        let species = self.net.species_count();
        let volume = self.grid.cell_volume();
        let r = self.grid.diffusivity * dt / (self.grid.dx * self.grid.dx);
        let p_exit_1 = -(-r).exp_m1();
        let p_exit_2 = -(-2.0 * r).exp_m1();
        let mut remaining = self.counts.clone();
        let mut transfers = vec![0_i128; cells * species];

        // Allocate stochastic hops per cell so a single molecule cannot leave
        // through both faces in the same step and total outflow never exceeds
        // the cell's inventory.
        for cell in 0..cells {
            if !self.is_stochastic(cell) {
                continue;
            }
            let left_stoch = cell > 0 && self.is_stochastic(cell - 1);
            let right_stoch = cell + 1 < cells && self.is_stochastic(cell + 1);
            if !left_stoch && !right_stoch {
                continue;
            }
            for s in 0..species {
                let avail = remaining[cell][s];
                if avail == 0 {
                    continue;
                }
                let (go_left, go_right) = match (left_stoch, right_stoch) {
                    (true, true) => {
                        let exiting = binomial(&mut self.rng, avail, p_exit_2);
                        let left = binomial(&mut self.rng, exiting, 0.5);
                        (left, exiting - left)
                    }
                    (true, false) => (binomial(&mut self.rng, avail, p_exit_1), 0),
                    (false, true) => (0, binomial(&mut self.rng, avail, p_exit_1)),
                    (false, false) => (0, 0),
                };
                let outgoing = go_left + go_right;
                remaining[cell][s] -= outgoing;
                transfers[cell * species + s] -= i128::from(outgoing);
                if go_left > 0 {
                    transfers[(cell - 1) * species + s] += i128::from(go_left);
                }
                if go_right > 0 {
                    transfers[(cell + 1) * species + s] += i128::from(go_right);
                }
            }
        }

        // Continuum and mixed edges draw from the remaining unallocated counts
        // so coupled stochastic/continuum transfers remain strictly conservative.
        for cell in 0..cells.saturating_sub(1) {
            if self.is_stochastic(cell) && self.is_stochastic(cell + 1) {
                continue;
            }
            for s in 0..species {
                let c_left = self.counts[cell][s] as f64 / volume;
                let c_right = self.counts[cell + 1][s] as f64 / volume;
                let flux = self.grid.diffusivity * (c_left - c_right) / self.grid.dx;
                let expected = flux * self.grid.area * dt;
                let residual = &mut self.edge_residual[cell][s];
                *residual += expected;
                let mut moved = residual.trunc() as i64;
                if moved > 0 {
                    moved = moved.min(remaining[cell][s] as i64);
                    remaining[cell][s] -= moved as u64;
                } else if moved < 0 {
                    moved = moved.max(-(remaining[cell + 1][s] as i64));
                    remaining[cell + 1][s] -= moved.unsigned_abs();
                }
                *residual -= moved as f64;
                transfers[cell * species + s] -= i128::from(moved);
                transfers[(cell + 1) * species + s] += i128::from(moved);
            }
        }

        for cell in 0..cells {
            for s in 0..species {
                let delta = transfers[cell * species + s];
                let updated = i128::from(self.counts[cell][s]) + delta;
                debug_assert!(updated >= 0, "diffusion must never drive counts negative");
                self.counts[cell][s] = updated as u64;
            }
        }
    }

    /// Advances one step of size `dt`.
    ///
    /// Regions are classified at the start of the step from the current counts;
    /// flooding in from neighbours can therefore change a cell's class between
    /// steps, and that is what the region-flip counter records.
    pub fn step(&mut self, dt: f64) -> Result<HybridStep, BridgeError> {
        self.grid.check_dt(dt)?;
        let total_before = self.total_molecules();
        let regions: Vec<bool> = (0..self.grid.cells)
            .map(|c| self.is_stochastic(c))
            .collect();
        let flips = regions
            .iter()
            .zip(&self.previous_regions)
            .filter(|(now, before)| now != before)
            .count();
        if flips > 0 {
            self.flips += flips;
        }
        self.previous_regions = regions.clone();
        let stochastic_cells = regions.iter().filter(|s| **s).count();

        for (cell, _) in regions.iter().enumerate().filter(|(_, s)| **s) {
            self.react_stochastic(cell, dt)?;
        }
        // Whole firings of the ODE rate; only the fraction that is left over
        // is carried, not firings that the reactants could not support.
        let volume = self.grid.cell_volume();
        let mut kinetics = Kinetics::new(&self.net);
        let mut firings = vec![0; self.net.reactions().len()];
        for (cell, _) in regions.iter().enumerate().filter(|(_, s)| !**s) {
            kinetics.fire(
                &mut self.counts[cell],
                volume,
                dt,
                &mut self.reaction_residual[cell],
                &mut firings,
            )?;
        }
        self.diffuse(dt);
        Ok(HybridStep {
            total_before,
            total_after: self.total_molecules(),
            stochastic_cells,
            region_flips: flips,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{ReactionSpec, reversible_pair};
    use crate::{MassAction, MichaelisMenten};

    #[test]
    fn a_fast_reaction_limits_the_continuum_step() {
        let decay = |rate: f64| {
            let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
            net.add_reaction(
                ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)])
                    .with_law(MassAction::new(rate)),
            )
            .unwrap();
            let grid = Grid1D::new(2, 1.0, 1.0, 0.0).unwrap();
            let start = vec![vec![1.0, 0.0]; 2];
            ContinuumBridge::new(net, grid, &start, Wall::Sealed, Wall::Sealed).unwrap()
        };
        let mut bridge = decay(1e3);
        assert!(matches!(
            bridge.step(5.0),
            Err(BridgeError::CflViolated { .. })
        ));
        assert_eq!(bridge.concentration(0, 0), 1.0);
        bridge.integrate(5e-3, 1e-4).unwrap();
        let expected = (-5.0_f64).exp();
        assert!((bridge.concentration(1, 0) - expected).abs() < 1e-5 * expected);
        // A step at the bound stays positive.
        let mut coarse = decay(1e3);
        coarse.step(coarse.max_stable_dt()).unwrap();
        assert!(coarse.concentration(0, 0) > 0.0);
    }

    #[test]
    fn firings_without_a_co_reactant_are_not_saved_up() {
        let mut net = ReactionNetwork::new(["S", "O", "P"]).unwrap();
        net.add_reaction(
            ReactionSpec::new("mm", [("S", 1.0), ("O", 1.0)], [("P", 1.0)])
                .with_law(MichaelisMenten::new(100.0, 1.0))
                .with_substrate("S"),
        )
        .unwrap();
        let grid = Grid1D::new(1, 1.0, 1.0, 0.0).unwrap();
        let mut bridge = HybridBridge::new(net, grid, &[vec![100_000, 0, 0]], 1, 3).unwrap();
        for _ in 0..100 {
            bridge.step(1.0).unwrap();
        }
        assert_eq!(bridge.counts()[0][2], 0);
        bridge.counts[0][1] = 5_000;
        bridge.step(1.0).unwrap();
        // At most 100 per second, not the backlog of the 100 s before.
        assert!(
            (99..=101).contains(&bridge.counts()[0][2]),
            "{:?}",
            bridge.counts()
        );
    }

    fn capwall_net() -> ReactionNetwork {
        reversible_pair(1.0, 0.5).unwrap()
    }

    #[test]
    fn face_flux_limits_are_sealed_and_fixed_concentration() {
        let outside = 2.0;
        let inside = 0.5;
        let g = 3.0;
        assert_eq!(Wall::Sealed.face_flux(0, inside, g), 0.0);
        let zero = Wall::permeable(1, outside, 0.0);
        assert_eq!(zero.face_flux(0, inside, g), 0.0);

        let p = 4.0;
        let wall = Wall::permeable(1, outside, p);
        let face = (g * inside + p * outside) / (g + p);
        let expected = p * (outside - face);
        assert!((wall.face_flux(0, inside, g) - expected).abs() < 1e-12);

        let big = Wall::permeable(1, outside, 1.0e6);
        let limit = g * (outside - inside);
        let gap = (big.face_flux(0, inside, g) - limit).abs() / limit;
        assert!(
            gap < 1.0e-4,
            "p -> infinity must recover g (outside - inside), gap {gap:e}"
        );
    }

    #[test]
    fn permeability_wall_flux_matches_blueprint_expression() {
        // O2_tissue only, no reactions: the wall is the sole source.
        let net = ReactionNetwork::new(["O2_tissue"]).unwrap();
        let grid = Grid1D::new(1, 1e-4, 1.0, 0.0).unwrap();
        let permeability = 2.0e-3;
        let outside = 0.21;
        let mut bridge = ContinuumBridge::new(
            net,
            grid,
            &[vec![0.0]],
            Wall::permeable(1, outside, permeability),
            Wall::Sealed,
        )
        .unwrap();
        let inside = bridge.concentration(0, 0);
        let expected = permeability * (outside - inside);
        let flux = bridge.wall_flux(Side::Left, 0);
        assert!(
            (flux - expected).abs() <= 1e-12 * expected.abs(),
            "flux={flux} expected p*(outside-inside)={expected}"
        );
        assert_eq!(bridge.wall_flux(Side::Right, 0), 0.0);

        // Explicit stability for the wall is dx/(2p); one step past it errors.
        let max_dt = bridge.max_stable_dt();
        assert!((max_dt - grid.dx / (2.0 * permeability)).abs() < 1e-18);
        assert!(matches!(
            bridge.step(max_dt * 1.5),
            Err(BridgeError::CflViolated { .. })
        ));

        // The ODE is dA/dt = (p/dx)(outside − A) = λ(outside − A); the RK4 step
        // must recover A(t) = outside·(1 − e^(−λt)) (4th-order local error ≈ 1e-5).
        let dt = max_dt * 0.5;
        let lambda = permeability / grid.dx;
        bridge.step(dt).unwrap();
        let expected_after = outside * (1.0 - (-lambda * dt).exp());
        let rel = (bridge.concentration(0, 0) - expected_after).abs() / expected_after;
        assert!(
            rel < 1e-4,
            "concentration={} analytic={expected_after} rel={rel:e}",
            bridge.concentration(0, 0)
        );

        // The instantaneous rate of change equals the wall flux divided by dx.
        let tiny = 1e-8;
        let slope = bridge.concentration(0, 0);
        bridge.step(tiny).unwrap();
        let rate = (bridge.concentration(0, 0) - slope) / tiny;
        let expected_rate = permeability * (outside - slope) / grid.dx;
        assert!(
            (rate - expected_rate).abs() / expected_rate < 1e-5,
            "dA/dt={rate} expected J/dx={expected_rate}"
        );

        // Integrate to equilibrium: the tissue cell reaches the blood value and
        // the wall flux decays to zero.
        bridge.integrate(0.5, dt).unwrap();
        let equilibrium = bridge.concentration(0, 0);
        let rel = (equilibrium - outside).abs() / outside;
        assert!(
            rel < 1e-3,
            "equilibrium O2={equilibrium} outside={outside} rel={rel:e}"
        );
        assert!(bridge.wall_flux(Side::Left, 0).abs() < 1e-5);

        // A sealed wall never moves anything.
        let net = ReactionNetwork::new(["O2_tissue"]).unwrap();
        let mut sealed =
            ContinuumBridge::new(net, grid, &[vec![1.0]], Wall::Sealed, Wall::Sealed).unwrap();
        sealed.step(dt).unwrap();
        assert_eq!(sealed.concentration(0, 0), 1.0);
    }

    #[test]
    fn sealed_diffusion_conserves_total_and_cfl_is_enforced() {
        let net = capwall_net();
        let grid = Grid1D::new(8, 1e-3, 1.0, 5e-4).unwrap();
        let mut initial = vec![vec![0.0, 0.0]; 8];
        for cell in initial.iter_mut() {
            cell[0] = 1.0;
            cell[1] = 0.5;
        }
        let mut bridge =
            ContinuumBridge::new(net, grid, &initial, Wall::Sealed, Wall::Sealed).unwrap();
        let before = bridge.species_totals();
        let max_dt = grid.max_stable_dt();
        let err = bridge.step(max_dt * 1.01).unwrap_err();
        match err {
            BridgeError::CflViolated { dt, max_dt: bound } => {
                assert!(dt > bound && (bound - max_dt).abs() < 1e-18);
            }
            other => panic!("expected CFL error, got {other:?}"),
        }
        bridge.integrate(1.0, max_dt).unwrap();
        // A ⇌ B conserves the molecule total; diffusion only redistributes it.
        let before_total: f64 = before.iter().sum();
        let after_total: f64 = bridge.species_totals().iter().sum();
        let rel = (after_total - before_total).abs() / before_total;
        assert!(
            rel < 1e-12,
            "total drifted by {rel:e} (before={before_total}, after={after_total})"
        );
    }

    fn hybrid(threshold: u64) -> HybridBridge {
        // Cell 0 starts far below the threshold, its neighbours far above it;
        // diffusion floods cell 0 until it crosses into the continuum region.
        let net = reversible_pair(5.0, 1.0).unwrap();
        let grid = Grid1D::new(6, 1e-3, 1.0, 1e-5).unwrap();
        let mut initial = vec![vec![0_u64, 0_u64]; 6];
        initial[0] = vec![20, 0];
        for cell in initial.iter_mut().skip(1) {
            *cell = vec![2100, 0];
        }
        HybridBridge::new(net, grid, &initial, threshold, 2024).unwrap()
    }

    #[test]
    fn bridge_conserves_total_molecules_exactly_across_region_switch() {
        let mut bridge = hybrid(1000);
        let total = bridge.total_molecules();
        assert!(bridge.is_stochastic(0), "cell 0 must start stochastic");
        let dt = bridge.grid.max_stable_dt() * 0.1;
        let mut flips = 0;
        let mut stochastic_steps = 0;
        for _ in 0..2000 {
            let report = bridge.step(dt).unwrap();
            flips += report.region_flips;
            if report.stochastic_cells > 0 {
                stochastic_steps += 1;
            }
            assert_eq!(
                report.total_before, report.total_after,
                "step lost molecules: {} -> {}",
                report.total_before, report.total_after
            );
        }
        assert_eq!(
            bridge.total_molecules(),
            total,
            "total changed across the switch"
        );
        assert_eq!(bridge.region_flips(), flips);
        assert!(
            !bridge.is_stochastic(0),
            "cell 0 should have flooded past the threshold"
        );
        assert!(
            flips >= 1,
            "expected cell 0 to switch region, flips={flips}"
        );
        assert!(
            stochastic_steps > 1,
            "stochastic region ran only {stochastic_steps} steps"
        );
        assert!(
            bridge.stochastic_events() > 0,
            "no Gillespie event fired in the stochastic region"
        );
        let totals = bridge.species_totals();
        assert_eq!(totals[0] + totals[1], total);
    }

    #[test]
    fn hybrid_rejects_bad_cfl() {
        let mut bridge = hybrid(64);
        let too_big = bridge.grid.max_stable_dt() * 2.0;
        assert!(matches!(
            bridge.step(too_big),
            Err(BridgeError::CflViolated { .. })
        ));
    }

    #[test]
    fn hybrid_adjacent_stochastic_cells_never_create_molecules() {
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = Grid1D::new(3, 1.0, 1.0, 1.0).unwrap();
        let mut bridge =
            HybridBridge::new(net, grid, &[vec![0], vec![1], vec![0]], 100, 12345).unwrap();
        let dt = grid.max_stable_dt();
        for step in 0..200 {
            let report = bridge.step(dt).unwrap();
            assert_eq!(report.total_before, 1, "step {step} before");
            assert_eq!(report.total_after, 1, "step {step} after");
            assert_eq!(bridge.total_molecules(), 1, "step {step} total");
            // Reset to the middle cell so both outgoing edges compete every step.
            bridge.counts = vec![vec![0], vec![1], vec![0]];
        }
    }

    #[test]
    fn sealed_zero_diffusivity_wall_face_flux_is_zero_not_nan() {
        let wall = Wall::permeable(1, 0.0, 1.0);
        assert_eq!(wall.face_flux(0, 0.5, 0.0), 0.0);
    }

    #[test]
    fn continuum_integrate_rejects_negative_and_nan_t_end() {
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = Grid1D::new(2, 1.0, 1.0, 1.0).unwrap();
        let mut bridge = ContinuumBridge::new(
            net,
            grid,
            &[vec![1.0], vec![1.0]],
            Wall::Sealed,
            Wall::Sealed,
        )
        .unwrap();
        assert!(matches!(
            bridge.integrate(-1.0, 0.1),
            Err(BridgeError::InvalidGrid(_))
        ));
        assert!(matches!(
            bridge.integrate(f64::NAN, 0.1),
            Err(BridgeError::InvalidGrid(_))
        ));
    }
}
