//! The 3D compartment Gillespie solver and its hybrid seam.

mod tau;

use std::collections::{BTreeSet, HashMap};

use physis_space::{Cell3, Key3, Space3};

use crate::bridge::Wall;
use crate::kinetics::Kinetics;
use crate::network::{NetworkError, ReactionNetwork};
use crate::rng::Rng;
use crate::sampling::exponential;
use crate::spatial::edges::{Edge, exchange};
use crate::spatial::fenwick::Fenwick;
use crate::spatial::{Diffusivity, SpatialRunReport, SpatialStep};

/// The six von Neumann neighbour directions, in the order the hop channels are
/// laid out: `+x, −x, +y, −y, +z, −z`.
const DIRECTIONS: [(i64, i64, i64); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

/// The indices of the positive-axis directions in [`DIRECTIONS`], used to
/// visit every interior face exactly once when integrating the continuum seam.
const POSITIVE_AXES: [usize; 3] = [0, 2, 4];

/// A domain face that can carry a permeable wall.
///
/// The wall sits on the outer face of every boundary cell on that side, so
/// [`WallSide3::Left`] is the −x face of the plane `x = 0`,
/// [`WallSide3::Right`] the +x face of the last plane, and likewise for the
/// other axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WallSide3 {
    /// The −x face, `x = 0`.
    Left,
    /// The +x face, `x = cells_x − 1`.
    Right,
    /// The −y face, `y = 0`.
    Bottom,
    /// The +y face, `y = cells_y − 1`.
    Top,
    /// The −z face, `z = 0`.
    Front,
    /// The +z face, `z = cells_z − 1`.
    Back,
}

impl WallSide3 {
    /// Every side, in index order.
    const ALL: [Self; 6] = [
        Self::Left,
        Self::Right,
        Self::Bottom,
        Self::Top,
        Self::Front,
        Self::Back,
    ];

    /// The side at index `0..6` of [`Self::ALL`].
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
            Self::Front => 4,
            Self::Back => 5,
        }
    }

    /// Whether `cell` lies on this plane of the domain, i.e. whether it owns a
    /// face on this side.
    fn owns_face(self, cell: Cell3, grid: &SpatialGrid3) -> bool {
        match self {
            Self::Left => cell.x == 0,
            Self::Right => cell.x as usize + 1 == grid.cells_x(),
            Self::Bottom => cell.y == 0,
            Self::Top => cell.y as usize + 1 == grid.cells_y(),
            Self::Front => cell.z == 0,
            Self::Back => cell.z as usize + 1 == grid.cells_z(),
        }
    }

    /// Whether two sides share at least one cell, i.e. whether they would both
    /// claim a face of the same cell. Opposite sides of an axis avoid each
    /// other only when the domain is at least two cells thick along that axis.
    fn cells_overlap(self, other: Self, grid: &SpatialGrid3) -> bool {
        match (self, other) {
            (Self::Left, Self::Right) | (Self::Right, Self::Left) => grid.cells_x() == 1,
            (Self::Bottom, Self::Top) | (Self::Top, Self::Bottom) => grid.cells_y() == 1,
            (Self::Front, Self::Back) | (Self::Back, Self::Front) => grid.cells_z() == 1,
            _ => true,
        }
    }
}

/// Cell geometry and transport parameters for a cubic 3D compartment lattice.
///
/// Cells are `spacing × spacing × spacing` cubes, so a cell volume is
/// `spacing³` and each of its six faces has area `spacing²`. Diffusion through
/// each face is the lattice form of `D ∇²m`: a molecule hops at `D / spacing²`
/// per second per face, i.e. the face propensity is `D · m / spacing²`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialGrid3 {
    cells_x: usize,
    cells_y: usize,
    cells_z: usize,
    spacing: f64,
    diffusivity: Diffusivity,
}

impl SpatialGrid3 {
    /// Builds a cubic grid from a diffusivity description.
    pub fn new(
        cells_x: usize,
        cells_y: usize,
        cells_z: usize,
        spacing: f64,
        diffusivity: Diffusivity,
    ) -> Result<Self, SpatialError3> {
        let grid = Self {
            cells_x,
            cells_y,
            cells_z,
            spacing,
            diffusivity,
        };
        grid.validate()?;
        Ok(grid)
    }

    /// Builds a grid on which every species has the same diffusivity.
    pub fn uniform(
        cells_x: usize,
        cells_y: usize,
        cells_z: usize,
        spacing: f64,
        diffusivity: f64,
    ) -> Result<Self, SpatialError3> {
        Self::new(
            cells_x,
            cells_y,
            cells_z,
            spacing,
            Diffusivity::Uniform(diffusivity),
        )
    }

    fn validate(&self) -> Result<(), SpatialError3> {
        if self.cells_x == 0 || self.cells_y == 0 || self.cells_z == 0 {
            return Err(SpatialError3::InvalidGrid(
                "at least one cell along each axis is required",
            ));
        }
        if self
            .cells_x
            .checked_mul(self.cells_y)
            .and_then(|n| n.checked_mul(self.cells_z))
            .is_none()
            || [self.cells_x, self.cells_y, self.cells_z]
                .into_iter()
                .any(|n| i64::try_from(n).is_err())
        {
            return Err(SpatialError3::InvalidGrid(
                "grid dimensions exceed the cell index range",
            ));
        }
        if !(self.spacing.is_finite() && self.spacing > 0.0) {
            return Err(SpatialError3::InvalidGrid("spacing must be positive"));
        }
        if !(self.cell_volume().is_finite() && self.cell_volume() > 0.0) {
            return Err(SpatialError3::InvalidGrid(
                "cell volume must be finite and positive",
            ));
        }
        let values = match &self.diffusivity {
            Diffusivity::Uniform(d) => std::slice::from_ref(d),
            Diffusivity::PerSpecies(values) => values,
        };
        if values.is_empty() || values.iter().any(|d| !(d.is_finite() && *d >= 0.0)) {
            return Err(SpatialError3::InvalidGrid(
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

    /// Cells along `z`.
    #[must_use]
    pub fn cells_z(&self) -> usize {
        self.cells_z
    }

    /// Total number of cells.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cells_x * self.cells_y * self.cells_z
    }

    /// Cell width, `m`.
    #[must_use]
    pub fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Area of one cell face, `m²`.
    #[must_use]
    pub fn face_area(&self) -> f64 {
        self.spacing * self.spacing
    }

    /// Volume of one cell, `m³`.
    #[must_use]
    pub fn cell_volume(&self) -> f64 {
        self.spacing * self.spacing * self.spacing
    }

    /// Whether `cell` lies inside the domain.
    #[must_use]
    pub fn contains(&self, cell: Cell3) -> bool {
        cell.x >= 0
            && cell.y >= 0
            && cell.z >= 0
            && (cell.x as u64) < self.cells_x as u64
            && (cell.y as u64) < self.cells_y as u64
            && (cell.z as u64) < self.cells_z as u64
    }

    /// Cell at a row-major index, `x` fastest, then `y`, then `z`.
    #[must_use]
    pub fn cell_of(&self, index: usize) -> Cell3 {
        let plane = self.cells_x * self.cells_y;
        Cell3::new(
            (index % self.cells_x) as i64,
            ((index / self.cells_x) % self.cells_y) as i64,
            (index / plane) as i64,
        )
    }

    /// Row-major index of `cell`, if it is inside the domain.
    #[must_use]
    pub fn index_of(&self, cell: Cell3) -> Option<usize> {
        self.contains(cell).then(|| {
            (cell.z as usize * self.cells_y + cell.y as usize) * self.cells_x + cell.x as usize
        })
    }

    /// Per-species hopping rate constant `Dₛ / h²`, in `1/s` per molecule per
    /// face.
    ///
    /// A cell holding `m` molecules therefore has propensity `Dₛ · m / h²` on
    /// each of its six faces.
    pub fn hop_rates(&self, species: usize) -> Result<Vec<f64>, SpatialError3> {
        let scale = 1.0 / (self.spacing * self.spacing);
        match &self.diffusivity {
            Diffusivity::Uniform(d) => Ok(vec![*d * scale; species]),
            Diffusivity::PerSpecies(values) if values.len() == species => {
                Ok(values.iter().map(|d| d * scale).collect())
            }
            Diffusivity::PerSpecies(values) => Err(SpatialError3::DiffusivityLength {
                species,
                found: values.len(),
            }),
        }
    }

    /// Per-species diffusivity, `m²/s`.
    pub fn diffusivities(&self, species: usize) -> Result<Vec<f64>, SpatialError3> {
        match &self.diffusivity {
            Diffusivity::Uniform(d) => Ok(vec![*d; species]),
            Diffusivity::PerSpecies(values) if values.len() == species => Ok(values.clone()),
            Diffusivity::PerSpecies(values) => Err(SpatialError3::DiffusivityLength {
                species,
                found: values.len(),
            }),
        }
    }

    /// Largest step stable for the explicit continuum flux, `h² / (6·max D)`.
    #[must_use]
    pub fn max_stable_dt(&self) -> f64 {
        let values = match &self.diffusivity {
            Diffusivity::Uniform(d) => std::slice::from_ref(d),
            Diffusivity::PerSpecies(values) => values,
        };
        let max = values.iter().copied().fold(0.0_f64, f64::max);
        if max > 0.0 {
            self.spacing * self.spacing / (6.0 * max)
        } else {
            f64::INFINITY
        }
    }
}

/// Errors from the 3D spatial solver.
#[derive(Debug, Clone, PartialEq)]
pub enum SpatialError3 {
    /// The reaction network rejected a state.
    Network(NetworkError),
    /// The 3D tile store rejected an allocation.
    Space(physis_space::SpaceError3),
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
        cell: Cell3,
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
    /// A tau-leap could not avoid negative populations within the attempt
    /// budget.
    LeapRejected {
        /// Time reached before the failure.
        time: f64,
        /// Smallest leap attempted.
        tau: f64,
    },
    /// A caller-supplied diffusion backend rejected the step.
    DiffusionBackend(String),
}

impl std::fmt::Display for SpatialError3 {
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
                write!(
                    f,
                    "cell ({}, {}, {}) is outside the domain",
                    cell.x, cell.y, cell.z
                )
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
            Self::LeapRejected { time, tau } => {
                write!(f, "tau-leap rejected at t={time} down to tau={tau:e}")
            }
            Self::DiffusionBackend(why) => write!(f, "diffusion backend failed: {why}"),
        }
    }
}

impl std::error::Error for SpatialError3 {}

impl From<NetworkError> for SpatialError3 {
    fn from(err: NetworkError) -> Self {
        Self::Network(err)
    }
}

impl From<physis_space::SpaceError3> for SpatialError3 {
    fn from(err: physis_space::SpaceError3) -> Self {
        Self::Space(err)
    }
}

/// A caller-supplied implementation of the continuum edge diffusion.
///
/// [`SpatialSsa3::step_with_diffuser`] invokes the backend once per step
/// instead of running the residual-carrying rounded edge flux on the host, so
/// a device kernel can take over the diffusion part while the continuum
/// reactions, the permeable wall, and the stochastic event loop stay on the
/// host.
pub trait EdgeDiffuser {
    /// Advances the diffusive edge fluxes carried by `view`.
    ///
    /// # Errors
    ///
    /// Returns an error when the backend rejects the step.
    fn diffuse(&mut self, view: &mut EdgeDiffusion<'_>) -> Result<(), SpatialError3>;
}

/// The per-slot continuum state supplied to an [`EdgeDiffuser`].
///
/// Slots are the solver's sparse cells in insertion order (all seeded cells
/// plus their one-cell halo). `counts` is slot-major
/// `[slot * species + kind]`, and `residuals` carries the fractional flux of
/// the three positive axes, `[(slot * 3 + axis) * species + kind]`. The solver
/// packs these views out of its slots before the call and unpacks the updated
/// values afterwards, so an implementation does not need to know the solver's
/// internal layout.
pub struct EdgeDiffusion<'a> {
    /// Number of allocated slots, including halos.
    pub slots: usize,
    /// Species in the network.
    pub species: usize,
    /// Cell spacing `h`, metres.
    pub spacing: f64,
    /// Face area `h²`, square metres.
    pub area: f64,
    /// Time step, seconds.
    pub dt: f64,
    /// Slot-major molecule counts, `[slot * species + kind]`.
    pub counts: &'a mut [u64],
    /// Slot-major carried fluxes for the positive `x`, `y` and `z` faces.
    pub residuals: &'a mut [f64],
    /// Whether a slot is a pinned reservoir.
    pub pinned: &'a [bool],
    /// Whether a slot stays on the stochastic side of the hybrid threshold.
    pub stochastic: &'a [bool],
    /// Neighbour slot for each direction (`+x, -x, +y, -y, +z, -z`),
    /// `[slot * 6 + dir]`; `u32::MAX` when the neighbour has no slot.
    pub neighbours: &'a [u32],
    /// Per-species diffusivity, `m²/s`.
    pub diffusivities: &'a [f64],
    /// Slots whose counts changed, to have their propensities refreshed.
    pub touched: &'a mut Vec<usize>,
}

/// One occupied or halo cell.
#[derive(Debug, Clone, PartialEq)]
struct Slot {
    cell: Cell3,
    counts: Vec<u64>,
    total: u64,
    pinned: bool,
    /// Time integral of the counts since the last statistics reset.
    integral: Vec<f64>,
    /// Time the integral was last advanced to.
    last: f64,
}

/// Exact 3D compartment Gillespie on sparse cubic tiles.
#[derive(Debug, Clone)]
pub struct SpatialSsa3 {
    net: ReactionNetwork,
    grid: SpatialGrid3,
    space: Space3,
    slots: Vec<Slot>,
    index: HashMap<Cell3, usize>,
    neighbours: Vec<[Option<usize>; 6]>,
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
    /// Walls by side index, see [`WallSide3::ALL`].
    walls: [Option<Wall>; 6],
    /// `walls` in series with the half cell between face and cell centre.
    face_walls: [Option<Wall>; 6],
    /// The side index of the wall owning each slot's outer face, if any.
    slot_walls: Vec<Option<usize>>,
    /// Fractional wall transfer not yet materialised, `[slot][species]`.
    wall_residual: Vec<f64>,
    scratch: Vec<f64>,
}

impl SpatialSsa3 {
    /// Builds an empty 3D spatial solver.
    pub fn new(net: ReactionNetwork, grid: SpatialGrid3, seed: u64) -> Result<Self, SpatialError3> {
        Self::build(net, grid, seed, None)
    }

    /// Builds a 3D spatial solver whose cells at or above `threshold` molecules
    /// use the deterministic continuum description from [`crate::bridge`].
    pub fn with_threshold(
        net: ReactionNetwork,
        grid: SpatialGrid3,
        seed: u64,
        threshold: u64,
    ) -> Result<Self, SpatialError3> {
        if threshold == 0 {
            return Err(SpatialError3::InvalidThreshold(threshold));
        }
        Self::build(net, grid, seed, Some(threshold))
    }

    fn build(
        net: ReactionNetwork,
        grid: SpatialGrid3,
        seed: u64,
        threshold: Option<u64>,
    ) -> Result<Self, SpatialError3> {
        let species = net.species_count();
        if species == 0 {
            return Err(SpatialError3::EmptyNetwork);
        }
        let hop_rates = grid.hop_rates(species)?;
        let diffusivities = grid.diffusivities(species)?;
        let space = Space3::new(1)?;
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
            walls: [None, None, None, None, None, None],
            face_walls: [None, None, None, None, None, None],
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
    pub fn grid(&self) -> &SpatialGrid3 {
        &self.grid
    }

    /// The sparse 3D tile store backing the occupancy.
    #[must_use]
    pub fn space(&self) -> &Space3 {
        &self.space
    }

    /// Simulation time reached.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Sets the molecule counts of `cell`, allocating its tile and halo.
    pub fn seed(&mut self, cell: Cell3, counts: &[u64]) -> Result<(), SpatialError3> {
        self.seed_cells(&[cell], counts)
    }

    fn seed_total(&self, counts: &[u64]) -> Result<u64, SpatialError3> {
        let species = self.net.species_count();
        if counts.len() != species {
            return Err(SpatialError3::ShapeMismatch {
                species,
                found: counts.len(),
            });
        }
        counts
            .iter()
            .try_fold(0u64, |sum, &count| sum.checked_add(count))
            .ok_or(SpatialError3::CountOverflow)
    }

    fn write_seed(&mut self, cell: Cell3, counts: &[u64], total: u64) -> Result<(), SpatialError3> {
        let slot = self.ensure_slot(cell)?;
        self.slots[slot].counts.copy_from_slice(counts);
        self.slots[slot].total = total;
        Ok(())
    }

    /// Initializes every cell with the same counts, without building a
    /// separate coordinate array or synchronizing after each cell.
    pub fn seed_all(&mut self, counts: &[u64]) -> Result<(), SpatialError3> {
        let grid = self.grid.clone();
        let cells = grid.cells();
        let total = self.seed_total(counts)?;
        total
            .checked_mul(cells as u64)
            .ok_or(SpatialError3::CountOverflow)?;
        if cells > isize::MAX as usize / size_of::<Slot>() {
            return Err(SpatialError3::InvalidGrid(
                "the dense initial state is too large",
            ));
        }
        for index in 0..cells {
            self.write_seed(grid.cell_of(index), counts, total)?;
        }
        self.sync()
    }

    /// Sets the same molecule counts in every cell of `cells`, syncing once.
    pub fn seed_cells(&mut self, cells: &[Cell3], counts: &[u64]) -> Result<(), SpatialError3> {
        let total = self.seed_total(counts)?;
        for &cell in cells {
            self.check_cell(cell)?;
        }
        if !crate::spatial::population_fits(
            self.slots.iter().map(|slot| (slot.cell, slot.total)),
            cells,
            total,
        ) {
            return Err(SpatialError3::CountOverflow);
        }
        for &cell in cells {
            self.write_seed(cell, counts, total)?;
        }
        self.sync()
    }

    /// Copies the molecule counts of every occupied cell of `other`, which must
    /// have the same grid.
    pub fn seed_like(&mut self, other: &Self) -> Result<(), SpatialError3> {
        if self.grid != other.grid {
            return Err(SpatialError3::InvalidGrid("the grids differ"));
        }
        for state in other.slots.iter().filter(|state| state.total > 0) {
            let total = self.seed_total(&state.counts)?;
            self.write_seed(state.cell, &state.counts, total)?;
        }
        self.sync()
    }

    /// Replaces the counts of species `kind` in every occupied cell with those
    /// that `count` returns for the cell and its present count.
    pub fn replace_counts(
        &mut self,
        kind: usize,
        count: impl Fn(Cell3, u64) -> u64,
    ) -> Result<(), SpatialError3> {
        for slot in 0..self.slots.len() {
            let state = &self.slots[slot];
            if state.total == 0 || kind >= state.counts.len() {
                continue;
            }
            let mut counts = state.counts.clone();
            counts[kind] = count(state.cell, counts[kind]);
            let total = self.seed_total(&counts)?;
            self.slots[slot].counts = counts;
            self.slots[slot].total = total;
        }
        self.sync()
    }

    /// Holds `cell` fixed at its current counts.
    ///
    /// A pinned cell never reacts and its counts never change: stochastic hops
    /// out of it are emitted from the fixed reservoir, hops into it are
    /// absorbed, and a continuum edge touching it only moves the other side.
    /// This gives a Dirichlet boundary at the cell centres of a fixed source
    /// plane; the `p → ∞` limit of [`Self::set_wall`] is one at the wall face.
    /// A pinned cell ignores any wall on
    /// its outer face.
    pub fn pin(&mut self, cell: Cell3) -> Result<(), SpatialError3> {
        self.check_cell(cell)?;
        let slot = self.ensure_slot(cell)?;
        self.slots[slot].pinned = true;
        self.sync()
    }

    /// Attaches a permeable wall to the outer face of every cell on `side`.
    ///
    /// Blueprint 5.4's `couple CapillaryWall` gives the net rate through the
    /// wetted face `h²` of a boundary cell as
    ///
    /// ```text
    /// p_s · h² · (c_outside,s − c_face,s)     molecules / s
    /// ```
    ///
    /// with `c_outside` the reservoir outside the wall and `c_face` the
    /// concentration on its inner face. Diffusion across the half cell carries
    /// the same flux from the face to the cell's own `c_inside = n / h³`, which
    /// gives `P · h² · (c_outside − c_inside)` with `1/P = 1/p + h/(2D)`
    /// ([`Wall::behind_half_cell`]). The signed rate is split into two
    /// non-negative channels, `P·h²·c_outside` inward and `P·h²·n/h³` outward ([`Wall::split_flux`]), so a stochastic cell samples
    /// both directions exactly as Gillespie events and a continuum cell
    /// materialises them through a carried fractional residual. Every transfer
    /// moves whole molecules across the face and is counted in
    /// [`SpatialStep::wall_inflow`] / [`SpatialStep::wall_outflow`], so
    /// `after + outflow == before + inflow` holds in integers.
    ///
    /// Setting a side again replaces its wall. [`Wall::Sealed`] removes it.
    /// Walls on different sides may not share a boundary cell.
    pub fn set_wall(&mut self, side: WallSide3, wall: Wall) -> Result<(), SpatialError3> {
        let species = self.net.species_count();
        if let Err(err) = wall.validate(species) {
            return Err(SpatialError3::InvalidWall(match err {
                crate::bridge::BridgeError::InvalidGrid(why) => why,
                _ => "wall rejected",
            }));
        }
        if !matches!(wall, Wall::Sealed) {
            for (index, existing) in self.walls.iter().enumerate() {
                let other = WallSide3::from_index(index);
                if index != side.index()
                    && existing.is_some()
                    && other.cells_overlap(side, &self.grid)
                {
                    return Err(SpatialError3::InvalidWall(
                        "walls on two sides that share a boundary cell are ambiguous",
                    ));
                }
            }
        }
        // An unoccupied boundary cell still has an inward channel. Walk
        // just the source face, keeping the rest of the domain sparse.
        if (0..species).any(|kind| wall.split_flux(kind, 0.0).0 > 0.0) {
            let mut x = 0..self.grid.cells_x();
            let mut y = 0..self.grid.cells_y();
            let mut z = 0..self.grid.cells_z();
            match side {
                WallSide3::Left => x = 0..1,
                WallSide3::Right => x.start = x.end - 1,
                WallSide3::Bottom => y = 0..1,
                WallSide3::Top => y.start = y.end - 1,
                WallSide3::Front => z = 0..1,
                WallSide3::Back => z.start = z.end - 1,
            }
            for k in z {
                for j in y.clone() {
                    for i in x.clone() {
                        self.ensure_slot(Cell3::new(i as i64, j as i64, k as i64))?;
                    }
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
        let spacing = self.grid.spacing();
        self.face_walls[side.index()] = replacement
            .as_ref()
            .map(|wall| wall.behind_half_cell(|kind| 2.0 * self.diffusivities[kind] / spacing));
        self.walls[side.index()] = replacement;
        self.sync()
    }

    /// The wall on `side`, if one is configured.
    #[must_use]
    pub fn wall(&self, side: WallSide3) -> Option<&Wall> {
        self.walls[side.index()].as_ref()
    }

    /// Largest step stable for the explicit continuum wall flux, `h / (2·p_max)`
    /// for the strongest permeability in series with its half cell. Sealed and
    /// wall-free configurations return `inf`.
    #[must_use]
    pub fn wall_max_dt(&self) -> f64 {
        let mut max_permeability: f64 = 0.0;
        for wall in self.face_walls.iter().flatten() {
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
    pub fn counts(&self, cell: Cell3) -> Option<&[u64]> {
        self.index
            .get(&cell)
            .map(|&slot| self.slots[slot].counts.as_slice())
    }

    /// Total molecules in `cell`.
    #[must_use]
    pub fn total(&self, cell: Cell3) -> u64 {
        self.index
            .get(&cell)
            .map_or(0, |&slot| self.slots[slot].total)
    }

    /// Whether `cell` is pinned.
    #[must_use]
    pub fn is_pinned(&self, cell: Cell3) -> bool {
        self.index
            .get(&cell)
            .is_some_and(|&slot| self.slots[slot].pinned)
    }

    /// Number of cells holding at least one molecule.
    #[must_use]
    pub fn occupied_cells(&self) -> usize {
        self.slots.iter().filter(|slot| slot.total > 0).count()
    }

    /// Number of level-0 bricks containing an occupied cell.
    #[must_use]
    pub fn active_tiles(&self) -> usize {
        let mut keys = BTreeSet::<Key3>::new();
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
    pub fn mean_counts(&self, cell: Cell3) -> Option<Vec<f64>> {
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
    pub fn step(&mut self, dt: f64) -> Result<SpatialStep, SpatialError3> {
        self.step_with_diffuser::<dyn EdgeDiffuser>(dt, None)
    }

    /// Largest step stable for a continuum cell that both diffuses and faces a
    /// wall.
    #[must_use]
    pub fn continuum_max_dt(&self) -> f64 {
        let diff_dt = self.grid.max_stable_dt();
        let wall_dt = self.wall_max_dt();
        if diff_dt.is_finite() && wall_dt.is_finite() {
            1.0 / (1.0 / diff_dt + 1.0 / wall_dt)
        } else {
            diff_dt.min(wall_dt)
        }
    }

    /// Runs one reaction step, delegating the continuum edge diffusion to
    /// `diffuser` when one is supplied.
    ///
    /// The continuum reactions, the permeable wall, the stochastic event loop
    /// and the integer ledger are unchanged; only the residual-carrying edge
    /// flux of [`Self::advance_continuum`] is handed to the backend.
    ///
    /// # Errors
    ///
    /// Returns a message when the solver rejects the step or the backend
    /// fails.
    pub fn step_with_diffuser<D: EdgeDiffuser + ?Sized>(
        &mut self,
        dt: f64,
        diffuser: Option<&mut D>,
    ) -> Result<SpatialStep, SpatialError3> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SpatialError3::InvalidTime(dt));
        }
        let species = self.net.species_count();
        let reactions = self.net.reactions().len();
        let start = self.time;
        let end = start + dt;
        if !end.is_finite() || end <= start {
            return Err(SpatialError3::InvalidTime(dt));
        }
        let has_continuum = self
            .slots
            .iter()
            .enumerate()
            .any(|(slot, state)| state.total > 0 && !self.stochastic[slot]);
        if has_continuum {
            let max_dt = self.continuum_max_dt();
            if dt > max_dt {
                return Err(SpatialError3::CflViolated { dt, max_dt });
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
                return Err(SpatialError3::CflViolated { dt, max_dt });
            }
            let mut touched = Vec::new();
            self.flush_all(start);
            self.advance_continuum(
                dt,
                &mut continuum_by_reaction,
                &mut wall_inflow,
                &mut wall_outflow,
                &mut touched,
                diffuser,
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
            } else if offset < reactions + 6 * species {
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
                let wall = offset - (reactions + 6 * species);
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
    pub fn run(&mut self, t_end: f64, dt: f64) -> Result<SpatialRunReport, SpatialError3> {
        self.run_with_diffuser::<dyn EdgeDiffuser>(t_end, dt, None)
    }

    /// Advances to `t_end` in steps no larger than `dt`, delegating the
    /// continuum edge diffusion to `diffuser` when one is supplied.
    ///
    /// # Errors
    ///
    /// Returns a message when the solver or the backend rejects a step.
    pub fn run_with_diffuser<D: EdgeDiffuser + ?Sized>(
        &mut self,
        t_end: f64,
        dt: f64,
        mut diffuser: Option<&mut D>,
    ) -> Result<SpatialRunReport, SpatialError3> {
        if !(t_end.is_finite() && t_end > self.time) {
            return Err(SpatialError3::InvalidTime(t_end));
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(SpatialError3::InvalidTime(dt));
        }
        let totals_start = self.species_totals();
        let mut steps = Vec::new();
        while self.time < t_end {
            let step = dt.min(t_end - self.time);
            steps.push(self.step_with_diffuser(step, diffuser.as_deref_mut())?);
        }
        Ok(SpatialRunReport {
            steps,
            totals_start,
            totals_end: self.species_totals(),
        })
    }

    fn check_cell(&self, cell: Cell3) -> Result<(), SpatialError3> {
        if self.grid.contains(cell) {
            Ok(())
        } else {
            Err(SpatialError3::CellOutOfRange { cell })
        }
    }

    fn channels_per_slot(&self) -> usize {
        self.net.reactions().len() + 6 * self.net.species_count() + self.wall_channels()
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
    fn ensure_slot(&mut self, cell: Cell3) -> Result<usize, SpatialError3> {
        if let Some(&slot) = self.index.get(&cell) {
            return Ok(slot);
        }
        let slot = self.push_slot(cell)?;
        for (dx, dy, dz) in DIRECTIONS {
            let neighbour = cell.offset(dx, dy, dz);
            if self.grid.contains(neighbour) && !self.index.contains_key(&neighbour) {
                self.push_slot(neighbour)?;
            }
        }
        Ok(slot)
    }

    fn push_slot(&mut self, cell: Cell3) -> Result<usize, SpatialError3> {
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
    fn sync(&mut self) -> Result<(), SpatialError3> {
        let species = self.net.species_count();
        let channels = self.channels_per_slot();
        let slots = self.slots.len();
        self.neighbours = self
            .slots
            .iter()
            .map(|state| {
                DIRECTIONS
                    .map(|(dx, dy, dz)| self.index.get(&state.cell.offset(dx, dy, dz)).copied())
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
                WallSide3::ALL.into_iter().position(|side| {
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
        self.edge_residual.resize(slots * 6 * species, 0.0);
        self.wall_residual.resize(slots * species, 0.0);
        Ok(())
    }

    /// Propensities of every channel owned by `slot`.
    fn slot_values(&self, slot: usize, out: &mut [f64]) -> Result<(), SpatialError3> {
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
        let hops = self.stochastic[slot];
        for (dir, target) in self.neighbours[slot].iter().enumerate() {
            let allows = hops && target.is_some_and(|to| self.stochastic[to]);
            for kind in 0..species {
                out[reactions + dir * species + kind] = if allows {
                    self.hop_rates[kind] * state.counts[kind] as f64
                } else {
                    0.0
                };
            }
        }
        let wall_base = reactions + 6 * species;
        if out.len() > wall_base {
            out[wall_base..].fill(0.0);
            if let Some(side) = self.slot_walls.get(slot).copied().flatten()
                && hops
                && !state.pinned
            {
                let wall = self.face_walls[side]
                    .as_ref()
                    .expect("slot_walls only names configured walls");
                let area = self.grid.face_area();
                let volume = self.grid.cell_volume();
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

    fn refresh_slot(&mut self, slot: usize) -> Result<(), SpatialError3> {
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

    fn fire_reaction(&mut self, slot: usize, reaction: usize) -> Result<(), SpatialError3> {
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
    fn expand_frontier(&mut self) -> Result<(), SpatialError3> {
        let mut wanted: Vec<Cell3> = Vec::new();
        for state in &self.slots {
            if state.total == 0 {
                continue;
            }
            for (dx, dy, dz) in DIRECTIONS {
                let neighbour = state.cell.offset(dx, dy, dz);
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
    fn reclassify(&mut self) -> Result<usize, SpatialError3> {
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
    fn advance_continuum<D: EdgeDiffuser + ?Sized>(
        &mut self,
        dt: f64,
        firings: &mut [u64],
        wall_inflow: &mut [u64],
        wall_outflow: &mut [u64],
        touched: &mut Vec<usize>,
        diffuser: Option<&mut D>,
    ) -> Result<(), SpatialError3> {
        let species = self.net.species_count();
        let reactions = self.net.reactions().len();
        let volume = self.grid.cell_volume();

        let mut kinetics = Kinetics::new(&self.net);
        for slot in 0..self.slots.len() {
            if self.slots[slot].total == 0 || self.stochastic[slot] || self.slots[slot].pinned {
                continue;
            }
            if kinetics.fire(
                &mut self.slots[slot].counts,
                volume,
                dt,
                &mut self.reaction_residual[slot * reactions..(slot + 1) * reactions],
                firings,
            )? {
                touched.push(slot);
            }
            self.slots[slot].total = self.slots[slot].counts.iter().sum();
        }

        // A wall on a continuum cell moves whole molecules at the net rate
        // `P·A·(c_out − c_in)`, carrying the fractional part so the wall's
        // time-averaged flux is exact and no molecule is invented or lost.
        if self.wall_channels() > 0 {
            let area = self.grid.face_area();
            for slot in 0..self.slots.len() {
                let Some(side) = self.slot_walls[slot] else {
                    continue;
                };
                if self.stochastic[slot] || self.slots[slot].pinned {
                    continue;
                }
                let wall = self.face_walls[side]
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
        // Only the positive directions are visited so that every interior edge
        // is integrated once: walking the negative directions as well would
        // apply the same diffusive transfer twice.
        let spacing = self.grid.spacing();
        let area = self.grid.face_area();
        if let Some(backend) = diffuser {
            self.diffuse_edges_with(backend, dt, spacing, area, touched)?;
        } else {
            self.diffuse_edges(dt, touched);
        }
        for state in &mut self.slots {
            state.total = state.counts.iter().sum();
        }
        Ok(())
    }

    /// Advances every edge that touches a continuum cell on the host.
    fn diffuse_edges(&mut self, dt: f64, touched: &mut Vec<usize>) {
        let species = self.net.species_count();
        let mut edges = Vec::with_capacity(3 * self.slots.len());
        for (left, neighbours) in self.neighbours.iter().enumerate() {
            for (axis, dir) in POSITIVE_AXES.into_iter().enumerate() {
                let Some(right) = neighbours[dir] else {
                    continue;
                };
                if (self.slots[left].pinned && self.slots[right].pinned)
                    || (self.stochastic[left] && self.stochastic[right])
                {
                    continue;
                }
                let residual = (left * 6 + dir) * species;
                edges.push(Edge {
                    axis,
                    left,
                    right,
                    residual,
                });
            }
        }
        let alpha: Vec<f64> = self.hop_rates.iter().map(|rate| rate * dt).collect();
        let pinned: Vec<bool> = self.slots.iter().map(|state| state.pinned).collect();
        let mut counts: Vec<u64> = Vec::with_capacity(self.slots.len() * species);
        for state in &self.slots {
            counts.extend_from_slice(&state.counts);
        }
        let residuals = &mut self.edge_residual;
        exchange(&edges, &alpha, &pinned, &mut counts, residuals, touched);
        for (state, counts) in self.slots.iter_mut().zip(counts.chunks_exact(species)) {
            state.counts.copy_from_slice(counts);
        }
    }

    /// Packs the slot graph into flat views, hands the edge diffusion to
    /// `backend`, and unpacks the updated counts and residuals.
    fn diffuse_edges_with<D: EdgeDiffuser + ?Sized>(
        &mut self,
        backend: &mut D,
        dt: f64,
        spacing: f64,
        area: f64,
        touched: &mut Vec<usize>,
    ) -> Result<(), SpatialError3> {
        let species = self.net.species_count();
        let slots = self.slots.len();
        let mut counts = vec![0_u64; slots * species];
        for (slot, state) in self.slots.iter().enumerate() {
            counts[slot * species..(slot + 1) * species].copy_from_slice(&state.counts);
        }
        let mut residuals = vec![0.0_f64; slots * 3 * species];
        for slot in 0..slots {
            for (axis, dir) in POSITIVE_AXES.into_iter().enumerate() {
                let from = (slot * 6 + dir) * species;
                let to = (slot * 3 + axis) * species;
                residuals[to..to + species]
                    .copy_from_slice(&self.edge_residual[from..from + species]);
            }
        }
        let pinned: Vec<bool> = self.slots.iter().map(|state| state.pinned).collect();
        let neighbours: Vec<u32> = self
            .neighbours
            .iter()
            .flatten()
            .map(|slot| match slot {
                Some(slot) => u32::try_from(*slot).unwrap_or(u32::MAX),
                None => u32::MAX,
            })
            .collect();
        let mut view = EdgeDiffusion {
            slots,
            species,
            spacing,
            area,
            dt,
            counts: &mut counts,
            residuals: &mut residuals,
            pinned: &pinned,
            stochastic: &self.stochastic,
            neighbours: &neighbours,
            diffusivities: &self.diffusivities,
            touched,
        };
        backend.diffuse(&mut view)?;
        for (slot, state) in self.slots.iter_mut().enumerate() {
            let range = slot * species..(slot + 1) * species;
            state.counts.copy_from_slice(&counts[range]);
            state.total = state.counts.iter().sum();
        }
        for slot in 0..slots {
            for (axis, dir) in POSITIVE_AXES.into_iter().enumerate() {
                let from = (slot * 3 + axis) * species;
                let to = (slot * 6 + dir) * species;
                self.edge_residual[to..to + species]
                    .copy_from_slice(&residuals[from..from + species]);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_seeds_leave_the_initial_population_intact() {
        let net = ReactionNetwork::new(["A", "B"]).unwrap();
        let grid = SpatialGrid3::uniform(2, 1, 1, 1.0, 0.0).unwrap();
        let mut solver = SpatialSsa3::new(net, grid, 1).unwrap();
        let origin = Cell3::new(0, 0, 0);
        solver.seed(origin, &[1, 2]).unwrap();
        assert!(matches!(
            solver.seed(origin, &[u64::MAX, 1]),
            Err(SpatialError3::CountOverflow)
        ));
        assert!(
            solver
                .seed_cells(&[origin, Cell3::new(0, 0, -1)], &[3, 4])
                .is_err()
        );
        assert!(matches!(
            solver.seed(Cell3::new(1, 0, 0), &[u64::MAX, 0]),
            Err(SpatialError3::CountOverflow)
        ));
        assert_eq!(solver.species_totals(), vec![1, 2]);
        assert!(matches!(
            solver.seed_all(&[u64::MAX, 0]),
            Err(SpatialError3::CountOverflow)
        ));
        solver.seed_all(&[2, 3]).unwrap();
        assert_eq!(solver.species_totals(), vec![4, 6]);
    }

    #[test]
    fn a_step_must_advance_the_clock() {
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid3::uniform(2, 1, 1, 1., 0.).unwrap();
        let mut solver = SpatialSsa3::new(net, grid, 1).unwrap();
        assert!(solver.run(1., f64::NAN).is_err());
        solver.step(1.).unwrap();
        assert!(solver.step(1e-30).is_err());
        assert!(solver.tau_step(1e-30).is_err());
        assert_eq!(solver.time(), 1.);
    }

    #[test]
    fn grid_checks_dimensions_and_ignores_exterior_indices() {
        assert!(SpatialGrid3::uniform(2, 2, usize::MAX / 3, 1.0, 0.0).is_err());
        assert!(SpatialGrid3::uniform(1, 1, 1, 1e-200, 0.0).is_err());
        let grid = SpatialGrid3::uniform(2, 2, 2, 1.0, 0.0).unwrap();
        assert_eq!(grid.index_of(Cell3::new(1, 0, -1)), None);
    }

    #[test]
    fn hop_propensity_is_diffusivity_m_over_h2_per_face() {
        // D = 0.5, h = 2: D/h² = 0.125 per molecule per face, so a cell holding
        // 16 molecules has 2/s on each of its interior faces.
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid3::uniform(2, 1, 1, 2.0, 0.5).unwrap();
        let mut solver = SpatialSsa3::new(net, grid, 1).unwrap();
        solver.seed(Cell3::new(0, 0, 0), &[16]).unwrap();
        let channels = solver.channels_per_slot();
        let slot = solver.index[&Cell3::new(0, 0, 0)];
        let directions = &solver.neighbours[slot];
        assert!(directions[0].is_some(), "+x face must exist");
        assert!(directions[1].is_none(), "-x face is outside the domain");
        assert_eq!(solver.propensities[slot * channels], 2.0);
        assert_eq!(solver.propensities[slot * channels + 1], 0.0);
        // Two interior faces on the middle cell of a 3×1×1 grid.
        let mut interior = SpatialSsa3::new(
            ReactionNetwork::new(["A"]).unwrap(),
            SpatialGrid3::uniform(3, 1, 1, 2.0, 0.5).unwrap(),
            1,
        )
        .unwrap();
        interior.seed(Cell3::new(1, 0, 0), &[16]).unwrap();
        let channels = interior.channels_per_slot();
        let slot = interior.index[&Cell3::new(1, 0, 0)];
        assert_eq!(interior.neighbours[slot].iter().flatten().count(), 2);
        assert_eq!(interior.propensities[slot * channels], 2.0);
        assert_eq!(interior.propensities[slot * channels + 1], 2.0);
        assert_eq!(interior.propensities[slot * channels + 2], 0.0);
    }

    #[test]
    fn empty_domain_has_no_propensity_and_no_active_cells() {
        let net = crate::network::reversible_pair(1.0, 0.5).unwrap();
        let grid = SpatialGrid3::uniform(5, 4, 3, 1.0, 1.0).unwrap();
        let mut solver = SpatialSsa3::new(net, grid, 3).unwrap();
        let report = solver.run(4.0, 0.5).unwrap();
        assert_eq!(report.peak_active_cells(), 0);
        assert_eq!(report.reaction_events(), 0);
        assert_eq!(report.hop_events(), 0);
        assert_eq!(solver.allocated_slots(), 0);
    }

    #[test]
    fn hop_moves_one_molecule_and_keeps_totals_integer() {
        let net = crate::network::reversible_pair(1.0, 0.5).unwrap();
        let grid = SpatialGrid3::uniform(4, 1, 1, 1.0, 0.25).unwrap();
        let mut solver = SpatialSsa3::new(net, grid, 5).unwrap();
        solver.seed(Cell3::new(0, 0, 0), &[50, 0]).unwrap();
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
    }

    #[test]
    fn wall_channels_are_the_two_directions_of_p_area_delta_c() {
        // p = 0.5 behind a half cell of conductance 2D/h = 2 is P = 0.4. With
        // A = 1 and c_out = 4 the inward rate is P·A·c_out = 1.6/s; with 2
        // molecules in a unit-volume cell the outward rate is 0.8/s.
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid3::uniform(2, 1, 1, 1.0, 1.0).unwrap();
        let mut solver = SpatialSsa3::new(net, grid, 1).unwrap();
        solver.seed(Cell3::new(0, 0, 0), &[2]).unwrap();
        solver
            .set_wall(WallSide3::Left, Wall::permeable(1, 4.0, 0.5))
            .unwrap();
        let channels = solver.channels_per_slot();
        let reactions = solver.net.reactions().len();
        let wall_base = reactions + 6;
        let left = solver.index[&Cell3::new(0, 0, 0)];
        let right = solver.index[&Cell3::new(1, 0, 0)];
        assert_eq!(solver.propensities[left * channels + wall_base], 1.6);
        assert_eq!(solver.propensities[left * channels + wall_base + 1], 0.8);
        // Only the cell that owns the outer face has a wall channel.
        assert_eq!(solver.propensities[right * channels + wall_base], 0.0);
        assert_eq!(solver.propensities[right * channels + wall_base + 1], 0.0);
        assert_eq!(
            solver.wall(WallSide3::Left).unwrap().flux(0, 2.0),
            0.5 * (4.0 - 2.0)
        );
        assert!(solver.wall(WallSide3::Right).is_none());
    }

    #[test]
    fn wall_rejects_bad_species_counts_and_overlapping_sides() {
        let net = ReactionNetwork::new(["A", "B"]).unwrap();
        let grid = SpatialGrid3::uniform(4, 4, 4, 1.0, 1.0).unwrap();
        let mut solver = SpatialSsa3::new(net, grid, 1).unwrap();
        assert!(matches!(
            solver.set_wall(WallSide3::Left, Wall::permeable(1, 1.0, 1.0)),
            Err(SpatialError3::InvalidWall(_))
        ));
        solver
            .set_wall(WallSide3::Left, Wall::permeable(2, 1.0, 1.0))
            .unwrap();
        assert!(matches!(
            solver.set_wall(WallSide3::Bottom, Wall::permeable(2, 1.0, 1.0)),
            Err(SpatialError3::InvalidWall(_))
        ));
        assert!(matches!(
            solver.set_wall(WallSide3::Front, Wall::permeable(2, 1.0, 1.0)),
            Err(SpatialError3::InvalidWall(_))
        ));
        solver
            .set_wall(WallSide3::Right, Wall::permeable(2, 1.0, 1.0))
            .unwrap();
        assert!(matches!(
            solver.set_wall(WallSide3::Back, Wall::permeable(2, 1.0, 1.0)),
            Err(SpatialError3::InvalidWall(_))
        ));
        solver.set_wall(WallSide3::Left, Wall::Sealed).unwrap();
        solver.set_wall(WallSide3::Right, Wall::Sealed).unwrap();
        solver
            .set_wall(WallSide3::Back, Wall::permeable(2, 1.0, 1.0))
            .unwrap();
        assert!(solver.wall(WallSide3::Left).is_none());
    }

    #[test]
    fn wall_moves_whole_molecules_and_balances_the_ledger() {
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid3::uniform(3, 1, 1, 1.0, 0.5).unwrap();
        let mut solver = SpatialSsa3::new(net, grid, 7).unwrap();
        solver.seed(Cell3::new(1, 0, 0), &[40]).unwrap();
        solver
            .set_wall(WallSide3::Left, Wall::permeable(1, 200.0, 2.0))
            .unwrap();
        let report = solver.run(4.0, 0.05).unwrap();
        let inflow: u64 = report.wall_inflow().iter().sum();
        let outflow: u64 = report.wall_outflow().iter().sum();
        assert!(inflow > 0 && outflow > 0, "both directions must run");
        assert!(report.steps.iter().all(SpatialStep::balance_holds));
        assert!(report.molecule_balance_holds());
    }

    #[test]
    fn continuum_materialisation_conserves_and_follows_the_rate_law() {
        let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
        net.add_reaction(
            crate::network::ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)])
                .with_law(crate::rate::MassAction::new(0.5)),
        )
        .unwrap();
        let grid = SpatialGrid3::uniform(1, 1, 1, 1.0, 0.0).unwrap();
        let mut solver = SpatialSsa3::with_threshold(net, grid, 9, 32).unwrap();
        solver.seed(Cell3::new(0, 0, 0), &[400, 0]).unwrap();
        let report = solver.run(0.5, 0.01).unwrap();
        assert!(report.continuum_firings() > 0);
        assert!(report.conserved());
        let a = solver.counts(Cell3::new(0, 0, 0)).unwrap()[0] as f64;
        let analytic = 400.0 * (-0.25_f64).exp();
        assert!(
            (a - analytic).abs() / analytic < 0.01,
            "continuum A={a} analytic={analytic}"
        );
    }

    /// A host gather implementation of the same residual-carrying flux, the
    /// shape of the device kernel.
    struct GatherDiffuser;

    impl EdgeDiffuser for GatherDiffuser {
        fn diffuse(&mut self, view: &mut EdgeDiffusion<'_>) -> Result<(), SpatialError3> {
            let species = view.species;
            let slots = view.slots;
            let scale = view.dt / (view.spacing * view.spacing);
            let alpha: Vec<f64> = view
                .diffusivities
                .iter()
                .map(|diffusivity| diffusivity * scale)
                .collect();
            let mut moved = vec![0_i64; slots * 3 * species];
            let old = view.counts.to_vec();
            for slot in 0..slots {
                for axis in 0..3 {
                    let neighbour = view.neighbours[slot * 6 + axis * 2];
                    if neighbour == u32::MAX {
                        continue;
                    }
                    let neighbour = neighbour as usize;
                    if (view.pinned[slot] && view.pinned[neighbour])
                        || (view.stochastic[slot] && view.stochastic[neighbour])
                    {
                        continue;
                    }
                    for kind in 0..species {
                        let residual = &mut view.residuals[(slot * 3 + axis) * species + kind];
                        *residual += alpha[kind]
                            * (old[slot * species + kind] as f64
                                - old[neighbour * species + kind] as f64);
                        let whole = residual.trunc();
                        *residual -= whole;
                        moved[(slot * 3 + axis) * species + kind] = whole as i64;
                    }
                }
            }
            for slot in 0..slots {
                if view.pinned[slot] {
                    continue;
                }
                for kind in 0..species {
                    let mut count = i128::from(old[slot * species + kind]);
                    for axis in 0..3 {
                        count -= i128::from(moved[(slot * 3 + axis) * species + kind]);
                        let neighbour = view.neighbours[slot * 6 + axis * 2 + 1];
                        if neighbour != u32::MAX {
                            count += i128::from(
                                moved[((neighbour as usize) * 3 + axis) * species + kind],
                            );
                        }
                    }
                    view.counts[slot * species + kind] = count.max(0) as u64;
                }
            }
            Ok(())
        }
    }

    #[test]
    fn a_custom_diffuser_advances_the_continuum_diffusion_step() {
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid3::uniform(3, 1, 1, 1.0, 0.5).unwrap();
        let mut host = SpatialSsa3::with_threshold(net.clone(), grid.clone(), 1, 1).unwrap();
        let mut device = SpatialSsa3::with_threshold(net, grid, 1, 1).unwrap();
        for solver in [&mut host, &mut device] {
            solver.seed(Cell3::new(0, 0, 0), &[100]).unwrap();
        }
        let host_step = host.step(0.1).unwrap();
        let device_step = device
            .step_with_diffuser(0.1, Some(&mut GatherDiffuser))
            .unwrap();
        assert_eq!(host_step.totals_before, device_step.totals_before);
        assert_eq!(host_step.totals_after, device_step.totals_after);
        assert_eq!(
            device.counts(Cell3::new(1, 0, 0)).unwrap()[0],
            host.counts(Cell3::new(1, 0, 0)).unwrap()[0]
        );
        assert!(device.counts(Cell3::new(0, 0, 0)).unwrap()[0] < 100);
    }

    #[test]
    fn cfl_uses_3d_bound_and_sync_preserves_residuals() {
        let net = ReactionNetwork::new(["A"]).unwrap();
        let grid = SpatialGrid3::uniform(4, 4, 4, 1.0, 2.0).unwrap();
        assert!((grid.max_stable_dt() - 1.0 / 12.0).abs() < 1e-15);

        let mut solver = SpatialSsa3::with_threshold(net, grid, 1, 1).unwrap();
        solver.seed(Cell3::new(0, 0, 0), &[10]).unwrap();
        let slot = solver.index[&Cell3::new(0, 0, 0)];
        let edge_idx = slot * 6;
        solver.edge_residual[edge_idx] = 0.625;
        solver.wall_residual[slot] = 0.375;
        solver.ensure_slot(Cell3::new(3, 3, 3)).unwrap();
        solver.sync().unwrap();
        assert_eq!(solver.edge_residual[edge_idx], 0.625);
        assert_eq!(solver.wall_residual[slot], 0.375);
    }
}
