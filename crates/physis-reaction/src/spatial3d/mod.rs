//! Spatial stochastic chemistry on sparse 3D tiles.
//!
//! [`SpatialSsa3`] is the 3D counterpart of [`crate::spatial::SpatialSsa`]: it
//! keeps integer molecule counts per cubic compartment of a 3D lattice and
//! simulates the spatial chemical master equation exactly, with reactions
//! inside a cell through the same propensity machinery as
//! [`crate::stochastic`] and diffusion as first-order jumps between the six
//! von Neumann neighbours. The hopping rate of species `s` from one cell to
//! each of its six neighbours is
//!
//! ```text
//! a_hop = Dₛ · A / h · c = Dₛ · h² / h · m / h³ = Dₛ m / h²
//! ```
//!
//! i.e. `Dₛ / h²` per molecule per face, the standard lattice discretisation
//! of `D ∇²m` on cubic cells of side `h`, face area `h²` and volume `h³`. A
//! hop moves exactly one molecule, so molecule counts stay integer.
//!
//! # Sparse occupancy
//!
//! Cells live in [`physis_space`] level-0 3D bricks that are allocated on
//! demand, only around occupied cells. At the start of each step the occupied
//! frontier is grown by one cell (and that cell's halo), so every hop target
//! already has a slot and the event loop never allocates; every event channel
//! belongs to a slot, a cell with zero molecules contributes no propensity, and
//! an all-zero domain performs no reaction work at all:
//! [`SpatialStep::active_cells`] reports `0` for it.
//!
//! A cell can be [`SpatialSsa3::pin`]ned to its current counts, which turns it
//! into a Dirichlet reservoir: it never reacts, emits from its fixed count,
//! absorbs arrivals and only moves its neighbour on a continuum edge.
//!
//! # Permeable walls (blueprint 5.4)
//!
//! [`SpatialSsa3::set_wall`] replaces the hard `pin` with the finite-permeability
//! `couple CapillaryWall` boundary: the outer face of every boundary cell on a
//! side becomes a diffusive channel of area `h²` whose net rate, per species,
//! is
//!
//! ```text
//! P · h² · (c_outside − c_inside),   1/P = 1/p + h/(2D)      molecules / s
//! ```
//!
//! with `c = n / h³` the cell's own count concentration. `P` puts the wall in
//! series with the half cell between its face and the cell centre
//! ([`crate::bridge::Wall::behind_half_cell`]). The signed rate is split
//! into two non-negative channels, `P·h²·c_outside` inward and `P·h²·n/h³`
//! outward, so both directions are sampled as ordinary Gillespie events in
//! stochastic cells and materialised through a carried fractional residual in
//! continuum cells. Every transfer is an integer molecule move across the face,
//! counted in [`SpatialStep::wall_inflow`] / [`SpatialStep::wall_outflow`], so
//! `after + outflow == before + inflow` holds exactly
//! ([`SpatialStep::balance_holds`]). Pinning holds the cell centre at the
//! reservoir; the `p → ∞` wall holds the face.
//!
//! # Event selection and propensity updates
//!
//! The solver uses the same **dependency graph** and Fenwick selection as the
//! 2D solver. Each slot owns `R` reaction channels and `6·S` hop channels with
//! stable ids, so a change to a slot's counts only invalidates that slot's
//! channels: its reactions depend on its own counts, and a hop `i → j` depends
//! on `i` alone. Firing a hop therefore refreshes exactly two slots (source and
//! destination), a bounded `2·(R + 6S)` set, and each refreshed channel is a
//! point update in a Fenwick tree, which keeps selection `O(log K)` and the
//! update `O(log K)` per channel.
//!
//! # Hybrid seam
//!
//! With a threshold set ([`SpatialSsa3::with_threshold`]), cells whose total
//! count reaches the threshold switch to the deterministic continuum
//! description of [`crate::bridge`]: their reactions are evaluated at the cell
//! concentration `m / h³` through the same rate laws used by
//! [`crate::bridge::ContinuumBridge`], and materialised into integer firings
//! through a carried fractional residual — the scheme
//! [`crate::bridge::HybridBridge`] uses for its continuum cells. Every event is
//! an integer stoichiometry change or an integer molecule transfer, so the
//! total molecule count is exactly conserved through any sequence of switches;
//! the fraction that is not yet materialised is bookkeeping, never molecules.
//! Edges that touch a continuum cell use the residual-carrying rounded flux of
//! the same bridge, so the seam is conservative in both directions.
//!
//! # Tau-leaping for large populations
//!
//! [`SpatialSsa3::tau_step`] and [`SpatialSsa3::run_tau`] add an explicit
//! tau-leaping step alongside the exact Gillespie path. At the start of each
//! leap the reaction, hop and wall propensities of every stochastic cell are
//! frozen and each channel fires a Poisson-distributed number of times; the
//! leap is bounded so no species count changes by more than a small fraction
//! over the step (and by the explicit diffusion stability limit), and a leap
//! that would make a count negative is redrawn with `tau` halved. Every firing
//! is still an exact integer stoichiometry change or molecule transfer, and
//! the same [`SpatialStep`] ledger is reported, so integer conservation and
//! wall balances hold exactly. The exact [`SpatialSsa3::step`] path is
//! unchanged, and the two can be interleaved on the same state. With a high
//! hybrid threshold the whole slab is tau-leaped, which reaches steady state
//! much faster than exact SSA in the large-population (tissue) regime.
//!
//! ```
//! use physis_reaction::spatial3d::{SpatialGrid3, SpatialSsa3};
//! use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec};
//!
//! let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
//! net.add_reaction(
//!     ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(0.5)),
//! )
//! .unwrap();
//! let grid = SpatialGrid3::uniform(4, 4, 4, 1.0, 10.0).unwrap();
//! let mut solver = SpatialSsa3::new(net, grid, 7).unwrap();
//! solver.seed(physis_space::Cell3::new(0, 0, 0), &[200, 0]).unwrap();
//! let report = solver.run(1.0, 0.01).unwrap();
//! assert!(report.conserved());
//! assert!(report.steps.iter().all(|step| step.active_cells > 0));
//! ```

mod solver;

pub use crate::spatial::{Diffusivity, SpatialRunReport, SpatialStep};
pub use solver::{
    EdgeDiffuser, EdgeDiffusion, SpatialError3, SpatialGrid3, SpatialSsa3, WallSide3,
};
