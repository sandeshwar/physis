//! Spatial stochastic chemistry on sparse tiles.
//!
//! [`SpatialSsa`] keeps integer molecule counts per compartment and simulates
//! the full spatial chemical master equation exactly: reactions fire inside a
//! cell with the same propensity machinery as [`crate::stochastic`], and
//! diffusion is a set of first-order jumps between neighbouring cells. The
//! hopping rate of species `s` from one cell to each of its four neighbours is
//!
//! ```text
//! a_hop = Dₛ · A / h² · c = Dₛ · A / h² · m / (A h) = Dₛ m / h²
//! ```
//!
//! i.e. `Dₛ / h²` per molecule per face, the standard lattice discretisation of
//! `D ∇²m`. A hop moves exactly one molecule, so molecule counts stay integer.
//!
//! # Sparse occupancy
//!
//! Cells live in [`physis_space`] level-0 tiles that are allocated on demand,
//! only around occupied cells. At the start of each step the
//! occupied frontier is grown by one cell (and that cell's halo), so every hop
//! target already has a slot and the event loop never allocates; a step can
//! carry a molecule at most two cells, negligible when `dt` is short against the
//! hopping time `1/γ`. Every event channel belongs to a slot, a cell with zero
//! molecules contributes no propensity, and an all-zero domain performs no
//! reaction work at all: [`SpatialStep::active_cells`] reports `0` for it.
//!
//! A cell can be [`SpatialSsa::pin`]ned to its current counts, which turns it
//! into a Dirichlet reservoir: it never reacts, emits from its fixed count,
//! absorbs arrivals and only moves its neighbour on a continuum edge.
//!
//! # Event selection and propensity updates
//!
//! The solver uses a **dependency graph** rather than a bounded candidate set.
//! Each slot owns `R` reaction channels and `4·S` hop channels with stable ids,
//! so a change to a slot's counts only invalidates that slot's channels: its
//! reactions depend on its own counts, and a hop `i → j` depends on `i` alone.
//! Firing a hop therefore refreshes exactly two slots (source and destination),
//! a bounded `2·(R + 4S)` set, and each refreshed channel is a point update in a
//! Fenwick tree, which keeps selection `O(log K)` and the update `O(log K)` per
//! channel instead of a scan over every active face.
//!
//! # Hybrid seam
//!
//! With a threshold set ([`SpatialSsa::with_threshold`]), cells whose total
//! count reaches the threshold switch to the deterministic continuum
//! description of [`crate::bridge`]: their reactions are evaluated at the cell
//! concentration `m / V` through the same rate laws used by
//! [`crate::bridge::ContinuumBridge`], and materialised into integer firings
//! through a carried fractional residual — the scheme
//! [`crate::bridge::HybridBridge`] uses for its continuum cells. Every event is
//! an integer stoichiometry change or an integer molecule transfer, so the
//! total molecule count is exactly conserved through any sequence of switches;
//! the fraction that is not yet materialised is bookkeeping, never molecules.
//! Edges that touch a continuum cell use the residual-carrying rounded flux of
//! the same bridge, so the seam is conservative in both directions.
//!
//! ```
//! use physis_reaction::spatial::{SpatialGrid, SpatialSsa};
//! use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec};
//!
//! let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
//! net.add_reaction(
//!     ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(0.5)),
//! )
//! .unwrap();
//! let grid = SpatialGrid::uniform(8, 1, 1.0, 1.0, 10.0).unwrap();
//! let mut solver = SpatialSsa::new(net, grid, 7).unwrap();
//! solver.seed(physis_space::Cell::new(0, 0), &[200, 0]).unwrap();
//! let report = solver.run(1.0, 0.01).unwrap();
//! assert!(report.conserved());
//! assert!(report.steps.iter().all(|step| step.active_cells > 0));
//! ```

mod fenwick;
mod solver;

pub use solver::{
    Diffusivity, SpatialError, SpatialGrid, SpatialRunReport, SpatialSsa, SpatialStep,
};
