//! Spatial stochastic chemistry on sparse tiles.
//!
//! [`SpatialSsa`] keeps integer molecule counts per compartment and simulates
//! the full spatial chemical master equation exactly: reactions fire inside a
//! cell with the same propensity machinery as [`crate::stochastic`], and
//! diffusion is a set of first-order jumps between neighbouring cells. The
//! hopping rate of species `s` from one cell to each of its four neighbours is
//!
//! ```text
//! a_hop = Dₛ · A / h · c = Dₛ · A / h · m / (A h) = Dₛ m / h²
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
//! # Permeable walls (blueprint 5.4)
//!
//! [`SpatialSsa::set_wall`] replaces the hard `pin` with the finite-permeability
//! `couple CapillaryWall` boundary: the outer face of every boundary cell on a
//! side becomes a diffusive channel of area `A` whose net rate, per species, is
//!
//! ```text
//! p · A · (c_outside − c_inside)      molecules / s
//! ```
//!
//! with `c = n / V` the cell's own count concentration and the same
//! [`crate::bridge::Wall::flux`] the 1D solver uses. The signed rate is split
//! into two non-negative channels, `p·A·c_outside` inward and `p·A·n/V`
//! outward, so both directions are sampled as ordinary Gillespie events in
//! stochastic cells and materialised through a carried fractional residual in
//! continuum cells. Every transfer is an integer molecule move across the face,
//! counted in [`SpatialStep::wall_inflow`] / [`SpatialStep::wall_outflow`], so
//! `after + outflow == before + inflow` holds exactly
//! ([`SpatialStep::balance_holds`]). Pinning remains the `p → ∞` limit of the
//! same wall.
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

pub(crate) mod edges;
pub(crate) mod fenwick;
mod solver;

pub use solver::{
    Diffusivity, SpatialError, SpatialGrid, SpatialRunReport, SpatialSsa, SpatialStep, WallSide,
};

/// Check the total after replacing a batch, counting duplicate cells once.
/// Only build a set when the cheap upper bound cannot establish safety.
pub(crate) fn population_fits<C: Copy + Eq + std::hash::Hash>(
    existing: impl Iterator<Item = (C, u64)> + Clone,
    cells: &[C],
    total: u64,
) -> bool {
    let current: u128 = existing.clone().map(|(_, n)| u128::from(n)).sum();
    let limit = u128::from(u64::MAX);
    if (cells.len() as u128 * u128::from(total)).saturating_add(current) <= limit {
        return true;
    }
    let unique: std::collections::HashSet<_> = cells.iter().copied().collect();
    let remaining: u128 = existing
        .filter(|(cell, _)| !unique.contains(cell))
        .map(|(_, n)| u128::from(n))
        .sum();
    (unique.len() as u128 * u128::from(total)).saturating_add(remaining) <= limit
}
