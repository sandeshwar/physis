//! Reaction kinetics for Physis: rate laws, deterministic and stochastic
//! solvers, and the bridge between them.
//!
//! This crate implements the numerical half of blueprint 5.4 (`reaction` and
//! `couple` blocks for vascular oxygenation) and 6.2–6.3 (Gillespie/tau-leaping
//! selection and the stochastic-to-continuum transition). It consumes species
//! *names* and stoichiometry only; dimensional and stoichiometric checking stays
//! in `physis-physir`.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`rate`] | mass action, Michaelis–Menten (`Vmax`/`Km`), Arrhenius, power law |
//! | [`network`] | named species, reactions, stoichiometry, propensities |
//! | [`deterministic`] | RK4 with step-doubling and per-step error estimates |
//! | [`kinetics`] | sub-stepped RK4 in reaction extents, for operator-split cells |
//! | [`stochastic`] | Gillespie direct, fixed-step tau-leaping |
//! | [`rng`] | seeded xoshiro256\*\* / SplitMix64, no external crates |
//! | [`bridge`] | 1D diffusion, capillary-wall permeability, hybrid switching |
//! | [`spatial`] | compartment Gillespie on sparse `physis-space` tiles, diffusion jumps, hybrid seam |
//!
//! Everything is `f64`. The stochastic solvers use integer molecule counts, and
//! the hybrid bridge conserves the total count exactly across region switches.
//!
//! # Units
//!
//! Rate constants are normally per `mol/m³`, which is what the deterministic
//! solver takes. The solvers that count molecules ([`stochastic`], [`spatial`],
//! [`spatial3d`] and [`HybridBridge`]) form `counts / volume`, so they need
//! constants per `molecule/m³`: convert with
//! [`ReactionNetwork::in_molecule_units`].
//!
//! ```
//! use physis_reaction::{
//!     MassAction, ReactionNetwork, ReactionSpec, Rk4Config, integrate,
//! };
//!
//! let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
//! net.add_reaction(
//!     ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(0.5)),
//! )
//! .unwrap();
//!
//! let run = integrate(&net, &[1.0, 0.0], 2.0, &Rk4Config::with_tolerance(1e-10, 1e-10)).unwrap();
//! let a = run.final_state()[0];
//! assert!((a - (-1.0_f64).exp()).abs() < 1e-9);
//! ```

#![forbid(unsafe_code)]

pub mod bridge;
pub mod deterministic;
pub mod elements;
pub mod kinetics;
pub mod network;
pub mod rate;
pub mod rng;
pub mod sampling;
pub mod spatial;
pub mod spatial3d;
pub mod stochastic;

pub use bridge::{
    BridgeError, ContinuumBridge, DEFAULT_SWITCH_THRESHOLD, Grid1D, HybridBridge, HybridStep, Side,
    Wall,
};
pub use deterministic::{
    DeterministicError, Rk4Config, StepReport, Trajectory, integrate, integrate_fixed,
    rk4_step_plain, step_doubling,
};
pub use elements::{Formula, element_imbalance, element_totals, relative_drift};
pub use network::{
    NetworkError, Reaction, ReactionNetwork, ReactionSpec, SpeciesIndex, aerobic_respiration,
    reversible_pair,
};
pub use rate::{
    AVOGADRO, Arrhenius, BLUEPRINT_KM, BLUEPRINT_VMAX, GAS_CONSTANT, MassAction, MichaelisMenten,
    PowerLaw, RateError, RateLaw,
};
pub use rng::Rng;
pub use sampling::{binomial, exponential, poisson};
pub use stochastic::{SsaTrajectory, StochasticError, gillespie_direct, tau_leap};
