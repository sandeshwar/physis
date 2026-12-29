//! CPU simulation models for Physis. The modules expose their state so
//! callers can choose their own initial conditions and output cadence.
//! Spatial coordinates and time steps are in SI units unless documented.

pub mod acoustics;
pub mod aero6dof;
pub mod astro;
pub mod atmosphere;
pub mod coast;
pub mod contact;
pub mod earth;
pub mod ecology;
pub mod electrostatic;
pub mod electrothermal;
pub mod em;
pub mod eos;
pub mod flood3d;
pub mod frame;
pub mod gas;
pub mod geometry;
pub mod induction;
pub mod landscape;
pub mod liquid;
pub mod marine;
pub mod md;
pub mod ocean;
pub mod optics;
pub mod orbit;
pub mod perturbations;
pub mod polarization;
pub mod quantum;
pub mod radiation;
pub mod reacting_flow;
pub mod scenarios;
pub mod seismic;
pub mod shallow;
pub mod thermoelastic;
pub mod truss;
pub mod weather;
