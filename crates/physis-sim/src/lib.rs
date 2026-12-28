//! CPU simulation models for Physis. The modules expose their state so
//! callers can choose their own initial conditions and output cadence.
//! Spatial coordinates and time steps are in SI units unless documented.

pub mod acoustics;
pub mod coast;
pub mod contact;
pub mod electrostatic;
pub mod electrothermal;
pub mod em;
pub mod flood3d;
pub mod frame;
pub mod gas;
pub mod geometry;
pub mod landscape;
pub mod liquid;
pub mod marine;
pub mod optics;
pub mod orbit;
pub mod seismic;
pub mod shallow;
pub mod truss;
pub mod weather;
