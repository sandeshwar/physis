//! Dimensionally typed value types shared by every Physis compiler stage.
//!
//! The crate provides an exact dimensional type system:
//!
//! - [`Rational`] for exact exponents and scales that must stay cancelled;
//! - [`Dimension`] as rational exponents over the seven SI base dimensions;
//! - [`Unit`] and [`parse_unit`] to turn unit expressions such as
//!   `kg/(m*s²)` or `J/(kg*K)` into a unit;
//! - [`Quantity`], a numeric value with a unit, whose arithmetic enforces
//!   dimensional compatibility;
//! - [`SimpleRng`], the shared deterministic xorshift64* generator whose
//!   single-`u64` state round-trips through checkpoints.
//!
//! ```
//! use physis_core::{Quantity, parse_unit};
//!
//! let pressure = Quantity::new(101_325.0, parse_unit("Pa").unwrap());
//! assert_eq!(pressure.to_string(), "101325<Pa>");
//! assert_eq!(pressure.dimension(), parse_unit("kg/(m*s²)").unwrap().dimension());
//! ```
//!
//! Parsing failures are returned as [`UnitError`] values carrying the offending
//! expression and byte offset; they never panic.

pub mod dimension;
pub mod quantity;
pub mod rng;
pub mod unit;

pub use dimension::{Base, Dimension, RatioKind, Rational};
pub use quantity::{Quantity, QuantityError};
pub use rng::SimpleRng;
pub use unit::{Unit, UnitError, parse_unit};
