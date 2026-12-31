//! Material records, a format-versioned registry, and material assignment.
//!
//! The [`materials`] module defines the core record types
//! ([`MaterialRecord`], [`Property`], [`MaterialClass`]) and the builtin
//! library ([`builtin_library`]). The [`registry`] module provides the
//! format-versioned on-disk registry and the [`assignment`] module ties
//! named materials to simulation regions with provenance checks. The
//! [`pairs`] module holds friction and bounce, which belong to two
//! materials in contact.
//!
//! ```
//! use physis_materials::{MaterialClass, builtin_library};
//!
//! let library = builtin_library();
//! assert!(library.iter().all(|record| record.validate().is_ok()));
//! assert!(library.iter().any(|record| record.class == MaterialClass::Metal));
//! ```

pub mod assignment;
pub mod materials;
pub mod pairs;
pub mod registry;

pub use materials::{
    MaterialClass, MaterialError, MaterialRecord, Property, REFERENCE_TEMP_K, ROOM_TEMP_RANGE_K,
    builtin_library,
};
