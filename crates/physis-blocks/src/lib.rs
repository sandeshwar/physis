//! Physical building blocks: say what a thing is made of and its shape, and
//! its behaviour follows.
//!
//! This is stage 7 of ADR 0017. A [`Piece`] is one [`Shape`] filled with one
//! material, and an [`Object`] is several of them held together by [`Glue`].
//! Mass, balance point and inertia follow from the pieces. In their
//! [`Surroundings`], objects fall, bounce off each other, slide, tumble, turn on a
//! [`Hinge`], cool, bend and break without any behaviour being attached to them.
//!
//! - [`shape`] holds the shapes and their geometry;
//! - [`piece`] fills a shape with a material from the [`Library`];
//! - [`object`] glues pieces and objects together;
//! - [`scene`] puts objects in their surroundings and moves time forward;
//! - [`language`] builds objects and scenes from `.phys` files;
//! - [`report`] says where the energy went, what broke, which values were used,
//!   and which effects were computed or left out.
//!
//! No number is invented. If a run needs a value that the library does not
//! have, it stops and names it. [`Scene::assume`] supplies one, and the report
//! marks it as assumed. All quantities are in SI units.
//!
//! ```
//! use physis_blocks::{Floor, Library, PairProperty, Piece, Scene, Shape, State, Surroundings};
//!
//! let library = Library::builtin()?;
//! let ball = Piece::new(Shape::Sphere { radius: 0.05 }, "structural_steel", &library)?;
//! let surroundings = Surroundings {
//!     floor: Some(Floor::level("structural_steel", 0.0)),
//!     ..Surroundings::earth()
//! };
//! let start = State::at([0.0, 0.0, 1.05], 293.15);
//! let mut scene = Scene::new(ball, start, surroundings, library)?;
//!
//! // The fourth bounce is slower than any bounce that was measured.
//! let stopped = scene.advance(3.0).unwrap_err();
//! assert!(stopped.to_string().contains("impact speed for restitution"));
//! assert_eq!(scene.hits().len(), 3);
//!
//! scene.assume(PairProperty::Restitution, 0.7)?;
//! scene.advance(3.0)?;
//! println!("{}", scene.report());
//! # Ok::<(), physis_blocks::BlockError>(())
//! ```
//!
//! A hammer is two pieces and a layer of glue:
//!
//! ```
//! use physis_blocks::{Glue, Joint, Library, Object, Piece, Shape, Side, Spot};
//!
//! let library = Library::builtin()?;
//! let handle = Shape::Cylinder { radius: 0.015, height: 0.3 };
//! let head = Shape::Box { size: [0.1, 0.03, 0.03] };
//! let glue = Glue { material: "pmma".to_string(), thickness: 2e-4 };
//!
//! let handle = Piece::new(handle, "oak_along_grain", &library)?;
//! let mut hammer = Object::new("hammer", "handle", handle);
//! let joint = Joint::new(Spot::on(Side::Top), Spot::on(Side::Bottom), glue);
//! let head = Piece::new(head, "structural_steel", &library)?;
//! hammer.glue("head", head, &joint, &library)?;
//!
//! // Most of the mass is in the head, so the balance point is near it.
//! assert!(hammer.mass() > 0.8 && hammer.balance_point()[2] > 0.13);
//! # Ok::<(), physis_blocks::BlockError>(())
//! ```

mod drag;
mod effects;
mod field;
mod heat;
mod inside;
pub mod language;
mod motion;
pub mod object;
mod overlap;
pub mod piece;
mod press;
pub mod report;
pub mod scene;
pub mod shape;
mod solids;
mod surfaces;
mod swing;
mod vector;
mod walls;

use std::error::Error;
use std::fmt;

use physis_materials::{MaterialError, pairs::PairLibrary, registry::MaterialLibrary};

pub use object::{Glue, Joint, Object, Spot, Swivel};
pub use physis_materials::pairs::PairProperty;
pub use piece::Piece;
pub use report::{
    Bend, Break, Effect, EnergyRecord, Failure, Hanging, Hit, Load, Origin, Report, Treatment,
    UsedValue,
};
pub use scene::{Air, Floor, Hinge, Scene, State, Surroundings, Tolerances};
pub use shape::{Shape, Side};
pub use solids::ASSUMABLE;

/// Where blocks look up material values.
#[derive(Clone, Debug, PartialEq)]
pub struct Library {
    /// Properties of single materials.
    pub materials: MaterialLibrary,
    /// Friction, bounce and heat flow of two materials in contact.
    pub pairs: PairLibrary,
}

impl Library {
    /// The values shipped with Physis.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Material`] if the shipped data is invalid, which a
    /// test rules out.
    pub fn builtin() -> Result<Self, BlockError> {
        Ok(Self {
            materials: MaterialLibrary::builtin()?,
            pairs: PairLibrary::builtin()?,
        })
    }
}

/// Why a block could not be built or a run could not go on.
#[derive(Clone, Debug, PartialEq)]
pub enum BlockError {
    /// A material value is missing or used outside its range. The message names
    /// the material and the value.
    Material(MaterialError),
    /// A size, state or setting that makes no physical sense.
    Invalid(String),
    /// The contact solver could not complete a step.
    Solver(String),
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Material(error) => error.fmt(f),
            Self::Invalid(message) => write!(f, "{message}"),
            Self::Solver(message) => write!(f, "contact solver: {message}"),
        }
    }
}

impl Error for BlockError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Material(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MaterialError> for BlockError {
    fn from(error: MaterialError) -> Self {
        Self::Material(error)
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> BlockError {
    BlockError::Invalid(message.into())
}
