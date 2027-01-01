//! A piece: one shape filled with one material.

use physis_materials::MaterialRecord;

use crate::{BlockError, Library, Shape, invalid};

/// One shape filled with one material. Everything else is derived.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    shape: Shape,
    material: MaterialRecord,
    density: f64,
}

impl Piece {
    /// Fill `shape` with the material of that id.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] for an impossible size or for a liquid
    /// or gas, and [`BlockError::Material`] for an unknown material or one
    /// without a density.
    pub fn new(shape: Shape, material: &str, library: &Library) -> Result<Self, BlockError> {
        use physis_materials::MaterialClass::{Gas, Liquid};
        shape.validate()?;
        let record = library.materials.get(material)?;
        if matches!(record.class, Liquid | Gas) {
            return Err(invalid(format!(
                "a piece must be solid, but {material} is a {}",
                record.class.as_str()
            )));
        }
        let piece = Self {
            shape,
            density: record.require("density")?.value,
            material: record.clone(),
        };
        if !piece.mass().is_normal() || !piece.inertia().iter().all(|moment| moment.is_normal()) {
            return Err(invalid("the piece is too small or too large to compute"));
        }
        Ok(piece)
    }

    /// Another shape of the same material.
    pub(crate) fn reshaped(&self, shape: Shape) -> Self {
        Self {
            shape,
            ..self.clone()
        }
    }

    /// The shape, whose own coordinates start at the balance point.
    #[must_use]
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// The material record, as it was in the library.
    #[must_use]
    pub fn material(&self) -> &MaterialRecord {
        &self.material
    }

    /// Mass in kg.
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.density * self.shape.volume()
    }

    /// Moments of inertia about the shape's x, y and z axes, in kg m².
    #[must_use]
    pub fn inertia(&self) -> [f64; 3] {
        let mass = self.mass();
        self.shape.inertia_per_mass().map(|moment| mass * moment)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_and_inertia_follow_from_shape_and_density() {
        let library = Library::builtin().unwrap();
        let shape = Shape::Box {
            size: [0.1, 0.2, 0.3],
        };
        let piece = Piece::new(shape, "structural_steel", &library).unwrap();
        assert!((piece.mass() - 47.1).abs() < 1e-12);
        let expected = 47.1 * (0.04 + 0.09) / 12.0;
        assert!((piece.inertia()[0] - expected).abs() < 1e-12);
    }

    #[test]
    fn unknown_and_fluid_materials_are_refused_by_name() {
        let library = Library::builtin().unwrap();
        let shape = Shape::Sphere { radius: 0.1 };
        for id in ["unobtainium", "water_liquid", "dry_air"] {
            let error = Piece::new(shape, id, &library).unwrap_err();
            assert!(error.to_string().contains(id), "{error}");
        }
    }
}
