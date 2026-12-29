//! Materials for the reference 2D solver.
//!
//! Property values are constructed as [`Quantity`] values and converted into
//! SI once, so the dimensional checking lives in `physis-core` instead of being
//! re-derived here. The solver then works with plain `f64` base-SI numbers.

use std::fmt;

use physis_core::{Quantity, QuantityError, parse_unit};

/// A homogeneous material described by scalar transport properties.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    name: String,
    density: f64,
    heat_capacity: f64,
    conductivity: f64,
    dynamic_viscosity: f64,
    thermal_expansion: f64,
    reference_temperature: f64,
}

/// Why a material could not be built from the supplied quantities.
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialError {
    /// A property was expressed in a unit of the wrong dimension.
    Property {
        /// Name of the offending property.
        property: &'static str,
        /// The conversion failure reported by `physis-core`.
        source: QuantityError,
    },
}

impl fmt::Display for MaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MaterialError::Property { property, source } => {
                write!(
                    f,
                    "material property `{property}` is not convertible: {source}"
                )
            }
        }
    }
}

impl std::error::Error for MaterialError {}

impl Material {
    /// Builds a material from dimensionally checked properties.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::Property`] when a property cannot be converted
    /// into kg/m³, J/(kg·K), W/(m·K), Pa·s, 1/K and K respectively.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        density: &Quantity,
        heat_capacity: &Quantity,
        conductivity: &Quantity,
        dynamic_viscosity: &Quantity,
        thermal_expansion: &Quantity,
        reference_temperature: &Quantity,
    ) -> Result<Self, MaterialError> {
        Ok(Self {
            name: name.into(),
            density: to_si(density, "kg/m^3", "density")?,
            heat_capacity: to_si(heat_capacity, "J/(kg*K)", "heat_capacity")?,
            conductivity: to_si(conductivity, "W/(m*K)", "conductivity")?,
            dynamic_viscosity: to_si(dynamic_viscosity, "Pa*s", "dynamic_viscosity")?,
            thermal_expansion: to_si(thermal_expansion, "1/K", "thermal_expansion")?,
            reference_temperature: to_si(reference_temperature, "K", "reference_temperature")?,
        })
    }

    /// Water at room temperature, from the blueprint's example A.
    pub fn water() -> Self {
        blueprint(
            "Water",
            [
                (998.0, "kg/m^3"),
                (4184.0, "J/(kg*K)"),
                (0.60, "W/(m*K)"),
                (1.0e-3, "Pa*s"),
                (2.1e-4, "1/K"),
                (293.15, "K"),
            ],
        )
    }

    /// Mild steel, from the blueprint's example A.
    pub fn steel() -> Self {
        blueprint(
            "Steel",
            [
                (7850.0, "kg/m^3"),
                (490.0, "J/(kg*K)"),
                (45.0, "W/(m*K)"),
                (0.0, "Pa*s"),
                (0.0, "1/K"),
                (293.15, "K"),
            ],
        )
    }

    /// Material name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Mass density in kg/m³.
    pub fn density(&self) -> f64 {
        self.density
    }

    /// Specific heat capacity in J/(kg·K).
    pub fn heat_capacity(&self) -> f64 {
        self.heat_capacity
    }

    /// Thermal conductivity in W/(m·K).
    pub fn conductivity(&self) -> f64 {
        self.conductivity
    }

    /// Dynamic viscosity in Pa·s.
    pub fn dynamic_viscosity(&self) -> f64 {
        self.dynamic_viscosity
    }

    /// Volumetric thermal expansion coefficient in 1/K.
    pub fn thermal_expansion(&self) -> f64 {
        self.thermal_expansion
    }

    /// Reference temperature in K.
    pub fn reference_temperature(&self) -> f64 {
        self.reference_temperature
    }

    /// Volumetric heat capacity in J/(m³·K).
    pub fn volumetric_heat_capacity(&self) -> f64 {
        self.density * self.heat_capacity
    }

    /// Thermal diffusivity in m²/s.
    pub fn thermal_diffusivity(&self) -> f64 {
        self.conductivity / self.volumetric_heat_capacity()
    }
}

fn to_si(quantity: &Quantity, unit: &str, property: &'static str) -> Result<f64, MaterialError> {
    let target = parse_unit(unit).map_err(|error| MaterialError::Property {
        property,
        source: QuantityError::IncompatibleUnit {
            value_unit: quantity.unit().symbol().to_string(),
            target_unit: error.text().to_string(),
        },
    })?;
    quantity
        .to_unit(&target)
        .map(|converted| converted.value())
        .map_err(|source| MaterialError::Property { property, source })
}

fn blueprint(name: &'static str, properties: [(f64, &str); 6]) -> Material {
    let quantity = |index: usize| {
        Quantity::new(
            properties[index].0,
            parse_unit(properties[index].1).expect("blueprint units are valid"),
        )
    };
    Material::new(
        name,
        &quantity(0),
        &quantity(1),
        &quantity(2),
        &quantity(3),
        &quantity(4),
        &quantity(5),
    )
    .expect("blueprint properties have the expected dimensions")
}

#[cfg(test)]
mod tests {
    use super::{Material, MaterialError};
    use physis_core::{Quantity, parse_unit};

    #[test]
    fn water_matches_the_blueprint_constants() {
        let water = Material::water();
        assert_eq!(water.name(), "Water");
        assert_eq!(water.density(), 998.0);
        assert_eq!(water.heat_capacity(), 4184.0);
        assert_eq!(water.conductivity(), 0.60);
        assert_eq!(water.dynamic_viscosity(), 1.0e-3);
        assert!((water.thermal_expansion() - 2.1e-4).abs() < 1e-18);
        assert_eq!(water.reference_temperature(), 293.15);
        assert!((water.volumetric_heat_capacity() - 998.0 * 4184.0).abs() < 1e-6);
    }

    #[test]
    fn steel_diffusivity_is_conductivity_over_capacity() {
        let steel = Material::steel();
        let expected = 45.0 / (7850.0 * 490.0);
        assert!((steel.thermal_diffusivity() - expected).abs() < 1e-18);
        assert!(steel.thermal_diffusivity() > 10.0 * Material::water().thermal_diffusivity());
    }

    #[test]
    fn quantities_are_converted_into_si() {
        // A density given in g/cm³ must arrive as kg/m³.
        let material = Material::new(
            format!("Test-{}", 42),
            &Quantity::new(1.0, parse_unit("g/cm^3").unwrap()),
            &Quantity::new(1000.0, parse_unit("J/(kg*K)").unwrap()),
            &Quantity::new(1.0, parse_unit("W/(m*K)").unwrap()),
            &Quantity::new(0.0, parse_unit("Pa*s").unwrap()),
            &Quantity::new(0.0, parse_unit("1/K").unwrap()),
            &Quantity::new(300.0, parse_unit("K").unwrap()),
        )
        .unwrap();
        assert_eq!(material.name(), "Test-42");
        assert!((material.density() - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn wrong_dimension_is_reported_not_panicked() {
        let material = Material::new(
            "Broken",
            &Quantity::new(1.0, parse_unit("m").unwrap()),
            &Quantity::new(1000.0, parse_unit("J/(kg*K)").unwrap()),
            &Quantity::new(1.0, parse_unit("W/(m*K)").unwrap()),
            &Quantity::new(0.0, parse_unit("Pa*s").unwrap()),
            &Quantity::new(0.0, parse_unit("1/K").unwrap()),
            &Quantity::new(300.0, parse_unit("K").unwrap()),
        );
        assert!(matches!(
            material,
            Err(MaterialError::Property {
                property: "density",
                ..
            })
        ));
    }
}
