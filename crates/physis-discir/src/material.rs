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
    /// A property value is not physically admissible.
    NonPhysical {
        /// Name of the offending property.
        property: &'static str,
        /// The offending value, converted to SI units.
        value: f64,
        /// Short description of the required condition.
        requirement: &'static str,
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
            MaterialError::NonPhysical {
                property,
                value,
                requirement,
            } => write!(
                f,
                "material property `{property}` value {value} is not physically admissible: must be {requirement}"
            ),
        }
    }
}

impl std::error::Error for MaterialError {}

impl Material {
    /// Builds a material from dimensionally checked properties.
    ///
    /// Properties are converted to SI through [`physis_core`] and checked for
    /// physical admissibility: density must be positive; heat capacity,
    /// conductivity and dynamic viscosity must be non-negative; thermal
    /// expansion must be finite; reference temperature must be non-negative,
    /// and strictly positive whenever thermal expansion is nonzero (a buoyant
    /// thermal model references absolute temperature). Any material with a
    /// thermal model must have a strictly positive heat capacity. A pure
    /// flow-only material may pass zero heat capacity, conductivity, thermal
    /// expansion and reference temperature — the sentinel used by the
    /// open-channel lowering, which needs only density and viscosity. A zero
    /// reference temperature with zero thermal expansion is accepted as an
    /// offset reference for pure-conduction or nondimensional setups (the
    /// existing nondimensional conjugate-convection fixture); negative values
    /// are never accepted.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::Property`] when a property cannot be converted
    /// into kg/m³, J/(kg·K), W/(m·K), Pa·s, 1/K and K respectively.
    /// Returns [`MaterialError::NonPhysical`] when a converted value fails the
    /// admissibility checks above.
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
        let density = to_si(density, "kg/m^3", "density")?;
        let heat_capacity = to_si(heat_capacity, "J/(kg*K)", "heat_capacity")?;
        let conductivity = to_si(conductivity, "W/(m*K)", "conductivity")?;
        let dynamic_viscosity = to_si(dynamic_viscosity, "Pa*s", "dynamic_viscosity")?;
        let thermal_expansion = to_si(thermal_expansion, "1/K", "thermal_expansion")?;
        let reference_temperature = to_si(reference_temperature, "K", "reference_temperature")?;
        check_admissible(
            density,
            heat_capacity,
            conductivity,
            dynamic_viscosity,
            thermal_expansion,
            reference_temperature,
        )?;
        Ok(Self {
            name: name.into(),
            density,
            heat_capacity,
            conductivity,
            dynamic_viscosity,
            thermal_expansion,
            reference_temperature,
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

fn require(
    property: &'static str,
    value: f64,
    condition: bool,
    requirement: &'static str,
) -> Result<(), MaterialError> {
    if condition {
        Ok(())
    } else {
        Err(MaterialError::NonPhysical {
            property,
            value,
            requirement,
        })
    }
}

fn check_admissible(
    density: f64,
    heat_capacity: f64,
    conductivity: f64,
    dynamic_viscosity: f64,
    thermal_expansion: f64,
    reference_temperature: f64,
) -> Result<(), MaterialError> {
    require(
        "density",
        density,
        density.is_finite() && density > 0.0,
        "positive and finite",
    )?;
    require(
        "heat_capacity",
        heat_capacity,
        heat_capacity.is_finite() && heat_capacity >= 0.0,
        "non-negative and finite",
    )?;
    require(
        "conductivity",
        conductivity,
        conductivity.is_finite() && conductivity >= 0.0,
        "non-negative and finite",
    )?;
    require(
        "dynamic_viscosity",
        dynamic_viscosity,
        dynamic_viscosity.is_finite() && dynamic_viscosity >= 0.0,
        "non-negative and finite",
    )?;
    require(
        "thermal_expansion",
        thermal_expansion,
        thermal_expansion.is_finite(),
        "finite",
    )?;
    require(
        "reference_temperature",
        reference_temperature,
        reference_temperature.is_finite() && reference_temperature >= 0.0,
        "non-negative and finite",
    )?;
    // A pure flow-only material (for example the open-channel lowering, which
    // binds only density and viscosity) carries zero thermal placeholders and
    // a zero reference temperature. Everything else is thermally active and
    // must have positive heat capacity and an absolute reference temperature.
    let flow_only = heat_capacity == 0.0
        && conductivity == 0.0
        && thermal_expansion == 0.0
        && reference_temperature == 0.0;
    if !flow_only {
        require(
            "heat_capacity",
            heat_capacity,
            heat_capacity > 0.0,
            "positive for any material with a thermal model (only a pure flow-only material may use zero)",
        )?;
    }
    if thermal_expansion != 0.0 {
        require(
            "reference_temperature",
            reference_temperature,
            reference_temperature > 0.0,
            "positive for a buoyant material with nonzero thermal expansion (kelvin is an absolute scale)",
        )?;
    }
    Ok(())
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

    fn build(
        density: f64,
        heat_capacity: f64,
        conductivity: f64,
        dynamic_viscosity: f64,
        thermal_expansion: f64,
        reference_temperature: f64,
    ) -> Result<Material, MaterialError> {
        let quantity = |value: f64, unit: &str| Quantity::new(value, parse_unit(unit).unwrap());
        Material::new(
            "Test",
            &quantity(density, "kg/m^3"),
            &quantity(heat_capacity, "J/(kg*K)"),
            &quantity(conductivity, "W/(m*K)"),
            &quantity(dynamic_viscosity, "Pa*s"),
            &quantity(thermal_expansion, "1/K"),
            &quantity(reference_temperature, "K"),
        )
    }

    fn assert_nonphysical(result: Result<Material, MaterialError>, property: &str) {
        match result {
            Err(MaterialError::NonPhysical { property: got, .. }) => assert_eq!(got, property),
            other => panic!("expected NonPhysical({property}), got {other:?}"),
        }
    }

    #[test]
    fn rejects_nonphysical_properties() {
        assert_nonphysical(build(0.0, 1000.0, 1.0, 0.0, 0.0, 300.0), "density");
        assert_nonphysical(build(-1.0, 1000.0, 1.0, 0.0, 0.0, 300.0), "density");
        assert_nonphysical(build(f64::NAN, 1000.0, 1.0, 0.0, 0.0, 300.0), "density");
        // Zero heat capacity is rejected once any thermal property is active.
        assert_nonphysical(build(1.0, 0.0, 1.0, 0.0, 0.0, 300.0), "heat_capacity");
        assert_nonphysical(build(1.0, -1.0, 1.0, 0.0, 0.0, 300.0), "heat_capacity");
        assert_nonphysical(build(1.0, 1000.0, -1.0, 0.0, 0.0, 300.0), "conductivity");
        assert_nonphysical(
            build(1.0, 1000.0, 1.0, -0.1, 0.0, 300.0),
            "dynamic_viscosity",
        );
        assert_nonphysical(
            build(1.0, 1000.0, 1.0, 0.0, f64::NAN, 300.0),
            "thermal_expansion",
        );
        assert_nonphysical(
            build(1.0, 1000.0, 1.0, 0.0, 0.0, -10.0),
            "reference_temperature",
        );
        assert_nonphysical(
            build(1.0, 1000.0, 1.0, 0.0, 0.0, f64::INFINITY),
            "reference_temperature",
        );
        // A buoyant material (nonzero thermal expansion) needs an absolute
        // positive reference temperature; zero is not accepted there.
        assert_nonphysical(
            build(1.0, 1000.0, 1.0, 0.0, 1.0e-4, 0.0),
            "reference_temperature",
        );
        assert_nonphysical(build(1.0, 0.0, 0.0, 0.0, 0.0, 300.0), "heat_capacity");

        let error = build(-1.0, 1000.0, 1.0, 0.0, 0.0, 300.0).unwrap_err();
        let text = error.to_string();
        assert!(text.contains("density"), "{text}");
        assert!(text.contains("positive"), "{text}");
    }

    #[test]
    fn accepts_zero_transport_limits_and_the_flow_only_sentinel() {
        // An insulating, inviscid thermal material is admissible.
        let insulating = build(1.0, 1000.0, 0.0, 0.0, 0.0, 300.0).unwrap();
        assert_eq!(insulating.conductivity(), 0.0);
        assert_eq!(insulating.dynamic_viscosity(), 0.0);
        assert_eq!(insulating.reference_temperature(), 300.0);

        // Pure-conduction / nondimensional materials may use zero as an
        // offset reference temperature (no thermal expansion references an
        // absolute scale).
        let offset = build(1.0, 1000.0, 1.0, 0.0, 0.0, 0.0).unwrap();
        assert_eq!(offset.reference_temperature(), 0.0);
        let buoyant = build(1.0, 1000.0, 1.0, 0.0, 1.0e-4, 300.0).unwrap();
        assert_eq!(buoyant.thermal_expansion(), 1.0e-4);
        assert_eq!(buoyant.reference_temperature(), 300.0);

        // The flow-only lowering passes zero thermal placeholders and T_ref = 0;
        // only density and viscosity are meaningful.
        let flow_only = build(1000.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0).unwrap();
        assert_eq!(flow_only.density(), 1000.0);
        assert_eq!(flow_only.dynamic_viscosity(), 1.0e-3);
        assert_eq!(flow_only.heat_capacity(), 0.0);
        assert_eq!(flow_only.conductivity(), 0.0);
        assert_eq!(flow_only.reference_temperature(), 0.0);
    }
}
