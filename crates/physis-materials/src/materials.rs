//! Core material record types and the builtin material library.
//!
//! A [`MaterialRecord`] carries a stable string id, a [`MaterialClass`],
//! a revision number, a human-readable source string, a list of scalar
//! [`Property`] values, an applicable temperature and pressure window,
//! a constitutive-model label, and free-form notes.
//!
//! Property values are nominal values at [`REFERENCE_TEMP_K`] (293.15 K,
//! i.e. 20 degrees Celsius). [`MaterialRecord::property_at`] applies a
//! quadratic-in-temperature model
//!
//! ```text
//! value(T) = value * (1 + temp_coeff_per_k * (T - REFERENCE_TEMP_K)
//!                     + temp_coeff2_per_k2 * (T - REFERENCE_TEMP_K)^2)
//! ```
//!
//! and rejects temperatures outside the applicable range. The
//! [`builtin_library`] function returns the shipped dataset: at least
//! one material per class, each at revision 1, with typical published
//! handbook values and a source string naming the kind of reference the
//! values were taken from. Uncertainties in the builtin data are typical
//! spreads across grades and sources, not standard uncertainties of a
//! single measurement.

use std::error::Error;
use std::fmt;

/// Reference temperature at which all property values are nominal, in kelvin.
pub const REFERENCE_TEMP_K: f64 = 293.15;

/// Broad physical class of a material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialClass {
    /// Metals and alloys.
    Metal,
    /// Cementitious structural material such as concrete.
    Concrete,
    /// Unit masonry such as fired clay brick.
    Masonry,
    /// Timber and other wood products.
    Wood,
    /// Soils and unconsolidated granular media.
    Soil,
    /// Natural rock.
    Rock,
    /// Liquids.
    Liquid,
    /// Gases.
    Gas,
    /// Glasses and amorphous transparent solids.
    Glass,
    /// Technical ceramics.
    Ceramic,
    /// Polymers.
    Polymer,
    /// Fibre-reinforced or otherwise heterogeneous composites.
    Composite,
    /// Elemental or compound semiconductors.
    Semiconductor,
}

impl MaterialClass {
    /// Lowercase label for this class, for example `metal` or `semiconductor`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Metal => "metal",
            Self::Concrete => "concrete",
            Self::Masonry => "masonry",
            Self::Wood => "wood",
            Self::Soil => "soil",
            Self::Rock => "rock",
            Self::Liquid => "liquid",
            Self::Gas => "gas",
            Self::Glass => "glass",
            Self::Ceramic => "ceramic",
            Self::Polymer => "polymer",
            Self::Composite => "composite",
            Self::Semiconductor => "semiconductor",
        }
    }

    /// Parse a lowercase class label as produced by [`MaterialClass::as_str`].
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "metal" => Some(Self::Metal),
            "concrete" => Some(Self::Concrete),
            "masonry" => Some(Self::Masonry),
            "wood" => Some(Self::Wood),
            "soil" => Some(Self::Soil),
            "rock" => Some(Self::Rock),
            "liquid" => Some(Self::Liquid),
            "gas" => Some(Self::Gas),
            "glass" => Some(Self::Glass),
            "ceramic" => Some(Self::Ceramic),
            "polymer" => Some(Self::Polymer),
            "composite" => Some(Self::Composite),
            "semiconductor" => Some(Self::Semiconductor),
            _ => None,
        }
    }
}

/// One scalar property of a material, nominal at [`REFERENCE_TEMP_K`].
#[derive(Clone, Debug, PartialEq)]
pub struct Property {
    /// Property name, for example `density` or `youngs_modulus`.
    pub name: String,
    /// Nominal value at [`REFERENCE_TEMP_K`], expressed in `unit`.
    pub value: f64,
    /// Unit string for `value`, for example `kg/m^3` or `Pa`.
    pub unit: String,
    /// Typical absolute uncertainty or spread, in the same unit as `value`.
    pub uncertainty: f64,
    /// Linear temperature coefficient in 1/K around the reference temperature.
    ///
    /// The value at temperature `T` is `value * (1 + c1 * dT + c2 * dT^2)`
    /// with `dT = T - REFERENCE_TEMP_K`, `c1 = temp_coeff_per_k`, and
    /// `c2 = temp_coeff2_per_k2`.
    ///
    /// A zero linear coefficient removes the linear term; together with
    /// a zero quadratic coefficient the value is treated as temperature
    /// independent within the applicable range.
    pub temp_coeff_per_k: f64,
    /// Quadratic temperature coefficient in 1/K^2 around the reference
    /// temperature.
    ///
    /// The value at temperature `T` includes the term
    /// `temp_coeff2_per_k2 * (T - REFERENCE_TEMP_K)^2` alongside the
    /// linear term. A coefficient of zero reduces the temperature model
    /// to the linear one. Every builtin property currently carries a
    /// quadratic coefficient of zero; the field exists so individual
    /// records can model curvature without a format change.
    pub temp_coeff2_per_k2: f64,
}

/// Errors produced by material record lookup, validation, and registries.
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialError {
    /// No material or property with the given name was found.
    ///
    /// For property lookup the payload is the requested property name.
    /// For registry lookup the payload is the requested material id.
    NotFound(String),
    /// A value lies outside the applicable range of a material record.
    OutOfApplicableRange {
        /// Id of the material record whose range was violated.
        material: String,
        /// What was measured, for example `temperature` or `pressure`.
        what: String,
        /// The offending value.
        value: f64,
        /// Inclusive lower bound of the applicable range.
        min: f64,
        /// Inclusive upper bound of the applicable range.
        max: f64,
    },
    /// A material record is internally inconsistent.
    ///
    /// The payload describes the problem found by
    /// [`MaterialRecord::validate`].
    InvalidRecord(String),
    /// A registry already contains a material with this id.
    DuplicateId(String),
    /// A serialised registry uses an unsupported format version.
    UnsupportedFormat(u32),
}

impl fmt::Display for MaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(name) => write!(f, "material property not found: {name}"),
            Self::OutOfApplicableRange {
                material,
                what,
                value,
                min,
                max,
            } => {
                write!(
                    f,
                    "{what} {value} for material {material} is outside the applicable range [{min}, {max}]"
                )
            }
            Self::InvalidRecord(message) => write!(f, "invalid material record: {message}"),
            Self::DuplicateId(id) => write!(f, "duplicate material id: {id}"),
            Self::UnsupportedFormat(version) => {
                write!(f, "unsupported material format version: {version}")
            }
        }
    }
}

impl Error for MaterialError {}

/// A single versioned material record.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialRecord {
    /// Stable machine-readable id, for example `structural_steel`.
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Broad physical class of the material.
    pub class: MaterialClass,
    /// Record revision; must be at least 1.
    pub revision: u32,
    /// Reference the values were taken from, for example a handbook or
    /// textbook name plus a note that the values are typical.
    pub source: String,
    /// Scalar properties, nominal at [`REFERENCE_TEMP_K`].
    pub properties: Vec<Property>,
    /// Inclusive lower bound of the applicable temperature range, in kelvin.
    pub min_temp_k: f64,
    /// Inclusive upper bound of the applicable temperature range, in kelvin.
    pub max_temp_k: f64,
    /// Inclusive lower bound of the applicable pressure range, in pascals.
    pub min_pressure_pa: f64,
    /// Inclusive upper bound of the applicable pressure range, in pascals.
    pub max_pressure_pa: f64,
    /// Constitutive model label, for example `linear_elastic_isotropic`.
    pub constitutive: String,
    /// Free-form notes: scope limits, anisotropy caveats, and modelling
    /// assumptions that are not captured by the numeric fields.
    pub notes: String,
}

impl MaterialRecord {
    /// Look up a property by name, for example `density`.
    #[must_use]
    pub fn property(&self, name: &str) -> Option<&Property> {
        self.properties
            .iter()
            .find(|property| property.name == name)
    }

    /// Value of a property at `temp_k` under the quadratic temperature
    /// model `value * (1 + c1 * dT + c2 * dT^2)` with `dT = temp_k -
    /// REFERENCE_TEMP_K`, `c1 = temp_coeff_per_k`, and
    /// `c2 = temp_coeff2_per_k2`.
    ///
    /// Returns [`MaterialError::OutOfApplicableRange`] with `what` set to
    /// `temperature` when `temp_k` is outside the inclusive applicable
    /// temperature range (including non-finite temperatures), and
    /// [`MaterialError::NotFound`] when the record has no property with
    /// the requested name. The temperature range is checked first.
    ///
    /// # Errors
    ///
    /// See the error cases in the method documentation above.
    pub fn property_at(&self, name: &str, temp_k: f64) -> Result<f64, MaterialError> {
        self.check_range("temperature", temp_k, self.min_temp_k, self.max_temp_k)?;
        let property = self
            .property(name)
            .ok_or_else(|| MaterialError::NotFound(name.to_string()))?;
        let dt = temp_k - REFERENCE_TEMP_K;
        Ok(property.value
            * (1.0 + property.temp_coeff_per_k * dt + property.temp_coeff2_per_k2 * dt * dt))
    }

    /// Check that `temp_k` and `pressure_pa` both lie inside the inclusive
    /// applicable ranges of this record.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::OutOfApplicableRange`] with `what` set to
    /// `temperature` or `pressure` for the first violated range.
    pub fn validate_at(&self, temp_k: f64, pressure_pa: f64) -> Result<(), MaterialError> {
        self.check_range("temperature", temp_k, self.min_temp_k, self.max_temp_k)?;
        self.check_range(
            "pressure",
            pressure_pa,
            self.min_pressure_pa,
            self.max_pressure_pa,
        )
    }

    /// Check the internal consistency of this record.
    ///
    /// Requirements: a nonempty id (ignoring surrounding whitespace), a
    /// revision of at least 1, finite and ordered temperature and pressure
    /// ranges, finite property values, finite and nonnegative property
    /// uncertainties, and finite linear and quadratic temperature
    /// coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidRecord`] describing the first
    /// problem found.
    pub fn validate(&self) -> Result<(), MaterialError> {
        if self.id.trim().is_empty() {
            return Err(MaterialError::InvalidRecord(
                "material id must be nonempty".to_string(),
            ));
        }
        let bad = |message: String| {
            MaterialError::InvalidRecord(format!("material {}: {message}", self.id))
        };
        if self.revision == 0 {
            return Err(bad("revision must be at least 1".to_string()));
        }
        if !self.min_temp_k.is_finite()
            || !self.max_temp_k.is_finite()
            || self.min_temp_k > self.max_temp_k
        {
            return Err(bad(format!(
                "temperature range [{}, {}] must be finite and ordered",
                self.min_temp_k, self.max_temp_k
            )));
        }
        if !self.min_pressure_pa.is_finite()
            || !self.max_pressure_pa.is_finite()
            || self.min_pressure_pa > self.max_pressure_pa
        {
            return Err(bad(format!(
                "pressure range [{}, {}] must be finite and ordered",
                self.min_pressure_pa, self.max_pressure_pa
            )));
        }
        for property in &self.properties {
            if !property.value.is_finite() {
                return Err(bad(format!(
                    "property {} has a non-finite value {}",
                    property.name, property.value
                )));
            }
            if !property.uncertainty.is_finite() || property.uncertainty < 0.0 {
                return Err(bad(format!(
                    "property {} has an invalid uncertainty {}",
                    property.name, property.uncertainty
                )));
            }
            if !property.temp_coeff_per_k.is_finite() {
                return Err(bad(format!(
                    "property {} has a non-finite temperature coefficient {}",
                    property.name, property.temp_coeff_per_k
                )));
            }
            if !property.temp_coeff2_per_k2.is_finite() {
                return Err(bad(format!(
                    "property {} has a non-finite quadratic temperature coefficient {}",
                    property.name, property.temp_coeff2_per_k2
                )));
            }
        }
        Ok(())
    }

    fn check_range(&self, what: &str, value: f64, min: f64, max: f64) -> Result<(), MaterialError> {
        if value.is_finite() && (min..=max).contains(&value) {
            Ok(())
        } else {
            Err(MaterialError::OutOfApplicableRange {
                material: self.id.clone(),
                what: what.to_string(),
                value,
                min,
                max,
            })
        }
    }
}

fn prop(name: &str, value: f64, unit: &str, uncertainty: f64, temp_coeff_per_k: f64) -> Property {
    Property {
        name: name.to_string(),
        value,
        unit: unit.to_string(),
        uncertainty,
        temp_coeff_per_k,
        temp_coeff2_per_k2: 0.0,
    }
}

/// The builtin material library shipped with this crate.
///
/// The library contains at least one material per [`MaterialClass`] (20
/// records in total), each at revision 1. Values are typical published
/// handbook values nominal at [`REFERENCE_TEMP_K`]; the `source` field of
/// each record names the kind of reference the values come from.
/// `uncertainty` fields are typical spreads across grades, compositions,
/// and sources rather than standard uncertainties of a single specimen,
/// and must not be read as fabricated precision.
///
/// Temperature coefficients are zero for nearly every property: within
/// the stated applicable ranges only two effects are modelled, namely
/// the density of liquid water (`-2.1e-4` per K around the reference
/// temperature) and the density of dry air (`-1/REFERENCE_TEMP_K` per K,
/// the constant-pressure ideal-gas approximation). Because
/// [`MaterialRecord::property_at`] does not take pressure, the air
/// density coefficient implicitly assumes approximately constant
/// pressure. Every other property is treated as temperature
/// independent inside its applicable range, which is a deliberate
/// simplification of this dataset rather than a physical claim.
/// Quadratic temperature coefficients (`temp_coeff2_per_k2`) are zero
/// for every builtin property, so builtin records currently follow the
/// linear model above.
///
/// Applicable ranges are deliberately conservative statements of where
/// the typical values remain representative. Pressure ranges for solids
/// are wide hydrostatic bounds, not strength limits.
#[must_use]
pub fn builtin_library() -> Vec<MaterialRecord> {
    vec![
        MaterialRecord {
            id: "structural_steel".to_string(),
            name: "Structural steel".to_string(),
            class: MaterialClass::Metal,
            revision: 1,
            source: "Callister and Rethwisch, Materials Science and Engineering: An Introduction, typical mild steel values; see also Ashby and Jones, Engineering Materials".to_string(),
            properties: vec![
                prop("density", 7850.0, "kg/m^3", 50.0, 0.0),
                prop("youngs_modulus", 200.0e9, "Pa", 5.0e9, 0.0),
                prop("poisson_ratio", 0.30, "-", 0.03, 0.0),
                prop("thermal_conductivity", 50.0, "W/(m*K)", 5.0, 0.0),
                prop("specific_heat", 490.0, "J/(kg*K)", 20.0, 0.0),
                prop("thermal_expansion", 12.0e-6, "1/K", 1.0e-6, 0.0),
            ],
            min_temp_k: 200.0,
            max_temp_k: 800.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e9,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Typical structural (mild, S355-like) steel. Values vary with grade and alloy content; valid only below the range where creep and phase changes matter.".to_string(),
        },
        MaterialRecord {
            id: "aluminium_alloy".to_string(),
            name: "Aluminium alloy".to_string(),
            class: MaterialClass::Metal,
            revision: 1,
            source: "Callister and Rethwisch, Materials Science and Engineering: An Introduction, typical aluminium alloy (2024/6061 class) values".to_string(),
            properties: vec![
                prop("density", 2700.0, "kg/m^3", 30.0, 0.0),
                prop("youngs_modulus", 69.0e9, "Pa", 2.0e9, 0.0),
                prop("poisson_ratio", 0.33, "-", 0.02, 0.0),
                prop("thermal_conductivity", 167.0, "W/(m*K)", 10.0, 0.0),
                prop("specific_heat", 900.0, "J/(kg*K)", 30.0, 0.0),
                prop("thermal_expansion", 23.0e-6, "1/K", 1.0e-6, 0.0),
            ],
            min_temp_k: 200.0,
            max_temp_k: 600.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 5.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Typical precipitation-hardened aluminium alloy. Upper temperature bound reflects loss of temper in common alloys, well below melting.".to_string(),
        },
        MaterialRecord {
            id: "concrete_c30".to_string(),
            name: "Concrete C30".to_string(),
            class: MaterialClass::Concrete,
            revision: 1,
            source: "EN 1992-1-1 typical properties for class C30 concrete and standard textbook values".to_string(),
            properties: vec![
                prop("density", 2400.0, "kg/m^3", 100.0, 0.0),
                prop("youngs_modulus", 30.0e9, "Pa", 3.0e9, 0.0),
                prop("poisson_ratio", 0.20, "-", 0.05, 0.0),
                prop("thermal_conductivity", 1.4, "W/(m*K)", 0.3, 0.0),
                prop("specific_heat", 880.0, "J/(kg*K)", 80.0, 0.0),
                prop("thermal_expansion", 10.0e-6, "1/K", 2.0e-6, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 600.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Uncracked, pre-cracking elastic response only. Moisture state and aggregate type shift density and conductivity noticeably.".to_string(),
        },
        MaterialRecord {
            id: "clay_brick".to_string(),
            name: "Fired clay brick".to_string(),
            class: MaterialClass::Masonry,
            revision: 1,
            source: "Typical fired clay brick values from materials handbooks such as Ashby and Jones, Engineering Materials; wide variation between brick types is normal".to_string(),
            properties: vec![
                prop("density", 1800.0, "kg/m^3", 200.0, 0.0),
                prop("youngs_modulus", 15.0e9, "Pa", 5.0e9, 0.0),
                prop("poisson_ratio", 0.15, "-", 0.05, 0.0),
                prop("thermal_conductivity", 0.7, "W/(m*K)", 0.2, 0.0),
                prop("specific_heat", 840.0, "J/(kg*K)", 80.0, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 1000.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Single fired clay unit, not mortared masonry assemblage. Stiffness varies strongly with firing and porosity.".to_string(),
        },
        MaterialRecord {
            id: "oak_along_grain".to_string(),
            name: "Oak along grain".to_string(),
            class: MaterialClass::Wood,
            revision: 1,
            source: "USDA Wood Handbook typical oak properties along the grain".to_string(),
            properties: vec![
                prop("density", 720.0, "kg/m^3", 80.0, 0.0),
                prop("youngs_modulus", 11.0e9, "Pa", 2.0e9, 0.0),
                prop("poisson_ratio", 0.40, "-", 0.10, 0.0),
                prop("thermal_conductivity", 0.17, "W/(m*K)", 0.03, 0.0),
                prop("specific_heat", 1600.0, "J/(kg*K)", 200.0, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 450.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "orthotropic_linear_elastic".to_string(),
            notes: "Values along the grain only, stored in a scalar record for convenience. Wood is strongly anisotropic and moisture dependent; transverse properties differ greatly and are not represented here. Poisson ratio is a rough along-grain estimate.".to_string(),
        },
        MaterialRecord {
            id: "dry_soil".to_string(),
            name: "Dry soil".to_string(),
            class: MaterialClass::Soil,
            revision: 1,
            source: "Typical dry soil thermal properties from geotechnical and ground heat transfer textbooks".to_string(),
            properties: vec![
                prop("density", 1600.0, "kg/m^3", 200.0, 0.0),
                prop("thermal_conductivity", 0.5, "W/(m*K)", 0.2, 0.0),
                prop("specific_heat", 800.0, "J/(kg*K)", 150.0, 0.0),
            ],
            min_temp_k: 253.0,
            max_temp_k: 400.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e7,
            constitutive: "thermal_only".to_string(),
            notes: "Thermal properties only; no mechanical stiffness is claimed. Moisture content changes conductivity and heat capacity by large factors, hence the wide uncertainties.".to_string(),
        },
        MaterialRecord {
            id: "granite".to_string(),
            name: "Granite".to_string(),
            class: MaterialClass::Rock,
            revision: 1,
            source: "Typical granite values from rock mechanics and engineering geology handbooks".to_string(),
            properties: vec![
                prop("density", 2700.0, "kg/m^3", 100.0, 0.0),
                prop("youngs_modulus", 60.0e9, "Pa", 15.0e9, 0.0),
                prop("poisson_ratio", 0.25, "-", 0.05, 0.0),
                prop("thermal_conductivity", 2.8, "W/(m*K)", 0.5, 0.0),
                prop("specific_heat", 790.0, "J/(kg*K)", 80.0, 0.0),
                prop("thermal_expansion", 8.0e-6, "1/K", 2.0e-6, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 800.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 5.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Intact rock specimen values. Jointed rock masses are far more compliant and are not represented by these numbers.".to_string(),
        },
        MaterialRecord {
            id: "water_liquid".to_string(),
            name: "Liquid water".to_string(),
            class: MaterialClass::Liquid,
            revision: 1,
            source: "Standard fluid tables at atmospheric pressure (IAPWS formulations and Incropera, Fundamentals of Heat and Mass Transfer); density, heat capacity, and conductivity nominal near 20 degrees Celsius".to_string(),
            properties: vec![
                prop("density", 998.2, "kg/m^3", 1.0, -2.1e-4),
                prop("specific_heat", 4182.0, "J/(kg*K)", 10.0, 0.0),
                prop("thermal_conductivity", 0.598, "W/(m*K)", 0.01, 0.0),
                prop("bulk_modulus", 2.2e9, "Pa", 0.1e9, 0.0),
            ],
            min_temp_k: 273.15,
            max_temp_k: 373.15,
            min_pressure_pa: 1000.0,
            max_pressure_pa: 1.0e8,
            constitutive: "incompressible_newtonian".to_string(),
            notes: "Liquid range stated at about atmospheric pressure; pressurised water stays liquid above 373.15 K but the properties here are not claimed there. Only density carries a temperature coefficient (-2.1e-4 per K); heat capacity, conductivity, and bulk modulus are nominal at the reference temperature. No viscosity is asserted because its strong temperature dependence does not fit the linear model over this range.".to_string(),
        },
        MaterialRecord {
            id: "dry_air".to_string(),
            name: "Dry air".to_string(),
            class: MaterialClass::Gas,
            revision: 1,
            source: "Standard dry air tables near atmospheric pressure (Incropera air tables; ideal gas relations)".to_string(),
            properties: vec![
                prop("density", 1.204, "kg/m^3", 0.01, -1.0 / REFERENCE_TEMP_K),
                prop("specific_heat", 1005.0, "J/(kg*K)", 5.0, 0.0),
                prop("thermal_conductivity", 0.0257, "W/(m*K)", 0.001, 0.0),
                prop("viscosity", 1.825e-5, "Pa*s", 0.05e-5, 0.0),
            ],
            min_temp_k: 180.0,
            max_temp_k: 350.0,
            min_pressure_pa: 100.0,
            max_pressure_pa: 1.0e7,
            constitutive: "ideal_gas_newtonian".to_string(),
            notes: "Density coefficient -1/293.15 per K is the constant-pressure ideal-gas approximation, so property_at for density implicitly assumes roughly constant pressure. Heat capacity, conductivity, and viscosity are nominal at the reference temperature and are not temperature modelled.".to_string(),
        },
        MaterialRecord {
            id: "soda_lime_glass".to_string(),
            name: "Soda-lime glass".to_string(),
            class: MaterialClass::Glass,
            revision: 1,
            source: "Typical soda-lime glass values from materials handbooks (Callister and Rethwisch typical glasses)".to_string(),
            properties: vec![
                prop("density", 2500.0, "kg/m^3", 50.0, 0.0),
                prop("youngs_modulus", 72.0e9, "Pa", 3.0e9, 0.0),
                prop("poisson_ratio", 0.22, "-", 0.02, 0.0),
                prop("thermal_conductivity", 1.0, "W/(m*K)", 0.1, 0.0),
                prop("specific_heat", 840.0, "J/(kg*K)", 60.0, 0.0),
                prop("thermal_expansion", 9.0e-6, "1/K", 1.0e-6, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 750.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Upper bound stays below the glass transition region where elastic behaviour gives way to viscous flow.".to_string(),
        },
        MaterialRecord {
            id: "alumina_ceramic".to_string(),
            name: "Alumina ceramic".to_string(),
            class: MaterialClass::Ceramic,
            revision: 1,
            source: "Callister and Rethwisch and ceramic handbooks, typical high-purity polycrystalline alumina values".to_string(),
            properties: vec![
                prop("density", 3900.0, "kg/m^3", 100.0, 0.0),
                prop("youngs_modulus", 370.0e9, "Pa", 20.0e9, 0.0),
                prop("poisson_ratio", 0.22, "-", 0.03, 0.0),
                prop("thermal_conductivity", 30.0, "W/(m*K)", 5.0, 0.0),
                prop("specific_heat", 880.0, "J/(kg*K)", 40.0, 0.0),
                prop("thermal_expansion", 8.0e-6, "1/K", 1.0e-6, 0.0),
            ],
            min_temp_k: 200.0,
            max_temp_k: 1200.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e9,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Dense polycrystalline alumina. Porosity and grain size shift conductivity and stiffness, hence the stated spreads.".to_string(),
        },
        MaterialRecord {
            id: "pmma".to_string(),
            name: "PMMA acrylic".to_string(),
            class: MaterialClass::Polymer,
            revision: 1,
            source: "Callister and Rethwisch typical PMMA values and polymer handbook data".to_string(),
            properties: vec![
                prop("density", 1180.0, "kg/m^3", 20.0, 0.0),
                prop("youngs_modulus", 3.0e9, "Pa", 0.5e9, 0.0),
                prop("poisson_ratio", 0.37, "-", 0.03, 0.0),
                prop("thermal_conductivity", 0.19, "W/(m*K)", 0.03, 0.0),
                prop("specific_heat", 1460.0, "J/(kg*K)", 100.0, 0.0),
                prop("thermal_expansion", 70.0e-6, "1/K", 10.0e-6, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 380.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Short-term room-temperature stiffness only; PMMA creeps under sustained load and softens near the glass transition around 378 K, which sets the upper bound.".to_string(),
        },
        MaterialRecord {
            id: "cfrp_quasi_isotropic".to_string(),
            name: "CFRP quasi-isotropic laminate".to_string(),
            class: MaterialClass::Composite,
            revision: 1,
            source: "Typical quasi-isotropic carbon fibre reinforced polymer laminate data from composite materials handbooks and laminate theory texts".to_string(),
            properties: vec![
                prop("density", 1600.0, "kg/m^3", 50.0, 0.0),
                prop("youngs_modulus", 70.0e9, "Pa", 10.0e9, 0.0),
                prop("poisson_ratio", 0.30, "-", 0.05, 0.0),
                prop("thermal_conductivity", 7.0, "W/(m*K)", 2.0, 0.0),
                prop("specific_heat", 1100.0, "J/(kg*K)", 150.0, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 450.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 5.0e8,
            constitutive: "quasi_isotropic_linear_elastic".to_string(),
            notes: "Laminate-averaged in-plane values for a quasi-isotropic layup. Through-thickness stiffness and conductivity are far lower and are not represented. Upper bound reflects typical epoxy matrix glass transition and degradation.".to_string(),
        },
        MaterialRecord {
            id: "silicon".to_string(),
            name: "Silicon".to_string(),
            class: MaterialClass::Semiconductor,
            revision: 1,
            source: "Typical single-crystal silicon room-temperature values from semiconductor handbooks".to_string(),
            properties: vec![
                prop("density", 2329.0, "kg/m^3", 5.0, 0.0),
                prop("youngs_modulus", 170.0e9, "Pa", 10.0e9, 0.0),
                prop("poisson_ratio", 0.28, "-", 0.03, 0.0),
                prop("thermal_conductivity", 148.0, "W/(m*K)", 10.0, 0.0),
                prop("specific_heat", 700.0, "J/(kg*K)", 20.0, 0.0),
                prop("thermal_expansion", 2.6e-6, "1/K", 0.3e-6, 0.0),
            ],
            min_temp_k: 200.0,
            max_temp_k: 600.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e9,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Single-crystal silicon. Elastic stiffness is orientation dependent (roughly 130 GPa to 188 GPa between principal orientations); 170 GPa is a nominal mid value. Doping mainly affects thermal conductivity.".to_string(),
        },
        MaterialRecord {
            id: "stainless_steel_304".to_string(),
            name: "Stainless steel 304".to_string(),
            class: MaterialClass::Metal,
            revision: 1,
            source: "Callister and Rethwisch, Materials Science and Engineering: An Introduction, typical austenitic stainless steel (304) values; see also Ashby and Jones, Engineering Materials".to_string(),
            properties: vec![
                prop("density", 7900.0, "kg/m^3", 50.0, 0.0),
                prop("youngs_modulus", 193.0e9, "Pa", 5.0e9, 0.0),
                prop("poisson_ratio", 0.30, "-", 0.03, 0.0),
                prop("thermal_conductivity", 16.0, "W/(m*K)", 1.0, 0.0),
                prop("specific_heat", 500.0, "J/(kg*K)", 20.0, 0.0),
            ],
            min_temp_k: 200.0,
            max_temp_k: 800.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e9,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Typical annealed austenitic stainless steel 304. The low thermal conductivity relative to carbon steel is characteristic of this alloy family; values vary somewhat with cold work and product form.".to_string(),
        },
        MaterialRecord {
            id: "titanium_ti6al4v".to_string(),
            name: "Titanium Ti-6Al-4V".to_string(),
            class: MaterialClass::Metal,
            revision: 1,
            source: "Typical Ti-6Al-4V alloy values from metal handbooks such as Callister and Rethwisch, Materials Science and Engineering, and ASM handbook data for the alloy".to_string(),
            properties: vec![
                prop("density", 4430.0, "kg/m^3", 30.0, 0.0),
                prop("youngs_modulus", 113.8e9, "Pa", 3.0e9, 0.0),
                prop("poisson_ratio", 0.34, "-", 0.03, 0.0),
                prop("thermal_conductivity", 6.7, "W/(m*K)", 0.5, 0.0),
                prop("specific_heat", 526.0, "J/(kg*K)", 20.0, 0.0),
            ],
            min_temp_k: 200.0,
            max_temp_k: 750.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 8.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Typical wrought Ti-6Al-4V (grade 5) titanium alloy. Low thermal conductivity and roughly half the modulus of steel are characteristic; upper bound stays below the range where oxidation and creep become significant in sustained service.".to_string(),
        },
        MaterialRecord {
            id: "copper_c110".to_string(),
            name: "Copper C110".to_string(),
            class: MaterialClass::Metal,
            revision: 1,
            source: "Typical electrolytic tough pitch copper (UNS C11000) values from metal handbooks such as Callister and Rethwisch and the Copper Development Association".to_string(),
            properties: vec![
                prop("density", 8960.0, "kg/m^3", 50.0, 0.0),
                prop("youngs_modulus", 115.0e9, "Pa", 5.0e9, 0.0),
                prop("poisson_ratio", 0.34, "-", 0.03, 0.0),
                prop("thermal_conductivity", 401.0, "W/(m*K)", 10.0, 0.0),
                prop("specific_heat", 385.0, "J/(kg*K)", 10.0, 0.0),
            ],
            min_temp_k: 200.0,
            max_temp_k: 600.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 5.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Typical oxygen-bearing high-conductivity copper (C11000). Annealed copper is soft and creeps readily, hence the conservative upper temperature bound; stiffness and conductivity vary modestly with cold work and impurities.".to_string(),
        },
        MaterialRecord {
            id: "hdpe".to_string(),
            name: "HDPE".to_string(),
            class: MaterialClass::Polymer,
            revision: 1,
            source: "Typical high-density polyethylene values from polymer handbooks such as Callister and Rethwisch typical polymer data and Ashby and Jones, Engineering Materials".to_string(),
            properties: vec![
                prop("density", 950.0, "kg/m^3", 20.0, 0.0),
                prop("youngs_modulus", 0.8e9, "Pa", 0.2e9, 0.0),
                prop("poisson_ratio", 0.42, "-", 0.04, 0.0),
                prop("thermal_conductivity", 0.45, "W/(m*K)", 0.05, 0.0),
                prop("specific_heat", 1900.0, "J/(kg*K)", 100.0, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 350.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Short-term room-temperature stiffness only; HDPE is viscoelastic, creeps under sustained load, and softens well below its melting range around 400 K, which sets the conservative upper bound. Molecular weight and crystallinity shift the modulus noticeably.".to_string(),
        },
        MaterialRecord {
            id: "polycarbonate".to_string(),
            name: "Polycarbonate".to_string(),
            class: MaterialClass::Polymer,
            revision: 1,
            source: "Typical polycarbonate values from polymer handbooks such as Callister and Rethwisch typical polymer data and Ashby and Jones, Engineering Materials".to_string(),
            properties: vec![
                prop("density", 1200.0, "kg/m^3", 20.0, 0.0),
                prop("youngs_modulus", 2.3e9, "Pa", 0.3e9, 0.0),
                prop("poisson_ratio", 0.37, "-", 0.03, 0.0),
                prop("thermal_conductivity", 0.20, "W/(m*K)", 0.03, 0.0),
                prop("specific_heat", 1200.0, "J/(kg*K)", 100.0, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 390.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Amorphous engineering thermoplastic. Short-term stiffness only; polycarbonate creeps under sustained load and approaches its glass transition around 420 K above the stated upper bound. Impact toughness is not represented by these scalar values.".to_string(),
        },
        MaterialRecord {
            id: "basalt".to_string(),
            name: "Basalt".to_string(),
            class: MaterialClass::Rock,
            revision: 1,
            source: "Typical basalt values from rock mechanics and engineering geology handbooks; intact-specimen properties".to_string(),
            properties: vec![
                prop("density", 2900.0, "kg/m^3", 100.0, 0.0),
                prop("youngs_modulus", 60.0e9, "Pa", 15.0e9, 0.0),
                prop("poisson_ratio", 0.25, "-", 0.05, 0.0),
                prop("thermal_conductivity", 1.8, "W/(m*K)", 0.3, 0.0),
                prop("specific_heat", 840.0, "J/(kg*K)", 80.0, 0.0),
            ],
            min_temp_k: 233.0,
            max_temp_k: 800.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 5.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Intact rock specimen values for a dense fine-grained basalt. Vesicular varieties are lighter and more compliant, and jointed rock masses are far more compliant than intact specimens and are not represented here.".to_string(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn by_id(id: &str) -> MaterialRecord {
        builtin_library()
            .into_iter()
            .find(|record| record.id == id)
            .unwrap_or_else(|| panic!("missing builtin material {id}"))
    }

    #[test]
    fn every_class_is_present_in_builtin_library() {
        let library = builtin_library();
        assert_eq!(library.len(), 20);
        let all_classes = [
            MaterialClass::Metal,
            MaterialClass::Concrete,
            MaterialClass::Masonry,
            MaterialClass::Wood,
            MaterialClass::Soil,
            MaterialClass::Rock,
            MaterialClass::Liquid,
            MaterialClass::Gas,
            MaterialClass::Glass,
            MaterialClass::Ceramic,
            MaterialClass::Polymer,
            MaterialClass::Composite,
            MaterialClass::Semiconductor,
        ];
        for class in all_classes {
            assert!(
                library.iter().any(|record| record.class == class),
                "no builtin material of class {:?}",
                class
            );
        }
    }

    #[test]
    fn all_builtin_records_validate_and_have_unique_ids() {
        let library = builtin_library();
        let mut ids = HashSet::new();
        for record in &library {
            record.validate().unwrap();
            assert_eq!(record.revision, 1);
            assert!(!record.source.is_empty());
            assert!(ids.insert(record.id.clone()), "duplicate id {}", record.id);
        }
        assert_eq!(ids.len(), library.len());
    }

    #[test]
    fn builtin_library_has_twenty_records_including_new_additions() {
        let library = builtin_library();
        assert_eq!(library.len(), 20);
        for id in [
            "stainless_steel_304",
            "titanium_ti6al4v",
            "copper_c110",
            "hdpe",
            "polycarbonate",
            "basalt",
        ] {
            let record = by_id(id);
            record.validate().unwrap();
            assert_eq!(record.revision, 1);
            record.validate_at(REFERENCE_TEMP_K, 101_325.0).unwrap();
        }
        // Spot-check the headline values of the new records.
        let stainless = by_id("stainless_steel_304");
        assert_eq!(stainless.class, MaterialClass::Metal);
        assert_eq!(stainless.property("density").unwrap().value, 7900.0);
        assert_eq!(stainless.property("youngs_modulus").unwrap().value, 193.0e9);
        assert_eq!(
            stainless.property("thermal_conductivity").unwrap().value,
            16.0
        );
        let titanium = by_id("titanium_ti6al4v");
        assert_eq!(titanium.class, MaterialClass::Metal);
        assert_eq!(titanium.property("density").unwrap().value, 4430.0);
        assert_eq!(titanium.property("youngs_modulus").unwrap().value, 113.8e9);
        assert_eq!(titanium.property("specific_heat").unwrap().value, 526.0);
        let copper = by_id("copper_c110");
        assert_eq!(copper.class, MaterialClass::Metal);
        assert_eq!(copper.property("density").unwrap().value, 8960.0);
        assert_eq!(
            copper.property("thermal_conductivity").unwrap().value,
            401.0
        );
        let hdpe = by_id("hdpe");
        assert_eq!(hdpe.class, MaterialClass::Polymer);
        assert_eq!(hdpe.property("density").unwrap().value, 950.0);
        assert_eq!(hdpe.property("youngs_modulus").unwrap().value, 0.8e9);
        let polycarbonate = by_id("polycarbonate");
        assert_eq!(polycarbonate.class, MaterialClass::Polymer);
        assert_eq!(polycarbonate.property("density").unwrap().value, 1200.0);
        assert_eq!(
            polycarbonate.property("youngs_modulus").unwrap().value,
            2.3e9
        );
        let basalt = by_id("basalt");
        assert_eq!(basalt.class, MaterialClass::Rock);
        assert_eq!(basalt.property("density").unwrap().value, 2900.0);
        assert_eq!(basalt.property("youngs_modulus").unwrap().value, 60.0e9);
        assert_eq!(basalt.property("poisson_ratio").unwrap().value, 0.25);
    }

    #[test]
    fn quadratic_temperature_model_matches_closed_form_at_reference_plus_100k() {
        let mut steel = by_id("structural_steel");
        let density = steel
            .properties
            .iter_mut()
            .find(|property| property.name == "density")
            .unwrap();
        density.temp_coeff_per_k = 1.0e-4;
        density.temp_coeff2_per_k2 = -5.0e-7;
        let value = density.value;
        let c1 = density.temp_coeff_per_k;
        let c2 = density.temp_coeff2_per_k2;
        // Closed form at dT = 100 K: value * (1 + c1*100 + c2*100^2).
        let dt = 100.0_f64;
        let expected = value * (1.0 + c1 * dt + c2 * dt * dt);
        let linear_only = value * (1.0 + c1 * dt);
        let got = steel.property_at("density", REFERENCE_TEMP_K + dt).unwrap();
        assert!(
            (got - expected).abs() <= 1.0e-9 * expected.abs(),
            "quadratic model: got {got}, expected {expected}"
        );
        assert_ne!(got, linear_only);
    }

    #[test]
    fn steel_property_at_reference_temperature_is_the_nominal_value() {
        let steel = by_id("structural_steel");
        let density = steel.property("density").unwrap();
        assert_eq!(density.value, 7850.0);
        assert_eq!(
            steel.property_at("density", REFERENCE_TEMP_K).unwrap(),
            density.value
        );
        assert_eq!(
            steel
                .property_at("youngs_modulus", REFERENCE_TEMP_K)
                .unwrap(),
            steel.property("youngs_modulus").unwrap().value
        );
    }

    #[test]
    fn water_density_at_373k_uses_the_linear_temperature_model_exactly() {
        let water = by_id("water_liquid");
        let density = water.property("density").unwrap();
        // 373 K minus the 293.15 K reference is 79.85 K, not 80 K; the
        // expected value is recomputed from the record fields with the
        // same arithmetic as the implementation.
        let expected =
            density.value * (1.0 + density.temp_coeff_per_k * (373.0 - REFERENCE_TEMP_K));
        assert_eq!(water.property_at("density", 373.0).unwrap(), expected);
        assert!(density.temp_coeff_per_k < 0.0);
    }

    #[test]
    fn temperature_out_of_range_is_an_out_of_applicable_range_error() {
        let steel = by_id("structural_steel");
        let above = steel.max_temp_k + 1.0;
        match steel.property_at("density", above) {
            Err(MaterialError::OutOfApplicableRange {
                material,
                what,
                value,
                min,
                max,
            }) => {
                assert_eq!(material, "structural_steel");
                assert_eq!(what, "temperature");
                assert_eq!(value, above);
                assert_eq!(min, steel.min_temp_k);
                assert_eq!(max, steel.max_temp_k);
            }
            other => panic!("expected OutOfApplicableRange, got {other:?}"),
        }
        assert!(matches!(
            steel.property_at("density", steel.min_temp_k - 1.0),
            Err(MaterialError::OutOfApplicableRange { .. })
        ));
        // Inclusive boundaries are applicable.
        assert!(steel.property_at("density", steel.min_temp_k).is_ok());
        assert!(steel.property_at("density", steel.max_temp_k).is_ok());
    }

    #[test]
    fn pressure_out_of_range_fails_validate_at() {
        let steel = by_id("structural_steel");
        match steel.validate_at(REFERENCE_TEMP_K, steel.max_pressure_pa + 1.0) {
            Err(MaterialError::OutOfApplicableRange {
                material,
                what,
                min,
                max,
                ..
            }) => {
                assert_eq!(material, "structural_steel");
                assert_eq!(what, "pressure");
                assert_eq!(min, steel.min_pressure_pa);
                assert_eq!(max, steel.max_pressure_pa);
            }
            other => panic!("expected OutOfApplicableRange, got {other:?}"),
        }
        assert!(matches!(
            steel.validate_at(REFERENCE_TEMP_K, -1.0),
            Err(MaterialError::OutOfApplicableRange { .. })
        ));
        // Inclusive boundaries and the reference state are applicable.
        assert!(
            steel
                .validate_at(steel.min_temp_k, steel.min_pressure_pa)
                .is_ok()
        );
        assert!(
            steel
                .validate_at(steel.max_temp_k, steel.max_pressure_pa)
                .is_ok()
        );
        assert!(steel.validate_at(REFERENCE_TEMP_K, 101_325.0).is_ok());
    }

    #[test]
    fn every_builtin_record_is_applicable_at_reference_conditions() {
        for record in builtin_library() {
            record.validate_at(REFERENCE_TEMP_K, 101_325.0).unwrap();
        }
    }

    #[test]
    fn class_labels_round_trip_for_all_variants() {
        let all_classes = [
            MaterialClass::Metal,
            MaterialClass::Concrete,
            MaterialClass::Masonry,
            MaterialClass::Wood,
            MaterialClass::Soil,
            MaterialClass::Rock,
            MaterialClass::Liquid,
            MaterialClass::Gas,
            MaterialClass::Glass,
            MaterialClass::Ceramic,
            MaterialClass::Polymer,
            MaterialClass::Composite,
            MaterialClass::Semiconductor,
        ];
        for class in all_classes {
            let label = class.as_str();
            assert_eq!(label, label.to_lowercase());
            assert_eq!(MaterialClass::from_label(label), Some(class));
        }
        assert_eq!(MaterialClass::from_label("Metal"), None);
        assert_eq!(MaterialClass::from_label("unobtanium"), None);
        assert_eq!(MaterialClass::from_label(""), None);
    }

    #[test]
    fn unknown_property_is_not_found() {
        let steel = by_id("structural_steel");
        assert_eq!(
            steel.property_at("nonexistent_property", REFERENCE_TEMP_K),
            Err(MaterialError::NotFound("nonexistent_property".to_string()))
        );
        assert!(steel.property("nonexistent_property").is_none());
    }

    #[test]
    fn documented_temperature_coefficients_are_the_modelled_ones() {
        let water = by_id("water_liquid");
        assert_eq!(water.property("density").unwrap().temp_coeff_per_k, -2.1e-4);
        let air = by_id("dry_air");
        assert_eq!(
            air.property("density").unwrap().temp_coeff_per_k,
            -1.0 / REFERENCE_TEMP_K
        );
        // Every other builtin property is temperature independent here.
        for record in builtin_library() {
            for property in &record.properties {
                let modelled = (record.id == "water_liquid" || record.id == "dry_air")
                    && property.name == "density";
                if !modelled {
                    assert_eq!(
                        property.temp_coeff_per_k, 0.0,
                        "{} {} carries an unexpected temperature coefficient",
                        record.id, property.name
                    );
                }
                assert_eq!(
                    property.temp_coeff2_per_k2, 0.0,
                    "{} {} carries an unexpected quadratic temperature coefficient",
                    record.id, property.name
                );
            }
        }
    }

    #[test]
    fn validate_rejects_inconsistent_records() {
        let steel = by_id("structural_steel");

        let mut record = steel.clone();
        record.id = String::new();
        assert!(matches!(
            record.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        let mut record = steel.clone();
        record.revision = 0;
        assert!(matches!(
            record.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        let mut record = steel.clone();
        record.min_temp_k = record.max_temp_k + 1.0;
        assert!(matches!(
            record.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        let mut record = steel.clone();
        record.min_pressure_pa = record.max_pressure_pa + 1.0;
        assert!(matches!(
            record.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        let mut record = steel.clone();
        record.properties[0].value = f64::NAN;
        assert!(matches!(
            record.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        let mut record = steel.clone();
        record.properties[0].uncertainty = -1.0;
        assert!(matches!(
            record.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        let mut record = steel.clone();
        record.properties[0].temp_coeff_per_k = f64::INFINITY;
        assert!(matches!(
            record.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        let mut record = steel.clone();
        record.properties[0].temp_coeff2_per_k2 = f64::NAN;
        assert!(matches!(
            record.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));
    }

    #[test]
    fn error_display_mentions_the_offending_values() {
        let steel = by_id("structural_steel");
        let error = steel.property_at("density", 900.0).unwrap_err();
        let text = error.to_string();
        assert!(
            text.contains("structural_steel"),
            "unexpected message: {text}"
        );
        assert!(text.contains("temperature"), "unexpected message: {text}");
        let duplicate = MaterialError::DuplicateId("structural_steel".to_string());
        assert!(duplicate.to_string().contains("structural_steel"));
        let unsupported = MaterialError::UnsupportedFormat(99);
        assert!(unsupported.to_string().contains("99"));
    }
}
