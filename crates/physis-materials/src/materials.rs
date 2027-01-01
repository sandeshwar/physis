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
//! and rejects temperatures outside the applicable range. Units are
//! validated through `physis-core`: property units must be canonical
//! coherent SI (for example `kg/m^3`, `Pa`, `W/(m*K)` or `-` for
//! dimensionless). [`MaterialRecord::canonicalize_units`] converts a
//! record from convertible non-SI spellings (for example `g/cm^3`) into
//! canonical SI, and [`MaterialLibrary::new`](crate::registry::MaterialLibrary::new)
//! applies that conversion before validation. [`MaterialRecord::validate`]
//! also enforces physical admissibility: positive density and specific
//! heat, non-negative conductivity and viscosity, positive elastic
//! moduli, strengths and fracture toughness, a Poisson ratio in `(-1, 0.5)`, positive absolute temperature
//! bounds and non-negative absolute pressure bounds. The
//! [`builtin_library`] function returns the shipped dataset: at least
//! one material per class, with typical published handbook values and a
//! source string naming the kind of reference the values were taken from.
//! Strength and toughness values carry their own [`Property::source`] and
//! [`Property::temp_range_k`]; where no published value with a spread was
//! found, the property is absent and [`MaterialRecord::require`] names it. Uncertainties in the builtin data are typical
//! spreads across grades and sources, not standard uncertainties of a
//! single measurement.

use std::error::Error;
use std::fmt;

use physis_core::{Unit, parse_unit};

/// Reference temperature at which all property values are nominal, in kelvin.
pub const REFERENCE_TEMP_K: f64 = 293.15;

/// Temperature range, in kelvin, given to builtin values that were measured
/// at room temperature only: 10 to 30 degrees Celsius.
///
/// The width is a choice of this library, not a published limit. It keeps a
/// strength measured at 20 degrees Celsius from being used at, say, 600 K.
pub const ROOM_TEMP_RANGE_K: (f64, f64) = (283.15, 303.15);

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
    /// Canonical SI unit string for `value`, for example `kg/m^3`, `Pa` or
    /// `-` for dimensionless. Units are parsed and validated through
    /// `physis-core`; [`MaterialRecord::canonicalize_units`] converts
    /// convertible spellings before validation.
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
    /// to the linear one. In the builtin library only the density of
    /// liquid water and the density of dry air carry nonzero coefficients
    /// (both linear and quadratic), fitted over their complete applicable
    /// temperature ranges.
    pub temp_coeff2_per_k2: f64,
    /// Where this value comes from. Empty when
    /// [`MaterialRecord::source`] covers it; see
    /// [`MaterialRecord::source_of`].
    pub source: String,
    /// Inclusive temperature range in kelvin in which this value may be
    /// used, when that is narrower than the range of the whole record.
    pub temp_range_k: Option<(f64, f64)>,
}

/// Errors produced by material record lookup, validation, and registries.
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialError {
    /// No material or property with the given name was found.
    ///
    /// For property lookup the payload is the requested property name.
    /// For registry lookup the payload is the requested material id.
    NotFound(String),
    /// A calculation needs a property that the material, or the pair of
    /// materials, does not have.
    MissingProperty {
        /// Material id, or both ids as `first + second` for a pair.
        material: String,
        /// Name of the property that is needed.
        property: String,
    },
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
    /// A material record is internally inconsistent or physically
    /// inadmissible: an unorderable or non-positive temperature range, a
    /// non-canonical or unparseable unit, or a property value outside its
    /// physical domain (negative density, specific heat, conductivity,
    /// viscosity or elastic modulus, or a Poisson ratio outside
    /// `(-1, 0.5)`).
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
            Self::MissingProperty { material, property } => write!(
                f,
                "material {material} has no {property}, which this calculation needs"
            ),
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

    /// Look up a property that a calculation cannot do without.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::MissingProperty`] naming this material and
    /// the property when the record does not have it.
    pub fn require(&self, name: &str) -> Result<&Property, MaterialError> {
        self.property(name)
            .ok_or_else(|| MaterialError::MissingProperty {
                material: self.id.clone(),
                property: name.to_string(),
            })
    }

    /// Value at `temp_k` of a property that a calculation cannot do
    /// without: [`MaterialRecord::require`] followed by
    /// [`MaterialRecord::property_at`].
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::MissingProperty`] when the record does not
    /// have the property, and otherwise the errors of
    /// [`MaterialRecord::property_at`].
    pub fn require_at(&self, name: &str, temp_k: f64) -> Result<f64, MaterialError> {
        self.require(name)?;
        self.property_at(name, temp_k)
    }

    /// Source of a property value: its own source if it has one, otherwise
    /// the source of the record. `None` when the property is absent.
    #[must_use]
    pub fn source_of(&self, name: &str) -> Option<&str> {
        self.property(name).map(|property| {
            if property.source.trim().is_empty() {
                self.source.as_str()
            } else {
                property.source.as_str()
            }
        })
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
    /// the requested name. The temperature range is checked first. A
    /// property with its own [`Property::temp_range_k`] is then checked
    /// against that range, with `what` set to `temperature for <name>`.
    ///
    /// # Errors
    ///
    /// See the error cases in the method documentation above.
    pub fn property_at(&self, name: &str, temp_k: f64) -> Result<f64, MaterialError> {
        self.check_range("temperature", temp_k, self.min_temp_k, self.max_temp_k)?;
        let property = self
            .property(name)
            .ok_or_else(|| MaterialError::NotFound(name.to_string()))?;
        if let Some((min, max)) = property.temp_range_k {
            self.check_range(&format!("temperature for {name}"), temp_k, min, max)?;
        }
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

    /// Convert every property unit into its canonical coherent-SI unit.
    ///
    /// Known property names are converted to fixed canonical units:
    /// `density` to `kg/m^3`, `specific_heat` to `J/(kg*K)`,
    /// `thermal_conductivity` to `W/(m*K)`, `viscosity` to `Pa*s`,
    /// `youngs_modulus`, `bulk_modulus`, `shear_modulus` and the four
    /// strengths to `Pa`, `fracture_toughness` to `Pa*m^(1/2)`,
    /// `fracture_energy` to `J/m^2`, `thermal_expansion` to `1/K`, and
    /// `poisson_ratio` to `-` (dimensionless). `value` and `uncertainty` are scaled by the
    /// conversion factor computed by `physis-core`; relative temperature
    /// coefficients (`1/K`) are unchanged by a value-unit conversion.
    /// Unknown property names are accepted only in coherent SI (unit
    /// scale 1) and dimensionless units are normalised to `-`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidRecord`] naming the first property
    /// whose unit cannot be parsed, has the wrong physical dimension, or
    /// (for an unknown property name) is not coherent SI.
    pub fn canonicalize_units(&mut self) -> Result<(), MaterialError> {
        let id = self.id.clone();
        for property in &mut self.properties {
            canonicalize_property(&id, property)?;
        }
        Ok(())
    }

    /// Check the internal consistency and physical admissibility of this
    /// record.
    ///
    /// Requirements:
    ///
    /// - a nonempty id (ignoring surrounding whitespace) and a revision of
    ///   at least 1;
    /// - finite, ordered temperature bounds with `min_temp_k > 0` (kelvin
    ///   is an absolute scale) and finite, ordered pressure bounds with
    ///   `min_pressure_pa >= 0`;
    /// - finite, nonempty, uniquely named properties with finite
    ///   nonnegative uncertainties and finite linear and quadratic
    ///   temperature coefficients;
    /// - units that parse through `physis-core` and are canonical SI for
    ///   known property names (call [`MaterialRecord::canonicalize_units`]
    ///   first to convert convertible spellings) or coherent SI (scale 1)
    ///   for unknown names;
    /// - physically admissible values at the reference temperature, at both
    ///   ends of the applicable temperature range and at any interior
    ///   turning point of a quadratic temperature model: density > 0,
    ///   specific heat > 0, thermal conductivity >= 0, viscosity >= 0,
    ///   Young's/bulk/shear modulus > 0, yield/tensile/compressive/flexural
    ///   strength > 0, fracture toughness and energy > 0, and Poisson ratio
    ///   strictly between -1 and 0.5. A property with its own temperature range is
    ///   checked over that range, which must lie inside the record's range.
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
        if self.min_temp_k <= 0.0 {
            return Err(bad(format!(
                "temperature range lower bound {} K must be positive (absolute temperature)",
                self.min_temp_k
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
        if self.min_pressure_pa < 0.0 {
            return Err(bad(format!(
                "pressure range lower bound {} Pa must be non-negative",
                self.min_pressure_pa
            )));
        }
        for (index, property) in self.properties.iter().enumerate() {
            if property.name.trim().is_empty() {
                return Err(bad(format!("property at index {index} has an empty name")));
            }
            if self.properties[..index]
                .iter()
                .any(|other| other.name == property.name)
            {
                return Err(bad(format!("duplicate property name {}", property.name)));
            }
            validate_property(&self.id, property, self.min_temp_k, self.max_temp_k)?;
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

fn bad_property(record_id: &str, property: &str, message: impl fmt::Display) -> MaterialError {
    MaterialError::InvalidRecord(format!(
        "material {record_id} property {property}: {message}"
    ))
}

/// Canonical coherent-SI unit expected for a known scalar property name, `-` for
/// a plain number, or `None` for another name.
#[must_use]
pub fn canonical_unit_for(property: &str) -> Option<&'static str> {
    match property {
        "density" => Some("kg/m^3"),
        "specific_heat" => Some("J/(kg*K)"),
        "thermal_conductivity" => Some("W/(m*K)"),
        "viscosity" => Some("Pa*s"),
        "youngs_modulus" | "bulk_modulus" | "shear_modulus" => Some("Pa"),
        "yield_strength" | "tensile_strength" | "compressive_strength" | "flexural_strength" => {
            Some("Pa")
        }
        "fracture_toughness" => Some("Pa*m^(1/2)"),
        "fracture_energy" => Some("J/m^2"),
        "thermal_expansion" => Some("1/K"),
        "poisson_ratio" => Some("-"),
        _ => None,
    }
}

/// Parse a property unit expression, treating `-` and `1` as dimensionless.
fn parse_property_unit(unit: &str) -> Result<Unit, String> {
    let trimmed = unit.trim();
    if trimmed.is_empty() {
        return Err("unit must be nonempty".to_string());
    }
    if trimmed == "-" || trimmed == "1" {
        return Ok(Unit::dimensionless());
    }
    parse_unit(trimmed)
        .map_err(|error| format!("unit '{unit}' is not a valid unit expression: {error}"))
}

fn canonicalize_property(record_id: &str, property: &mut Property) -> Result<(), MaterialError> {
    let name = property.name.clone();
    let unit_text = property.unit.clone();
    let source = parse_property_unit(&unit_text)
        .map_err(|message| bad_property(record_id, &name, message))?;
    if let Some(target_text) = canonical_unit_for(&name) {
        let target = parse_property_unit(target_text).map_err(|message| {
            bad_property(
                record_id,
                &name,
                format!("canonical unit '{target_text}' is invalid: {message}"),
            )
        })?;
        if source.dimension() != target.dimension() {
            return Err(bad_property(
                record_id,
                &name,
                format!(
                    "unit '{unit_text}' has dimension {} but {name} requires '{target_text}' (dimension {})",
                    source.dimension(),
                    target.dimension()
                ),
            ));
        }
        let factor = source.scale() / target.scale();
        if factor != 1.0 {
            property.value *= factor;
            property.uncertainty *= factor;
        }
        property.unit = target_text.to_string();
    } else {
        if source.scale() != 1.0 {
            return Err(bad_property(
                record_id,
                &name,
                format!(
                    "unit '{unit_text}' has scale {} relative to coherent SI; unknown property '{name}' must be expressed in coherent SI",
                    source.scale()
                ),
            ));
        }
        property.unit = if source.is_dimensionless() {
            "-".to_string()
        } else {
            unit_text.trim().to_string()
        };
    }
    Ok(())
}

fn check_property_value(name: &str, value: f64, location: &str) -> Result<(), String> {
    let admissible = match name {
        "density" | "specific_heat" => value > 0.0,
        "thermal_conductivity" | "viscosity" => value >= 0.0,
        "youngs_modulus" | "bulk_modulus" | "shear_modulus" => value > 0.0,
        "yield_strength" | "tensile_strength" | "compressive_strength" | "flexural_strength" => {
            value > 0.0
        }
        "fracture_toughness" | "fracture_energy" => value > 0.0,
        "poisson_ratio" => value > -1.0 && value < 0.5,
        _ => return Ok(()),
    };
    if admissible {
        Ok(())
    } else {
        let requirement = match name {
            "thermal_conductivity" | "viscosity" => "must be non-negative",
            "poisson_ratio" => "must lie strictly between -1 and 0.5",
            _ => "must be positive",
        };
        Err(format!(
            "{name} value {value} {location} is physically inadmissible ({requirement})"
        ))
    }
}

fn validate_property(
    record_id: &str,
    property: &Property,
    min_temp_k: f64,
    max_temp_k: f64,
) -> Result<(), MaterialError> {
    let bad = |message: String| bad_property(record_id, &property.name, message);
    if !property.value.is_finite() {
        return Err(bad(format!("non-finite value {}", property.value)));
    }
    if !property.uncertainty.is_finite() || property.uncertainty < 0.0 {
        return Err(bad(format!("invalid uncertainty {}", property.uncertainty)));
    }
    if !property.temp_coeff_per_k.is_finite() {
        return Err(bad(format!(
            "non-finite temperature coefficient {}",
            property.temp_coeff_per_k
        )));
    }
    if !property.temp_coeff2_per_k2.is_finite() {
        return Err(bad(format!(
            "non-finite quadratic temperature coefficient {}",
            property.temp_coeff2_per_k2
        )));
    }
    let unit_text = property.unit.trim();
    let source = parse_property_unit(unit_text).map_err(bad)?;
    if let Some(target_text) = canonical_unit_for(&property.name) {
        let target = parse_property_unit(target_text).map_err(|message| {
            bad(format!(
                "canonical unit '{target_text}' is invalid: {message}"
            ))
        })?;
        if source.dimension() != target.dimension() {
            return Err(bad(format!(
                "unit '{}' has dimension {} but {} requires '{target_text}' (dimension {})",
                property.unit,
                source.dimension(),
                property.name,
                target.dimension()
            )));
        }
        let dimensionless_canonical = target_text == "-" && (unit_text == "-" || unit_text == "1");
        if unit_text != target_text && !dimensionless_canonical {
            return Err(bad(format!(
                "unit '{}' is not canonical SI for {}; expected '{target_text}' (call canonicalize_units to convert)",
                property.unit, property.name
            )));
        }
    } else if source.scale() != 1.0 {
        return Err(bad(format!(
            "unit '{}' has scale {} relative to coherent SI; unknown property '{}' must be expressed in coherent SI",
            property.unit,
            source.scale(),
            property.name
        )));
    }
    let (min_temp_k, max_temp_k) = match property.temp_range_k {
        None => (min_temp_k, max_temp_k),
        Some((min, max)) => {
            // Written so that a NaN bound is rejected as well.
            if !(min_temp_k <= min && min <= max && max <= max_temp_k) {
                return Err(bad(format!(
                    "temperature range [{min}, {max}] must be ordered and lie inside the range [{min_temp_k}, {max_temp_k}] of the material"
                )));
            }
            (min, max)
        }
    };
    check_property_value(
        &property.name,
        property.value,
        "at the reference temperature",
    )
    .map_err(bad)?;
    let evaluate = |temp_k: f64| -> Result<f64, MaterialError> {
        let dt = temp_k - REFERENCE_TEMP_K;
        let value = property.value
            * (1.0 + property.temp_coeff_per_k * dt + property.temp_coeff2_per_k2 * dt * dt);
        if value.is_finite() {
            Ok(value)
        } else {
            Err(bad(format!(
                "temperature model is non-finite at {temp_k} K"
            )))
        }
    };
    for temp_k in [min_temp_k, max_temp_k] {
        let value = evaluate(temp_k)?;
        check_property_value(&property.name, value, &format!("at {temp_k} K")).map_err(bad)?;
    }
    if property.temp_coeff2_per_k2 != 0.0 {
        let turning_point =
            REFERENCE_TEMP_K - property.temp_coeff_per_k / (2.0 * property.temp_coeff2_per_k2);
        if turning_point.is_finite() && (min_temp_k..=max_temp_k).contains(&turning_point) {
            let value = evaluate(turning_point)?;
            check_property_value(
                &property.name,
                value,
                &format!("at turning point {turning_point} K"),
            )
            .map_err(bad)?;
        }
    }
    Ok(())
}

fn prop(name: &str, value: f64, unit: &str, uncertainty: f64, temp_coeff_per_k: f64) -> Property {
    prop_quadratic(name, value, unit, uncertainty, temp_coeff_per_k, 0.0)
}

fn prop_quadratic(
    name: &str,
    value: f64,
    unit: &str,
    uncertainty: f64,
    temp_coeff_per_k: f64,
    temp_coeff2_per_k2: f64,
) -> Property {
    Property {
        name: name.to_string(),
        value,
        unit: unit.to_string(),
        uncertainty,
        temp_coeff_per_k,
        temp_coeff2_per_k2,
        source: String::new(),
        temp_range_k: None,
    }
}

/// A value measured at room temperature, with its own source.
fn measured(name: &str, value: f64, unit: &str, uncertainty: f64, source: &str) -> Property {
    measured_over(name, value, unit, uncertainty, source, ROOM_TEMP_RANGE_K)
}

/// A value measured over `temp_range_k`, with its own source.
fn measured_over(
    name: &str,
    value: f64,
    unit: &str,
    uncertainty: f64,
    source: &str,
    temp_range_k: (f64, f64),
) -> Property {
    Property {
        source: source.to_string(),
        temp_range_k: Some(temp_range_k),
        ..prop(name, value, unit, uncertainty, 0.0)
    }
}

/// The builtin material library shipped with this crate.
///
/// The library contains at least one material per [`MaterialClass`] (20
/// records in total). A record starts at revision 1; those that gained
/// strength or toughness values are at revision 2. Values are typical published
/// handbook values nominal at [`REFERENCE_TEMP_K`]; the `source` field of
/// each record names the kind of reference the values come from.
/// `uncertainty` fields are typical spreads across grades, compositions,
/// and sources rather than standard uncertainties of a single specimen,
/// and must not be read as fabricated precision.
///
/// Temperature coefficients are zero for nearly every property: within
/// the stated applicable ranges only two effects are modelled, namely
/// the density of liquid water and the density of dry air. Both are
/// quadratic fits (nonzero `temp_coeff_per_k` and `temp_coeff2_per_k2`)
/// over their complete applicable ranges:
///
/// - liquid water density is a minimax relative-error quadratic fit to
///   tabulated atmospheric-pressure values over 273.15-373.15 K, with a
///   maximum relative deviation of about 0.084% (under 0.84 kg/m^3)
///   against the table; the quadratic cannot reproduce the asymmetric
///   shape of the 4 degrees Celsius maximum exactly, but matches the
///   tabulated values there and at both range ends within 0.084%;
/// - dry air density is a minimax relative-error quadratic fit to the
///   constant-pressure ideal-gas relation `rho = p / (R_d T)` at
///   101325 Pa over 180-350 K (`R_d = 287.058 J/(kg*K)`), with a maximum
///   relative deviation of about 1.2% because `1/T` is not quadratic.
///   Because [`MaterialRecord::property_at`] does not take pressure, the
///   fit implicitly assumes roughly 101325 Pa.
///
/// Every other builtin property is treated as temperature independent
/// inside its applicable range, which is a deliberate simplification of
/// this dataset rather than a physical claim.
///
/// Strength and toughness values are the exception to the single source and
/// range per record: each names its own source, and each is valid only in the
/// temperature range where it was measured. Their spread is the range found
/// across the named sources, products or specimens. A property is left out
/// when no published value with a spread was found; `docs/materials.md` lists
/// what is missing and why.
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
            revision: 2,
            source: "Callister and Rethwisch, Materials Science and Engineering: An Introduction, typical mild steel values; see also Ashby and Jones, Engineering Materials".to_string(),
            properties: vec![
                prop("density", 7850.0, "kg/m^3", 50.0, 0.0),
                prop("youngs_modulus", 200.0e9, "Pa", 5.0e9, 0.0),
                prop("poisson_ratio", 0.30, "-", 0.03, 0.0),
                prop("thermal_conductivity", 50.0, "W/(m*K)", 5.0, 0.0),
                prop("specific_heat", 490.0, "J/(kg*K)", 20.0, 0.0),
                prop("thermal_expansion", 12.0e-6, "1/K", 1.0e-6, 0.0),
                measured("yield_strength", 355.0e6, "Pa", 60.0e6, "Guaranteed minimum for grade S355 in EN 10025-2 as listed by ArcelorMittal Constructalia: 355 MPa up to 16 mm thick, falling to 295 MPa at 120 mm; the spread is that fall, and real steel is usually stronger"),
                measured("tensile_strength", 550.0e6, "Pa", 80.0e6, "Permitted range 470 to 630 MPa for grade S355 in EN 10025-2, up to 100 mm thick, as listed by ArcelorMittal Constructalia"),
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
            revision: 2,
            source: "Callister and Rethwisch, Materials Science and Engineering: An Introduction, typical aluminium alloy (2024/6061 class) values".to_string(),
            properties: vec![
                prop("density", 2700.0, "kg/m^3", 30.0, 0.0),
                prop("youngs_modulus", 69.0e9, "Pa", 2.0e9, 0.0),
                prop("poisson_ratio", 0.33, "-", 0.02, 0.0),
                prop("thermal_conductivity", 167.0, "W/(m*K)", 10.0, 0.0),
                prop("specific_heat", 900.0, "J/(kg*K)", 30.0, 0.0),
                prop("thermal_expansion", 23.0e-6, "1/K", 1.0e-6, 0.0),
                measured("yield_strength", 276.0e6, "Pa", 21.0e6, "6061-T6: 276 MPa typical (Aerospace Specification Metals data sheet, Aluminum Association value); the spread reaches the 255 MPa in Hibbeler, Mechanics of Materials"),
                measured("tensile_strength", 310.0e6, "Pa", 20.0e6, "6061-T6: 310 MPa typical (Aerospace Specification Metals data sheet, Aluminum Association value); the spread reaches the 290 MPa in Hibbeler, Mechanics of Materials"),
            ],
            min_temp_k: 200.0,
            max_temp_k: 600.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 5.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Typical precipitation-hardened aluminium alloy. Strengths are for 6061-T6; other alloys and tempers differ widely. Upper temperature bound reflects loss of temper in common alloys, well below melting.".to_string(),
        },
        MaterialRecord {
            id: "concrete_c30".to_string(),
            name: "Concrete C30".to_string(),
            class: MaterialClass::Concrete,
            revision: 3,
            source: "EN 1992-1-1 typical properties for class C30 concrete and standard textbook values".to_string(),
            properties: vec![
                prop("density", 2400.0, "kg/m^3", 100.0, 0.0),
                prop("youngs_modulus", 30.0e9, "Pa", 3.0e9, 0.0),
                prop("poisson_ratio", 0.20, "-", 0.05, 0.0),
                prop("thermal_conductivity", 1.4, "W/(m*K)", 0.3, 0.0),
                prop("specific_heat", 880.0, "J/(kg*K)", 80.0, 0.0),
                prop("thermal_expansion", 10.0e-6, "1/K", 2.0e-6, 0.0),
                measured("compressive_strength", 38.0e6, "Pa", 8.0e6, "EN 1992-1-1 Table 3.1, mean cylinder strength of C30/37 at 28 days; the spread reaches the 30 MPa that 95 % of the concrete exceeds"),
                measured("tensile_strength", 2.9e6, "Pa", 0.9e6, "EN 1992-1-1 Table 3.1, mean axial tensile strength of C30/37; the spread covers the 5 % and 95 % limits, 2.0 and 3.8 MPa"),
                measured("fracture_energy", 100.0, "J/m^2", 30.0, "Bazant and Becq-Giraudon, Cement and Concrete Research 32, 529 (2002), equation 3 with its constants for work-of-fracture tests (161 tests): 90 to 110 J/m^2 for a strength of 30 to 38 MPa, 16 mm river or crushed aggregate and a water-cement ratio of 0.5; the spread is the 29.9 % by which tests differ from the formula"),
            ],
            min_temp_k: 233.0,
            max_temp_k: 600.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "The elastic values describe uncracked concrete. Tension failure starts at about a thirteenth of the compressive strength. Moisture state and aggregate type shift density and conductivity noticeably.".to_string(),
        },
        MaterialRecord {
            id: "clay_brick".to_string(),
            name: "Fired clay brick".to_string(),
            class: MaterialClass::Masonry,
            revision: 3,
            source: "Typical fired clay brick values from materials handbooks such as Ashby and Jones, Engineering Materials; wide variation between brick types is normal".to_string(),
            properties: vec![
                prop("density", 1800.0, "kg/m^3", 200.0, 0.0),
                prop("youngs_modulus", 15.0e9, "Pa", 5.0e9, 0.0),
                prop("poisson_ratio", 0.15, "-", 0.05, 0.0),
                prop("thermal_conductivity", 0.7, "W/(m*K)", 0.2, 0.0),
                prop("specific_heat", 840.0, "J/(kg*K)", 80.0, 0.0),
                measured("compressive_strength", 26.5e6, "Pa", 17.6e6, "Middle of two tests on solid fired clay bricks: 9.0 MPa (Materials and Structures 2020, doi 10.1617/s11527-020-01493-w) and 44.1 MPa (Materials 2021, PMC8585325); the spread covers both"),
                measured("flexural_strength", 2.4e6, "Pa", 0.85e6, "Middle of the same two tests: 1.55 MPa (doi 10.1617/s11527-020-01493-w) and 3.2 MPa (PMC8585325); the spread covers both"),
                measured("fracture_toughness", 0.49e6, "Pa*m^(1/2)", 0.16e6, "Three kinds of solid clay brick, notched and bent, 0.33 to 0.65 MPa m^(1/2) (Xiao and Shrive, 9th Canadian Masonry Symposium, Table 4); those bricks were stronger in compression, 60 to 93 MPa, than the ones behind the strengths here"),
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
            revision: 2,
            source: "USDA Wood Handbook typical oak properties along the grain".to_string(),
            properties: vec![
                prop("density", 720.0, "kg/m^3", 80.0, 0.0),
                prop("youngs_modulus", 11.0e9, "Pa", 2.0e9, 0.0),
                prop("poisson_ratio", 0.40, "-", 0.10, 0.0),
                prop("thermal_conductivity", 0.17, "W/(m*K)", 0.03, 0.0),
                prop("specific_heat", 1600.0, "J/(kg*K)", 200.0, 0.0),
                measured("flexural_strength", 99.0e6, "Pa", 15.8e6, "USDA Wood Handbook FPL-GTR-190, Table 5-3a, northern red oak at 12 % moisture, modulus of rupture; spread is the 16 % variation of Table 5-6"),
                measured("compressive_strength", 46.6e6, "Pa", 8.4e6, "USDA Wood Handbook FPL-GTR-190, Table 5-3a, northern red oak at 12 % moisture, parallel to the grain; spread is the 18 % variation of Table 5-6"),
                measured("tensile_strength", 95.0e6, "Pa", 24.0e6, "USDA Wood Handbook FPL-GTR-190, Table 5-7, parallel to the grain, middle of overcup oak (77.9 MPa) and pin oak (112.4 MPa); spread is the 25 % variation of Table 5-6"),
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
            revision: 2,
            source: "Typical granite values from rock mechanics and engineering geology handbooks".to_string(),
            properties: vec![
                prop("density", 2700.0, "kg/m^3", 100.0, 0.0),
                prop("youngs_modulus", 60.0e9, "Pa", 15.0e9, 0.0),
                prop("poisson_ratio", 0.25, "-", 0.05, 0.0),
                prop("thermal_conductivity", 2.8, "W/(m*K)", 0.5, 0.0),
                prop("specific_heat", 790.0, "J/(kg*K)", 80.0, 0.0),
                prop("thermal_expansion", 8.0e-6, "1/K", 2.0e-6, 0.0),
                measured("compressive_strength", 145.5e6, "Pa", 32.0e6, "Middle of 113.6 MPa for fresh Malaysian granite (Sains Malaysiana 41, 193, 2012) and 177.4 MPa for G603 granite at the fastest loading (Advances in Geosciences 62, 11, 2023); the spread covers both"),
                measured("tensile_strength", 10.2e6, "Pa", 1.6e6, "Brazilian tests on G603 granite, 8.6 to 11.8 MPa from slow to fast loading (Advances in Geosciences 62, 11, 2023); 8.8 MPa for fresh Malaysian granite lies inside (Sains Malaysiana 41, 193, 2012)"),
                measured("fracture_toughness", 1.5e6, "Pa*m^(1/2)", 0.4e6, "Barre granite, 1.14 to 1.89 MPa m^(1/2) depending on crack direction (Nasseri, Mohanty and Young 2006, doi 10.1007/s00024-006-0064-8)"),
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
            source: "Standard fluid tables at atmospheric pressure (IAPWS-95 density values and Incropera, Fundamentals of Heat and Mass Transfer); heat capacity, conductivity, and bulk modulus nominal near 20 degrees Celsius".to_string(),
            properties: vec![
                prop_quadratic(
                    "density",
                    998.2,
                    "kg/m^3",
                    1.0,
                    -2.012_059_454_862_32e-4,
                    -3.848_103_503_102_88e-6,
                ),
                prop("specific_heat", 4182.0, "J/(kg*K)", 10.0, 0.0),
                prop("thermal_conductivity", 0.598, "W/(m*K)", 0.01, 0.0),
                prop("bulk_modulus", 2.2e9, "Pa", 0.1e9, 0.0),
            ],
            min_temp_k: 273.15,
            max_temp_k: 373.15,
            min_pressure_pa: 1000.0,
            max_pressure_pa: 1.0e8,
            constitutive: "incompressible_newtonian".to_string(),
            notes: "Liquid range stated at about atmospheric pressure; pressurised water stays liquid above 373.15 K but the properties here are not claimed there. Density is a minimax relative-error quadratic fit to tabulated liquid-water density over the complete 273.15-373.15 K range: nominal 998.2 kg/m^3 at 20 C, maximum relative deviation about 0.084% (under 0.84 kg/m^3) against table values, including 0 C, 4 C, and 100 C. A quadratic cannot reproduce the asymmetric shape of the 4 C density maximum exactly (its turning point lies near -6.1 C), although the density value near 4 C is matched within 0.05%. Heat capacity, conductivity, and bulk modulus are nominal at the reference temperature. No viscosity is asserted because its strong temperature dependence is not modelled.".to_string(),
        },
        MaterialRecord {
            id: "dry_air".to_string(),
            name: "Dry air".to_string(),
            class: MaterialClass::Gas,
            revision: 1,
            source: "Standard dry air tables near atmospheric pressure (Incropera air tables); density fit to the ideal-gas relation rho = p/(R_d*T) at 101325 Pa with R_d = 287.058 J/(kg*K)".to_string(),
            properties: vec![
                prop_quadratic(
                    "density",
                    1.204,
                    "kg/m^3",
                    0.01,
                    -3.585_024_547_371_81e-3,
                    1.590_887_512_699_15e-5,
                ),
                prop("specific_heat", 1005.0, "J/(kg*K)", 5.0, 0.0),
                prop("thermal_conductivity", 0.0257, "W/(m*K)", 0.001, 0.0),
                prop("viscosity", 1.825e-5, "Pa*s", 0.05e-5, 0.0),
            ],
            min_temp_k: 180.0,
            max_temp_k: 350.0,
            min_pressure_pa: 100.0,
            max_pressure_pa: 1.0e7,
            constitutive: "ideal_gas_newtonian".to_string(),
            notes: "Density is a minimax relative-error quadratic fit to the constant-pressure ideal-gas relation rho = p/(R_d*T) at 101325 Pa over 180-350 K with R_d = 287.058 J/(kg*K). The nominal 1.204 kg/m^3 at 293.15 K agrees with the ideal-gas value 1.2041 kg/m^3; over the range the quadratic deviates from the ideal-gas relation by at most about 1.2% (0.023 kg/m^3 at 180 K), because 1/T is not exactly quadratic. Since property_at takes no pressure argument, density implicitly assumes roughly 101325 Pa. Heat capacity, conductivity, and viscosity are nominal at the reference temperature and are not temperature modelled.".to_string(),
        },
        MaterialRecord {
            id: "soda_lime_glass".to_string(),
            name: "Soda-lime glass".to_string(),
            class: MaterialClass::Glass,
            revision: 2,
            source: "Typical soda-lime glass values from materials handbooks (Callister and Rethwisch typical glasses)".to_string(),
            properties: vec![
                prop("density", 2500.0, "kg/m^3", 50.0, 0.0),
                prop("youngs_modulus", 72.0e9, "Pa", 3.0e9, 0.0),
                prop("poisson_ratio", 0.22, "-", 0.02, 0.0),
                prop("thermal_conductivity", 1.0, "W/(m*K)", 0.1, 0.0),
                prop("specific_heat", 840.0, "J/(kg*K)", 60.0, 0.0),
                prop("thermal_expansion", 9.0e-6, "1/K", 1.0e-6, 0.0),
                measured("fracture_toughness", 0.75e6, "Pa*m^(1/2)", 0.05e6, "Quinn and Swab, Fracture toughness of glasses as measured by the SCF and SEPB methods (2017): 0.75 MPa m^(1/2) in room air; the spread covers the standard deviations of the methods compared there"),
            ],
            min_temp_k: 233.0,
            max_temp_k: 750.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Upper bound stays below the glass transition region where elastic behaviour gives way to viscous flow. No strength is given because it depends on surface scratches and on the area under load; use the fracture toughness with a scratch depth.".to_string(),
        },
        MaterialRecord {
            id: "alumina_ceramic".to_string(),
            name: "Alumina ceramic".to_string(),
            class: MaterialClass::Ceramic,
            revision: 2,
            source: "Callister and Rethwisch and ceramic handbooks, typical high-purity polycrystalline alumina values".to_string(),
            properties: vec![
                prop("density", 3900.0, "kg/m^3", 100.0, 0.0),
                prop("youngs_modulus", 370.0e9, "Pa", 20.0e9, 0.0),
                prop("poisson_ratio", 0.22, "-", 0.03, 0.0),
                prop("thermal_conductivity", 30.0, "W/(m*K)", 5.0, 0.0),
                prop("specific_heat", 880.0, "J/(kg*K)", 40.0, 0.0),
                prop("thermal_expansion", 8.0e-6, "1/K", 1.0e-6, 0.0),
                measured_over("flexural_strength", 380.0e6, "Pa", 50.0e6, "NIST property data summary for sintered alumina of at least 99.5 % purity (Munro, J. Am. Ceram. Soc. 80, 1919, 1997), with its stated uncertainty; 375 MPa at 773 K", (283.15, 773.15)),
                measured_over("tensile_strength", 267.0e6, "Pa", 30.0e6, "NIST property data summary for sintered alumina of at least 99.5 % purity (Munro, J. Am. Ceram. Soc. 80, 1919, 1997), with its stated uncertainty; 267 MPa at 773 K", (283.15, 773.15)),
                measured("compressive_strength", 3.0e9, "Pa", 0.5e9, "NIST property data summary for sintered alumina of at least 99.5 % purity (Munro, J. Am. Ceram. Soc. 80, 1919, 1997), with its stated uncertainty"),
                measured_over("fracture_toughness", 3.5e6, "Pa*m^(1/2)", 0.5e6, "NIST property data summary for sintered alumina of at least 99.5 % purity (Munro, J. Am. Ceram. Soc. 80, 1919, 1997), with its stated uncertainty; 3.0 MPa m^(1/2) at 773 K", (283.15, 773.15)),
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
            revision: 3,
            source: "Callister and Rethwisch typical PMMA values and polymer handbook data".to_string(),
            properties: vec![
                prop("density", 1180.0, "kg/m^3", 20.0, 0.0),
                prop("youngs_modulus", 3.0e9, "Pa", 0.5e9, 0.0),
                prop("poisson_ratio", 0.37, "-", 0.03, 0.0),
                prop("thermal_conductivity", 0.19, "W/(m*K)", 0.03, 0.0),
                prop("specific_heat", 1460.0, "J/(kg*K)", 100.0, 0.0),
                prop("thermal_expansion", 70.0e-6, "1/K", 10.0e-6, 0.0),
                measured("tensile_strength", 75.0e6, "Pa", 5.0e6, "71 MPa (MakeItFrom, PMMA) to 80 MPa (Professional Plastics, Mechanical Properties of Plastic Materials)"),
                measured("fracture_toughness", 1.28e6, "Pa*m^(1/2)", 0.48e6, "Plane strain, 0.80 to 1.75 MPa m^(1/2) for compact tension samples after ASTM D5045 (University of California San Diego, MAE 171A laboratory handout); the 0.8 to 0.9 of AZoM lies inside"),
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
            revision: 2,
            source: "Typical single-crystal silicon room-temperature values from semiconductor handbooks".to_string(),
            properties: vec![
                prop("density", 2329.0, "kg/m^3", 5.0, 0.0),
                prop("youngs_modulus", 170.0e9, "Pa", 10.0e9, 0.0),
                prop("poisson_ratio", 0.28, "-", 0.03, 0.0),
                prop("thermal_conductivity", 148.0, "W/(m*K)", 10.0, 0.0),
                prop("specific_heat", 700.0, "J/(kg*K)", 20.0, 0.0),
                prop("thermal_expansion", 2.6e-6, "1/K", 0.3e-6, 0.0),
                measured("fracture_toughness", 1.0e6, "Pa*m^(1/2)", 0.2e6, "Single crystal, 0.82 (NASA, ntrs 19800047921) to 1.18 MPa m^(1/2) (IEEJ Trans. SM 125, 307, 2005), depending on crystal plane and method"),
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
            revision: 2,
            source: "Callister and Rethwisch, Materials Science and Engineering: An Introduction, typical austenitic stainless steel (304) values; see also Ashby and Jones, Engineering Materials".to_string(),
            properties: vec![
                prop("density", 7900.0, "kg/m^3", 50.0, 0.0),
                prop("youngs_modulus", 193.0e9, "Pa", 5.0e9, 0.0),
                prop("poisson_ratio", 0.30, "-", 0.03, 0.0),
                prop("thermal_conductivity", 16.0, "W/(m*K)", 1.0, 0.0),
                prop("specific_heat", 500.0, "J/(kg*K)", 20.0, 0.0),
                measured("yield_strength", 230.0e6, "Pa", 23.0e6, "Annealed 304: 230 MPa (MakeItFrom); the spread reaches the 207 MPa in Hibbeler, Mechanics of Materials"),
                measured("tensile_strength", 580.0e6, "Pa", 63.0e6, "Annealed 304: 580 MPa (MakeItFrom); the spread reaches the 517 MPa in Hibbeler, Mechanics of Materials"),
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
            revision: 2,
            source: "Typical Ti-6Al-4V alloy values from metal handbooks such as Callister and Rethwisch, Materials Science and Engineering, and ASM handbook data for the alloy".to_string(),
            properties: vec![
                prop("density", 4430.0, "kg/m^3", 30.0, 0.0),
                prop("youngs_modulus", 113.8e9, "Pa", 3.0e9, 0.0),
                prop("poisson_ratio", 0.34, "-", 0.03, 0.0),
                prop("thermal_conductivity", 6.7, "W/(m*K)", 0.5, 0.0),
                prop("specific_heat", 526.0, "J/(kg*K)", 20.0, 0.0),
                measured("yield_strength", 910.0e6, "Pa", 55.0e6, "Annealed: 910 MPa (MakeItFrom); the spread reaches the 965 MPa measured by Lewis (ASTM STP28655S, 1976) and includes the 924 MPa in Hibbeler, Mechanics of Materials"),
                measured("fracture_toughness", 49.0e6, "Pa*m^(1/2)", 7.0e6, "Annealed 25 mm plate, 42 to 56 MPa m^(1/2) depending on cooling rate (Lewis, Effect of Cooling Rate on Fracture Behavior of Mill-Annealed Ti-6Al-4V, ASTM STP28655S, 1976)"),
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
            revision: 2,
            source: "Typical electrolytic tough pitch copper (UNS C11000) values from metal handbooks such as Callister and Rethwisch and the Copper Development Association".to_string(),
            properties: vec![
                prop("density", 8960.0, "kg/m^3", 50.0, 0.0),
                prop("youngs_modulus", 115.0e9, "Pa", 5.0e9, 0.0),
                prop("poisson_ratio", 0.34, "-", 0.03, 0.0),
                prop("thermal_conductivity", 401.0, "W/(m*K)", 10.0, 0.0),
                prop("specific_heat", 385.0, "J/(kg*K)", 10.0, 0.0),
                measured("tensile_strength", 220.0e6, "Pa", 42.0e6, "Soft temper, 179 to 262 MPa (Aurubis C11000 data sheet); cold-worked copper is stronger, up to 400 MPa"),
            ],
            min_temp_k: 200.0,
            max_temp_k: 600.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 5.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Typical oxygen-bearing high-conductivity copper (C11000). The tensile strength is for soft copper. Annealed copper is soft and creeps readily, hence the conservative upper temperature bound; stiffness and conductivity vary modestly with cold work and impurities.".to_string(),
        },
        MaterialRecord {
            id: "hdpe".to_string(),
            name: "HDPE".to_string(),
            class: MaterialClass::Polymer,
            revision: 3,
            source: "Typical high-density polyethylene values from polymer handbooks such as Callister and Rethwisch typical polymer data and Ashby and Jones, Engineering Materials".to_string(),
            properties: vec![
                prop("density", 950.0, "kg/m^3", 20.0, 0.0),
                prop("youngs_modulus", 0.8e9, "Pa", 0.2e9, 0.0),
                prop("poisson_ratio", 0.42, "-", 0.04, 0.0),
                prop("thermal_conductivity", 0.45, "W/(m*K)", 0.05, 0.0),
                prop("specific_heat", 1900.0, "J/(kg*K)", 100.0, 0.0),
                measured("tensile_strength", 27.5e6, "Pa", 12.5e6, "15 to 40 MPa across grades (Professional Plastics, Mechanical Properties of Plastic Materials); 24 MPa for unfilled HDPE (MakeItFrom) lies inside"),
                measured("fracture_energy", 13.5e3, "J/m^2", 6.5e3, "Critical J-integral, which is the energy to start a crack: 7 to above 20 kJ/m^2 in earlier studies and 8.4 kJ/m^2 for PE100 pipe (Dallali and others, Engineering Failure Analysis 131, 105834, 2022); about 30 kJ/m^2 was found for a tough grade"),
            ],
            min_temp_k: 233.0,
            max_temp_k: 350.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "Short-term room-temperature stiffness only; HDPE is viscoelastic, creeps under sustained load, and softens well below its melting range around 400 K, which sets the conservative upper bound. Molecular weight and crystallinity shift the modulus noticeably.".to_string(),
        },
        MaterialRecord {
            id: "epoxy_adhesive".to_string(),
            name: "Epoxy adhesive".to_string(),
            class: MaterialClass::Polymer,
            revision: 1,
            source: "Araldite 2015, a toughened two-part epoxy paste: Viana and others, Frattura ed Integrita Strutturale 48, 286 (2019), Table 1, and the Huntsman datasheet of Araldite 2015-1 (July 2018)".to_string(),
            properties: vec![
                measured("density", 1400.0, "kg/m^3", 50.0, "Huntsman datasheet of Araldite 2015-1, specific gravity 1.4 when mixed; spread is the rounding"),
                measured("youngs_modulus", 1.85e9, "Pa", 0.25e9, "Viana and others 2019, Table 1, 1.85 GPa with a deviation of 0.21 GPa; the spread also covers the 1.6 GPa of the Huntsman datasheet"),
                measured("poisson_ratio", 0.33, "-", 0.03, "Viana and others 2019, Table 1, from the manufacturer without a spread; the spread here is an estimate"),
                measured_over("thermal_conductivity", 0.345, "W/(m*K)", 0.175, "Epoxy resins in general, 0.17 to 0.52 W/(m K) (NETZSCH, thermal properties of polymers); not measured for this adhesive", (233.0, 323.0)),
                measured_over("specific_heat", 1885.0, "J/(kg*K)", 215.0, "Epoxy resins in general, 1670 to 2100 J/(kg K) (NETZSCH, thermal properties of polymers); not measured for this adhesive", (233.0, 323.0)),
                measured("tensile_strength", 26.3e6, "Pa", 4.7e6, "21.6 MPa (Viana and others 2019, Table 1) to 31 MPa (Huntsman datasheet, ISO 527, cured 16 h at 40 C)"),
                measured("fracture_energy", 430.0, "J/m^2", 20.0, "Viana and others 2019, Table 1, opening mode, double cantilever beams with a layer of 0.2 mm; thicker layers of a toughened adhesive usually take more"),
            ],
            min_temp_k: 233.0,
            max_temp_k: 323.0,
            min_pressure_pa: 0.0,
            max_pressure_pa: 1.0e8,
            constitutive: "linear_elastic_isotropic".to_string(),
            notes: "One product stands for its class; epoxies differ widely. Strength is that of the adhesive itself. A joint can let go earlier where the surfaces were not cleaned and roughened, above all on plastics. It starts to yield at about 13 MPa, and loses half of its shear strength by 333 to 353 K, hence the upper bound.".to_string(),
        },
        MaterialRecord {
            id: "polycarbonate".to_string(),
            name: "Polycarbonate".to_string(),
            class: MaterialClass::Polymer,
            revision: 3,
            source: "Typical polycarbonate values from polymer handbooks such as Callister and Rethwisch typical polymer data and Ashby and Jones, Engineering Materials".to_string(),
            properties: vec![
                prop("density", 1200.0, "kg/m^3", 20.0, 0.0),
                prop("youngs_modulus", 2.3e9, "Pa", 0.3e9, 0.0),
                prop("poisson_ratio", 0.37, "-", 0.03, 0.0),
                prop("thermal_conductivity", 0.20, "W/(m*K)", 0.03, 0.0),
                prop("specific_heat", 1200.0, "J/(kg*K)", 100.0, 0.0),
                measured("tensile_strength", 65.0e6, "Pa", 10.0e6, "55 to 75 MPa across grades (Professional Plastics, Mechanical Properties of Plastic Materials); 66 MPa for unfilled polycarbonate (MakeItFrom) lies inside"),
                measured("fracture_toughness", 3.0e6, "Pa*m^(1/2)", 0.3e6, "Plane strain, 2.75 to 3.30 MPa m^(1/2) for compact tension samples after ASTM D5045 (University of California San Diego, MAE 171A laboratory handout); thin sheets are much tougher"),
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
            revision: 2,
            source: "Typical basalt values from rock mechanics and engineering geology handbooks; intact-specimen properties".to_string(),
            properties: vec![
                prop("density", 2900.0, "kg/m^3", 100.0, 0.0),
                prop("youngs_modulus", 60.0e9, "Pa", 15.0e9, 0.0),
                prop("poisson_ratio", 0.25, "-", 0.05, 0.0),
                prop("thermal_conductivity", 1.8, "W/(m*K)", 0.3, 0.0),
                prop("specific_heat", 840.0, "J/(kg*K)", 80.0, 0.0),
                measured("compressive_strength", 280.0e6, "Pa", 199.0e6, "Hanford basalts, 81 to 479 MPa (compilation citing Schultz 1993 and 1995); vesicles and fractures cause most of the range"),
                measured("tensile_strength", 18.5e6, "Pa", 7.5e6, "Hanford basalts, 11 to 26 MPa (compilation citing Schultz 1993 and 1995)"),
                measured("fracture_toughness", 2.6e6, "Pa*m^(1/2)", 1.2e6, "Icelandic, Vesuvian and Etnean basalts, 1.4 to 3.8 MPa m^(1/2) (Balme and others, J. Volcanol. Geotherm. Res. 132, 159, 2004)"),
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

    const MECHANICAL_LIMITS: [&str; 6] = [
        "yield_strength",
        "tensile_strength",
        "compressive_strength",
        "flexural_strength",
        "fracture_toughness",
        "fracture_energy",
    ];

    /// Records that got their toughness or fracture energy later.
    const TOUGHNESS_ADDED: [&str; 5] = [
        "concrete_c30",
        "clay_brick",
        "pmma",
        "polycarbonate",
        "hdpe",
    ];

    #[test]
    fn every_builtin_value_has_a_spread_and_a_source() {
        for record in builtin_library() {
            for property in &record.properties {
                let name = &property.name;
                assert!(property.uncertainty > 0.0, "{} {name}", record.id);
                assert!(!record.source_of(name).unwrap().trim().is_empty());
                if MECHANICAL_LIMITS.contains(&name.as_str()) {
                    assert!(!property.source.is_empty(), "{} {name}", record.id);
                    assert!(property.temp_range_k.is_some(), "{} {name}", record.id);
                    assert!(property.uncertainty < property.value);
                }
            }
        }
        assert_eq!(by_id("granite").source_of("no_such_property"), None);
    }

    /// The gaps are listed in docs/materials.md with the reason for each.
    #[test]
    fn missing_strength_and_toughness_are_exactly_the_documented_gaps_and_are_named() {
        let no_strength = [
            "dry_soil",
            "soda_lime_glass",
            "cfrp_quasi_isotropic",
            "silicon",
        ];
        let no_toughness = [
            "structural_steel",
            "aluminium_alloy",
            "concrete_c30",
            "oak_along_grain",
            "dry_soil",
            "cfrp_quasi_isotropic",
            "stainless_steel_304",
            "copper_c110",
            "hdpe",
            "epoxy_adhesive",
        ];
        for record in builtin_library() {
            // These are described by the energy of a crack instead.
            assert_eq!(
                record.property("fracture_energy").is_some(),
                ["concrete_c30", "hdpe", "epoxy_adhesive"].contains(&record.id.as_str())
            );
            if matches!(record.class, MaterialClass::Liquid | MaterialClass::Gas) {
                continue;
            }
            let id = record.id.as_str();
            let strength = MECHANICAL_LIMITS[..4]
                .iter()
                .any(|name| record.property(name).is_some());
            assert_eq!(strength, !no_strength.contains(&id), "{id} strength");
            let toughness = record.require("fracture_toughness");
            if no_toughness.contains(&id) {
                assert_eq!(
                    toughness,
                    Err(MaterialError::MissingProperty {
                        material: id.to_string(),
                        property: "fracture_toughness".to_string(),
                    })
                );
            } else {
                assert!(toughness.is_ok(), "{id} toughness");
            }
        }
    }

    #[test]
    fn values_are_refused_outside_their_own_temperature_range() {
        let steel = by_id("structural_steel");
        assert_eq!(
            steel.require_at("yield_strength", REFERENCE_TEMP_K),
            Ok(355.0e6)
        );
        // 600 K is inside the record's range but not the strength's.
        assert_eq!(steel.require_at("density", 600.0), Ok(7850.0));
        assert_eq!(
            steel.require_at("yield_strength", 600.0),
            Err(MaterialError::OutOfApplicableRange {
                material: "structural_steel".to_string(),
                what: "temperature for yield_strength".to_string(),
                value: 600.0,
                min: ROOM_TEMP_RANGE_K.0,
                max: ROOM_TEMP_RANGE_K.1,
            })
        );
        // Alumina was measured at 773 K as well.
        let alumina = by_id("alumina_ceramic");
        assert_eq!(alumina.require_at("flexural_strength", 773.0), Ok(380.0e6));
        assert!(alumina.require_at("compressive_strength", 773.0).is_err());
    }

    #[test]
    fn strength_and_toughness_are_checked_and_converted() {
        let mut record = by_id("titanium_ti6al4v");
        let index = |record: &MaterialRecord, name: &str| {
            record
                .properties
                .iter()
                .position(|property| property.name == name)
                .unwrap()
        };
        let toughness = index(&record, "fracture_toughness");
        let strength = index(&record, "yield_strength");
        record.properties[toughness].value = 49.0;
        record.properties[toughness].uncertainty = 7.0;
        record.properties[toughness].unit = "MPa*m^(1/2)".to_string();
        record.canonicalize_units().unwrap();
        assert!((record.properties[toughness].value / 49.0e6 - 1.0).abs() < 1.0e-12);
        assert_eq!(record.properties[toughness].unit, "Pa*m^(1/2)");
        record.validate().unwrap();

        let mut concrete = by_id("concrete_c30");
        let energy = index(&concrete, "fracture_energy");
        concrete.properties[energy].value = 0.1;
        concrete.properties[energy].uncertainty = 0.03;
        concrete.properties[energy].unit = "kJ/m^2".to_string();
        concrete.canonicalize_units().unwrap();
        assert!((concrete.properties[energy].value / 100.0 - 1.0).abs() < 1.0e-12);
        concrete.validate().unwrap();
        concrete.properties[energy].value = 0.0;
        assert_invalid_with(&concrete, "must be positive");

        let mut wrong_unit = record.clone();
        wrong_unit.properties[toughness].unit = "Pa".to_string();
        assert!(wrong_unit.canonicalize_units().is_err());
        for name in [toughness, strength] {
            let mut zero = record.clone();
            zero.properties[name].value = 0.0;
            assert_invalid_with(&zero, "must be positive");
        }
        for range in [(303.0, 283.0), (100.0, 300.0), (f64::NAN, 300.0)] {
            let mut bad_range = record.clone();
            bad_range.properties[strength].temp_range_k = Some(range);
            assert_invalid_with(&bad_range, "temperature range");
        }
    }

    #[test]
    fn every_class_is_present_in_builtin_library() {
        let library = builtin_library();
        assert_eq!(library.len(), 21);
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
            // Revision 2 added strength and toughness values, and revision 3
            // the toughness of four more materials.
            let extended = record
                .properties
                .iter()
                .any(|property| MECHANICAL_LIMITS.contains(&property.name.as_str()));
            let expected = match extended {
                _ if TOUGHNESS_ADDED.contains(&record.id.as_str()) => 3,
                // It came with its strength.
                _ if record.id == "epoxy_adhesive" => 1,
                true => 2,
                false => 1,
            };
            assert_eq!(record.revision, expected);
            assert!(!record.source.is_empty());
            assert!(ids.insert(record.id.clone()), "duplicate id {}", record.id);
        }
        assert_eq!(ids.len(), library.len());
    }

    #[test]
    fn builtin_library_has_all_records_including_later_additions() {
        let library = builtin_library();
        assert_eq!(library.len(), 21);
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
            let expected = if TOUGHNESS_ADDED.contains(&id) { 3 } else { 2 };
            assert_eq!(record.revision, expected);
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
    fn water_density_matches_tabulated_values_over_273_to_373_k() {
        let water = by_id("water_liquid");
        let density = water.property("density").unwrap();
        assert_eq!(density.value, 998.2);
        assert!(density.temp_coeff_per_k < 0.0);
        assert!(density.temp_coeff2_per_k2 < 0.0);
        // IAPWS-95 liquid-water density (kg/m^3) at 101325 Pa. The old
        // linear model gave 981.4 at 373.15 K (+2.4% against this table)
        // and missed the maximum near 4 C entirely.
        let table = [
            (273.15, 999.8425),
            (277.15, 999.9750),
            (283.15, 999.7026),
            (293.15, 998.2071),
            (323.15, 988.0354),
            (348.15, 974.8400),
            (373.15, 958.3521),
        ];
        let mut max_relative = 0.0_f64;
        for (temp_k, expected) in table {
            let got = water.property_at("density", temp_k).unwrap();
            let relative = (got - expected).abs() / expected;
            max_relative = max_relative.max(relative);
            assert!(
                relative <= 0.0009,
                "water density at {temp_k} K: got {got}, table {expected}, relative {relative}"
            );
        }
        assert!(max_relative <= 0.0009, "max relative {max_relative}");
        // Boundary regression checks: the old linear fit was 2.4% high at
        // 373.15 K; the quadratic fit stays within 1 kg/m^3 at both range
        // ends and 0.5 kg/m^3 of the 4 C maximum.
        let at_zero = water.property_at("density", 273.15).unwrap();
        assert!(
            (at_zero - 999.8425).abs() < 1.0,
            "density at 273.15 K: {at_zero}"
        );
        let at_four = water.property_at("density", 277.15).unwrap();
        assert!(
            (at_four - 999.9750).abs() < 0.5,
            "density at 277.15 K: {at_four}"
        );
        let at_hundred = water.property_at("density", 373.15).unwrap();
        assert!(
            (at_hundred - 958.3521).abs() < 1.0,
            "density at 373.15 K: {at_hundred}"
        );
        // Values stay positive across the whole applicable range.
        for temp_k in [273.15, 277.15, 293.15, 323.15, 373.15] {
            assert!(water.property_at("density", temp_k).unwrap() > 950.0);
        }
    }

    #[test]
    fn dry_air_density_tracks_ideal_gas_over_180_to_350_k() {
        let air = by_id("dry_air");
        let density = air.property("density").unwrap();
        assert_eq!(density.value, 1.204);
        assert!(density.temp_coeff_per_k < 0.0);
        assert!(density.temp_coeff2_per_k2 > 0.0);
        // Ideal-gas density rho = p/(R_d T) at 101325 Pa with the dry-air
        // specific gas constant R_d = 287.058 J/(kg*K). The old linear
        // model gave 1.669 kg/m^3 at 180 K (-14.9% vs 1.961).
        let pressure = 101_325.0;
        let r_dry_air = 287.058;
        let mut max_relative = 0.0_f64;
        let mut previous = f64::INFINITY;
        for index in 0..=34 {
            let temp_k = 180.0 + 5.0 * index as f64;
            let ideal = pressure / (r_dry_air * temp_k);
            let got = air.property_at("density", temp_k).unwrap();
            let relative = (got - ideal).abs() / ideal;
            max_relative = max_relative.max(relative);
            assert!(
                relative <= 0.0125,
                "air density at {temp_k} K: got {got}, ideal {ideal}, relative {relative}"
            );
            assert!(got < previous, "air density not decreasing at {temp_k} K");
            previous = got;
        }
        assert!(max_relative <= 0.0125, "max relative {max_relative}");
        let at_180 = air.property_at("density", 180.0).unwrap();
        let ideal_180 = pressure / (r_dry_air * 180.0);
        assert!(
            (at_180 - ideal_180).abs() < 0.025,
            "air density at 180 K: got {at_180}, ideal {ideal_180}"
        );
        let at_350 = air.property_at("density", 350.0).unwrap();
        let ideal_350 = pressure / (r_dry_air * 350.0);
        assert!(
            (at_350 - ideal_350).abs() < 0.015,
            "air density at 350 K: got {at_350}, ideal {ideal_350}"
        );
        assert_eq!(air.property_at("density", REFERENCE_TEMP_K).unwrap(), 1.204);
    }

    #[test]
    fn canonicalize_units_converts_convertible_units_and_rejects_bad_ones() {
        let mut record = by_id("structural_steel");
        let density = record
            .properties
            .iter_mut()
            .find(|property| property.name == "density")
            .unwrap();
        density.value = 7.85;
        density.unit = "g/cm^3".to_string();
        density.uncertainty = 0.05;
        let modulus = record
            .properties
            .iter_mut()
            .find(|property| property.name == "youngs_modulus")
            .unwrap();
        modulus.value = 200.0;
        modulus.unit = "GPa".to_string();
        modulus.uncertainty = 5.0;
        // Validation rejects non-canonical units; canonicalisation converts.
        match record.validate() {
            Err(MaterialError::InvalidRecord(message)) => {
                assert!(message.contains("canonicalize_units"), "{message}");
            }
            other => panic!("expected InvalidRecord for non-SI unit, got {other:?}"),
        }
        record.canonicalize_units().unwrap();
        let density = record.property("density").unwrap();
        assert_eq!(density.unit, "kg/m^3");
        assert!((density.value - 7850.0).abs() < 1e-9);
        assert!((density.uncertainty - 50.0).abs() < 1e-9);
        let modulus = record.property("youngs_modulus").unwrap();
        assert_eq!(modulus.unit, "Pa");
        assert!((modulus.value - 200.0e9).abs() < 1e-3);
        assert!((modulus.uncertainty - 5.0e9).abs() < 1e-3);
        assert_eq!(record.property("poisson_ratio").unwrap().unit, "-");
        record.validate().unwrap();

        // Superscript spelling canonicalises without changing the value.
        let mut superscript = by_id("structural_steel");
        superscript.properties[0].unit = "kg/m³".to_string();
        assert!(superscript.validate().is_err());
        superscript.canonicalize_units().unwrap();
        assert_eq!(superscript.property("density").unwrap().unit, "kg/m^3");
        assert_eq!(superscript.property("density").unwrap().value, 7850.0);

        // Unparseable, dimensionally wrong, and unknown non-SI units reject.
        let mut bad = by_id("structural_steel");
        bad.properties[0].unit = "kg per m^3".to_string();
        assert!(matches!(
            bad.canonicalize_units(),
            Err(MaterialError::InvalidRecord(_))
        ));
        assert!(matches!(
            bad.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        let mut wrong_dimension = by_id("structural_steel");
        wrong_dimension.properties[0].unit = "Pa".to_string();
        assert!(matches!(
            wrong_dimension.canonicalize_units(),
            Err(MaterialError::InvalidRecord(_))
        ));
        assert!(matches!(
            wrong_dimension.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        let mut unknown_non_si = by_id("structural_steel");
        unknown_non_si.properties.push(Property {
            name: "permeability".to_string(),
            value: 1.0,
            unit: "cm".to_string(),
            uncertainty: 0.0,
            temp_coeff_per_k: 0.0,
            temp_coeff2_per_k2: 0.0,
            source: String::new(),
            temp_range_k: None,
        });
        assert!(matches!(
            unknown_non_si.canonicalize_units(),
            Err(MaterialError::InvalidRecord(_))
        ));
        assert!(matches!(
            unknown_non_si.validate(),
            Err(MaterialError::InvalidRecord(_))
        ));

        // An unknown property in coherent SI is accepted unchanged.
        let mut unknown_si = by_id("structural_steel");
        unknown_si.properties.push(Property {
            name: "permeability".to_string(),
            value: 1.0e-12,
            unit: "m^2".to_string(),
            uncertainty: 1.0e-13,
            temp_coeff_per_k: 0.0,
            temp_coeff2_per_k2: 0.0,
            source: String::new(),
            temp_range_k: None,
        });
        unknown_si.canonicalize_units().unwrap();
        assert_eq!(unknown_si.property("permeability").unwrap().unit, "m^2");
        unknown_si.validate().unwrap();
    }

    #[test]
    fn canonicalizing_density_unit_keeps_relative_temperature_model() {
        let original = by_id("water_liquid");
        let mut record = original.clone();
        let density = record
            .properties
            .iter_mut()
            .find(|property| property.name == "density")
            .unwrap();
        density.value /= 1000.0;
        density.uncertainty /= 1000.0;
        density.unit = "g/cm^3".to_string();
        record.canonicalize_units().unwrap();
        record.validate().unwrap();
        let density = record.property("density").unwrap();
        assert_eq!(density.unit, "kg/m^3");
        assert!((density.value - 998.2).abs() < 1e-9);
        assert!((density.uncertainty - 1.0).abs() < 1e-12);
        let original_density = original.property("density").unwrap();
        assert_eq!(density.temp_coeff_per_k, original_density.temp_coeff_per_k);
        assert_eq!(
            density.temp_coeff2_per_k2,
            original_density.temp_coeff2_per_k2
        );
        for temp_k in [273.15, 293.15, 373.15] {
            let got = record.property_at("density", temp_k).unwrap();
            let expected = original.property_at("density", temp_k).unwrap();
            assert!(
                (got - expected).abs() < 1e-9,
                "at {temp_k} K: {got} vs {expected}"
            );
        }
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
        let water_density = water.property("density").unwrap();
        assert_eq!(water_density.temp_coeff_per_k, -2.01205945486232e-4);
        assert_eq!(water_density.temp_coeff2_per_k2, -3.84810350310288e-6);
        let air = by_id("dry_air");
        let air_density = air.property("density").unwrap();
        assert_eq!(air_density.temp_coeff_per_k, -3.58502454737181e-3);
        assert_eq!(air_density.temp_coeff2_per_k2, 1.59088751269915e-5);
        // Every other builtin property is temperature independent here; the
        // two density models carry both linear and quadratic coefficients.
        for record in builtin_library() {
            for property in &record.properties {
                let modelled = (record.id == "water_liquid" || record.id == "dry_air")
                    && property.name == "density";
                if modelled {
                    assert_ne!(
                        property.temp_coeff_per_k, 0.0,
                        "{} {} density must carry a fitted linear coefficient",
                        record.id, property.name
                    );
                    assert_ne!(
                        property.temp_coeff2_per_k2, 0.0,
                        "{} {} density must carry a fitted quadratic coefficient",
                        record.id, property.name
                    );
                } else {
                    assert_eq!(
                        property.temp_coeff_per_k, 0.0,
                        "{} {} carries an unexpected temperature coefficient",
                        record.id, property.name
                    );
                    assert_eq!(
                        property.temp_coeff2_per_k2, 0.0,
                        "{} {} carries an unexpected quadratic temperature coefficient",
                        record.id, property.name
                    );
                }
            }
        }
    }

    fn assert_invalid_with(record: &MaterialRecord, needle: &str) {
        match record.validate() {
            Err(MaterialError::InvalidRecord(message)) => {
                assert!(
                    message.contains(needle),
                    "message {message:?} does not contain {needle:?}"
                );
            }
            other => panic!("expected InvalidRecord containing {needle:?}, got {other:?}"),
        }
    }

    #[test]
    fn validate_rejects_physically_inadmissible_values() {
        let steel = by_id("structural_steel");

        let mut record = steel.clone();
        record.properties[0].value = 0.0;
        assert_invalid_with(&record, "density");
        let mut record = steel.clone();
        record.properties[0].value = -1.0;
        assert_invalid_with(&record, "density");

        let air = by_id("dry_air");
        let mut record = air.clone();
        let specific_heat = record
            .properties
            .iter_mut()
            .find(|property| property.name == "specific_heat")
            .unwrap();
        specific_heat.value = 0.0;
        assert_invalid_with(&record, "specific_heat");
        let mut record = air.clone();
        let specific_heat = record
            .properties
            .iter_mut()
            .find(|property| property.name == "specific_heat")
            .unwrap();
        specific_heat.value = -10.0;
        assert_invalid_with(&record, "specific_heat");

        let mut record = air.clone();
        let conductivity = record
            .properties
            .iter_mut()
            .find(|property| property.name == "thermal_conductivity")
            .unwrap();
        conductivity.value = -1.0e-3;
        assert_invalid_with(&record, "thermal_conductivity");
        // Zero conductivity and zero viscosity are admissible limits.
        let mut record = air.clone();
        for property in &mut record.properties {
            if property.name == "thermal_conductivity" || property.name == "viscosity" {
                property.value = 0.0;
            }
        }
        record.validate().unwrap();

        let mut record = air.clone();
        let viscosity = record
            .properties
            .iter_mut()
            .find(|property| property.name == "viscosity")
            .unwrap();
        viscosity.value = -1.0e-5;
        assert_invalid_with(&record, "viscosity");

        let mut record = steel.clone();
        record.properties[1].value = 0.0; // youngs_modulus
        assert_invalid_with(&record, "youngs_modulus");
        let mut record = steel.clone();
        record.properties[2].value = 0.5; // poisson_ratio
        assert_invalid_with(&record, "poisson_ratio");
        let mut record = steel.clone();
        record.properties[2].value = -1.0; // poisson_ratio
        assert_invalid_with(&record, "poisson_ratio");
    }

    #[test]
    fn validate_rejects_inadmissible_ranges_and_temperature_models() {
        let steel = by_id("structural_steel");

        let mut record = steel.clone();
        record.min_temp_k = 0.0;
        assert_invalid_with(&record, "temperature range lower bound");
        let mut record = steel.clone();
        record.min_temp_k = -10.0;
        assert_invalid_with(&record, "temperature range lower bound");

        let mut record = steel.clone();
        record.min_pressure_pa = -1.0;
        assert_invalid_with(&record, "pressure range lower bound");

        let mut record = steel.clone();
        record.properties.push(record.properties[0].clone());
        assert_invalid_with(&record, "duplicate property name");

        // Density turns non-positive at the upper temperature bound.
        let mut record = steel.clone();
        record.properties[0].temp_coeff_per_k = -1.0e-2;
        assert_invalid_with(&record, "density");

        // Endpoints stay positive, but an interior quadratic turning point
        // dips negative: 1 - 0.025*dt + 1e-4*dt^2 < 0 around 418 K while
        // both 273.15 K and 600 K remain positive.
        let mut record = steel.clone();
        record.min_temp_k = 273.15;
        record.max_temp_k = 600.0;
        record.properties[0].value = 10.0;
        record.properties[0].temp_coeff_per_k = -0.025;
        record.properties[0].temp_coeff2_per_k2 = 1.0e-4;
        assert_invalid_with(&record, "turning point");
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
