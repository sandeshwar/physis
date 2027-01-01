//! Friction and bounce, which belong to a pair of materials.
//!
//! No single material has "a friction coefficient": oak on steel and oak on
//! oak differ. A [`PairRecord`] holds up to three values for two material
//! ids, and the order of the ids does not matter. Each [`PairValue`] carries
//! a spread, a source and the conditions of the test.
//!
//! Asking for a value that is not in the library is a
//! [`MaterialError::MissingProperty`] naming both materials and the value.
//! Nothing is estimated from similar pairs.
//!
//! ```
//! use physis_materials::pairs::{PairLibrary, PairProperty};
//!
//! let pairs = PairLibrary::builtin().unwrap();
//! let grip = pairs
//!     .require("structural_steel", "oak_along_grain", PairProperty::StaticFriction)
//!     .unwrap();
//! assert_eq!((grip.value, grip.uncertainty), (0.4, 0.2));
//!
//! let missing = pairs
//!     .require("oak_along_grain", "granite", PairProperty::Restitution)
//!     .unwrap_err();
//! assert!(missing.to_string().contains("oak_along_grain + granite has no restitution"));
//! ```

use crate::materials::MaterialError;

/// A value that belongs to two materials in contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairProperty {
    /// Friction coefficient that must be overcome to start sliding.
    StaticFriction,
    /// Friction coefficient while sliding.
    KineticFriction,
    /// Rebound speed divided by impact speed, for a square hit.
    Restitution,
    /// Heat flow per area and kelvin through the thin gap between two sides that
    /// lie on each other, in W/(m² K). It depends on how rough they are and how
    /// hard they are pressed together, so the library has no values for it.
    ContactConductance,
}

impl PairProperty {
    /// All of them, in the order they are listed in.
    pub const ALL: [Self; 4] = [
        Self::StaticFriction,
        Self::KineticFriction,
        Self::Restitution,
        Self::ContactConductance,
    ];

    /// Lowercase name, for example `static_friction`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StaticFriction => "static_friction",
            Self::KineticFriction => "kinetic_friction",
            Self::Restitution => "restitution",
            Self::ContactConductance => "contact_conductance",
        }
    }

    /// SI unit, or `-` for a plain number.
    #[must_use]
    pub fn unit(self) -> &'static str {
        match self {
            Self::ContactConductance => "W/(m^2*K)",
            _ => "-",
        }
    }
}

/// One dimensionless value for a pair, with where it comes from.
#[derive(Clone, Debug, PartialEq)]
pub struct PairValue {
    /// Middle of the published range.
    pub value: f64,
    /// Half-width of the published range, or the stated uncertainty.
    pub uncertainty: f64,
    /// Publication or data sheet the value was taken from.
    pub source: String,
    /// What was tested: surface state, shape, size, load.
    pub conditions: String,
    /// Inclusive impact speeds in m/s that were tested. Always present for
    /// restitution, which falls with speed, and absent for friction.
    pub speed_range_m_s: Option<(f64, f64)>,
}

/// Published values for one pair of materials.
#[derive(Clone, Debug, PartialEq)]
pub struct PairRecord {
    /// Id of one material.
    pub first: String,
    /// Id of the other; may be the same as `first`.
    pub second: String,
    /// Friction coefficient at rest, if published.
    pub static_friction: Option<PairValue>,
    /// Friction coefficient while sliding, if published.
    pub kinetic_friction: Option<PairValue>,
    /// Coefficient of restitution, if published.
    pub restitution: Option<PairValue>,
}

impl PairRecord {
    /// The value for `property`, if this pair has it.
    #[must_use]
    pub fn get(&self, property: PairProperty) -> Option<&PairValue> {
        match property {
            PairProperty::StaticFriction => self.static_friction.as_ref(),
            PairProperty::KineticFriction => self.kinetic_friction.as_ref(),
            PairProperty::Restitution => self.restitution.as_ref(),
            PairProperty::ContactConductance => None,
        }
    }

    fn joins(&self, a: &str, b: &str) -> bool {
        (self.first == a && self.second == b) || (self.first == b && self.second == a)
    }

    /// Check ids, numbers, sources and speed ranges.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidRecord`] for an empty id, a pair with
    /// no values, a value or spread that is not finite and positive, a
    /// restitution above 1, an empty source or test description, a
    /// restitution without a valid speed range, or friction with one.
    pub fn validate(&self) -> Result<(), MaterialError> {
        let bad = |message: String| {
            MaterialError::InvalidRecord(format!(
                "pair {}: {message}",
                pair_name(&self.first, &self.second)
            ))
        };
        if self.first.trim().is_empty() || self.second.trim().is_empty() {
            return Err(bad("both material ids must be nonempty".to_string()));
        }
        let mut found = false;
        for property in PairProperty::ALL {
            let Some(entry) = self.get(property) else {
                continue;
            };
            found = true;
            let name = property.as_str();
            for (what, number) in [("value", entry.value), ("spread", entry.uncertainty)] {
                if !number.is_finite() || number <= 0.0 {
                    return Err(bad(format!(
                        "{name} {what} {number} must be finite and positive"
                    )));
                }
            }
            if entry.source.trim().is_empty() || entry.conditions.trim().is_empty() {
                return Err(bad(format!("{name} needs a source and test conditions")));
            }
            if property == PairProperty::Restitution {
                if entry.value > 1.0 {
                    return Err(bad(format!("{name} value {} is above 1", entry.value)));
                }
                // Written so that a NaN bound is rejected as well.
                if !entry
                    .speed_range_m_s
                    .is_some_and(|(min, max)| 0.0 <= min && min <= max && max.is_finite())
                {
                    return Err(bad(format!("{name} needs an ordered impact speed range")));
                }
            } else if entry.speed_range_m_s.is_some() {
                return Err(bad(format!("{name} must not have an impact speed range")));
            }
        }
        if found {
            Ok(())
        } else {
            Err(bad("holds no values".to_string()))
        }
    }
}

/// A validated collection of pairs, each pair at most once.
#[derive(Clone, Debug, PartialEq)]
pub struct PairLibrary {
    records: Vec<PairRecord>,
}

impl PairLibrary {
    /// Build a library, checking every record.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::InvalidRecord`] for an invalid record, and
    /// [`MaterialError::DuplicateId`] when a pair appears twice, in either
    /// order.
    pub fn new(records: Vec<PairRecord>) -> Result<Self, MaterialError> {
        for (index, record) in records.iter().enumerate() {
            record.validate()?;
            if records[..index]
                .iter()
                .any(|other| other.joins(&record.first, &record.second))
            {
                return Err(MaterialError::DuplicateId(pair_name(
                    &record.first,
                    &record.second,
                )));
            }
        }
        Ok(Self { records })
    }

    /// The pairs shipped with this crate.
    ///
    /// # Errors
    ///
    /// As [`PairLibrary::new`]; a test asserts that it succeeds.
    pub fn builtin() -> Result<Self, MaterialError> {
        Self::new(builtin_pairs())
    }

    /// All records.
    #[must_use]
    pub fn records(&self) -> &[PairRecord] {
        &self.records
    }

    /// The record for two materials, in either order, if there is one.
    #[must_use]
    pub fn pair(&self, a: &str, b: &str) -> Option<&PairRecord> {
        self.records.iter().find(|record| record.joins(a, b))
    }

    /// A value that a calculation cannot do without.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::MissingProperty`] naming both materials and
    /// the property when it is not in the library.
    pub fn require(
        &self,
        a: &str,
        b: &str,
        property: PairProperty,
    ) -> Result<&PairValue, MaterialError> {
        self.pair(a, b)
            .and_then(|record| record.get(property))
            .ok_or_else(|| MaterialError::MissingProperty {
                material: pair_name(a, b),
                property: property.as_str().to_string(),
            })
    }

    /// Restitution for a square hit at `speed_m_s`.
    ///
    /// # Errors
    ///
    /// Returns [`MaterialError::MissingProperty`] when the pair has no
    /// restitution, and [`MaterialError::OutOfApplicableRange`] when the
    /// speed was not covered by the test.
    pub fn restitution_at(
        &self,
        a: &str,
        b: &str,
        speed_m_s: f64,
    ) -> Result<&PairValue, MaterialError> {
        let entry = self.require(a, b, PairProperty::Restitution)?;
        match entry.speed_range_m_s {
            Some((min, max)) if !(min..=max).contains(&speed_m_s) => {
                Err(MaterialError::OutOfApplicableRange {
                    material: pair_name(a, b),
                    what: "impact speed for restitution".to_string(),
                    value: speed_m_s,
                    min,
                    max,
                })
            }
            _ => Ok(entry),
        }
    }
}

fn pair_name(a: &str, b: &str) -> String {
    format!("{a} + {b}")
}

const FRICTION_TABLE: &str = "Engineering ToolBox, Friction coefficients";

fn friction(value: f64, uncertainty: f64, source: &str, conditions: &str) -> Option<PairValue> {
    Some(PairValue {
        value,
        uncertainty,
        source: source.to_string(),
        conditions: conditions.to_string(),
        speed_range_m_s: None,
    })
}

fn bounce(
    value: f64,
    uncertainty: f64,
    source: &str,
    conditions: &str,
    speed_range_m_s: (f64, f64),
) -> Option<PairValue> {
    Some(PairValue {
        value,
        uncertainty,
        source: source.to_string(),
        conditions: conditions.to_string(),
        speed_range_m_s: Some(speed_range_m_s),
    })
}

fn pair(first: &str, second: &str) -> PairRecord {
    PairRecord {
        first: first.to_string(),
        second: second.to_string(),
        static_friction: None,
        kinetic_friction: None,
        restitution: None,
    }
}

/// The pairs shipped with this crate, as plain records.
///
/// Friction values are for clean, dry surfaces and vary with roughness, load
/// and humidity; a value given as one number without a range is left out.
#[must_use]
pub fn builtin_pairs() -> Vec<PairRecord> {
    const IMPACT_ON_STEEL: &str = "Zou and others, J. Phys. Conf. Ser. 2730, 012008 (2024)";
    vec![
        PairRecord {
            static_friction: friction(
                0.65,
                0.15,
                FRICTION_TABLE,
                "clean and dry; range 0.5 to 0.8",
            ),
            kinetic_friction: friction(
                0.52,
                0.10,
                "Handbook values collected in Wikipedia, Friction",
                "clean and dry; range 0.42 to 0.62",
            ),
            restitution: bounce(
                0.62,
                0.06,
                IMPACT_ON_STEEL,
                "10 mm steel ball dropped 0.1 to 1.2 m on a Q235 mild steel plate; 0.68 at the lowest and 0.56 at the highest drops, read from a graph; hardened bearing balls bounce much better",
                (1.4, 4.8),
            ),
            ..pair("structural_steel", "structural_steel")
        },
        PairRecord {
            static_friction: friction(
                0.4,
                0.2,
                FRICTION_TABLE,
                "wood on clean, dry metal; range 0.2 to 0.6",
            ),
            ..pair("oak_along_grain", "structural_steel")
        },
        PairRecord {
            static_friction: friction(
                0.58,
                0.04,
                FRICTION_TABLE,
                "clean and dry; 0.54 across the grain, 0.62 along it",
            ),
            kinetic_friction: friction(
                0.40,
                0.08,
                FRICTION_TABLE,
                "clean and dry; 0.32 across the grain, 0.48 along it",
            ),
            ..pair("oak_along_grain", "oak_along_grain")
        },
        PairRecord {
            static_friction: friction(
                0.3,
                0.1,
                FRICTION_TABLE,
                "wood on stone, clean and dry; range 0.2 to 0.4",
            ),
            ..pair("oak_along_grain", "granite")
        },
        PairRecord {
            static_friction: friction(
                0.635,
                0.065,
                "Rabbat and Russell, J. Struct. Eng. 111, 505 (1985)",
                "rolled steel plate on cast concrete or grout, wet and dry; range 0.57 to 0.70, with 0.57 recommended for a dry joint",
            ),
            ..pair("structural_steel", "concrete_c30")
        },
        PairRecord {
            static_friction: friction(
                1.2,
                0.15,
                FRICTION_TABLE,
                "clean and dry; range 1.05 to 1.35",
            ),
            ..pair("aluminium_alloy", "aluminium_alloy")
        },
        PairRecord {
            static_friction: friction(
                0.95,
                0.05,
                FRICTION_TABLE,
                "clean and dry; range 0.9 to 1.0",
            ),
            ..pair("soda_lime_glass", "soda_lime_glass")
        },
        PairRecord {
            static_friction: friction(
                0.6,
                0.1,
                FRICTION_TABLE,
                "glass on metal, clean and dry; range 0.5 to 0.7",
            ),
            restitution: bounce(
                0.70,
                0.02,
                IMPACT_ON_STEEL,
                "glass ball dropped 0.5 and 1.0 m on a Q235 mild steel plate, five tests each; the paper gives 0.71 in its table and 0.68 in its text",
                (3.2, 4.4),
            ),
            ..pair("soda_lime_glass", "structural_steel")
        },
        PairRecord {
            restitution: bounce(
                0.945,
                0.03,
                "Sandeep, Luo and Senetakis, Materials 13, 814 (2020)",
                "smooth glass balls of 2 to 4 mm on granite; range 0.92 to 0.97; roughened balls gave 0.87 to 0.91",
                (1.74, 2.43),
            ),
            ..pair("soda_lime_glass", "granite")
        },
        PairRecord {
            static_friction: friction(
                0.45,
                0.05,
                FRICTION_TABLE,
                "acrylic on steel, clean and dry; range 0.4 to 0.5",
            ),
            ..pair("pmma", "structural_steel")
        },
        PairRecord {
            kinetic_friction: friction(
                0.40,
                0.05,
                "NIST property data summary for sintered alumina (Munro, J. Am. Ceram. Soc. 80, 1919, 1997)",
                "dry, at a contact pressure of 2 GPa",
            ),
            ..pair("alumina_ceramic", "alumina_ceramic")
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::MaterialLibrary;

    #[test]
    fn builtin_pairs_are_valid_and_name_known_materials() {
        let pairs = PairLibrary::builtin().unwrap();
        let materials = MaterialLibrary::builtin().unwrap();
        assert_eq!(pairs.records().len(), 11);
        for record in pairs.records() {
            materials.get(&record.first).unwrap();
            materials.get(&record.second).unwrap();
        }
    }

    #[test]
    fn order_does_not_matter() {
        let pairs = PairLibrary::builtin().unwrap();
        let property = PairProperty::StaticFriction;
        let one = pairs.require("oak_along_grain", "structural_steel", property);
        let other = pairs.require("structural_steel", "oak_along_grain", property);
        assert!(one.is_ok());
        assert_eq!(one, other);
    }

    #[test]
    fn missing_pair_and_missing_value_are_named() {
        let pairs = PairLibrary::builtin().unwrap();
        // No record at all, and a record without this value.
        for (a, b) in [("hdpe", "basalt"), ("oak_along_grain", "structural_steel")] {
            assert_eq!(
                pairs.require(a, b, PairProperty::Restitution),
                Err(MaterialError::MissingProperty {
                    material: format!("{a} + {b}"),
                    property: "restitution".to_string(),
                })
            );
        }
    }

    #[test]
    fn restitution_is_only_given_at_tested_speeds() {
        let pairs = PairLibrary::builtin().unwrap();
        let steel = "structural_steel";
        assert_eq!(pairs.restitution_at(steel, steel, 2.0).unwrap().value, 0.62);
        for speed in [0.1, 20.0, f64::NAN] {
            assert!(matches!(
                pairs.restitution_at(steel, steel, speed),
                Err(MaterialError::OutOfApplicableRange { .. })
            ));
        }
    }

    #[test]
    fn invalid_and_duplicate_pairs_are_rejected() {
        let good = PairRecord {
            restitution: bounce(0.5, 0.1, "source", "conditions", (1.0, 2.0)),
            ..pair("a", "b")
        };
        good.validate().unwrap();
        let broken: [fn(&mut PairRecord); 9] = [
            |r| r.first = " ".to_string(),
            |r| r.restitution = None,
            |r| r.restitution.as_mut().unwrap().value = 1.1,
            |r| r.restitution.as_mut().unwrap().value = f64::NAN,
            |r| r.restitution.as_mut().unwrap().uncertainty = 0.0,
            |r| r.restitution.as_mut().unwrap().source = String::new(),
            |r| r.restitution.as_mut().unwrap().speed_range_m_s = None,
            |r| r.restitution.as_mut().unwrap().speed_range_m_s = Some((2.0, 1.0)),
            |r| r.static_friction = r.restitution.clone(),
        ];
        for (index, break_it) in broken.iter().enumerate() {
            let mut record = good.clone();
            break_it(&mut record);
            assert!(
                matches!(record.validate(), Err(MaterialError::InvalidRecord(_))),
                "case {index} was accepted"
            );
        }
        let swapped = PairRecord {
            first: good.second.clone(),
            second: good.first.clone(),
            ..good.clone()
        };
        assert_eq!(
            PairLibrary::new(vec![good, swapped]),
            Err(MaterialError::DuplicateId("b + a".to_string()))
        );
    }
}
