//! Stiffness and strength of materials: published values first, then those the
//! user assumed, and otherwise an error.

use physis_materials::{MaterialClass, MaterialRecord};

use crate::object::Layer;
use crate::press::Resistance;
use crate::report::{Origin, UsedValue};
use crate::{BlockError, invalid};

/// Properties of one material that [`Scene::assume_of`](crate::Scene::assume_of)
/// can supply.
pub const ASSUMABLE: [&str; 8] = [
    "youngs_modulus",
    "poisson_ratio",
    "yield_strength",
    "tensile_strength",
    "flexural_strength",
    "compressive_strength",
    "fracture_toughness",
    "fracture_energy",
];
/// How much more pressure a small dent in a solid carries than a bar of it that
/// is pressed on its ends, because the material around the dent holds it in
/// (Tabor). Wood gives way into its own pores and gets no such help.
const HELD_IN: f64 = 3.0;

/// What a bar of a material carries before it fails.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Limits {
    pub tension: UsedValue,
    pub bending: UsedValue,
    /// `None` if it is not known.
    pub compression: Option<UsedValue>,
    /// It bends for good at these stresses and does not break.
    pub ductile: bool,
}

/// What it takes to open a crack.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Cracking {
    /// In J for each m² of the crack.
    pub energy: f64,
    /// The values behind it.
    pub used: Vec<UsedValue>,
}

/// What an object can take, at its current temperature.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Strength {
    /// For each piece, or why it is not known.
    pub pieces: Vec<Result<Limits, BlockError>>,
    /// Tensile strength of each layer of glue, or why it is not known.
    pub layers: Vec<Result<UsedValue, BlockError>>,
    /// Whether the layer is a place where a metal is bent, and not glue.
    pub kinks: Vec<bool>,
    /// Young's modulus of each piece in Pa, if known.
    pub moduli: Vec<Option<f64>>,
    /// Poisson's ratio of each piece, if known.
    pub poissons: Vec<Option<f64>>,
    /// The same for each layer of glue.
    pub glue_moduli: Vec<Option<f64>>,
    /// Energy of a crack through each piece, or why it is not known.
    pub cracks: Vec<Result<Cracking, BlockError>>,
    /// The same for each layer of glue.
    pub glue_cracks: Vec<Result<Cracking, BlockError>>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Solids {
    assumed: Vec<(String, String, f64)>,
}

impl Solids {
    pub fn assume(&mut self, material: &str, name: &str, value: f64) -> Result<(), BlockError> {
        if !ASSUMABLE.contains(&name) {
            return Err(invalid(format!(
                "{name} cannot be assumed, only one of: {}",
                ASSUMABLE.join(", ")
            )));
        }
        let fits = if name == "poisson_ratio" {
            value > -1.0 && value < 0.5
        } else {
            value.is_finite() && value > 0.0
        };
        if !fits {
            return Err(invalid(format!("{name} {value} is not possible")));
        }
        self.assumed
            .retain(|(m, n, _)| (&**m, &**n) != (material, name));
        self.assumed
            .push((material.to_string(), name.to_string(), value));
        Ok(())
    }

    /// The value at a temperature, or at any temperature if it is not known.
    pub fn value(
        &self,
        material: &MaterialRecord,
        name: &str,
        kelvin: Option<f64>,
    ) -> Result<UsedValue, BlockError> {
        let known = material.require(name).and_then(|property| {
            let value = match kelvin {
                Some(kelvin) => material.property_at(name, kelvin)?,
                None => property.value,
            };
            Ok((value, property))
        });
        let (value, spread, unit, origin) = match known {
            Ok((value, property)) => (
                value,
                Some(property.uncertainty),
                property.unit.clone(),
                Origin::Library(material.source_of(name).unwrap_or_default().to_string()),
            ),
            Err(error) => {
                let fits = |(m, n, _): &&(String, String, f64)| *m == material.id && n == name;
                let Some((_, _, value)) = self.assumed.iter().find(fits) else {
                    return Err(error.into());
                };
                let unit = match name {
                    "poisson_ratio" => "-",
                    "fracture_toughness" => "Pa*m^(1/2)",
                    "fracture_energy" => "J/m^2",
                    _ => "Pa",
                };
                (*value, None, unit.to_string(), Origin::Assumed)
            }
        };
        Ok(UsedValue {
            of: material.id.clone(),
            name: name.to_string(),
            value,
            spread,
            unit,
            origin,
        })
    }

    /// The first of these properties that has a value. The error is that of the
    /// first one.
    fn first(
        &self,
        material: &MaterialRecord,
        names: &[&str],
        kelvin: Option<f64>,
    ) -> Result<UsedValue, BlockError> {
        let mut result = self.value(material, names[0], kelvin);
        for name in &names[1..] {
            if result.is_ok() {
                break;
            }
            result = self.value(material, name, kelvin).or(result);
        }
        result
    }

    /// How two surfaces resist when they press on each other, and the values
    /// behind it.
    pub fn resistance(
        &self,
        materials: [(&MaterialRecord, Option<f64>); 2],
    ) -> Result<(Resistance, Vec<UsedValue>), BlockError> {
        let mut used = Vec::new();
        let mut softness = 0.0;
        let mut pressure: Option<(f64, UsedValue)> = None;
        for (material, kelvin) in materials {
            let modulus = self.value(material, "youngs_modulus", kelvin)?;
            let ratio = self.value(material, "poisson_ratio", kelvin)?;
            softness += (1.0 - ratio.value * ratio.value) / modulus.value;
            used.extend([modulus, ratio]);
            // A dent hardens a metal, so its tensile strength counts and not
            // the stress at which it starts to yield.
            let names: &[&str] = match material.class {
                MaterialClass::Metal => &["tensile_strength", "yield_strength"],
                MaterialClass::Polymer => &["yield_strength", "tensile_strength"],
                _ => &["compressive_strength"],
            };
            let help = if material.class == MaterialClass::Wood {
                1.0
            } else {
                HELD_IN
            };
            if let Ok(value) = self.first(material, names, kelvin) {
                let limit = help * value.value;
                if pressure.as_ref().is_none_or(|(known, _)| limit < *known) {
                    pressure = Some((limit, value));
                }
            }
        }
        let resistance = Resistance {
            modulus: 1.0 / softness,
            pressure: pressure.as_ref().map(|(limit, _)| *limit),
        };
        used.extend(pressure.map(|(_, value)| value));
        Ok((resistance, used))
    }

    /// What a bar of the material carries.
    pub fn limits(&self, material: &MaterialRecord, kelvin: f64) -> Result<Limits, BlockError> {
        let kelvin = Some(kelvin);
        if material.class == MaterialClass::Metal {
            let limit = self.value(material, "yield_strength", kelvin)?;
            return Ok(Limits {
                tension: limit.clone(),
                bending: limit,
                compression: None,
                ductile: true,
            });
        }
        Ok(Limits {
            tension: self.first(material, &["tensile_strength", "flexural_strength"], kelvin)?,
            bending: self.first(material, &["flexural_strength", "tensile_strength"], kelvin)?,
            compression: self.value(material, "compressive_strength", kelvin).ok(),
            ductile: false,
        })
    }

    /// What a layer carries: glue until it breaks, and a kink until it bends on.
    pub fn layer(&self, layer: &Layer, kelvin: f64) -> Result<UsedValue, BlockError> {
        let material = layer.piece.material();
        if layer.kink {
            self.limits(material, kelvin).map(|limits| limits.bending)
        } else {
            self.glue(material, kelvin)
        }
    }

    /// What a layer of glue carries when it is pulled.
    fn glue(&self, material: &MaterialRecord, kelvin: f64) -> Result<UsedValue, BlockError> {
        self.value(material, "tensile_strength", Some(kelvin))
    }

    /// The energy of a crack: measured as such, or `K² (1 - ν²) / E` from the
    /// toughness `K`. The error names the toughness.
    pub fn cracking(&self, material: &MaterialRecord, kelvin: f64) -> Result<Cracking, BlockError> {
        let kelvin = Some(kelvin);
        if let Ok(energy) = self.value(material, "fracture_energy", kelvin) {
            return Ok(Cracking {
                energy: energy.value,
                used: vec![energy],
            });
        }
        let toughness = self.value(material, "fracture_toughness", kelvin)?;
        let modulus = self.value(material, "youngs_modulus", kelvin)?;
        let ratio = self.value(material, "poisson_ratio", kelvin)?;
        Ok(Cracking {
            energy: toughness.value * toughness.value * (1.0 - ratio.value * ratio.value)
                / modulus.value,
            used: vec![toughness, modulus, ratio],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Library;

    fn material(id: &str) -> MaterialRecord {
        Library::builtin()
            .unwrap()
            .materials
            .get(id)
            .unwrap()
            .clone()
    }

    #[test]
    fn a_value_is_assumed_only_where_the_library_has_none() {
        let mut solids = Solids::default();
        let glass = material("soda_lime_glass");
        let error = solids.limits(&glass, 293.15).unwrap_err().to_string();
        assert!(error.contains("soda_lime_glass") && error.contains("tensile_strength"));
        solids
            .assume("soda_lime_glass", "tensile_strength", 4e7)
            .unwrap();
        solids
            .assume("soda_lime_glass", "youngs_modulus", 1.0)
            .unwrap();
        let limits = solids.limits(&glass, 293.15).unwrap();
        assert_eq!(limits.bending.value, 4e7);
        assert_eq!(limits.bending.origin, Origin::Assumed);
        let stiffness = solids.value(&glass, "youngs_modulus", None).unwrap();
        assert_eq!(stiffness.value, 7.2e10);
        assert!(solids.assume("soda_lime_glass", "density", 1.0).is_err());
        assert!(solids.assume("pmma", "tensile_strength", -1.0).is_err());
        assert!(solids.assume("pmma", "poisson_ratio", 0.6).is_err());
    }

    #[test]
    fn strength_outside_its_temperatures_is_refused() {
        let error = Solids::default()
            .glue(&material("pmma"), 340.0)
            .unwrap_err();
        assert!(error.to_string().contains("temperature"), "{error}");
    }

    #[test]
    fn crack_energy_comes_from_its_own_value_or_from_the_toughness() {
        let mut solids = Solids::default();
        let concrete = solids.cracking(&material("concrete_c30"), 293.15).unwrap();
        assert_eq!((concrete.energy, concrete.used.len()), (100.0, 1));
        let glass = solids
            .cracking(&material("soda_lime_glass"), 293.15)
            .unwrap();
        let expected = 0.75e6 * 0.75e6 * (1.0 - 0.23 * 0.23) / 7.2e10;
        assert!((glass.energy / expected - 1.0).abs() < 0.02, "{glass:?}");
        let oak = material("oak_along_grain");
        let error = solids.cracking(&oak, 293.15).unwrap_err().to_string();
        assert!(error.contains("fracture_toughness"), "{error}");
        solids
            .assume("oak_along_grain", "fracture_energy", 1.8e4)
            .unwrap();
        let assumed = solids.cracking(&oak, 293.15).unwrap();
        assert_eq!((assumed.energy, &*assumed.used[0].unit), (1.8e4, "J/m^2"));
    }

    #[test]
    fn the_softer_surface_limits_the_pressure() {
        let (steel, oak) = (material("structural_steel"), material("oak_along_grain"));
        let solids = Solids::default();
        let both = |a, b| solids.resistance([(a, None), (b, None)]).unwrap().0;
        assert_eq!(both(&steel, &steel).pressure, Some(1.65e9));
        assert_eq!(both(&steel, &oak).pressure, Some(4.66e7));
        let expected = 0.5 * 2e11 / (1.0 - 0.09);
        assert!((both(&steel, &steel).modulus / expected - 1.0).abs() < 1e-12);
    }
}
