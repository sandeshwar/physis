//! Friction, bounce and heat flow between two materials: published values first, then
//! those the user assumed, and otherwise an error.

use physis_materials::MaterialError;
use physis_materials::pairs::{PairLibrary, PairProperty, PairValue};

use crate::report::{Origin, UsedValue};
use crate::{BlockError, invalid};

#[derive(Clone, Debug)]
pub(crate) struct Surfaces {
    pairs: PairLibrary,
    assumed: Vec<Assumed>,
    used: Vec<UsedValue>,
}

#[derive(Clone, Debug)]
struct Assumed {
    /// Material ids in alphabetical order.
    pair: [String; 2],
    property: PairProperty,
    value: f64,
}

impl Assumed {
    fn is_for(&self, pair: &[String; 2], property: PairProperty) -> bool {
        self.property == property && self.pair == *pair
    }
}

/// The order of the two materials does not matter.
fn sorted(a: &str, b: &str) -> [String; 2] {
    [a.min(b).to_string(), a.max(b).to_string()]
}

impl Surfaces {
    pub fn new(pairs: PairLibrary) -> Self {
        Self {
            pairs,
            assumed: Vec::new(),
            used: Vec::new(),
        }
    }

    pub fn assume(
        &mut self,
        a: &str,
        b: &str,
        property: PairProperty,
        value: f64,
    ) -> Result<(), BlockError> {
        let highest = if property == PairProperty::Restitution {
            1.0
        } else {
            f64::MAX
        };
        if !(0.0..=highest).contains(&value) {
            return Err(invalid(format!(
                "{} {value} must be between 0 and {}",
                property.as_str(),
                if highest == 1.0 {
                    "1"
                } else {
                    "any finite value"
                }
            )));
        }
        let pair = sorted(a, b);
        self.assumed.retain(|known| !known.is_for(&pair, property));
        self.assumed.push(Assumed {
            pair,
            property,
            value,
        });
        Ok(())
    }

    pub fn friction(
        &self,
        a: &str,
        b: &str,
        property: PairProperty,
    ) -> Result<UsedValue, BlockError> {
        self.choose(a, b, property, self.pairs.require(a, b, property))
    }

    pub fn restitution(&self, a: &str, b: &str, speed: f64) -> Result<UsedValue, BlockError> {
        let known = self.pairs.restitution_at(a, b, speed);
        self.choose(a, b, PairProperty::Restitution, known)
    }

    /// Whether heat can pass between any two materials.
    pub fn conducts(&self) -> bool {
        let property = PairProperty::ContactConductance;
        self.assumed.iter().any(|known| known.property == property)
    }

    /// How well heat gets from one material into the other, if that is known.
    pub fn conductance(&self, a: &str, b: &str) -> Option<UsedValue> {
        let property = PairProperty::ContactConductance;
        let known = self.choose(a, b, property, self.pairs.require(a, b, property));
        known.ok().filter(|known| known.value > 0.0)
    }

    fn choose(
        &self,
        a: &str,
        b: &str,
        property: PairProperty,
        known: Result<&PairValue, MaterialError>,
    ) -> Result<UsedValue, BlockError> {
        let pair = sorted(a, b);
        let (value, spread, origin) = match known {
            Ok(entry) => (
                entry.value,
                Some(entry.uncertainty),
                Origin::Library(entry.source.clone()),
            ),
            Err(error) => match self
                .assumed
                .iter()
                .find(|known| known.is_for(&pair, property))
            {
                Some(known) => (known.value, None, Origin::Assumed),
                None => return Err(error.into()),
            },
        };
        Ok(UsedValue {
            of: format!("{a} + {b}"),
            name: property.as_str().to_string(),
            value,
            spread,
            unit: property.unit().to_string(),
            origin,
        })
    }

    /// Remember a value that affected the result, once.
    pub fn note(&mut self, value: UsedValue) {
        if !self.used.contains(&value) {
            self.used.push(value);
        }
    }

    pub fn used(&self) -> &[UsedValue] {
        &self.used
    }
}
