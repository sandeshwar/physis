//! Friction and bounce between the piece and the floor: published values
//! first, then those the user assumed, and otherwise an error.

use physis_materials::MaterialError;
use physis_materials::pairs::{PairLibrary, PairProperty, PairValue};

use crate::report::{Origin, UsedValue};
use crate::{BlockError, invalid};

#[derive(Clone, Debug)]
pub(crate) struct Surfaces {
    pairs: PairLibrary,
    piece: String,
    floor: String,
    assumed: Vec<(PairProperty, f64)>,
    used: Vec<UsedValue>,
}

impl Surfaces {
    pub fn new(pairs: PairLibrary, piece: &str, floor: &str) -> Self {
        Self {
            pairs,
            piece: piece.to_string(),
            floor: floor.to_string(),
            assumed: Vec::new(),
            used: Vec::new(),
        }
    }

    pub fn assume(&mut self, property: PairProperty, value: f64) -> Result<(), BlockError> {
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
        self.assumed.retain(|(known, _)| *known != property);
        self.assumed.push((property, value));
        Ok(())
    }

    pub fn friction(&self, property: PairProperty) -> Result<UsedValue, BlockError> {
        let known = self.pairs.require(&self.piece, &self.floor, property);
        self.choose(property, known)
    }

    pub fn restitution(&self, speed: f64) -> Result<UsedValue, BlockError> {
        let known = self.pairs.restitution_at(&self.piece, &self.floor, speed);
        self.choose(PairProperty::Restitution, known)
    }

    fn choose(
        &self,
        property: PairProperty,
        known: Result<&PairValue, MaterialError>,
    ) -> Result<UsedValue, BlockError> {
        let (value, spread, origin) = match known {
            Ok(entry) => (
                entry.value,
                Some(entry.uncertainty),
                Origin::Library(entry.source.clone()),
            ),
            Err(error) => match self.assumed.iter().find(|(known, _)| *known == property) {
                Some(&(_, value)) => (value, None, Origin::Assumed),
                None => return Err(error.into()),
            },
        };
        Ok(UsedValue {
            of: format!("{} + {}", self.piece, self.floor),
            name: property.as_str().to_string(),
            value,
            spread,
            unit: "-".to_string(),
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
