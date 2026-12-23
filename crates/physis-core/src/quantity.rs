use crate::unit::Unit;

/// A numeric magnitude together with the unit it is expressed in.
#[derive(Debug, Clone, PartialEq)]
pub struct Quantity {
    value: f64,
    unit: Unit,
}

impl Quantity {
    pub fn new(value: f64, unit: Unit) -> Self {
        Self { value, unit }
    }

    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn unit(&self) -> &Unit {
        &self.unit
    }
}

#[cfg(test)]
mod tests {
    use super::Quantity;
    use crate::dimension::{Base, Dimension};
    use crate::unit::Unit;

    #[test]
    fn construction_preserves_value_and_unit() {
        let unit = Unit::new("m", 1.0, Dimension::base(Base::Length));
        let quantity = Quantity::new(2.5, unit.clone());
        assert_eq!(quantity.value(), 2.5);
        assert_eq!(quantity.unit(), &unit);
    }
}
