//! Numeric quantities carrying a unit and an exact physical dimension.

use std::error::Error;
use std::fmt;

use crate::dimension::{Dimension, Rational};
use crate::unit::Unit;

/// A numeric magnitude together with the unit it is expressed in.
///
/// Addition and subtraction convert into the left operand's unit and fail when
/// the dimensions differ; multiplication, division and powers combine the
/// dimensions exactly.
///
/// ```
/// use physis_core::{Quantity, parse_unit};
///
/// let length = Quantity::new(2.0, parse_unit("m").unwrap());
/// let width = Quantity::new(3.0, parse_unit("cm").unwrap());
/// let total = length.add(&width).unwrap();
/// assert_eq!(total.unit(), length.unit());
/// assert!((total.value() - 2.03).abs() < 1e-12);
///
/// let time = Quantity::new(1.0, parse_unit("s").unwrap());
/// let error = length.add(&time).unwrap_err().to_string();
/// assert!(error.contains('m') && error.contains('s'));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Quantity {
    value: f64,
    unit: Unit,
}

/// Why a quantity operation could not be performed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum QuantityError {
    /// Addition or subtraction of quantities with different dimensions.
    DimensionMismatch {
        /// The operation that failed (`add`, `sub`, ...).
        operation: &'static str,
        /// Dimension of the left operand.
        left: Box<Dimension>,
        /// Dimension of the right operand.
        right: Box<Dimension>,
    },
    /// Conversion requested between units of different dimensions.
    IncompatibleUnit {
        /// Symbol of the unit being converted from.
        value_unit: String,
        /// Symbol of the requested target unit.
        target_unit: String,
    },
    /// An exact dimension exponent overflowed the rational representation.
    DimensionOverflow,
}

impl fmt::Display for QuantityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuantityError::DimensionMismatch {
                operation,
                left,
                right,
            } => write!(
                f,
                "cannot {operation} quantities with dimensions `{left}` and `{right}`"
            ),
            QuantityError::IncompatibleUnit {
                value_unit,
                target_unit,
            } => write!(
                f,
                "cannot convert from `{value_unit}` to `{target_unit}`: dimensions differ"
            ),
            QuantityError::DimensionOverflow => {
                write!(f, "dimension exponents overflowed the exact rational range")
            }
        }
    }
}

impl Error for QuantityError {}

#[allow(clippy::should_implement_trait)]
impl Quantity {
    /// Builds a quantity from a numeric value and a unit.
    pub fn new(value: f64, unit: Unit) -> Self {
        Self { value, unit }
    }

    /// The numeric value, expressed in [`Quantity::unit`].
    pub fn value(&self) -> f64 {
        self.value
    }

    /// The unit the value is expressed in.
    pub fn unit(&self) -> &Unit {
        &self.unit
    }

    /// The quantity's physical dimension.
    pub fn dimension(&self) -> &Dimension {
        self.unit.dimension()
    }

    /// Whether the quantity is dimensionless.
    pub fn is_dimensionless(&self) -> bool {
        self.unit.is_dimensionless()
    }

    /// Consumes the quantity and returns its numeric value.
    pub fn into_value(self) -> f64 {
        self.value
    }

    /// Sum, converted into `self`'s unit.
    ///
    /// Fails with [`QuantityError::DimensionMismatch`] when the dimensions
    /// differ.
    pub fn add(&self, other: &Quantity) -> Result<Quantity, QuantityError> {
        let converted = self.converted_value(other, "add")?;
        Ok(Quantity::new(self.value + converted, self.unit.clone()))
    }

    /// Difference, converted into `self`'s unit.
    pub fn sub(&self, other: &Quantity) -> Result<Quantity, QuantityError> {
        let converted = self.converted_value(other, "sub")?;
        Ok(Quantity::new(self.value - converted, self.unit.clone()))
    }

    /// Product of two quantities, with combined dimensions.
    pub fn mul(&self, other: &Quantity) -> Result<Quantity, QuantityError> {
        let unit = self
            .unit
            .mul(&other.unit)
            .ok_or(QuantityError::DimensionOverflow)?;
        Ok(Quantity::new(self.value * other.value, unit))
    }

    /// Quotient of two quantities, with divided dimensions.
    pub fn div(&self, other: &Quantity) -> Result<Quantity, QuantityError> {
        let unit = self
            .unit
            .div(&other.unit)
            .ok_or(QuantityError::DimensionOverflow)?;
        Ok(Quantity::new(self.value / other.value, unit))
    }

    /// The quantity raised to an exact rational power.
    pub fn pow(&self, exponent: Rational) -> Result<Quantity, QuantityError> {
        let unit = self
            .unit
            .pow(exponent)
            .ok_or(QuantityError::DimensionOverflow)?;
        Ok(Quantity::new(self.value.powf(exponent.to_f64()), unit))
    }

    /// The same physical quantity expressed in `unit`.
    ///
    /// Fails with [`QuantityError::IncompatibleUnit`] when the dimensions
    /// differ.
    pub fn to_unit(&self, unit: &Unit) -> Result<Quantity, QuantityError> {
        let factor =
            self.unit
                .conversion_factor(unit)
                .ok_or_else(|| QuantityError::IncompatibleUnit {
                    value_unit: self.unit.symbol().to_string(),
                    target_unit: unit.symbol().to_string(),
                })?;
        Ok(Quantity::new(self.value * factor, unit.clone()))
    }

    fn converted_value(
        &self,
        other: &Quantity,
        operation: &'static str,
    ) -> Result<f64, QuantityError> {
        if self.unit.dimension() != other.unit.dimension() {
            return Err(QuantityError::DimensionMismatch {
                operation,
                left: Box::new(*self.unit.dimension()),
                right: Box::new(*other.unit.dimension()),
            });
        }
        if other.unit.scale() == self.unit.scale() {
            return Ok(other.value);
        }
        Ok(other.value * (other.unit.scale() / self.unit.scale()))
    }
}

impl fmt::Display for Quantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}<{}>", self.value, self.unit)
    }
}

#[cfg(test)]
mod tests {
    use super::{Quantity, QuantityError};
    use crate::dimension::{Base, Dimension, RatioKind, Rational};
    use crate::parse_unit;

    fn quantity(value: f64, source: &str) -> Quantity {
        Quantity::new(value, parse_unit(source).unwrap())
    }

    #[test]
    fn construction_preserves_value_and_unit() {
        let unit = parse_unit("m").unwrap();
        let quantity = Quantity::new(2.5, unit.clone());
        assert_eq!(quantity.value(), 2.5);
        assert_eq!(quantity.unit(), &unit);
        assert_eq!(quantity.dimension(), &Dimension::base(Base::Length));
        assert!(!quantity.is_dimensionless());
        assert!(Quantity::new(1.0, parse_unit("rad").unwrap()).is_dimensionless());
    }

    #[test]
    fn addition_converts_into_left_unit() {
        let length = quantity(2.0, "m");
        let width = quantity(3.0, "cm");
        let total = length.add(&width).unwrap();
        assert_eq!(total.value(), 2.0 + 3.0 * 0.01);
        assert_eq!(total.unit(), length.unit());
        assert_eq!(total.to_string(), "2.03<m>");
    }

    #[test]
    fn addition_of_equal_units_is_plain() {
        let a = quantity(1.5, "m");
        let b = quantity(2.5, "m");
        let total = a.add(&b).unwrap();
        assert_eq!(total.value(), 4.0);
        assert_eq!(total.unit().symbol(), "m");
    }

    #[test]
    fn subtraction_converts_into_left_unit() {
        let total = quantity(1.0, "m");
        let part = quantity(25.0, "cm");
        let difference = total.sub(&part).unwrap();
        assert_eq!(difference.value(), 1.0 - 25.0 * 0.01);
        assert_eq!(difference.unit().symbol(), "m");
    }

    #[test]
    fn add_and_sub_reject_mismatched_dimensions_by_name() {
        let length = quantity(1.0, "m");
        let time = quantity(1.0, "s");

        let error = length.add(&time).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("`m`"), "{message}");
        assert!(message.contains("`s`"), "{message}");
        assert!(matches!(
            error,
            QuantityError::DimensionMismatch {
                operation: "add",
                ..
            }
        ));

        let error = length.sub(&time).unwrap_err();
        assert!(error.to_string().contains("cannot sub"));
    }

    #[test]
    fn addition_rejects_same_family_different_power() {
        let area = quantity(1.0, "m²");
        let length = quantity(1.0, "m");
        let message = area.add(&length).unwrap_err().to_string();
        assert!(message.contains("m^2"), "{message}");
        assert!(message.contains("`m`"), "{message}");
    }

    #[test]
    fn multiplication_and_division_combine_dimensions() {
        let length = quantity(3.0, "m");
        let width = quantity(2.0, "m");
        let area = length.mul(&width).unwrap();
        assert_eq!(area.value(), 6.0);
        assert_eq!(area.dimension(), &quantity(1.0, "m²").dimension().clone());

        let time = quantity(2.0, "s");
        let speed = length.div(&time).unwrap();
        assert_eq!(speed.value(), 1.5);
        assert_eq!(speed.dimension(), &quantity(1.0, "m/s").dimension().clone());
    }

    #[test]
    fn powers_combine_dimensions_exactly() {
        let length = quantity(3.0, "m");
        let square = length.pow(Rational::integer(2)).unwrap();
        assert_eq!(square.value(), 9.0);
        assert_eq!(square.dimension(), length.mul(&length).unwrap().dimension());

        let area = quantity(9.0, "m²");
        let side = area.pow(Rational::new(1, 2).unwrap()).unwrap();
        assert_eq!(side.value(), 3.0);
        assert_eq!(side.dimension(), &Dimension::base(Base::Length));
    }

    #[test]
    fn conversion_between_compatible_units() {
        let length = quantity(1.5, "m");
        let millimetres = length.to_unit(&parse_unit("mm").unwrap()).unwrap();
        assert_eq!(millimetres.value(), 1500.0);
        assert_eq!(millimetres.unit().symbol(), "mm");

        let back = millimetres.to_unit(&parse_unit("m").unwrap()).unwrap();
        assert_eq!(back.value(), 1.5);
    }

    #[test]
    fn conversion_across_dimensions_is_an_error() {
        let length = quantity(1.0, "m");
        let error = length.to_unit(&parse_unit("s").unwrap()).unwrap_err();
        assert!(matches!(error, QuantityError::IncompatibleUnit { .. }));
        assert!(error.to_string().contains('m'));
        assert!(error.to_string().contains('s'));
    }

    #[test]
    fn ratio_kinds_do_not_unify_with_plain_numbers() {
        let angle = quantity(1.0, "rad");
        let plain = quantity(1.0, "1");
        let error = angle.add(&plain).unwrap_err();
        assert!(matches!(
            error,
            QuantityError::DimensionMismatch {
                operation: "add",
                ..
            }
        ));
        assert!(angle.to_unit(&parse_unit("1").unwrap()).is_err());
        assert!(angle.to_unit(&parse_unit("sr").unwrap()).is_ok());
        assert_eq!(
            quantity(1.0, "rad")
                .add(&quantity(1.0, "sr"))
                .unwrap()
                .dimension()
                .kind(),
            RatioKind::Angle
        );

        let product = quantity(2.0, "rad").mul(&quantity(3.0, "rad")).unwrap();
        assert_eq!(product.value(), 6.0);
        assert_eq!(product.dimension(), &Dimension::dimensionless());
    }

    #[test]
    fn display_uses_angle_bracket_syntax() {
        assert_eq!(quantity(101325.0, "Pa").to_string(), "101325<Pa>");
        assert_eq!(quantity(0.6, "W/(m*K)").to_string(), "0.6<W/(m·K)>");
    }

    #[test]
    fn converted_value_avoids_scale_overflow_and_underflow() {
        let large = quantity(1e307, "km");
        let sum = large.add(&large).unwrap();
        assert_eq!(sum.value(), 2e307);
        assert!(sum.value().is_finite());

        let tiny = quantity(1e-315, "mm");
        assert_eq!(tiny.add(&tiny).unwrap().value(), 1e-315_f64 + 1e-315_f64);
    }
}
