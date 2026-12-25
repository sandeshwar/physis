//! Exact rational arithmetic and the algebraic physical dimension.
//!
//! A [`Dimension`] stores one exact [`Rational`] exponent per SI base
//! dimension, so equal physical dimensions always compare equal regardless of
//! how the unit expression that produced them was spelled.

use std::cmp::Ordering;
use std::fmt;

/// The seven SI base dimensions.
///
/// The order of the variants is the order in which exponents are stored and
/// is also the order used by [`Dimension`]'s derived ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Base {
    /// Length (`m`).
    Length,
    /// Mass (`kg`).
    Mass,
    /// Time (`s`).
    Time,
    /// Electric current (`A`).
    Current,
    /// Thermodynamic temperature (`K`).
    Temperature,
    /// Amount of substance (`mol`).
    Amount,
    /// Luminous intensity (`cd`).
    Luminous,
}

impl Base {
    /// Every base dimension in storage order.
    pub const ALL: [Base; 7] = [
        Base::Length,
        Base::Mass,
        Base::Time,
        Base::Current,
        Base::Temperature,
        Base::Amount,
        Base::Luminous,
    ];

    pub(crate) const fn index(self) -> usize {
        match self {
            Base::Length => 0,
            Base::Mass => 1,
            Base::Time => 2,
            Base::Current => 3,
            Base::Temperature => 4,
            Base::Amount => 5,
            Base::Luminous => 6,
        }
    }

    /// The SI symbol of the corresponding base unit (`m`, `kg`, `s`, `A`,
    /// `K`, `mol`, `cd`).
    pub const fn symbol(self) -> &'static str {
        match self {
            Base::Length => "m",
            Base::Mass => "kg",
            Base::Time => "s",
            Base::Current => "A",
            Base::Temperature => "K",
            Base::Amount => "mol",
            Base::Luminous => "cd",
        }
    }
}

const fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

/// An exact rational number, always stored reduced with a positive denominator.
///
/// The fallible operations return `None` instead of overflowing or panicking:
///
/// ```
/// use physis_core::Rational;
///
/// let third = Rational::new(1, 3).unwrap();
/// assert_eq!(third.mul(Rational::integer(3)), Some(Rational::integer(1)));
/// assert_eq!(Rational::integer(1).div(Rational::zero()), None);
/// assert_eq!(Rational::new(1, 0), None);
/// ```
///
/// A value that cannot be represented in `i64` numerator/denominator form is
/// also reported as `None` rather than silently wrapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rational {
    num: i64,
    den: i64,
}

#[allow(clippy::should_implement_trait)]
impl Rational {
    /// Creates the exact value `num / den`, reduced with a positive
    /// denominator. Returns `None` for a zero denominator or when the reduced
    /// value does not fit the internal `i64` fields.
    pub fn new(num: i64, den: i64) -> Option<Self> {
        Self::reduce(num as i128, den as i128)
    }

    /// The exact integer `n`.
    pub const fn integer(n: i64) -> Self {
        Self { num: n, den: 1 }
    }

    /// The exact additive identity.
    pub const fn zero() -> Self {
        Self::integer(0)
    }

    /// The exact multiplicative identity.
    pub const fn one() -> Self {
        Self::integer(1)
    }

    fn reduce(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
        let divisor = gcd(num.unsigned_abs(), den.unsigned_abs()).max(1) as i128;
        Some(Self {
            num: i64::try_from(num / divisor).ok()?,
            den: i64::try_from(den / divisor).ok()?,
        })
    }

    /// Exact sum, or `None` on overflow.
    pub fn add(self, other: Self) -> Option<Self> {
        let lhs = (self.num as i128).checked_mul(other.den as i128)?;
        let rhs = (other.num as i128).checked_mul(self.den as i128)?;
        let den = (self.den as i128).checked_mul(other.den as i128)?;
        Self::reduce(lhs.checked_add(rhs)?, den)
    }

    /// Exact difference, or `None` on overflow.
    pub fn sub(self, other: Self) -> Option<Self> {
        let lhs = (self.num as i128).checked_mul(other.den as i128)?;
        let rhs = (other.num as i128).checked_mul(self.den as i128)?;
        let den = (self.den as i128).checked_mul(other.den as i128)?;
        Self::reduce(lhs.checked_sub(rhs)?, den)
    }

    /// Exact product, or `None` on overflow.
    ///
    /// Factors are cross-reduced before multiplying so that intermediate
    /// values stay as small as possible.
    pub fn mul(self, other: Self) -> Option<Self> {
        let first = gcd(u128::from(self.num.unsigned_abs()), other.den as u128).max(1) as i128;
        let second = gcd(u128::from(other.num.unsigned_abs()), self.den as u128).max(1) as i128;
        let num = (self.num as i128 / first).checked_mul(other.num as i128 / second)?;
        let den = (self.den as i128 / second).checked_mul(other.den as i128 / first)?;
        Self::reduce(num, den)
    }

    /// Exact quotient, or `None` when `other` is zero or on overflow.
    pub fn div(self, other: Self) -> Option<Self> {
        if other.num == 0 {
            return None;
        }
        let first = gcd(
            u128::from(self.num.unsigned_abs()),
            u128::from(other.num.unsigned_abs()),
        )
        .max(1) as i128;
        let second = gcd(
            u128::from(other.den.unsigned_abs()),
            u128::from(self.den.unsigned_abs()),
        )
        .max(1) as i128;
        let num = (self.num as i128 / first).checked_mul(other.den as i128 / second)?;
        let den = (self.den as i128 / second).checked_mul(other.num as i128 / first)?;
        Self::reduce(num, den)
    }

    /// Exact negation, or `None` when the result does not fit.
    pub fn neg(self) -> Option<Self> {
        Some(Self {
            num: self.num.checked_neg()?,
            den: self.den,
        })
    }

    /// Exact reciprocal, or `None` when `self` is zero or on overflow.
    pub fn recip(self) -> Option<Self> {
        Self::one().div(self)
    }

    /// Exact integer power, or `None` on overflow or division by zero.
    pub fn pow(self, exponent: i32) -> Option<Self> {
        if exponent == 0 {
            return Some(Self::one());
        }
        let mut base = if exponent < 0 { self.recip()? } else { self };
        let mut remaining = exponent.unsigned_abs();
        let mut result = Self::one();
        while remaining > 0 {
            if remaining & 1 == 1 {
                result = result.mul(base)?;
            }
            remaining >>= 1;
            if remaining > 0 {
                base = base.mul(base)?;
            }
        }
        Some(result)
    }

    /// The reduced numerator.
    pub fn numerator(self) -> i64 {
        self.num
    }

    /// The reduced denominator, always positive.
    pub fn denominator(self) -> i64 {
        self.den
    }

    /// Whether this value is exactly zero.
    pub fn is_zero(self) -> bool {
        self.num == 0
    }

    /// Whether this value is exactly one.
    pub fn is_one(self) -> bool {
        self.num == 1 && self.den == 1
    }

    /// Whether this value is an exact integer.
    pub fn is_integer(self) -> bool {
        self.den == 1
    }

    /// The nearest `f64` (lossy, for numeric scales only).
    pub fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> Ordering {
        let lhs = self.num as i128 * other.den as i128;
        let rhs = other.num as i128 * self.den as i128;
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl From<i64> for Rational {
    fn from(value: i64) -> Self {
        Self::integer(value)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

/// A dimensionless ratio kind orthogonal to the SI base dimensions.
///
/// A [`Dimension`] whose SI exponents are all zero can carry one of these
/// kinds. `Plain` is the ordinary dimensionless number; `Angle`, `Strain`, and
/// `Stoichiometry` are distinct ratios that do not unify with plain numbers or
/// with each other. Kinds are only tracked for dimensionless quantities: once
/// a ratio is combined with a dimensioned quantity the result is `Plain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RatioKind {
    /// An ordinary dimensionless number.
    Plain,
    /// A plane or solid angle (`rad`, `sr`).
    Angle,
    /// A strain ratio.
    Strain,
    /// A reaction stoichiometry ratio.
    Stoichiometry,
}

impl RatioKind {
    /// Whether this is the ordinary dimensionless number.
    pub const fn is_plain(self) -> bool {
        matches!(self, RatioKind::Plain)
    }
}

/// A physical dimension: a rational exponent over each SI base dimension and,
/// for dimensionless quantities, an optional [`RatioKind`].
///
/// ```
/// use physis_core::{Base, Dimension, Rational, RatioKind, parse_unit};
///
/// let area = parse_unit("m²").unwrap().dimension().pow(Rational::new(1, 2).unwrap());
/// assert_eq!(area, Some(Dimension::base(Base::Length)));
/// assert_eq!(parse_unit("N").unwrap().dimension().to_string(), "kg·m·s^-2");
/// assert_eq!(parse_unit("rad").unwrap().dimension().kind(), RatioKind::Angle);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Dimension {
    exponents: [Rational; 7],
    kind: RatioKind,
}

impl Dimension {
    /// The dimension of a single base quantity.
    pub fn base(base: Base) -> Self {
        let mut exponents = [Rational::zero(); 7];
        exponents[base.index()] = Rational::integer(1);
        Self::from_exponents(exponents)
    }

    /// The plain dimensionless quantity `1`.
    pub fn dimensionless() -> Self {
        Self {
            exponents: [Rational::zero(); 7],
            kind: RatioKind::Plain,
        }
    }

    /// A dimensionless quantity carrying the given ratio kind.
    pub fn ratio(kind: RatioKind) -> Self {
        Self {
            exponents: [Rational::zero(); 7],
            kind,
        }
    }

    /// Builds a plain dimension from exponents in [`Base::ALL`] order.
    pub fn from_exponents(exponents: [Rational; 7]) -> Self {
        Self {
            exponents,
            kind: RatioKind::Plain,
        }
    }

    /// The ratio kind of a dimensionless quantity.
    pub fn kind(&self) -> RatioKind {
        self.kind
    }

    /// The exponents in [`Base::ALL`] order.
    pub fn exponents(&self) -> &[Rational; 7] {
        &self.exponents
    }

    /// The exact product of two dimensions, or `None` on exponent overflow.
    ///
    /// A ratio kind survives multiplication by a plain dimensionless scalar
    /// and is dropped as soon as the result carries a physical dimension. The
    /// product of two non-plain kinds is plain: two angles do not multiply to
    /// an angle.
    pub fn mul(&self, other: &Dimension) -> Option<Dimension> {
        let mut exponents = [Rational::zero(); 7];
        for (index, exponent) in exponents.iter_mut().enumerate() {
            *exponent = self.exponents[index].add(other.exponents[index])?;
        }
        let kind = if exponents.iter().all(|exponent| exponent.is_zero()) {
            match (self.kind, other.kind) {
                (RatioKind::Plain, other) => other,
                (kind, RatioKind::Plain) => kind,
                _ => RatioKind::Plain,
            }
        } else {
            RatioKind::Plain
        };
        Some(Self { exponents, kind })
    }

    /// The exact quotient of two dimensions, or `None` on exponent overflow.
    ///
    /// Dividing a ratio by a plain scalar preserves the kind; dividing by a
    /// non-plain ratio (including the same kind) cancels it to plain, and a
    /// dimensioned result is always plain.
    pub fn div(&self, other: &Dimension) -> Option<Dimension> {
        let mut exponents = [Rational::zero(); 7];
        for (index, exponent) in exponents.iter_mut().enumerate() {
            *exponent = self.exponents[index].sub(other.exponents[index])?;
        }
        let kind = if exponents.iter().all(|exponent| exponent.is_zero()) && other.kind.is_plain() {
            self.kind
        } else {
            RatioKind::Plain
        };
        Some(Self { exponents, kind })
    }

    /// The dimension raised to an exact rational power, or `None` on overflow.
    ///
    /// Only the first power of a ratio keeps its kind; any other power of a
    /// ratio is plain.
    pub fn pow(&self, exponent: Rational) -> Option<Dimension> {
        let mut exponents = [Rational::zero(); 7];
        for (index, value) in exponents.iter_mut().enumerate() {
            *value = self.exponents[index].mul(exponent)?;
        }
        let kind = if exponent.is_one() {
            self.kind
        } else {
            RatioKind::Plain
        };
        Some(Self { exponents, kind })
    }

    /// Whether every SI exponent is zero.
    ///
    /// A non-plain [`RatioKind`] is still dimensionless in the SI sense; use
    /// [`Dimension::kind`] to distinguish it from an ordinary number.
    pub fn is_dimensionless(&self) -> bool {
        self.exponents.iter().all(|exponent| exponent.is_zero())
    }

    /// The exponent of `base`.
    pub fn exponent_of(&self, base: Base) -> Rational {
        self.exponents[base.index()]
    }
}

impl fmt::Display for Dimension {
    /// Canonical, parseable form such as `kg·m^-1·s^-2`; `1` when plain
    /// dimensionless, or the ratio's name when it carries a kind.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_dimensionless() {
            return match self.kind {
                RatioKind::Plain => f.write_str("1"),
                RatioKind::Angle => f.write_str("rad"),
                RatioKind::Strain => f.write_str("strain"),
                RatioKind::Stoichiometry => f.write_str("stoichiometry"),
            };
        }
        let mut first = true;
        for base in [
            Base::Mass,
            Base::Length,
            Base::Time,
            Base::Current,
            Base::Temperature,
            Base::Amount,
            Base::Luminous,
        ] {
            let exponent = self.exponent_of(base);
            if exponent.is_zero() {
                continue;
            }
            if !first {
                f.write_str("·")?;
            }
            first = false;
            f.write_str(base.symbol())?;
            if exponent.is_one() {
                continue;
            }
            if exponent.is_integer() {
                write!(f, "^{}", exponent.numerator())?;
            } else {
                write!(f, "^({exponent})")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Base, Dimension, RatioKind, Rational};

    fn ratio(num: i64, den: i64) -> Rational {
        Rational::new(num, den).expect("test rationals are representable")
    }

    #[test]
    fn reduction_moves_sign_and_divides_by_gcd() {
        assert_eq!(ratio(6, 8), ratio(3, 4));
        assert_eq!(ratio(6, -8), ratio(-3, 4));
        assert_eq!(ratio(-6, -8), ratio(3, 4));
        assert_eq!(ratio(0, -5), Rational::zero());
        assert_eq!(ratio(5, -1), Rational::integer(-5));
        assert_eq!(ratio(7, 1).denominator(), 1);
        assert_eq!(Rational::new(1, 0), None);
    }

    #[test]
    fn display_is_canonical() {
        assert_eq!(ratio(3, 1).to_string(), "3");
        assert_eq!(ratio(1, 2).to_string(), "1/2");
        assert_eq!(ratio(-1, 3).to_string(), "-1/3");
        assert_eq!(ratio(4, -6).to_string(), "-2/3");
    }

    #[test]
    fn rational_arithmetic_is_exact() {
        let half = ratio(1, 2);
        let third = ratio(1, 3);
        assert_eq!(half.add(third), Some(ratio(5, 6)));
        assert_eq!(half.sub(third), Some(ratio(1, 6)));
        assert_eq!(half.mul(third), Some(ratio(1, 6)));
        assert_eq!(half.div(third), Some(ratio(3, 2)));
        assert_eq!(half.div(Rational::zero()), None);
        assert_eq!(ratio(2, 3).add(ratio(1, 3)), Some(Rational::integer(1)));
        assert_eq!(ratio(-1, 2).sub(ratio(1, 2)), Some(Rational::integer(-1)));
        assert_eq!(ratio(3, 2).div(ratio(-3, 4)), Some(Rational::integer(-2)));
        assert_eq!(half.neg(), Some(ratio(-1, 2)));
        assert_eq!(ratio(-2, 3).recip(), Some(ratio(-3, 2)));
    }

    #[test]
    fn overflow_is_reported_not_wrapped() {
        let large = Rational::integer(i64::MAX);
        assert_eq!(large.mul(Rational::integer(2)), None);
        assert_eq!(large.add(Rational::integer(1)), None);
        assert_eq!(large.pow(2), None);
        assert_eq!(
            large.mul(Rational::new(1, 2).unwrap()),
            Some(ratio(i64::MAX, 2))
        );
    }

    #[test]
    fn powers_handle_negative_and_fractional_exponents() {
        assert_eq!(ratio(2, 3).pow(2), Some(ratio(4, 9)));
        assert_eq!(ratio(2, 3).pow(-1), Some(ratio(3, 2)));
        assert_eq!(ratio(4, 9).pow(0), Some(Rational::one()));
        assert!(!ratio(1, 2).is_integer());
        assert!(Rational::integer(4).is_integer());
    }

    #[test]
    fn ordering_is_numeric() {
        assert!(ratio(1, 3) < ratio(1, 2));
        assert!(ratio(-2, 3) < ratio(0, 1));
        assert_eq!(ratio(2, 4).cmp(&ratio(1, 2)), std::cmp::Ordering::Equal);
    }

    #[test]
    fn dimension_products_and_quotients() {
        let length = Dimension::base(Base::Length);
        let time = Dimension::base(Base::Time);
        let area = length.mul(&length).unwrap();
        assert_eq!(area.exponent_of(Base::Length), Rational::integer(2));
        assert_eq!(area.exponent_of(Base::Time), Rational::zero());

        let velocity = length.div(&time).unwrap();
        assert_eq!(velocity.exponent_of(Base::Length), Rational::integer(1));
        assert_eq!(velocity.exponent_of(Base::Time), Rational::integer(-1));

        let acceleration = velocity.div(&time).unwrap();
        assert_eq!(acceleration.exponent_of(Base::Time), Rational::integer(-2));
        assert!(length.div(&length).unwrap().is_dimensionless());
        assert!(Dimension::dimensionless().is_dimensionless());
    }

    #[test]
    fn fractional_power_of_area_is_length() {
        let length = Dimension::base(Base::Length);
        let area = length.pow(Rational::integer(2)).unwrap();
        assert_eq!(area.pow(ratio(1, 2)), Some(length));
        assert_eq!(
            area.pow(ratio(3, 2)),
            Some(length.pow(Rational::integer(3)).unwrap())
        );
        assert_eq!(
            length.pow(Rational::zero()),
            Some(Dimension::dimensionless())
        );
    }

    #[test]
    fn dimension_display_is_canonical() {
        let mass = Dimension::base(Base::Mass);
        let length = Dimension::base(Base::Length);
        let time = Dimension::base(Base::Time);
        let acceleration = length
            .div(&time.pow(Rational::integer(2)).unwrap())
            .unwrap();
        let newton = mass.mul(&acceleration).unwrap();
        assert_eq!(newton.to_string(), "kg·m·s^-2");
        assert_eq!(Dimension::dimensionless().to_string(), "1");
        assert_eq!(length.pow(ratio(1, 2)).unwrap().to_string(), "m^(1/2)");
    }

    #[test]
    fn dimensions_compare_structurally() {
        let left = Dimension::base(Base::Length)
            .div(
                &Dimension::base(Base::Time)
                    .pow(Rational::integer(2))
                    .unwrap(),
            )
            .unwrap();
        let right = Dimension::base(Base::Time)
            .pow(Rational::integer(-2))
            .unwrap()
            .mul(&Dimension::base(Base::Length))
            .unwrap();
        assert_eq!(left, right);
        assert_eq!(left.cmp(&right), std::cmp::Ordering::Equal);
    }

    #[test]
    fn ratio_kinds_are_distinct_dimensionless_dimensions() {
        let plain = Dimension::dimensionless();
        let angle = Dimension::ratio(RatioKind::Angle);
        let strain = Dimension::ratio(RatioKind::Strain);
        let stoichiometry = Dimension::ratio(RatioKind::Stoichiometry);
        for dimension in [angle, strain, stoichiometry] {
            assert!(dimension.is_dimensionless());
            assert_ne!(dimension, plain);
            assert!(!dimension.kind().is_plain());
        }
        assert_ne!(angle, strain);
        assert_ne!(angle, stoichiometry);
        assert_ne!(strain, stoichiometry);
        assert_eq!(plain.kind(), RatioKind::Plain);
    }

    #[test]
    fn ratio_kinds_survive_plain_scalars_and_cancel_with_themselves() {
        let plain = Dimension::dimensionless();
        let angle = Dimension::ratio(RatioKind::Angle);
        let strain = Dimension::ratio(RatioKind::Strain);
        let length = Dimension::base(Base::Length);

        assert_eq!(angle.mul(&plain), Some(angle));
        assert_eq!(plain.mul(&angle), Some(angle));
        assert_eq!(angle.div(&plain), Some(angle));
        assert_eq!(plain.div(&angle), Some(plain));

        assert_eq!(angle.mul(&angle), Some(plain));
        assert_eq!(angle.div(&angle), Some(plain));
        assert_eq!(angle.mul(&strain), Some(plain));
        assert_eq!(angle.div(&strain), Some(plain));

        assert_eq!(angle.pow(Rational::integer(1)), Some(angle));
        assert_eq!(angle.pow(Rational::integer(2)), Some(plain));
        assert_eq!(angle.pow(Rational::integer(-1)), Some(plain));
        assert_eq!(angle.pow(Rational::zero()), Some(plain));

        assert_eq!(angle.mul(&length), Some(length));
        assert_eq!(length.mul(&angle), Some(length));
        assert_eq!(angle.div(&length), length.pow(Rational::integer(-1)));
    }

    #[test]
    fn ratio_kinds_display_distinctly() {
        assert_eq!(Dimension::ratio(RatioKind::Angle).to_string(), "rad");
        assert_eq!(Dimension::ratio(RatioKind::Strain).to_string(), "strain");
        assert_eq!(
            Dimension::ratio(RatioKind::Stoichiometry).to_string(),
            "stoichiometry"
        );
    }
}
