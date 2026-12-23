use std::fmt;

/// The seven SI base dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Base {
    Length,
    Mass,
    Time,
    Current,
    Temperature,
    Amount,
    Luminous,
}

impl Base {
    const ALL: [Base; 7] = [
        Base::Length,
        Base::Mass,
        Base::Time,
        Base::Current,
        Base::Temperature,
        Base::Amount,
        Base::Luminous,
    ];

    const fn index(self) -> usize {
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
}

/// An exact rational number, always stored reduced with a positive denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rational {
    num: i64,
    den: i64,
}

const fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

#[allow(clippy::should_implement_trait)]
impl Rational {
    /// Reduces `num / den`. Panics if `den` is zero.
    pub fn new(num: i64, den: i64) -> Self {
        Self::ratio(num as i128, den as i128).expect("rational denominator must be non-zero")
    }

    pub fn integer(n: i64) -> Self {
        Self { num: n, den: 1 }
    }

    pub fn zero() -> Self {
        Self::integer(0)
    }

    fn ratio(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
        let divisor = gcd(num.unsigned_abs(), den.unsigned_abs()) as i128;
        let num = i64::try_from(num / divisor).expect("rational numerator overflows i64");
        let den = i64::try_from(den / divisor).expect("rational denominator overflows i64");
        Some(Self { num, den })
    }

    pub fn add(self, other: Self) -> Self {
        Self::ratio(
            self.num as i128 * other.den as i128 + other.num as i128 * self.den as i128,
            self.den as i128 * other.den as i128,
        )
        .expect("rational sum has a non-zero denominator")
    }

    pub fn sub(self, other: Self) -> Self {
        Self::ratio(
            self.num as i128 * other.den as i128 - other.num as i128 * self.den as i128,
            self.den as i128 * other.den as i128,
        )
        .expect("rational difference has a non-zero denominator")
    }

    pub fn mul(self, other: Self) -> Self {
        Self::ratio(
            self.num as i128 * other.num as i128,
            self.den as i128 * other.den as i128,
        )
        .expect("rational product has a non-zero denominator")
    }

    /// Returns `None` when `other` is zero.
    pub fn div(self, other: Self) -> Option<Self> {
        if other.num == 0 {
            return None;
        }
        Self::ratio(
            self.num as i128 * other.den as i128,
            self.den as i128 * other.num as i128,
        )
    }

    pub fn numerator(self) -> i64 {
        self.num
    }

    pub fn denominator(self) -> i64 {
        self.den
    }

    fn is_zero(self) -> bool {
        self.num == 0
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

/// A physical dimension: a rational exponent over each SI base dimension.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Dimension {
    exponents: [Rational; 7],
}

impl Dimension {
    pub fn base(base: Base) -> Self {
        let mut exponents = [Rational::zero(); 7];
        exponents[base.index()] = Rational::integer(1);
        Self { exponents }
    }

    pub fn dimensionless() -> Self {
        Self {
            exponents: [Rational::zero(); 7],
        }
    }

    pub fn mul(&self, other: &Dimension) -> Dimension {
        let mut exponents = [Rational::zero(); 7];
        for (index, exponent) in exponents.iter_mut().enumerate() {
            *exponent = self.exponents[index].add(other.exponents[index]);
        }
        Self { exponents }
    }

    pub fn div(&self, other: &Dimension) -> Dimension {
        let mut exponents = [Rational::zero(); 7];
        for (index, exponent) in exponents.iter_mut().enumerate() {
            *exponent = self.exponents[index].sub(other.exponents[index]);
        }
        Self { exponents }
    }

    pub fn pow(&self, exponent: Rational) -> Dimension {
        let mut exponents = [Rational::zero(); 7];
        for (index, value) in exponents.iter_mut().enumerate() {
            *value = self.exponents[index].mul(exponent);
        }
        Self { exponents }
    }

    pub fn is_dimensionless(&self) -> bool {
        self.exponents.iter().all(|exponent| exponent.is_zero())
    }

    pub fn exponent_of(&self, base: Base) -> Rational {
        self.exponents[base.index()]
    }
}

impl fmt::Display for Dimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut written = false;
        for base in Base::ALL {
            let exponent = self.exponent_of(base);
            if exponent.is_zero() {
                continue;
            }
            if written {
                write!(f, "*")?;
            }
            let symbol = match base {
                Base::Length => "L",
                Base::Mass => "M",
                Base::Time => "T",
                Base::Current => "I",
                Base::Temperature => "Theta",
                Base::Amount => "N",
                Base::Luminous => "J",
            };
            write!(f, "{symbol}^{exponent}")?;
            written = true;
        }
        if !written {
            write!(f, "1")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Base, Dimension, Rational};

    fn ratio(num: i64, den: i64) -> Rational {
        Rational::new(num, den)
    }

    #[test]
    fn reduction_moves_sign_and_divides_by_gcd() {
        assert_eq!(ratio(6, 8), ratio(3, 4));
        assert_eq!(ratio(6, -8), ratio(-3, 4));
        assert_eq!(ratio(-6, -8), ratio(3, 4));
        assert_eq!(ratio(0, -5), Rational::zero());
        assert_eq!(ratio(5, -1), Rational::integer(-5));
        assert_eq!(ratio(7, 1).denominator(), 1);
    }

    #[test]
    fn integer_and_zero_constructors() {
        assert_eq!(Rational::integer(-3), ratio(-3, 1));
        assert_eq!(Rational::zero(), ratio(0, 9));
    }

    #[test]
    fn rational_arithmetic() {
        let half = ratio(1, 2);
        let third = ratio(1, 3);
        assert_eq!(half.add(third), ratio(5, 6));
        assert_eq!(half.sub(third), ratio(1, 6));
        assert_eq!(half.mul(third), ratio(1, 6));
        assert_eq!(half.div(third), Some(ratio(3, 2)));
        assert_eq!(half.div(Rational::zero()), None);
        assert_eq!(ratio(2, 3).add(ratio(1, 3)), Rational::integer(1));
        assert_eq!(ratio(-1, 2).sub(ratio(1, 2)), Rational::integer(-1));
        assert_eq!(ratio(3, 2).div(ratio(-3, 4)), Some(Rational::integer(-2)));
    }

    #[test]
    fn dimension_products_and_quotients() {
        let length = Dimension::base(Base::Length);
        let time = Dimension::base(Base::Time);
        let area = length.mul(&length);
        assert_eq!(area.exponent_of(Base::Length), Rational::integer(2));
        assert_eq!(area.exponent_of(Base::Time), Rational::zero());

        let velocity = length.div(&time);
        assert_eq!(velocity.exponent_of(Base::Length), Rational::integer(1));
        assert_eq!(velocity.exponent_of(Base::Time), Rational::integer(-1));

        let acceleration = velocity.div(&time);
        assert_eq!(acceleration.exponent_of(Base::Time), Rational::integer(-2));
        assert_eq!(length.div(&length), Dimension::dimensionless());
        assert!(Dimension::dimensionless().is_dimensionless());
    }

    #[test]
    fn dimension_powers() {
        let length = Dimension::base(Base::Length);
        let volume = length.pow(Rational::integer(3));
        assert_eq!(volume.exponent_of(Base::Length), Rational::integer(3));

        let root = volume.pow(ratio(1, 3));
        assert_eq!(root.exponent_of(Base::Length), Rational::integer(1));

        let inverse_square = Dimension::base(Base::Time).pow(Rational::integer(-2));
        assert_eq!(
            inverse_square.exponent_of(Base::Time),
            Rational::integer(-2)
        );

        let dimensionless = Dimension::base(Base::Mass).pow(Rational::zero());
        assert!(dimensionless.is_dimensionless());
    }

    #[test]
    fn dimensions_of_derived_quantities() {
        let newton = Dimension::base(Base::Mass)
            .mul(&Dimension::base(Base::Length))
            .div(&Dimension::base(Base::Time).pow(Rational::integer(2)));
        assert_eq!(newton.exponent_of(Base::Mass), Rational::integer(1));
        assert_eq!(newton.exponent_of(Base::Length), Rational::integer(1));
        assert_eq!(newton.exponent_of(Base::Time), Rational::integer(-2));

        let concentration = Dimension::base(Base::Amount)
            .div(&Dimension::base(Base::Length).pow(Rational::integer(3)));
        assert_eq!(
            concentration.exponent_of(Base::Length),
            Rational::integer(-3)
        );
        assert_eq!(
            concentration.exponent_of(Base::Amount),
            Rational::integer(1)
        );
    }
}
