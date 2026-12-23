use std::error::Error;
use std::fmt;

use crate::dimension::Dimension;

/// A named unit: a symbol, a scale relative to SI base units, and a dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct Unit {
    symbol: String,
    scale: f64,
    dimension: Dimension,
}

impl Unit {
    pub fn new(symbol: impl Into<String>, scale: f64, dimension: Dimension) -> Self {
        Self {
            symbol: symbol.into(),
            scale,
            dimension,
        }
    }

    pub fn dimension(&self) -> &Dimension {
        &self.dimension
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn symbol(&self) -> &str {
        &self.symbol
    }
}

/// Why a unit expression could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnitError {
    Empty,
    UnexpectedCharacter { character: char, position: usize },
    UnknownSymbol { symbol: String },
    UnbalancedParenthesis,
}

impl fmt::Display for UnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnitError::Empty => write!(f, "empty unit expression"),
            UnitError::UnexpectedCharacter {
                character,
                position,
            } => write!(f, "unexpected character {character:?} at byte {position}"),
            UnitError::UnknownSymbol { symbol } => {
                write!(f, "unknown unit symbol {symbol:?}")
            }
            UnitError::UnbalancedParenthesis => write!(f, "unbalanced parenthesis"),
        }
    }
}

impl Error for UnitError {}

/// Parses unit expressions such as `"kg/m³"`, `"J/(kg*K)"` and `"mol/L"`.
pub fn parse_unit(source: &str) -> Result<Unit, UnitError> {
    // TODO(stage1): the dimensions task owns the unit grammar and symbol table.
    let _ = source;
    unimplemented!("unit expression parsing")
}

#[cfg(test)]
mod tests {
    use super::Unit;
    use crate::dimension::{Base, Dimension, Rational};

    #[test]
    fn accessors_round_trip() {
        let dimension = Dimension::base(Base::Length).pow(Rational::integer(3));
        let unit = Unit::new("m³", 1.0, dimension.clone());
        assert_eq!(unit.symbol(), "m³");
        assert_eq!(unit.scale(), 1.0);
        assert_eq!(unit.dimension(), &dimension);
    }
}
