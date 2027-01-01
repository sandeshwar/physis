//! Units, SI prefixes, and the unit-expression parser.

use std::error::Error;
use std::f64::consts::PI;
use std::fmt;

use crate::dimension::{Base, Dimension, RatioKind, Rational};

/// A named unit: a symbol, a scale relative to SI base units, and a dimension.
///
/// The scale is a `f64` because unit conversions are numeric by nature; all
/// dimensional bookkeeping is exact. Units produced by [`parse_unit`] carry a
/// canonical symbol that can be fed back into the parser.
///
/// ```
/// use physis_core::{Unit, parse_unit};
///
/// let kilometre = parse_unit("km").unwrap();
/// let metre = parse_unit("m").unwrap();
/// assert_eq!(kilometre.scale() / metre.scale(), 1000.0);
/// assert!(kilometre.compatible(&metre));
/// assert_eq!(Unit::dimensionless().dimension().to_string(), "1");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Unit {
    symbol: String,
    scale: f64,
    dimension: Dimension,
}

impl Unit {
    /// Builds a unit from an explicit symbol, scale and dimension.
    pub fn new(symbol: impl Into<String>, scale: f64, dimension: Dimension) -> Self {
        Self {
            symbol: symbol.into(),
            scale,
            dimension,
        }
    }

    /// The dimension of this unit.
    pub fn dimension(&self) -> &Dimension {
        &self.dimension
    }

    /// The numeric scale of this unit relative to SI base units.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The unit's symbol, in canonical or source spelling.
    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    /// The dimensionless unit `1`.
    pub fn dimensionless() -> Self {
        Self::new("1", 1.0, Dimension::dimensionless())
    }

    /// Whether this unit carries no physical dimension.
    pub fn is_dimensionless(&self) -> bool {
        self.dimension.is_dimensionless()
    }

    /// Whether two units describe the same physical dimension.
    pub fn compatible(&self, other: &Unit) -> bool {
        self.dimension == other.dimension
    }

    /// The factor that converts a value in this unit to `target`, or `None`
    /// when the dimensions differ.
    pub fn conversion_factor(&self, target: &Unit) -> Option<f64> {
        if self.compatible(target) {
            Some(self.scale / target.scale)
        } else {
            None
        }
    }

    /// The product unit, or `None` on exponent or scale overflow.
    pub fn mul(&self, other: &Unit) -> Option<Unit> {
        let dimension = self.dimension.mul(&other.dimension)?;
        Some(Unit {
            symbol: format!(
                "{}·{}",
                wrap_symbol(&self.symbol),
                wrap_symbol(&other.symbol)
            ),
            scale: checked_scale(self.scale * other.scale)?,
            dimension,
        })
    }

    /// The quotient unit, or `None` on exponent or scale overflow.
    pub fn div(&self, other: &Unit) -> Option<Unit> {
        let dimension = self.dimension.div(&other.dimension)?;
        Some(Unit {
            symbol: format!(
                "{}/{}",
                wrap_symbol(&self.symbol),
                wrap_symbol(&other.symbol)
            ),
            scale: checked_scale(self.scale / other.scale)?,
            dimension,
        })
    }

    /// The unit raised to an exact rational power, or `None` on overflow.
    pub fn pow(&self, exponent: Rational) -> Option<Unit> {
        let dimension = self.dimension.pow(exponent)?;
        Some(Unit {
            symbol: format!("{}{}", wrap_symbol(&self.symbol), exponent_suffix(exponent)),
            scale: checked_scale(self.scale.powf(exponent.to_f64()))?,
            dimension,
        })
    }
}

// Every representable unit must permit a non-zero, finite scale conversion to SI.
fn checked_scale(scale: f64) -> Option<f64> {
    (scale.is_finite() && scale > 0.0).then_some(scale)
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.symbol)
    }
}

/// Why a unit expression could not be parsed.
///
/// Every variant carries the original expression text and a byte offset into
/// it, so callers can point diagnostics at the offending character.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnitError {
    /// The expression was empty or only whitespace.
    Empty {
        /// The original expression.
        text: String,
    },
    /// A character that cannot start or continue a unit expression.
    UnexpectedCharacter {
        /// The original expression.
        text: String,
        /// The offending character.
        character: char,
        /// Byte offset of the character.
        position: usize,
    },
    /// The expression ended while a factor was still required.
    UnexpectedEnd {
        /// The original expression.
        text: String,
        /// Byte offset of the end of input.
        position: usize,
    },
    /// A symbol that is neither a unit nor a prefix plus unit.
    UnknownUnit {
        /// The original expression.
        text: String,
        /// The unrecognised symbol.
        symbol: String,
        /// Byte offset where the symbol starts.
        position: usize,
    },
    /// A missing or extra parenthesis.
    UnbalancedParenthesis {
        /// The original expression.
        text: String,
        /// Byte offset of the parenthesis that opened the group.
        position: usize,
    },
    /// A division by zero, either explicit or via a zero exponent denominator.
    ZeroDivisor {
        /// The original expression.
        text: String,
        /// Byte offset of the offending operator or number.
        position: usize,
    },
    /// The numeric scale became non-finite.
    NonFiniteScale {
        /// The original expression.
        text: String,
        /// Byte offset of the offending factor.
        position: usize,
    },
    /// The parenthesis nesting exceeded the parser's limit.
    NestingTooDeep {
        /// The original expression.
        text: String,
        /// Byte offset where the group opened.
        position: usize,
    },
    /// An exponent or scale overflowed the exact representation.
    Overflow {
        /// The original expression.
        text: String,
        /// Byte offset of the offending factor.
        position: usize,
    },
}

impl UnitError {
    /// The original unit expression.
    pub fn text(&self) -> &str {
        match self {
            UnitError::Empty { text }
            | UnitError::UnexpectedCharacter { text, .. }
            | UnitError::UnexpectedEnd { text, .. }
            | UnitError::UnknownUnit { text, .. }
            | UnitError::UnbalancedParenthesis { text, .. }
            | UnitError::ZeroDivisor { text, .. }
            | UnitError::NonFiniteScale { text, .. }
            | UnitError::NestingTooDeep { text, .. }
            | UnitError::Overflow { text, .. } => text,
        }
    }

    /// The byte offset of the offending character (or of the end of input).
    pub fn position(&self) -> usize {
        match self {
            UnitError::Empty { .. } => 0,
            UnitError::UnexpectedCharacter { position, .. }
            | UnitError::UnexpectedEnd { position, .. }
            | UnitError::UnknownUnit { position, .. }
            | UnitError::UnbalancedParenthesis { position, .. }
            | UnitError::ZeroDivisor { position, .. }
            | UnitError::NonFiniteScale { position, .. }
            | UnitError::NestingTooDeep { position, .. }
            | UnitError::Overflow { position, .. } => *position,
        }
    }
}

impl fmt::Display for UnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnitError::Empty { text } => write!(f, "empty unit expression {text:?}"),
            UnitError::UnexpectedCharacter {
                text,
                character,
                position,
            } => write!(
                f,
                "unexpected character {character:?} at byte {position} in {text:?}"
            ),
            UnitError::UnexpectedEnd { text, position } => {
                write!(f, "unexpected end of {text:?} at byte {position}")
            }
            UnitError::UnknownUnit {
                text,
                symbol,
                position,
            } => write!(
                f,
                "unknown unit symbol {symbol:?} at byte {position} in {text:?}"
            ),
            UnitError::UnbalancedParenthesis { text, position } => {
                write!(f, "unbalanced parenthesis at byte {position} in {text:?}")
            }
            UnitError::ZeroDivisor { text, position } => {
                write!(f, "division by zero at byte {position} in {text:?}")
            }
            UnitError::NonFiniteScale { text, position } => {
                write!(f, "non-finite unit scale at byte {position} in {text:?}")
            }
            UnitError::NestingTooDeep { text, position } => write!(
                f,
                "parentheses nested too deeply at byte {position} in {text:?}"
            ),
            UnitError::Overflow { text, position } => {
                write!(f, "numeric overflow at byte {position} in {text:?}")
            }
        }
    }
}

impl Error for UnitError {}

const MAX_DEPTH: usize = 32;

/// A parsed unit expression with its canonical symbol.
#[derive(Debug)]
struct Piece {
    scale: f64,
    dimension: Dimension,
    symbol: String,
    start: usize,
}

impl Piece {
    fn wrapped(&self) -> String {
        wrap_symbol(&self.symbol)
    }
}

fn is_fully_parenthesized(symbol: &str) -> bool {
    if !symbol.starts_with('(') || !symbol.ends_with(')') {
        return false;
    }
    let mut depth = 0usize;
    let last = symbol.len() - 1;
    for (index, ch) in symbol.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
                if depth == 0 && index != last {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

fn wrap_symbol(symbol: &str) -> String {
    if is_fully_parenthesized(symbol) || !(symbol.contains('·') || symbol.contains('/')) {
        symbol.to_string()
    } else {
        format!("({symbol})")
    }
}

fn superscript_digit(character: char) -> Option<u32> {
    match character {
        '⁰' => Some(0),
        '¹' => Some(1),
        '²' => Some(2),
        '³' => Some(3),
        '⁴' => Some(4),
        '⁵' => Some(5),
        '⁶' => Some(6),
        '⁷' => Some(7),
        '⁸' => Some(8),
        '⁹' => Some(9),
        _ => None,
    }
}

fn superscript_char(digit: u32) -> Option<char> {
    match digit {
        0 => Some('⁰'),
        1 => Some('¹'),
        2 => Some('²'),
        3 => Some('³'),
        4 => Some('⁴'),
        5 => Some('⁵'),
        6 => Some('⁶'),
        7 => Some('⁷'),
        8 => Some('⁸'),
        9 => Some('⁹'),
        _ => None,
    }
}

fn is_superscript(character: char) -> bool {
    superscript_digit(character).is_some() || character == '⁻' || character == '⁺'
}

fn exponent_suffix(exponent: Rational) -> String {
    if exponent.is_one() {
        return String::new();
    }
    if exponent.is_integer() {
        let value = exponent.numerator();
        if let Some(digit) = u32::try_from(value).ok().and_then(superscript_char) {
            return digit.to_string();
        }
        if let Some(digit) = value
            .checked_neg()
            .and_then(|positive| u32::try_from(positive).ok())
            .and_then(superscript_char)
        {
            return format!("⁻{digit}");
        }
        return format!("^{value}");
    }
    format!("^({exponent})")
}

fn dim(entries: &[(Base, i64)]) -> Dimension {
    let mut exponents = [Rational::zero(); 7];
    for &(base, power) in entries {
        exponents[base.index()] = Rational::integer(power);
    }
    Dimension::from_exponents(exponents)
}

const PREFIXES: &[(&str, f64)] = &[
    ("da", 1e1),
    ("n", 1e-9),
    ("µ", 1e-6),
    ("μ", 1e-6),
    ("u", 1e-6),
    ("m", 1e-3),
    ("c", 1e-2),
    ("d", 1e-1),
    ("h", 1e2),
    ("k", 1e3),
    ("M", 1e6),
    ("G", 1e9),
    ("T", 1e12),
    ("P", 1e15),
    ("f", 1e-15),
    ("p", 1e-12),
];

fn is_prefixable(symbol: &str) -> bool {
    matches!(
        symbol,
        "m" | "g"
            | "s"
            | "A"
            | "K"
            | "mol"
            | "cd"
            | "N"
            | "Pa"
            | "J"
            | "W"
            | "Hz"
            | "C"
            | "V"
            | "F"
            | "L"
            | "l"
    )
}

fn resolve_symbol(symbol: &str) -> Option<(f64, Dimension)> {
    let direct = match symbol {
        "m" => Some((1.0, dim(&[(Base::Length, 1)]))),
        "kg" => Some((1.0, dim(&[(Base::Mass, 1)]))),
        "g" => Some((1e-3, dim(&[(Base::Mass, 1)]))),
        "s" => Some((1.0, dim(&[(Base::Time, 1)]))),
        "A" => Some((1.0, dim(&[(Base::Current, 1)]))),
        "K" => Some((1.0, dim(&[(Base::Temperature, 1)]))),
        "mol" => Some((1.0, dim(&[(Base::Amount, 1)]))),
        "cd" => Some((1.0, dim(&[(Base::Luminous, 1)]))),
        "rad" | "sr" => Some((1.0, Dimension::ratio(RatioKind::Angle))),
        "deg" => Some((PI / 180.0, Dimension::ratio(RatioKind::Angle))),
        "N" => Some((
            1.0,
            dim(&[(Base::Mass, 1), (Base::Length, 1), (Base::Time, -2)]),
        )),
        "Pa" => Some((
            1.0,
            dim(&[(Base::Mass, 1), (Base::Length, -1), (Base::Time, -2)]),
        )),
        "J" => Some((
            1.0,
            dim(&[(Base::Mass, 1), (Base::Length, 2), (Base::Time, -2)]),
        )),
        "W" => Some((
            1.0,
            dim(&[(Base::Mass, 1), (Base::Length, 2), (Base::Time, -3)]),
        )),
        "Hz" => Some((1.0, dim(&[(Base::Time, -1)]))),
        "C" => Some((1.0, dim(&[(Base::Current, 1), (Base::Time, 1)]))),
        "V" => Some((
            1.0,
            dim(&[
                (Base::Mass, 1),
                (Base::Length, 2),
                (Base::Time, -3),
                (Base::Current, -1),
            ]),
        )),
        "F" => Some((
            1.0,
            dim(&[
                (Base::Mass, -1),
                (Base::Length, -2),
                (Base::Time, 4),
                (Base::Current, 2),
            ]),
        )),
        "L" | "l" => Some((1e-3, dim(&[(Base::Length, 3)]))),
        _ => None,
    };
    if direct.is_some() {
        return direct;
    }
    for &(prefix, factor) in PREFIXES {
        if let Some(rest) = symbol.strip_prefix(prefix)
            && !rest.is_empty()
            && is_prefixable(rest)
        {
            let (scale, dimension) = resolve_symbol(rest)?;
            return Some((factor * scale, dimension));
        }
    }
    None
}

struct Parser<'a> {
    text: &'a str,
    chars: Vec<(usize, char)>,
    position: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            chars: text.char_indices().collect(),
            position: 0,
            depth: 0,
        }
    }

    fn error(&self) -> String {
        self.text.to_string()
    }

    fn peek(&self) -> Option<(usize, char)> {
        self.chars.get(self.position).copied()
    }

    fn bump(&mut self) -> Option<(usize, char)> {
        let current = self.peek();
        if current.is_some() {
            self.position += 1;
        }
        current
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some((_, character)) if character.is_whitespace()) {
            self.position += 1;
        }
    }

    fn parse(mut self) -> Result<Unit, UnitError> {
        self.skip_whitespace();
        if self.peek().is_none() {
            return Err(UnitError::Empty { text: self.error() });
        }
        let piece = self.parse_expression()?;
        self.skip_whitespace();
        match self.peek() {
            Some((position, ')')) => Err(UnitError::UnbalancedParenthesis {
                text: self.error(),
                position,
            }),
            Some((position, character)) => Err(UnitError::UnexpectedCharacter {
                text: self.error(),
                character,
                position,
            }),
            None if !piece.scale.is_finite() => Err(UnitError::NonFiniteScale {
                text: self.error(),
                position: piece.start,
            }),
            None if piece.scale == 0.0 => Err(UnitError::Overflow {
                text: self.error(),
                position: piece.start,
            }),
            None => Ok(Unit::new(piece.symbol, piece.scale, piece.dimension)),
        }
    }

    fn parse_expression(&mut self) -> Result<Piece, UnitError> {
        if self.depth > MAX_DEPTH {
            return Err(UnitError::NestingTooDeep {
                text: self.error(),
                position: self
                    .peek()
                    .map_or(self.text.len(), |(position, _)| position),
            });
        }
        let mut left = self.parse_term()?;
        loop {
            self.skip_whitespace();
            match self.peek() {
                Some((position, '*')) | Some((position, '·')) | Some((position, '×')) => {
                    self.position += 1;
                    let right = self.parse_term()?;
                    left = combine_product(left, right).ok_or(UnitError::Overflow {
                        text: self.error(),
                        position,
                    })?;
                }
                Some((position, '/')) => {
                    self.position += 1;
                    let right = self.parse_term()?;
                    left = combine_quotient(left, right, &self.error(), position)?;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_term(&mut self) -> Result<Piece, UnitError> {
        let mut piece = self.parse_factor()?;
        self.skip_whitespace();
        if let Some((position, '^')) = self.peek() {
            self.position += 1;
            let exponent = self.parse_caret_exponent(position)?;
            piece = apply_exponent(piece, exponent, &self.error(), position)?;
        } else if let Some((position, character)) = self.peek()
            && is_superscript(character)
        {
            let exponent = self.parse_superscript()?;
            piece = apply_exponent(piece, exponent, &self.error(), position)?;
        }
        Ok(piece)
    }

    fn parse_factor(&mut self) -> Result<Piece, UnitError> {
        self.skip_whitespace();
        let Some((position, character)) = self.peek() else {
            return Err(UnitError::UnexpectedEnd {
                text: self.error(),
                position: self.text.len(),
            });
        };
        match character {
            '(' => {
                self.position += 1;
                self.depth += 1;
                let inner = self.parse_expression()?;
                self.depth -= 1;
                self.skip_whitespace();
                match self.bump() {
                    Some((_, ')')) => Ok(Piece {
                        scale: inner.scale,
                        dimension: inner.dimension,
                        symbol: format!("({})", inner.symbol),
                        start: position,
                    }),
                    _ => Err(UnitError::UnbalancedParenthesis {
                        text: self.error(),
                        position,
                    }),
                }
            }
            ')' => Err(UnitError::UnbalancedParenthesis {
                text: self.error(),
                position,
            }),
            character if character.is_ascii_digit() || character == '.' => self.parse_number(),
            character if character.is_alphabetic() || character == 'µ' || character == 'μ' => {
                self.parse_symbol()
            }
            _ => Err(UnitError::UnexpectedCharacter {
                text: self.error(),
                character,
                position,
            }),
        }
    }

    fn parse_number(&mut self) -> Result<Piece, UnitError> {
        let start = self
            .peek()
            .map_or(self.text.len(), |(position, _)| position);
        let mut end = start;
        let mut seen_dot = false;
        while let Some((position, character)) = self.peek() {
            if character.is_ascii_digit() {
                self.position += 1;
                end = position + character.len_utf8();
            } else if character == '.' && !seen_dot {
                seen_dot = true;
                self.position += 1;
                end = position + character.len_utf8();
            } else {
                break;
            }
        }
        if matches!(self.peek(), Some((_, 'e' | 'E'))) {
            let checkpoint = (self.position, end);
            self.bump();
            if matches!(self.peek(), Some((_, '+' | '-'))) {
                self.bump();
            }
            let mut digits = 0;
            while let Some((position, character)) = self.peek() {
                if character.is_ascii_digit() {
                    digits += 1;
                    self.position += 1;
                    end = position + character.len_utf8();
                } else {
                    break;
                }
            }
            if digits == 0 {
                (self.position, end) = checkpoint;
            }
        }
        let literal = &self.text[start..end];
        let scale = literal
            .parse::<f64>()
            .map_err(|_| UnitError::UnexpectedCharacter {
                text: self.error(),
                character: literal.chars().next().unwrap_or('?'),
                position: start,
            })?;
        if !scale.is_finite() {
            return Err(UnitError::NonFiniteScale {
                text: self.error(),
                position: start,
            });
        }
        Ok(Piece {
            scale,
            dimension: Dimension::dimensionless(),
            symbol: literal.to_string(),
            start,
        })
    }

    fn parse_symbol(&mut self) -> Result<Piece, UnitError> {
        let start = self
            .peek()
            .map_or(self.text.len(), |(position, _)| position);
        let mut end = start;
        while let Some((position, character)) = self.peek() {
            if character.is_alphabetic() {
                self.position += 1;
                end = position + character.len_utf8();
            } else {
                break;
            }
        }
        let symbol = &self.text[start..end];
        let Some((scale, dimension)) = resolve_symbol(symbol) else {
            return Err(UnitError::UnknownUnit {
                text: self.error(),
                symbol: symbol.to_string(),
                position: start,
            });
        };
        Ok(Piece {
            scale,
            dimension,
            symbol: symbol.to_string(),
            start,
        })
    }

    fn parse_superscript(&mut self) -> Result<Rational, UnitError> {
        let position = self
            .peek()
            .map_or(self.text.len(), |(position, _)| position);
        let mut negative = false;
        if let Some((_, '⁻')) = self.peek() {
            negative = true;
            self.position += 1;
        } else if let Some((_, '⁺')) = self.peek() {
            self.position += 1;
        }
        let mut value: i64 = 0;
        let mut digits = 0;
        while let Some((_, character)) = self.peek() {
            let Some(digit) = superscript_digit(character) else {
                break;
            };
            value = value
                .checked_mul(10)
                .and_then(|value| value.checked_add(i64::from(digit)))
                .ok_or(UnitError::Overflow {
                    text: self.error(),
                    position,
                })?;
            digits += 1;
            self.position += 1;
        }
        if digits == 0 {
            return Err(UnitError::UnexpectedCharacter {
                text: self.error(),
                character: self.peek().map_or('?', |(_, character)| character),
                position,
            });
        }
        Rational::new(if negative { -value } else { value }, 1).ok_or(UnitError::Overflow {
            text: self.error(),
            position,
        })
    }

    fn parse_caret_exponent(&mut self, position: usize) -> Result<Rational, UnitError> {
        self.skip_whitespace();
        let mut parenthesized = false;
        if let Some((_, '(')) = self.peek() {
            parenthesized = true;
            self.position += 1;
            self.skip_whitespace();
        }
        let negative = if let Some((_, sign @ ('+' | '-'))) = self.peek() {
            self.position += 1;
            sign == '-'
        } else {
            false
        };
        self.skip_whitespace();
        let numerator = self.parse_integer(position)?;
        self.skip_whitespace();
        let mut lookahead = self.position + 1;
        while matches!(self.chars.get(lookahead), Some((_, character)) if character.is_whitespace())
        {
            lookahead += 1;
        }
        let fraction_follows = matches!(self.peek(), Some((_, '/')))
            && matches!(
                self.chars.get(lookahead),
                Some((_, character))
                    if character.is_ascii_digit() || *character == '+' || *character == '-'
            );
        let denominator = if fraction_follows {
            self.position += 1;
            self.skip_whitespace();
            self.parse_integer(position)?
        } else {
            1
        };
        if parenthesized {
            self.skip_whitespace();
            match self.bump() {
                Some((_, ')')) => {}
                _ => {
                    return Err(UnitError::UnbalancedParenthesis {
                        text: self.error(),
                        position,
                    });
                }
            }
        }
        let signed = if negative { -numerator } else { numerator };
        Rational::new(signed, denominator).ok_or(UnitError::ZeroDivisor {
            text: self.error(),
            position,
        })
    }

    fn parse_integer(&mut self, position: usize) -> Result<i64, UnitError> {
        let mut value: i64 = 0;
        let mut digits = 0;
        while let Some((_, character)) = self.peek() {
            let Some(digit) = character.to_digit(10) else {
                break;
            };
            value = value
                .checked_mul(10)
                .and_then(|value| value.checked_add(i64::from(digit)))
                .ok_or(UnitError::Overflow {
                    text: self.error(),
                    position,
                })?;
            digits += 1;
            self.position += 1;
        }
        if digits == 0 {
            return Err(UnitError::UnexpectedCharacter {
                text: self.error(),
                character: self.peek().map_or('?', |(_, character)| character),
                position,
            });
        }
        Ok(value)
    }
}

fn combine_product(left: Piece, right: Piece) -> Option<Piece> {
    let dimension = left.dimension.mul(&right.dimension)?;
    Some(Piece {
        scale: checked_scale(left.scale * right.scale)?,
        dimension,
        symbol: format!("{}·{}", left.wrapped(), right.wrapped()),
        start: left.start,
    })
}

fn combine_quotient(
    left: Piece,
    right: Piece,
    text: &str,
    position: usize,
) -> Result<Piece, UnitError> {
    if right.scale == 0.0 {
        return Err(UnitError::ZeroDivisor {
            text: text.to_string(),
            position,
        });
    }
    let dimension = left
        .dimension
        .div(&right.dimension)
        .ok_or(UnitError::Overflow {
            text: text.to_string(),
            position,
        })?;
    Ok(Piece {
        scale: checked_scale(left.scale / right.scale).ok_or(UnitError::Overflow {
            text: text.to_string(),
            position,
        })?,
        dimension,
        symbol: format!("{}/{}", left.wrapped(), right.wrapped()),
        start: left.start,
    })
}

fn apply_exponent(
    piece: Piece,
    exponent: Rational,
    text: &str,
    position: usize,
) -> Result<Piece, UnitError> {
    let dimension = piece.dimension.pow(exponent).ok_or(UnitError::Overflow {
        text: text.to_string(),
        position,
    })?;
    let scale = piece.scale.powf(exponent.to_f64());
    if !scale.is_finite() {
        return Err(UnitError::NonFiniteScale {
            text: text.to_string(),
            position,
        });
    }
    if scale == 0.0 {
        return Err(UnitError::Overflow {
            text: text.to_string(),
            position,
        });
    }
    let base = piece.wrapped();
    Ok(Piece {
        scale,
        dimension,
        symbol: format!("{base}{}", exponent_suffix(exponent)),
        start: piece.start,
    })
}

/// Parses an SI unit expression into a [`Unit`].
///
/// The grammar accepts:
///
/// - SI prefixes, including ASCII `u` for micro (`mm`, `cm`, `km`, `um`,
///   `ms`, `kPa`, `MHz`, ...);
/// - base and derived symbols (`m`, `kg`, `s`, `A`, `K`, `mol`, `cd`, `N`,
///   `Pa`, `J`, `W`, `Hz`, `rad`, `L`, ...);
/// - multiplication with `*`, `·` or `×`, division with `/`;
/// - superscript exponents (`m²`, `s⁻¹`) and caret exponents (`m^2`,
///   `m^-1`, `m^(1/2)`);
/// - grouping parentheses (`J/(kg*K)`) and bare numeric factors (`1/s`).
///
/// Errors are values ([`UnitError`]) carrying the expression and a byte
/// offset; parsing never panics.
///
/// ```
/// use physis_core::parse_unit;
///
/// let pressure = parse_unit("Pa").unwrap();
/// assert_eq!(pressure.dimension(), parse_unit("kg/(m*s²)").unwrap().dimension());
/// assert_eq!(parse_unit("mm").unwrap().scale(), 1e-3);
/// assert!(parse_unit("kg/").is_err());
/// assert_eq!(parse_unit("kg/").unwrap_err().position(), 3);
/// ```
pub fn parse_unit(source: &str) -> Result<Unit, UnitError> {
    Parser::new(source).parse()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::{Unit, parse_unit};
    use crate::dimension::{Base, Dimension, RatioKind, Rational};

    fn dimension(source: &str) -> Dimension {
        *parse_unit(source).unwrap().dimension()
    }

    #[test]
    fn accessors_round_trip() {
        let dimension = Dimension::base(Base::Length)
            .pow(Rational::integer(3))
            .unwrap();
        let unit = Unit::new("m³", 1.0, dimension);
        assert_eq!(unit.symbol(), "m³");
        assert_eq!(unit.scale(), 1.0);
        assert_eq!(unit.dimension(), &dimension);
        assert!(unit.compatible(&parse_unit("L").unwrap()));
        assert!(!unit.compatible(&parse_unit("m").unwrap()));
    }

    #[test]
    fn pascal_expands_to_base_units() {
        assert_eq!(dimension("Pa"), dimension("kg/(m*s²)"));
        assert_eq!(dimension("Pa"), dimension("kg·m^-1·s^-2"));
        assert_eq!(dimension("Pa"), dimension("N/m²"));
    }

    #[test]
    fn joule_aliases_unify() {
        assert_eq!(dimension("J"), dimension("N*m"));
        assert_eq!(dimension("J"), dimension("kg*m²/s²"));
        assert_eq!(dimension("J"), dimension("W*s"));
    }

    #[test]
    fn thermal_conductivity_dimension() {
        assert_eq!(dimension("W/(m*K)"), dimension("kg*m/(s³*K)"));
        assert_eq!(dimension("W/(m*K)"), dimension("J/(m*s*K)"));
    }

    #[test]
    fn millimetre_has_prefix_scale_and_length_dimension() {
        let millimetre = parse_unit("mm").unwrap();
        assert_eq!(millimetre.scale(), 1e-3);
        assert_eq!(millimetre.dimension(), &Dimension::base(Base::Length));
        let micrometre = parse_unit("µm").unwrap();
        assert_eq!(micrometre.scale(), millimetre.scale() / 1000.0);
        assert_eq!(micrometre.dimension(), millimetre.dimension());
        assert_eq!(parse_unit("um").unwrap().scale(), micrometre.scale());
    }

    #[test]
    fn length_prefixes_scale_correctly() {
        let metre = parse_unit("m").unwrap();
        let kilometre = parse_unit("km").unwrap();
        assert_eq!(kilometre.scale() / metre.scale(), 1000.0);
        assert_eq!(parse_unit("cm").unwrap().scale(), 1e-2);
        assert_eq!(parse_unit("nm").unwrap().scale(), 1e-9);
        assert_eq!(parse_unit("Mm").unwrap().scale(), 1e6);
    }

    #[test]
    fn time_prefixes_scale_correctly() {
        assert_eq!(parse_unit("ms").unwrap().scale(), 1e-3);
        assert_eq!(parse_unit("µs").unwrap().scale(), 1e-6);
        assert_eq!(parse_unit("ks").unwrap().scale(), 1e3);
        assert_eq!(
            parse_unit("ms").unwrap().dimension(),
            &Dimension::base(Base::Time)
        );
    }

    #[test]
    fn superscript_exponents() {
        assert_eq!(dimension("m²"), dimension("m^2"));
        assert_eq!(dimension("m³"), dimension("m*m*m"));
        assert_eq!(dimension("s⁻¹"), dimension("1/s"));
        assert_eq!(dimension("m⁻³"), dimension("1/m³"));
        assert_eq!(parse_unit("m²").unwrap().symbol(), "m²");
    }

    #[test]
    fn caret_exponents() {
        assert_eq!(dimension("m^2"), dimension("m²"));
        assert_eq!(dimension("m^-1"), dimension("1/m"));
        assert_eq!(dimension("m^10"), dimension("m²*m²*m²*m²*m²"));
        assert_eq!(
            parse_unit("m^(1/2)")
                .unwrap()
                .dimension()
                .exponent_of(Base::Length),
            Rational::new(1, 2).unwrap()
        );
        assert_eq!(parse_unit("m^(1/2)").unwrap().scale(), 1.0);
    }

    #[test]
    fn multiplication_and_division_chains() {
        assert_eq!(dimension("kg*m²/s²"), dimension("J"));
        assert_eq!(dimension("kg*m^2/s^2"), dimension("J"));
        assert_eq!(dimension("kg·m·s^-2"), dimension("N"));
        assert_eq!(dimension("m/s*s"), dimension("m"));
        assert_eq!(dimension("m/s/s"), dimension("m/s²"));
    }

    #[test]
    fn inverse_units() {
        assert_eq!(dimension("1/s"), dimension("Hz"));
        assert_eq!(dimension("1/s"), dimension("s^-1"));
        assert_eq!(
            dimension("1/K"),
            Dimension::base(Base::Temperature)
                .pow(Rational::integer(-1))
                .unwrap()
        );
        assert_eq!(parse_unit("1/s").unwrap().scale(), 1.0);
    }

    #[test]
    fn parenthesised_expressions() {
        assert_eq!(dimension("J/(kg*K)"), dimension("m²/(s²*K)"));
        assert_eq!(dimension("kg/(m*s²)"), dimension("Pa"));
        assert_eq!(dimension("(kg*m)/(s²)"), dimension("N"));
    }

    #[test]
    fn blueprint_units_all_parse() {
        for source in [
            "N",
            "Pa",
            "J",
            "W",
            "K",
            "rad",
            "mol/L",
            "kg/m³",
            "J/(kg*K)",
            "W/(m*K)",
            "N/m³",
            "1/K",
            "Pa*s",
            "m/s",
            "mm/s",
            "1/s",
            "K/m",
            "mol/(m³*s)",
            "mol/m³",
            "kg*m²/s²",
            "m^2",
            "m²",
            "s⁻¹",
            "kg/(m*s²)",
            "1/(m*s)",
        ] {
            let unit = parse_unit(source).unwrap_or_else(|error| panic!("{source}: {error}"));
            assert!(!unit.symbol().is_empty());
            assert!(unit.scale().is_finite() && unit.scale() != 0.0);
        }
    }

    #[test]
    fn blueprint_quantities_have_expected_dimensions() {
        assert_eq!(dimension("Pa*s"), dimension("kg/(m*s)"));
        assert_eq!(dimension("m/s"), dimension("m*s^-1"));
        assert_eq!(dimension("K/m"), dimension("K*m^-1"));
        assert_eq!(dimension("N/m³"), dimension("kg/(m²*s²)"));
        assert_eq!(dimension("mol/(m³*s)"), dimension("mol*m^-3*s^-1"));
        assert_eq!(dimension("mol/L"), dimension("mol/m³"));
    }

    #[test]
    fn radians_and_steradians_are_angle_kind() {
        let rad = parse_unit("rad").unwrap();
        let sr = parse_unit("sr").unwrap();
        assert!(rad.is_dimensionless());
        assert_eq!(rad.dimension().kind(), RatioKind::Angle);
        assert_eq!(rad.dimension(), sr.dimension());
        assert_ne!(rad.dimension(), &Dimension::dimensionless());
        assert!(!rad.compatible(&parse_unit("1").unwrap()));
        assert_eq!(rad.conversion_factor(&parse_unit("1").unwrap()), None);

        let deg = parse_unit("deg").unwrap();
        assert_eq!(deg.dimension(), rad.dimension());
        assert_eq!(180.0 * deg.scale(), PI);
        assert!(parse_unit("kdeg").is_err());

        assert_eq!(dimension("2*rad"), dimension("rad"));
        assert_eq!(dimension("rad/s"), dimension("1/s"));
        assert_eq!(dimension("rad*rad"), Dimension::dimensionless());
        assert_eq!(dimension("rad/rad"), Dimension::dimensionless());
        assert_eq!(dimension(&dimension("rad").to_string()), dimension("rad"));
    }

    #[test]
    fn kilogram_ratio_is_exact_and_gram_works() {
        assert_eq!(parse_unit("kg").unwrap().scale(), 1.0);
        assert_eq!(parse_unit("g").unwrap().scale(), 1e-3);
        assert_eq!(parse_unit("mg").unwrap().scale(), 1e-6);
    }

    #[test]
    fn numeric_factors() {
        assert_eq!(parse_unit("1000*m").unwrap().scale(), 1000.0);
        assert_eq!(parse_unit("1e-3*m").unwrap().scale(), 1e-3);
        assert_eq!(parse_unit("1/s").unwrap().scale(), 1.0);
        assert_eq!(dimension("1000*m"), dimension("m"));
    }

    #[test]
    fn rejects_unrepresentable_unit_scales() {
        for text in [
            "1e999",
            "1e-999",
            "1e308*km",
            "1e-308/km^10",
            "mm^200",
            "km^200",
        ] {
            assert!(parse_unit(text).is_err(), "{text}");
        }
        let large = parse_unit("1e308").unwrap();
        let small = parse_unit("1e-308").unwrap();
        assert!(large.mul(&large).is_none());
        assert!(large.div(&small).is_none());
        assert!(small.pow(Rational::integer(2)).is_none());
    }

    #[test]
    fn whitespace_is_ignored() {
        assert_eq!(dimension(" kg / ( m * s² ) "), dimension("Pa"));
        assert_eq!(dimension("kg · m"), dimension("kg*m"));
    }

    #[test]
    fn missing_factor_is_an_error_with_offset() {
        let error = parse_unit("kg/").unwrap_err();
        assert_eq!(error.position(), 3);
        assert_eq!(error.text(), "kg/");

        let error = parse_unit("").unwrap_err();
        assert!(matches!(error, super::UnitError::Empty { .. }));

        let error = parse_unit("   ").unwrap_err();
        assert!(matches!(error, super::UnitError::Empty { .. }));
    }

    #[test]
    fn unbalanced_parentheses_are_errors() {
        let error = parse_unit("(m").unwrap_err();
        assert_eq!(error.position(), 0);
        assert!(matches!(
            error,
            super::UnitError::UnbalancedParenthesis { .. }
        ));

        let error = parse_unit("m)").unwrap_err();
        assert_eq!(error.position(), 1);

        let error = parse_unit("(m*s").unwrap_err();
        assert_eq!(error.position(), 0);
    }

    #[test]
    fn unknown_and_unexpected_characters_carry_offsets() {
        let error = parse_unit("furlong").unwrap_err();
        assert_eq!(error.position(), 0);
        assert!(matches!(error, super::UnitError::UnknownUnit { .. }));

        let error = parse_unit("m%").unwrap_err();
        assert_eq!(error.position(), 1);
        assert!(matches!(
            error,
            super::UnitError::UnexpectedCharacter { .. }
        ));
    }

    #[test]
    fn offsets_are_byte_offsets_for_multibyte_input() {
        let error = parse_unit("m·x").unwrap_err();
        assert_eq!(error.position(), 3);
        assert!(matches!(error, super::UnitError::UnknownUnit { .. }));
    }

    #[test]
    fn division_by_zero_is_an_error() {
        let error = parse_unit("m/0").unwrap_err();
        assert_eq!(error.position(), 1);
        assert!(matches!(error, super::UnitError::ZeroDivisor { .. }));
        assert!(parse_unit("m^(1/0)").is_err());
    }

    #[test]
    fn errors_display_their_text_and_offset() {
        let message = parse_unit("kg/").unwrap_err().to_string();
        assert!(message.contains("kg/"));
        assert!(message.contains('3'));
    }

    #[test]
    fn unit_display_round_trips_through_parser() {
        for source in ["Pa", "J/(kg*K)", "kg*m²/s²", "1/s", "mol/(m³*s)"] {
            let unit = parse_unit(source).unwrap();
            let reparsed = parse_unit(&unit.to_string()).unwrap();
            assert_eq!(reparsed.dimension(), unit.dimension(), "{source}");
            assert_eq!(reparsed.scale(), unit.scale(), "{source}");
        }
    }

    #[test]
    fn dimension_display_round_trips_through_parser() {
        for source in ["N", "Pa", "J", "W", "mol/(m³*s)", "1/s"] {
            let parsed = dimension(source);
            let rendered = parsed.to_string();
            assert_eq!(dimension(&rendered), parsed, "{rendered}");
        }
    }

    #[test]
    fn unit_products_quotients_and_powers() {
        let metre = parse_unit("m").unwrap();
        let second = parse_unit("s").unwrap();
        let velocity = metre.div(&second).unwrap();
        assert_eq!(velocity.dimension(), &dimension("m/s"));
        assert_eq!(velocity.scale(), 1.0);
        assert_eq!(velocity.symbol(), "m/s");

        let kilometre = parse_unit("km").unwrap();
        let per_hour_like = kilometre.div(&second).unwrap();
        assert_eq!(per_hour_like.scale(), 1000.0);

        let square = velocity.pow(Rational::integer(2)).unwrap();
        assert_eq!(square.dimension(), &dimension("m²/s²"));

        let root = square.pow(Rational::new(1, 2).unwrap()).unwrap();
        assert_eq!(root.dimension(), velocity.dimension());

        assert_eq!(Unit::dimensionless().to_string(), "1");
        assert_eq!(
            metre.conversion_factor(&parse_unit("cm").unwrap()),
            Some(100.0)
        );
        assert_eq!(metre.conversion_factor(&second), None);
    }

    #[test]
    fn derived_symbols_have_documented_scales() {
        assert_eq!(parse_unit("L").unwrap().scale(), 1e-3);
        assert_eq!(parse_unit("Hz").unwrap().scale(), 1.0);
        assert_eq!(parse_unit("kPa").unwrap().scale(), 1e3);
        assert_eq!(parse_unit("kPa").unwrap().dimension(), &dimension("Pa"));
        assert_eq!(parse_unit("mN").unwrap().scale(), 1e-3);
        assert_eq!(parse_unit("GW").unwrap().scale(), 1e9);
    }

    #[test]
    fn wrap_symbol_checks_matching_outer_parentheses() {
        assert_eq!(super::wrap_symbol("(m)/(s)"), "((m)/(s))");
        assert_eq!(super::wrap_symbol("(m·s)"), "(m·s)");
        assert_eq!(super::wrap_symbol("((m)/(s))"), "((m)/(s))");
    }
}
