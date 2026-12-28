//! The geometry table: which spatial dimension a domain type or body shape
//! denotes, and the axis-aligned box a domain declares.
//!
//! The parser treats a type name as opaque text, so the names that carry
//! geometry live here. A `box:` attribute is a tuple of ranges, one per space
//! dimension: two for a 2D domain, three for a 3D one. [`parse_box`] turns it
//! into an SI box and reports the arity or unit mistake when it is malformed.

use physis_core::{Base, Dimension, Unit, parse_unit};
use physis_syntax::ast::{Argument, BinOp, Binding, Body, Domain, Expr, ExprKind, Member, UnaryOp};

/// The spatial dimension a geometry type denotes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Space {
    /// Two coordinates, as in `Volume2D<m>` or `Circle2D(...)`.
    Plane,
    /// Three coordinates, as in `Volume3D<m>` or `Sphere3D(...)`.
    Volume,
}

impl Space {
    /// How many components a box or a position in this space has.
    pub(crate) const fn components(self) -> usize {
        match self {
            Space::Plane => 2,
            Space::Volume => 3,
        }
    }

    /// The name used in diagnostics.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Space::Plane => "2D",
            Space::Volume => "3D",
        }
    }
}

/// The space a domain type name denotes, or `None` for an unknown name.
pub(crate) fn domain_space(name: &str) -> Option<Space> {
    match name {
        "Volume2D" | "SoftVolume2D" | "TubeNetwork2D" => Some(Space::Plane),
        "Volume3D" | "SoftVolume3D" | "TubeNetwork3D" => Some(Space::Volume),
        _ => None,
    }
}

/// The space a body shape name denotes, or `None` for an unknown name.
pub(crate) fn shape_space(name: &str) -> Option<Space> {
    match name {
        "Circle2D" | "Box2D" => Some(Space::Plane),
        "Sphere3D" | "Box3D" => Some(Space::Volume),
        _ => None,
    }
}

/// A domain's axis-aligned box, in SI base units.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DomainBox {
    /// The space the box lives in.
    pub(crate) space: Space,
    /// The dimension its coordinates carry.
    pub(crate) dimension: Dimension,
    /// Lower corners, one per axis.
    pub(crate) lo: Vec<f64>,
    /// Upper corners, one per axis.
    pub(crate) hi: Vec<f64>,
}

impl DomainBox {
    /// Whether `center ± radius` stays inside the box on every axis.
    pub(crate) fn contains_sphere(&self, center: &[f64], radius: f64) -> bool {
        const TOLERANCE: f64 = 1e-9;
        self.lo
            .iter()
            .zip(&self.hi)
            .zip(center)
            .all(|((lo, hi), center)| {
                center - radius >= lo - TOLERANCE && center + radius <= hi + TOLERANCE
            })
    }

    /// Whether an axis-aligned box centred at `center` with `half_extents`
    /// stays inside this box on every axis.
    pub(crate) fn contains_box(&self, center: &[f64], half_extents: &[f64]) -> bool {
        const TOLERANCE: f64 = 1e-9;
        self.lo
            .iter()
            .zip(&self.hi)
            .zip(center)
            .zip(half_extents)
            .all(|(((lo, hi), center), half)| {
                center - half >= lo - TOLERANCE && center + half <= hi + TOLERANCE
            })
    }
}

/// Why a `box:` attribute does not describe a valid box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BoxError {
    /// The box has the wrong number of components for its space.
    Arity {
        /// How many components the space needs.
        expected: usize,
        /// How many the attribute has.
        found: usize,
    },
    /// A component is not a `lo..hi` range of numbers.
    NotRange,
    /// Two components, or the two ends of one component, disagree.
    DimensionMismatch(Box<DimensionConflict>),
    /// A component carries a unit the unit parser does not know.
    UnknownUnit(String),
}

/// The two dimensions a box component (or two ranges) disagreed on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DimensionConflict {
    /// The dimension found first.
    pub(crate) left: Dimension,
    /// The dimension that disagreed with it.
    pub(crate) right: Dimension,
}

impl DimensionConflict {
    fn new(left: Dimension, right: Dimension) -> Box<DimensionConflict> {
        Box::new(DimensionConflict { left, right })
    }
}

/// The `box` attribute of a domain, if any.
pub(crate) fn box_attribute(domain: &Domain) -> Option<&Expr> {
    domain
        .attributes
        .iter()
        .find(|attribute| attribute.name == "box")
        .map(|attribute| &attribute.value)
}

/// Returns the finite, increasing bounds of each axis in metres for a
/// length-valued domain. Bare numbers inherit the domain's coordinate unit.
/// Missing, repeated or malformed boxes and unrepresentable extents have
/// no valid numerical bounds.
pub fn domain_bounds_si(domain: &Domain) -> Option<Vec<(f64, f64)>> {
    let space = domain_space(&domain.ty.name)?;
    let unit = coordinate_unit(domain);
    if !is_length(unit.dimension()) {
        return None;
    }
    let mut boxes = domain.attributes.iter().filter(|a| a.name == "box");
    let bounds = parse_box(&boxes.next()?.value, space, &unit).ok()?;
    if boxes.next().is_some() || bounds.dimension != *unit.dimension() {
        return None;
    }
    bounds
        .lo
        .into_iter()
        .zip(bounds.hi)
        .map(|(low, high)| (low < high && (high - low).is_finite()).then_some((low, high)))
        .collect()
}

/// The coordinate unit of a domain, from its type argument.
///
/// An absent or unparseable argument falls back to dimensionless, which leaves
/// unitless box numbers in SI base units.
pub(crate) fn coordinate_unit(domain: &Domain) -> Unit {
    domain
        .ty
        .arg
        .as_deref()
        .and_then(|text| parse_unit(text).ok())
        .unwrap_or_else(Unit::dimensionless)
}

/// Reads a `box:` value as a box in `space`.
///
/// Unitless endpoints take the domain's coordinate unit, so `(0..2, 0..2)` in
/// a `Volume2D<m>` domain is a two-metre square. Every endpoint in the box must
/// carry the same dimension.
pub(crate) fn parse_box(
    value: &Expr,
    space: Space,
    coordinate: &Unit,
) -> Result<DomainBox, BoxError> {
    let items = match &value.kind {
        ExprKind::Tuple(items) => items.iter().collect::<Vec<_>>(),
        _ => vec![value],
    };
    let expected = space.components();
    if items.len() != expected {
        return Err(BoxError::Arity {
            expected,
            found: items.len(),
        });
    }

    let mut dimension = None;
    let mut lo = Vec::with_capacity(expected);
    let mut hi = Vec::with_capacity(expected);
    for item in items {
        let ExprKind::Binary {
            op: BinOp::Range,
            lhs,
            rhs,
        } = &item.kind
        else {
            return Err(BoxError::NotRange);
        };
        let (left_dimension, left) = endpoint(lhs, coordinate)?;
        let (right_dimension, right) = endpoint(rhs, coordinate)?;
        if left_dimension != right_dimension {
            return Err(BoxError::DimensionMismatch(DimensionConflict::new(
                left_dimension,
                right_dimension,
            )));
        }
        match dimension {
            Some(found) if found != left_dimension => {
                return Err(BoxError::DimensionMismatch(DimensionConflict::new(
                    found,
                    left_dimension,
                )));
            }
            _ => dimension = Some(left_dimension),
        }
        lo.push(left);
        hi.push(right);
    }

    Ok(DomainBox {
        space,
        dimension: dimension.unwrap_or_else(Dimension::dimensionless),
        lo,
        hi,
    })
}

/// One endpoint of one box range, with the dimension it carries.
fn endpoint(expr: &Expr, coordinate: &Unit) -> Result<(Dimension, f64), BoxError> {
    match &expr.kind {
        ExprKind::Number(text) => Ok((*coordinate.dimension(), number(text)? * coordinate.scale())),
        ExprKind::Quantity { value, unit } => {
            let unit =
                parse_unit(&unit.text).map_err(|_| BoxError::UnknownUnit(unit.text.clone()))?;
            let value = numeric_value(value).ok_or(BoxError::NotRange)?;
            Ok((*unit.dimension(), value * unit.scale()))
        }
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => {
            let (dimension, value) = endpoint(expr, coordinate)?;
            Ok((dimension, -value))
        }
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => endpoint(expr, coordinate),
        _ => Err(BoxError::NotRange),
    }
}

/// The shape call of a body, as `(name, arguments)`.
pub(crate) fn body_shape(body: &Body) -> Option<(&str, &[Argument])> {
    let ExprKind::Call { callee, args } = &body_property(body, "shape")?.kind else {
        return None;
    };
    let ExprKind::Ident(name) = &callee.kind else {
        return None;
    };
    Some((name.as_str(), args.as_slice()))
}

/// The value of one named property in a body block.
pub(crate) fn body_property<'a>(body: &'a Body, name: &str) -> Option<&'a Expr> {
    body.entries.iter().find_map(|entry| match entry {
        Member::Property(Binding {
            name: found, value, ..
        }) if found == name => Some(value),
        _ => None,
    })
}

/// The value of one named call argument.
pub(crate) fn named_argument<'a>(args: &'a [Argument], name: &str) -> Option<&'a Expr> {
    args.iter().find_map(|argument| match argument {
        Argument::Named { name: found, value } if found == name => Some(value),
        _ => None,
    })
}

/// A scalar length in metres.
pub(crate) fn length_value(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Quantity { value, unit } => {
            let unit = parse_unit(&unit.text).ok()?;
            if !is_length(unit.dimension()) {
                return None;
            }
            let value = numeric_value(value)?;
            Some(value * unit.scale())
        }
        _ => None,
    }
}

/// A position vector in metres.
pub(crate) fn length_components(expr: &Expr) -> Option<Vec<f64>> {
    match &expr.kind {
        ExprKind::Quantity { value, unit } if matches!(&value.kind, ExprKind::Tuple(_)) => {
            let ExprKind::Tuple(items) = &value.kind else {
                return None;
            };
            let unit = parse_unit(&unit.text).ok()?;
            if !is_length(unit.dimension()) {
                return None;
            }
            components(items, unit.scale())
        }
        ExprKind::Tuple(items) => components(items, 1.0),
        _ => None,
    }
}

fn components(items: &[Expr], scale: f64) -> Option<Vec<f64>> {
    items
        .iter()
        .map(|item| numeric_value(item).map(|value| value * scale))
        .collect()
}

fn is_length(dimension: &Dimension) -> bool {
    *dimension == Dimension::base(Base::Length)
}

fn number(text: &str) -> Result<f64, BoxError> {
    text.parse::<f64>().map_err(|_| BoxError::NotRange)
}

fn numeric_value(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse().ok(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => numeric_value(expr).map(|value| -value),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => numeric_value(expr),
        _ => None,
    }
}
