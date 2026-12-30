//! Frame, form and conservation-structure analysis over a [`Term`].

use physis_core::{Base, Dimension};

use crate::Diagnostic;
use crate::calculus::diagnostic;
use crate::calculus::term::{
    Form, Frame, Shape, Term, TermKind, cross_shape, curl_shape, divergence_shape, dot_shape,
    gradient_shape, index_shape, integral_shape, magnitude_shape, material_derivative_shape,
    modulo_shape, partial_shape, power_shape, product_shape, quotient_shape, sum_shape,
    transpose_shape,
};

/// One divergence subterm of a conservation law, with the dimensions a
/// boundary-flux claim has to match.
#[derive(Debug, Clone, PartialEq)]
pub struct DivergenceForm {
    /// The divergence subterm, for example `∇·σ` or `∇·(m.k * ∇T)`.
    pub term: Term,
    /// The dimension of the divergence itself (a rate per volume).
    pub dimension: Dimension,
    /// The dimension of the flux inside the divergence (`dimension * m`), which
    /// is what a `conserves` clause claims crosses a face.
    pub flux_dimension: Dimension,
}

impl DivergenceForm {
    /// The flux carried by the divergence, `term / m`.
    pub fn flux_dimension(&self) -> Dimension {
        self.flux_dimension
    }
}

/// Every divergence subterm of `term`, outermost first.
///
/// For the momentum balance `ρ(∂v/∂t + (v·∇)v) == ∇·σ + f` this finds `∇·σ`
/// and reports its dimension (`Pa/m`, i.e. `kg/(m²·s²)`); for the thermal laws
/// it finds `∇·(m.k * ∇T)` with dimension `W/m³`. Those are exactly the terms a
/// `conserves` verification has to accept as boundary flux.
pub fn divergence_form(term: &Term) -> Vec<DivergenceForm> {
    let mut found = Vec::new();
    collect_divergences(term, &mut found);
    found
}

fn collect_divergences(term: &Term, out: &mut Vec<DivergenceForm>) {
    if matches!(term.kind(), TermKind::Divergence(_)) {
        let dimension = term.dimension();
        let flux_dimension = dimension
            .mul(&Dimension::base(Base::Length))
            .unwrap_or(dimension);
        out.push(DivergenceForm {
            term: term.clone(),
            dimension,
            flux_dimension,
        });
    }
    for child in term.kind().children() {
        collect_divergences(child, out);
    }
}

/// The frames a term mentions, plus whether a diagnostic was already reported
/// inside it.
#[derive(Debug, Clone, Copy, Default)]
struct Frames {
    eulerian: bool,
    lagrangian: bool,
    reported: bool,
}

impl Frames {
    fn from_frame(frame: Option<Frame>) -> Frames {
        match frame {
            Some(Frame::Eulerian) => Frames {
                eulerian: true,
                ..Frames::default()
            },
            Some(Frame::Lagrangian) => Frames {
                lagrangian: true,
                ..Frames::default()
            },
            None => Frames::default(),
        }
    }

    fn merge(self, other: Frames) -> Frames {
        Frames {
            eulerian: self.eulerian || other.eulerian,
            lagrangian: self.lagrangian || other.lagrangian,
            reported: self.reported || other.reported,
        }
    }

    fn mixed(self) -> bool {
        self.eulerian && self.lagrangian
    }
}

/// Checks the reference frames used by `term`.
///
/// Reports
///
/// - `∂/∂t` applied to a Lagrangian quantity;
/// - `D/Dt` applied to a Eulerian quantity;
/// - a frame conversion that is a no-op or has no source frame;
/// - one term that combines Eulerian and Lagrangian quantities without an
///   explicit conversion.
pub fn check_frames(term: &Term) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let frames = walk_frames(term, &mut diagnostics);
    if frames.mixed() && !frames.reported {
        diagnostics.push(mixing_diagnostic());
    }
    diagnostics
}

/// Checks the frames of both sides of one balance equation, including a
/// Eulerian/Lagrangian mix that only appears across the `==`.
pub fn check_equation(lhs: &Term, rhs: &Term) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let left = walk_frames(lhs, &mut diagnostics);
    let right = walk_frames(rhs, &mut diagnostics);
    if left.mixed() || right.mixed() {
        return diagnostics;
    }
    if left.merge(right).mixed() {
        diagnostics.push(mixing_diagnostic());
    }
    diagnostics
}

fn mixing_diagnostic() -> Diagnostic {
    diagnostic(
        "term mixes Eulerian and Lagrangian quantities; separate them or make the conversion explicit with eulerian(…), lagrangian(…) or a material derivative D/Dt",
    )
}

fn walk_frames(term: &Term, diagnostics: &mut Vec<Diagnostic>) -> Frames {
    match term.kind() {
        TermKind::Constant(_) | TermKind::Vector(..) | TermKind::Zero | TermKind::GradOp => {
            Frames::default()
        }
        TermKind::Symbol(_) => Frames::from_frame(term.frame()),
        TermKind::Neg(inner)
        | TermKind::Gradient(inner)
        | TermKind::Divergence(inner)
        | TermKind::Curl(inner)
        | TermKind::Transpose(inner)
        | TermKind::Magnitude(inner)
        | TermKind::Power(inner, _) => walk_frames(inner.as_ref(), diagnostics),
        TermKind::Restrict { expr, .. } => walk_frames(expr.as_ref(), diagnostics),
        TermKind::Integral { integrand, .. } => walk_frames(integrand.as_ref(), diagnostics),
        TermKind::Sum(terms) | TermKind::Product(terms) | TermKind::Apply { args: terms, .. } => {
            combine_frames(terms.iter(), diagnostics)
        }
        TermKind::Quotient(lhs, rhs)
        | TermKind::Modulo(lhs, rhs)
        | TermKind::Dot(lhs, rhs)
        | TermKind::Cross(lhs, rhs) => {
            combine_frames([lhs.as_ref(), rhs.as_ref()].into_iter(), diagnostics)
        }
        TermKind::Index { base, index } => {
            combine_frames([base.as_ref(), index.as_ref()].into_iter(), diagnostics)
        }
        TermKind::Partial { var, expr } => {
            let inner = walk_frames(expr.as_ref(), diagnostics);
            if var == "t" && inner.lagrangian {
                diagnostics.push(diagnostic(format!(
                    "∂/∂{var} of a Lagrangian quantity: use the material derivative D/Dt"
                )));
                return Frames {
                    reported: true,
                    ..Frames::default()
                };
            }
            inner
        }
        TermKind::MaterialDerivative(expr) => {
            let inner = walk_frames(expr.as_ref(), diagnostics);
            if inner.eulerian {
                diagnostics.push(diagnostic(
                    "D/Dt of a Eulerian quantity: a material derivative follows Lagrangian matter",
                ));
            }
            Frames {
                reported: inner.reported,
                ..Frames::default()
            }
        }
        TermKind::FrameConversion { target, expr } => {
            let inner = walk_frames(expr.as_ref(), diagnostics);
            let converted = Frames::from_frame(Some(*target));
            if inner.reported {
                return Frames {
                    reported: true,
                    ..converted
                };
            }
            match expr.frame() {
                None => {
                    diagnostics.push(diagnostic(format!(
                        "cannot convert a frame-agnostic quantity to the {target} frame: it has no reference frame"
                    )));
                    Frames {
                        reported: true,
                        ..converted
                    }
                }
                Some(source) if source == *target => {
                    diagnostics.push(diagnostic(format!(
                        "no-op frame conversion: the quantity is already {target}"
                    )));
                    Frames {
                        reported: true,
                        ..converted
                    }
                }
                Some(_) => converted,
            }
        }
    }
}

fn combine_frames<'a>(
    children: impl Iterator<Item = &'a Term>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Frames {
    let mut merged = Frames::default();
    for child in children {
        merged = merged.merge(walk_frames(child, diagnostics));
    }
    if merged.mixed() && !merged.reported {
        diagnostics.push(mixing_diagnostic());
        merged.reported = true;
    }
    merged
}

/// Validates every operator/operand pair in `term`.
///
/// [`super::Scope::translate`] only produces form-legal terms, so this pass is
/// for terms assembled through [`Term::from_parts`] or through another
/// producer: it recomputes each node's dimension and form from its children
/// and reports a node whose stored statics disagree with the rule table (for
/// example `grad` of a `Face`).
pub fn check_forms(term: &Term) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let _ = walk_forms(term, &mut diagnostics);
    diagnostics
}

fn walk_forms(term: &Term, diagnostics: &mut Vec<Diagnostic>) -> Option<Shape> {
    let mut shapes = Vec::new();
    for child in term.kind().children() {
        shapes.push(walk_forms(child, diagnostics)?);
    }
    let stored = term.statics().shape();
    let computed = match term.kind() {
        TermKind::Constant(quantity) => Ok(Shape {
            dimension: *quantity.dimension(),
            form: Form::Point,
        }),
        TermKind::Vector(_, unit) => Ok(Shape {
            dimension: *unit.dimension(),
            form: Form::Edge,
        }),
        TermKind::Symbol(_) | TermKind::Zero | TermKind::GradOp => Ok(stored),
        TermKind::Neg(_) | TermKind::Magnitude(_) => {
            Ok(magnitude_or_identity(term.kind(), &shapes))
        }
        TermKind::Sum(_) => fold(shapes, sum_shape),
        TermKind::Product(_) => fold(shapes, product_shape),
        TermKind::Quotient(..) => quotient_shape(shapes[0], shapes[1]),
        TermKind::Modulo(..) => modulo_shape(shapes[0], shapes[1]),
        TermKind::Index { .. } => index_shape(shapes[0], shapes[1]),
        TermKind::Power(_, exponent) => power_shape(shapes[0], *exponent),
        TermKind::Dot(..) => dot_shape(shapes[0], shapes[1]),
        TermKind::Cross(..) => cross_shape(shapes[0], shapes[1]),
        TermKind::Gradient(_) => gradient_shape(shapes[0]),
        TermKind::Divergence(_) => divergence_shape(shapes[0]),
        TermKind::Curl(_) => curl_shape(shapes[0]),
        TermKind::Partial { var, .. } => Ok(partial_shape(shapes[0], var)),
        TermKind::MaterialDerivative(_) => Ok(material_derivative_shape(shapes[0])),
        TermKind::FrameConversion { .. } => Ok(shapes[0]),
        TermKind::Restrict { .. } => Ok(shapes[0]),
        TermKind::Integral { measure, .. } => Ok(integral_shape(shapes[0], measure.as_deref())),
        TermKind::Transpose(_) => transpose_shape(shapes[0]),
        TermKind::Apply { function, args } => match Term::apply(function, args.clone()) {
            Ok(folded) => Ok(folded.statics().shape()),
            Err(error) => Err(error),
        },
    };
    match computed {
        Ok(shape) => {
            if shape != stored {
                diagnostics.push(diagnostic(format!(
                    "inconsistent static type: `{term}` is stored as `{}` but its operands give `{}@{}`",
                    term.statics(),
                    shape.dimension,
                    shape.form
                )));
                None
            } else {
                Some(shape)
            }
        }
        Err(error) => {
            diagnostics.push(error);
            None
        }
    }
}

fn magnitude_or_identity(kind: &TermKind, shapes: &[Shape]) -> Shape {
    match kind {
        TermKind::Magnitude(_) => magnitude_shape(shapes[0]),
        _ => shapes[0],
    }
}

fn fold(
    shapes: Vec<Shape>,
    rule: fn(Shape, Shape) -> Result<Shape, Diagnostic>,
) -> Result<Shape, Diagnostic> {
    let mut iter = shapes.into_iter();
    let Some(first) = iter.next() else {
        return Err(diagnostic("an empty sum or product has no shape"));
    };
    iter.try_fold(first, rule)
}

#[cfg(test)]
mod tests {
    use super::{check_equation, check_forms, check_frames, divergence_form};
    use crate::calculus::term::{Form, Frame, Statics, Term, TermKind};
    use physis_core::{Base, Dimension, parse_unit};

    fn field(name: &str, unit: &str, form: Form, frame: Frame) -> Term {
        Term::symbol(
            name,
            Statics::new(*parse_unit(unit).unwrap().dimension(), form, Some(frame)),
        )
    }

    #[test]
    fn partial_of_a_lagrangian_field_is_reported() {
        let body = field("T_s", "K", Form::Point, Frame::Lagrangian);
        let diagnostics = check_frames(&body.partial("t"));
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].message.contains("Lagrangian"));
    }

    #[test]
    fn material_derivative_of_a_eulerian_field_is_reported() {
        let fluid = field("T", "K", Form::Point, Frame::Eulerian);
        let diagnostics = check_frames(&fluid.material_derivative());
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].message.contains("Eulerian"));
    }

    #[test]
    fn mixing_frames_is_reported_once() {
        let fluid = field("T", "K", Form::Point, Frame::Eulerian);
        let body = field("T_s", "K", Form::Point, Frame::Lagrangian);
        let mixed = fluid.add(body).expect("K + K");
        let diagnostics = check_frames(&mixed);
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].message.contains("mixes"));
    }

    #[test]
    fn mixing_across_an_equation_is_reported() {
        let fluid = field("T", "K", Form::Point, Frame::Eulerian);
        let body = field("T_s", "K", Form::Point, Frame::Lagrangian);
        assert_eq!(check_equation(&fluid, &body).len(), 1);
    }

    #[test]
    fn explicit_material_derivative_permits_a_composition() {
        let fluid = field("v", "m/s", Form::Edge, Frame::Eulerian);
        let body = field("T_s", "K", Form::Point, Frame::Lagrangian);
        let converted = body.material_derivative();
        assert!(check_frames(&converted).is_empty());
        assert!(check_frames(&fluid.magnitude()).is_empty());
    }

    #[test]
    fn frame_conversion_retags_a_field() {
        let body = field("T_s", "K", Form::Point, Frame::Lagrangian);
        let dimension = body.dimension();
        let form = body.form();
        let converted = body.convert_frame(Frame::Eulerian);
        assert_eq!(converted.frame(), Some(Frame::Eulerian));
        assert_eq!(converted.dimension(), dimension);
        assert_eq!(converted.form(), form);
        assert!(check_frames(&converted).is_empty());
        assert!(check_frames(&converted.partial("t")).is_empty());

        let fluid = field("T", "K", Form::Point, Frame::Eulerian);
        let converted = fluid.convert_frame(Frame::Lagrangian);
        assert_eq!(converted.frame(), Some(Frame::Lagrangian));
        assert!(check_frames(&converted).is_empty());
        assert!(check_frames(&converted.material_derivative()).is_empty());
    }

    #[test]
    fn no_op_frame_conversion_is_reported() {
        let fluid = field("T", "K", Form::Point, Frame::Eulerian);
        let diagnostics = check_frames(&fluid.convert_frame(Frame::Eulerian));
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].message.contains("no-op"));
    }

    #[test]
    fn frame_conversion_of_a_frame_agnostic_quantity_is_reported() {
        let literal = Term::number(300.0);
        let diagnostics = check_frames(&literal.convert_frame(Frame::Eulerian));
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].message.contains("frame-agnostic"));
    }

    #[test]
    fn a_converted_field_still_obeys_derivative_rules() {
        let body = field("T_s", "K", Form::Point, Frame::Lagrangian);
        let eulerian = body.convert_frame(Frame::Eulerian);
        let diagnostics = check_frames(&eulerian.material_derivative());
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].message.contains("Eulerian"));

        let fluid = field("T", "K", Form::Point, Frame::Eulerian);
        let lagrangian = fluid.convert_frame(Frame::Lagrangian);
        let diagnostics = check_frames(&lagrangian.partial("t"));
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].message.contains("Lagrangian"));
    }

    #[test]
    fn legal_terms_pass_the_form_check() {
        let temperature = field("T", "K", Form::Point, Frame::Eulerian);
        let gradient = temperature.grad().expect("grad of a scalar");
        assert!(check_forms(&gradient).is_empty());
        let velocity = field("v", "m/s", Form::Edge, Frame::Eulerian);
        assert!(check_forms(&velocity.curl().expect("curl of a vector")).is_empty());
    }

    #[test]
    fn an_illegal_grad_is_reported() {
        let flux = field("q", "W/m²", Form::Face, Frame::Eulerian);
        let illegal = Term::from_parts(
            TermKind::Gradient(Box::new(flux.clone())),
            Statics::new(*parse_unit("W/m³").unwrap().dimension(), Form::Cell, None),
        );
        let diagnostics = check_forms(&illegal);
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].message.contains("Face"));
    }

    #[test]
    fn divergence_forms_name_their_flux_dimensions() {
        let stress = field("sigma", "Pa", Form::Symmetric2, Frame::Eulerian);
        let divergence = stress.divergence().expect("div of a stress tensor");
        let found = divergence_form(&divergence);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].dimension, *parse_unit("Pa/m").unwrap().dimension());
        assert_eq!(
            found[0].flux_dimension(),
            *parse_unit("Pa").unwrap().dimension()
        );
        assert_eq!(
            found[0].dimension,
            Dimension::dimensionless()
                .mul(&Dimension::base(Base::Mass))
                .unwrap()
                .mul(
                    &Dimension::base(Base::Length)
                        .pow(physis_core::Rational::integer(-2))
                        .unwrap()
                )
                .unwrap()
                .mul(
                    &Dimension::base(Base::Time)
                        .pow(physis_core::Rational::integer(-2))
                        .unwrap()
                )
                .unwrap()
        );
    }

    #[test]
    fn sums_find_each_divergence() {
        let flux = field("q", "W/m²", Form::Face, Frame::Eulerian);
        let first = flux.divergence().expect("div of a flux");
        let second = first.clone();
        let sum = first.add(second).expect("W/m³ + W/m³");
        assert_eq!(divergence_form(&sum).len(), 2);
    }
}
