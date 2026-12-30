//! Typed symbolic terms and the rules that combine their static properties.
//!
//! A [`Term`] is the value level of `physis-syntax`: the same tree, but every
//! node carries the three properties from blueprint section 5.1:
//!
//! - **dimension** — an exact [`Dimension`] over the seven SI base units;
//! - **form** — the discrete exterior-calculus grade ([`Form`]), which decides
//!   which differential operators are legal;
//! - **frame** — [`Frame::Eulerian`] or [`Frame::Lagrangian`], or `None` for
//!   quantities (numeric literals, material constants) that are frame
//!   agnostic.
//!
//! The constructors in this module are the *rule table*: they reject an
//! operand whose form does not fit the operator, so any term produced by them
//! (`grad: 0 → 1`, `curl: 1 → 2`, `div: 1 → 0`, `div: 2 → 3`, …) is
//! topologically well formed. [`Term::from_parts`] is the unchecked escape
//! hatch used to assemble terms that [`super::check_forms`] then validates.
//!
//! ```
//! use physis_core::{Dimension, Base, Unit};
//! use physis_physir::calculus::{Form, Statics, Term};
//!
//! let scalar = Term::symbol("T", Statics::new(Dimension::base(Base::Temperature), Form::Point, None));
//! assert_eq!(scalar.statics().dimension, Dimension::base(Base::Temperature));
//! ```

use std::fmt;

use physis_core::{Base, Dimension, Quantity, Rational, Unit};
use physis_syntax::ast::FieldType;

use crate::Diagnostic;
use crate::calculus::diagnostic;

/// The topological form of a term: a discrete differential form grade, plus
/// the rank-2 symmetric tensor that stress and strain occupy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Form {
    /// 0-form: scalars such as pressure or temperature.
    Point,
    /// 1-form: line quantities such as velocity or electric field.
    Edge,
    /// 2-form: surface quantities such as heat or mass flux.
    Face,
    /// 3-form: volume quantities such as density.
    Cell,
    /// A rank-2 symmetric tensor such as Cauchy stress.
    Symmetric2,
}

impl Form {
    /// The exterior-calculus degree, or `None` for [`Form::Symmetric2`], which
    /// is not a differential form.
    pub const fn degree(self) -> Option<u8> {
        match self {
            Form::Point => Some(0),
            Form::Edge => Some(1),
            Form::Face => Some(2),
            Form::Cell => Some(3),
            Form::Symmetric2 => None,
        }
    }

    /// Resolves a type name (`Scalar`) or a topological marker (`@Cell`) to a
    /// form.
    pub fn from_name(name: &str) -> Option<Form> {
        match name {
            "Node" | "Point" | "Scalar" | "Vertex" => Some(Form::Point),
            "Edge" | "Vector" | "Line" => Some(Form::Edge),
            "Face" | "Flux" => Some(Form::Face),
            "Cell" | "Volume" => Some(Form::Cell),
            "Symmetric2" | "SymTensor" => Some(Form::Symmetric2),
            _ => None,
        }
    }
}

/// Why a field type's name and marker do not resolve to one topological form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldFormError {
    /// Neither the type name nor the marker denotes a known form.
    Unknown {
        /// The type name as written.
        name: String,
        /// The marker as written, without the leading `@`.
        marker: Option<String>,
    },
    /// A known type name and a known marker denote different forms.
    Contradiction {
        /// The type name as written.
        name: String,
        /// The form the type name denotes.
        type_form: Form,
        /// The marker as written, without the leading `@`.
        marker: String,
        /// The form the marker denotes.
        marker_form: Form,
    },
}

/// Resolves a field type's topological form from its marker and type name.
///
/// The marker is the primary topological form: `@Cell` is a 3-form (`Cell`),
/// `@Face` a 2-form (`Face`), `@Edge` a 1-form (`Edge`) and `@Point`,
/// `@Vertex` or `@Node` a 0-form (`Point`). A known type name is cross-checked
/// against the marker, and a contradiction such as `Scalar @Edge` is reported
/// instead of silently picking one side.
///
/// `Scalar @Cell` is the conventional cell-centred scalar and remains a
/// 0-form (`Point`) sampled at cells, so `∇T` and `∇ · (k∇T)` stay legal. An
/// unknown type name falls back to the marker's form, and a known type with an
/// unrecognised marker keeps its type form.
pub fn field_form(ty: &FieldType) -> Result<Form, FieldFormError> {
    let type_form = Form::from_name(&ty.name);
    let marker_form = ty.marker.as_deref().and_then(Form::from_name);
    match (type_form, marker_form) {
        (Some(type_form), Some(marker_form)) => {
            if type_form == marker_form || is_cell_centred_scalar(type_form, marker_form) {
                Ok(type_form)
            } else {
                Err(FieldFormError::Contradiction {
                    name: ty.name.clone(),
                    type_form,
                    marker: ty.marker.clone().unwrap_or_default(),
                    marker_form,
                })
            }
        }
        (Some(type_form), None) => Ok(type_form),
        (None, Some(marker_form)) => Ok(marker_form),
        (None, None) => Err(FieldFormError::Unknown {
            name: ty.name.clone(),
            marker: ty.marker.clone(),
        }),
    }
}

/// The cell-centred scalar convention: a 0-form stored at cells.
fn is_cell_centred_scalar(type_form: Form, marker_form: Form) -> bool {
    type_form == Form::Point && marker_form == Form::Cell
}

impl fmt::Display for Form {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Form::Point => "Point",
            Form::Edge => "Edge",
            Form::Face => "Face",
            Form::Cell => "Cell",
            Form::Symmetric2 => "Symmetric2",
        };
        f.write_str(name)
    }
}

/// The reference frame a term lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Frame {
    /// Space-fixed: derivatives are taken at a fixed position (`∂/∂t`).
    Eulerian,
    /// Matter-following: derivatives are material (`D/Dt`).
    Lagrangian,
}

impl fmt::Display for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Frame::Eulerian => "Eulerian",
            Frame::Lagrangian => "Lagrangian",
        };
        f.write_str(name)
    }
}

impl From<physis_syntax::ast::Frame> for Frame {
    fn from(frame: physis_syntax::ast::Frame) -> Self {
        match frame {
            physis_syntax::ast::Frame::Eulerian => Frame::Eulerian,
            physis_syntax::ast::Frame::Lagrangian => Frame::Lagrangian,
        }
    }
}

/// The dimension-free part of a term's type: what an operator rule needs in
/// order to compute its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) dimension: Dimension,
    pub(crate) form: Form,
}

/// The three static properties carried by every `Term`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Statics {
    /// The exact physical dimension.
    pub dimension: Dimension,
    /// The topological form.
    pub form: Form,
    /// The reference frame, or `None` when the term is frame agnostic (a
    /// numeric literal or a material parameter).
    pub frame: Option<Frame>,
}

impl Statics {
    /// Builds a set of static properties.
    pub fn new(dimension: Dimension, form: Form, frame: Option<Frame>) -> Self {
        Self {
            dimension,
            form,
            frame,
        }
    }

    pub(crate) fn shape(self) -> Shape {
        Shape {
            dimension: self.dimension,
            form: self.form,
        }
    }
}

impl fmt::Display for Statics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.dimension, self.form)
    }
}

/// The kind of a symbolic term.
///
/// Operator nodes keep their operands as children; `Sum` and `Product` are
/// n-ary so that [flattening](super::simplify) has a canonical shape to work
/// with.
#[derive(Debug, Clone, PartialEq)]
pub enum TermKind {
    /// A numeric literal with the unit it was written in.
    Constant(Quantity),
    /// A tuple literal such as `(0, -0.5)<m/s>`; always a vector (`Edge`).
    Vector(Vec<f64>, Unit),
    /// A named quantity: a declared field, a body member or a `let` local.
    Symbol(String),
    /// The typed zero of a form and dimension.
    Zero,
    /// Unary negation `-x`.
    Neg(Box<Term>),
    /// A flattened sum `a + b + c`.
    Sum(Vec<Term>),
    /// A flattened product `a * b * c`.
    Product(Vec<Term>),
    /// A quotient `a / b`.
    Quotient(Box<Term>, Box<Term>),
    /// A remainder `a % b`.
    Modulo(Box<Term>, Box<Term>),
    /// A rational power `a^n`.
    Power(Box<Term>, Rational),
    /// The scalar product `a · b`.
    Dot(Box<Term>, Box<Term>),
    /// The vector product `a × b`.
    Cross(Box<Term>, Box<Term>),
    /// `grad(x)` or `∇x`.
    Gradient(Box<Term>),
    /// `∇ · x`.
    Divergence(Box<Term>),
    /// `∇ × x`.
    Curl(Box<Term>),
    /// A bare nabla, as in the advection operator `(v · ∇)v`.
    GradOp,
    /// A time derivative `∂x/∂t` at fixed position.
    Partial {
        /// The differentiated variable.
        var: String,
        /// The differentiated term.
        expr: Box<Term>,
    },
    /// A material derivative `Dx/Dt` following the matter.
    MaterialDerivative(Box<Term>),
    /// An explicit frame conversion `eulerian(x)` or `lagrangian(x)`.
    FrameConversion {
        /// The target reference frame.
        target: Frame,
        /// The converted term.
        expr: Box<Term>,
    },
    /// The trace `x|_S` of a quantity on a surface.
    Restrict {
        /// The restricted term.
        expr: Box<Term>,
        /// The surface or interface name.
        surface: String,
    },
    /// A surface integral `∫_S x dA`.
    Integral {
        /// The integration surface, when written.
        surface: Option<String>,
        /// The integrand.
        integrand: Box<Term>,
        /// The measure (`dA`, `dV`, …), when written.
        measure: Option<String>,
    },
    /// The transpose `x^T` of a tensor.
    Transpose(Box<Term>),
    /// The magnitude `|x|` of a vector.
    Magnitude(Box<Term>),
    /// One component `x[i]` of a vector.
    Index {
        /// The indexed vector.
        base: Box<Term>,
        /// The dimensionless integer index.
        index: Box<Term>,
    },
    /// Application of a named scalar function such as `exp` or `max`.
    Apply {
        /// The function name.
        function: String,
        /// The positional arguments.
        args: Vec<Term>,
    },
}

impl TermKind {
    /// Every direct child term, in display order.
    pub fn children(&self) -> Vec<&Term> {
        match self {
            TermKind::Constant(_)
            | TermKind::Vector(..)
            | TermKind::Symbol(_)
            | TermKind::Zero
            | TermKind::GradOp => Vec::new(),
            TermKind::Neg(inner)
            | TermKind::Gradient(inner)
            | TermKind::Divergence(inner)
            | TermKind::Curl(inner)
            | TermKind::MaterialDerivative(inner)
            | TermKind::Transpose(inner)
            | TermKind::Magnitude(inner) => vec![inner.as_ref()],
            TermKind::FrameConversion { expr, .. } => vec![expr.as_ref()],
            TermKind::Sum(terms) | TermKind::Product(terms) => terms.iter().collect(),
            TermKind::Quotient(lhs, rhs)
            | TermKind::Modulo(lhs, rhs)
            | TermKind::Dot(lhs, rhs)
            | TermKind::Cross(lhs, rhs) => {
                vec![lhs.as_ref(), rhs.as_ref()]
            }
            TermKind::Index { base, index } => vec![base.as_ref(), index.as_ref()],
            TermKind::Power(base, _) => vec![base.as_ref()],
            TermKind::Partial { expr, .. } | TermKind::Restrict { expr, .. } => vec![expr.as_ref()],
            TermKind::Integral { integrand, .. } => vec![integrand.as_ref()],
            TermKind::Apply { args, .. } => args.iter().collect(),
        }
    }
}

/// A typed symbolic term.
#[derive(Debug, Clone, PartialEq)]
pub struct Term {
    pub(crate) kind: TermKind,
    statics: Statics,
}

#[allow(clippy::should_implement_trait)]
impl Term {
    /// A numeric literal. A zero magnitude is canonicalised to [`TermKind::Zero`].
    pub fn constant(quantity: Quantity) -> Term {
        let statics = Statics::new(*quantity.dimension(), Form::Point, None);
        let kind = if quantity.value() == 0.0 {
            TermKind::Zero
        } else {
            TermKind::Constant(quantity)
        };
        Term { kind, statics }
    }

    /// A dimensionless numeric literal.
    pub fn number(value: f64) -> Term {
        Term::constant(Quantity::new(value, Unit::dimensionless()))
    }

    /// A tuple literal such as `(0, -0.5)<m/s>`, which is a vector (`Edge`).
    pub fn vector(components: Vec<f64>, unit: Unit) -> Term {
        let statics = Statics::new(*unit.dimension(), Form::Edge, None);
        Term {
            kind: TermKind::Vector(components, unit),
            statics,
        }
    }

    /// A named quantity with its declared type.
    pub fn symbol(name: impl Into<String>, statics: Statics) -> Term {
        Term {
            kind: TermKind::Symbol(name.into()),
            statics,
        }
    }

    /// The typed zero of a dimension and form.
    pub fn zero(dimension: Dimension, form: Form, frame: Option<Frame>) -> Term {
        Term {
            kind: TermKind::Zero,
            statics: Statics::new(dimension, form, frame),
        }
    }

    /// The zero term with the same type as `template`.
    pub fn zero_like(template: &Term) -> Term {
        Term::zero(template.dimension(), template.form(), template.frame())
    }

    /// Builds a term from a kind and explicit statics without validating the
    /// operator rules. [`super::check_forms`] is the validator for terms built
    /// this way.
    pub fn from_parts(kind: TermKind, statics: Statics) -> Term {
        Term { kind, statics }
    }

    /// The bare nabla used by the advection operator `(v · ∇)v`.
    pub fn grad_op() -> Term {
        Term {
            kind: TermKind::GradOp,
            statics: Statics::new(per_length(Dimension::dimensionless()), Form::Edge, None),
        }
    }

    /// The node kind.
    pub fn kind(&self) -> &TermKind {
        &self.kind
    }

    /// All three static properties.
    pub fn statics(&self) -> Statics {
        self.statics
    }

    /// The physical dimension.
    pub fn dimension(&self) -> Dimension {
        self.statics.dimension
    }

    /// The topological form.
    pub fn form(&self) -> Form {
        self.statics.form
    }

    /// The reference frame, or `None` for frame-agnostic quantities.
    pub fn frame(&self) -> Option<Frame> {
        self.statics.frame
    }

    /// Whether the term is a typed zero or a zero literal.
    pub fn is_zero(&self) -> bool {
        matches!(self.kind, TermKind::Zero)
            || matches!(&self.kind, TermKind::Constant(q) if q.value() == 0.0)
    }

    /// Whether the term is a literal number.
    pub fn is_constant(&self) -> bool {
        matches!(self.kind, TermKind::Constant(_) | TermKind::Vector(..))
    }

    /// `-self`.
    pub fn neg(self) -> Term {
        if self.is_zero() {
            return self;
        }
        let statics = self.statics;
        Term {
            kind: TermKind::Neg(Box::new(self)),
            statics,
        }
    }

    /// `self + other`.
    pub fn add(self, other: Term) -> Result<Term, Diagnostic> {
        let statics = sum_shape(self.statics.shape(), other.statics.shape())?;
        let mut terms = Vec::new();
        push_sum_terms(self, &mut terms);
        push_sum_terms(other, &mut terms);
        let frame = combined_frame(terms.iter());
        let statics = Statics::new(statics.dimension, statics.form, frame);
        Ok(Term {
            kind: TermKind::Sum(terms),
            statics,
        })
    }

    /// `self - other`.
    pub fn sub(self, other: Term) -> Result<Term, Diagnostic> {
        self.add(other.neg())
    }

    /// `self * other`.
    pub fn mul(self, other: Term) -> Result<Term, Diagnostic> {
        let statics = product_shape(self.statics.shape(), other.statics.shape())?;
        let mut factors = Vec::new();
        push_product_factors(self, &mut factors);
        push_product_factors(other, &mut factors);
        let frame = combined_frame(factors.iter());
        let statics = Statics::new(statics.dimension, statics.form, frame);
        Ok(Term {
            kind: TermKind::Product(factors),
            statics,
        })
    }

    /// `self / other`.
    pub fn div(self, other: Term) -> Result<Term, Diagnostic> {
        let statics = quotient_shape(self.statics.shape(), other.statics.shape())?;
        let frame = combine_frames(self.frame(), other.frame());
        let statics = Statics::new(statics.dimension, statics.form, frame);
        Ok(Term {
            kind: TermKind::Quotient(Box::new(self), Box::new(other)),
            statics,
        })
    }

    /// `self % other`, the remainder of two dimensionless scalars.
    pub fn modulo(self, other: Term) -> Result<Term, Diagnostic> {
        let statics = modulo_shape(self.statics.shape(), other.statics.shape())?;
        let frame = combine_frames(self.frame(), other.frame());
        let statics = Statics::new(statics.dimension, statics.form, frame);
        Ok(Term {
            kind: TermKind::Modulo(Box::new(self), Box::new(other)),
            statics,
        })
    }

    /// `self ^ exponent`.
    pub fn pow(self, exponent: Rational) -> Result<Term, Diagnostic> {
        let statics = power_shape(self.statics.shape(), exponent)?;
        let statics = Statics::new(statics.dimension, statics.form, self.frame());
        Ok(Term {
            kind: TermKind::Power(Box::new(self), exponent),
            statics,
        })
    }

    /// `self · other`.
    pub fn dot(self, other: Term) -> Result<Term, Diagnostic> {
        let statics = dot_shape(self.statics.shape(), other.statics.shape())?;
        let frame = combine_frames(self.frame(), other.frame());
        let statics = Statics::new(statics.dimension, statics.form, frame);
        Ok(Term {
            kind: TermKind::Dot(Box::new(self), Box::new(other)),
            statics,
        })
    }

    /// `self × other`.
    pub fn cross(self, other: Term) -> Result<Term, Diagnostic> {
        let statics = cross_shape(self.statics.shape(), other.statics.shape())?;
        let frame = combine_frames(self.frame(), other.frame());
        let statics = Statics::new(statics.dimension, statics.form, frame);
        Ok(Term {
            kind: TermKind::Cross(Box::new(self), Box::new(other)),
            statics,
        })
    }

    /// `grad(self)`; illegal operand forms are reported.
    pub fn grad(self) -> Result<Term, Diagnostic> {
        let statics = gradient_shape(self.statics.shape())?;
        let statics = Statics::new(statics.dimension, statics.form, self.frame());
        Ok(Term {
            kind: TermKind::Gradient(Box::new(self)),
            statics,
        })
    }

    /// `div(self)`; illegal operand forms are reported.
    pub fn divergence(self) -> Result<Term, Diagnostic> {
        let statics = divergence_shape(self.statics.shape())?;
        let statics = Statics::new(statics.dimension, statics.form, self.frame());
        Ok(Term {
            kind: TermKind::Divergence(Box::new(self)),
            statics,
        })
    }

    /// `curl(self)`; illegal operand forms are reported.
    pub fn curl(self) -> Result<Term, Diagnostic> {
        let statics = curl_shape(self.statics.shape())?;
        let statics = Statics::new(statics.dimension, statics.form, self.frame());
        Ok(Term {
            kind: TermKind::Curl(Box::new(self)),
            statics,
        })
    }

    /// `∂self/∂var`. Spatial coordinate derivatives (`x`, `y`, `z`) divide the
    /// dimension by length and time derivatives divide by time; all keep the
    /// frame, so that [`super::check_frames`] can reject an Eulerian
    /// derivative of a Lagrangian quantity.
    pub fn partial(self, var: impl Into<String>) -> Term {
        let var = var.into();
        let dimension = match var.as_str() {
            "x" | "y" | "z" => per_length(self.dimension()),
            _ => per_time(self.dimension()),
        };
        let statics = Statics::new(dimension, self.form(), self.frame());
        Term {
            kind: TermKind::Partial {
                var,
                expr: Box::new(self),
            },
            statics,
        }
    }

    /// `Dself/Dt`. The result is always Lagrangian: a material derivative
    /// describes matter-following evolution.
    pub fn material_derivative(self) -> Term {
        let statics = Statics::new(
            per_time(self.dimension()),
            self.form(),
            Some(Frame::Lagrangian),
        );
        Term {
            kind: TermKind::MaterialDerivative(Box::new(self)),
            statics,
        }
    }

    /// `eulerian(self)` or `lagrangian(self)`. The conversion preserves the
    /// dimension and topological form and tags the result with `target`; the
    /// frame rules in [`super::check_frames`] reject a no-op or a conversion
    /// of a frame-agnostic quantity.
    pub fn convert_frame(self, target: Frame) -> Term {
        let statics = Statics::new(self.dimension(), self.form(), Some(target));
        Term {
            kind: TermKind::FrameConversion {
                target,
                expr: Box::new(self),
            },
            statics,
        }
    }

    /// The trace `self|_surface`. The trace keeps the dimension and the form.
    pub fn restrict(self, surface: impl Into<String>) -> Term {
        let statics = self.statics;
        Term {
            kind: TermKind::Restrict {
                expr: Box::new(self),
                surface: surface.into(),
            },
            statics,
        }
    }

    /// The surface integral `∫_S self dA`.
    pub fn integral(surface: Option<String>, integrand: Term, measure: Option<String>) -> Term {
        let dimension = integrand
            .dimension()
            .mul(&measure_dimension(measure.as_deref()))
            .unwrap_or_else(Dimension::dimensionless);
        let statics = Statics::new(dimension, Form::Point, integrand.frame());
        Term {
            kind: TermKind::Integral {
                surface,
                integrand: Box::new(integrand),
                measure,
            },
            statics,
        }
    }

    /// The transpose `self^T`, defined for point, edge and symmetric tensors.
    pub fn transpose(self) -> Result<Term, Diagnostic> {
        match self.form() {
            Form::Point | Form::Edge | Form::Symmetric2 => {
                let statics = self.statics;
                Ok(Term {
                    kind: TermKind::Transpose(Box::new(self)),
                    statics,
                })
            }
            other => Err(diagnostic(format!(
                "transpose of a {other} is not defined: only Point, Edge and Symmetric2 terms have a transpose"
            ))),
        }
    }

    /// The magnitude `|self|`, which is always a scalar of the same dimension.
    pub fn magnitude(self) -> Term {
        let statics = Statics::new(self.dimension(), Form::Point, self.frame());
        Term {
            kind: TermKind::Magnitude(Box::new(self)),
            statics,
        }
    }

    /// `self[index]`, one component of a vector, which is a scalar of the same
    /// dimension.
    pub fn index(self, index: Term) -> Result<Term, Diagnostic> {
        let statics = index_shape(self.statics.shape(), index.statics.shape())?;
        let frame = combine_frames(self.frame(), index.frame());
        let statics = Statics::new(statics.dimension, statics.form, frame);
        Ok(Term {
            kind: TermKind::Index {
                base: Box::new(self),
                index: Box::new(index),
            },
            statics,
        })
    }

    /// Applies a named scalar function. Only the functions with known
    /// dimensional rules are accepted; anything else is a diagnostic.
    pub fn apply(function: &str, args: Vec<Term>) -> Result<Term, Diagnostic> {
        let statics = apply_shape(function, &args)?;
        let frame = combined_frame(args.iter());
        let statics = Statics::new(statics.dimension, statics.form, frame);
        Ok(Term {
            kind: TermKind::Apply {
                function: function.to_string(),
                args,
            },
            statics,
        })
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            TermKind::Constant(quantity) => write!(f, "{quantity}"),
            TermKind::Vector(components, unit) => {
                write!(f, "(")?;
                for (index, component) in components.iter().enumerate() {
                    if index > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{component}")?;
                }
                write!(f, ")<{unit}>")
            }
            TermKind::Symbol(name) => f.write_str(name),
            TermKind::Zero => write!(f, "0<{}>@{}", self.statics.dimension, self.statics.form),
            TermKind::Neg(inner) => write!(f, "-({inner})"),
            TermKind::Sum(terms) => write_joined(f, terms, " + "),
            TermKind::Product(terms) => write_joined(f, terms, " * "),
            TermKind::Quotient(lhs, rhs) => write!(f, "({lhs} / {rhs})"),
            TermKind::Modulo(lhs, rhs) => write!(f, "({lhs} % {rhs})"),
            TermKind::Power(base, exponent) => write!(f, "({base}^{exponent})"),
            TermKind::Dot(lhs, rhs) => write!(f, "({lhs} · {rhs})"),
            TermKind::Cross(lhs, rhs) => write!(f, "({lhs} × {rhs})"),
            TermKind::Gradient(inner) => write!(f, "∇({inner})"),
            TermKind::Divergence(inner) => write!(f, "∇·({inner})"),
            TermKind::Curl(inner) => write!(f, "∇×({inner})"),
            TermKind::GradOp => f.write_str("∇"),
            TermKind::Partial { var, expr } => write!(f, "∂({expr})/∂{var}"),
            TermKind::MaterialDerivative(inner) => write!(f, "D({inner})/Dt"),
            TermKind::FrameConversion { target, expr } => {
                write!(
                    f,
                    "{}({expr})",
                    match target {
                        Frame::Eulerian => "eulerian",
                        Frame::Lagrangian => "lagrangian",
                    }
                )
            }
            TermKind::Restrict { expr, surface } => write!(f, "({expr})|_{surface}"),
            TermKind::Integral {
                surface: Some(surface),
                integrand,
                measure,
            } => write!(
                f,
                "∫_{surface} ({integrand}) {}",
                measure.as_deref().unwrap_or("dA")
            ),
            TermKind::Integral {
                surface: None,
                integrand,
                measure,
            } => write!(f, "∫ ({integrand}) {}", measure.as_deref().unwrap_or("dA")),
            TermKind::Transpose(inner) => write!(f, "({inner})^T"),
            TermKind::Magnitude(inner) => write!(f, "|{inner}|"),
            TermKind::Index { base, index } => write!(f, "({base})[{index}]"),
            TermKind::Apply { function, args } => {
                write!(f, "{function}(")?;
                for (index, arg) in args.iter().enumerate() {
                    if index > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{arg}")?;
                }
                f.write_str(")")
            }
        }
    }
}

fn write_joined(f: &mut fmt::Formatter<'_>, terms: &[Term], separator: &str) -> fmt::Result {
    f.write_str("(")?;
    for (index, term) in terms.iter().enumerate() {
        if index > 0 {
            f.write_str(separator)?;
        }
        write!(f, "{term}")?;
    }
    f.write_str(")")
}

/// Appends the summands of `term` to `out`, flattening nested sums.
fn push_sum_terms(term: Term, out: &mut Vec<Term>) {
    match term.kind {
        TermKind::Sum(terms) => out.extend(terms),
        _ => out.push(term),
    }
}

/// Appends the factors of `term` to `out`, flattening nested products.
fn push_product_factors(term: Term, out: &mut Vec<Term>) {
    match term.kind {
        TermKind::Product(factors) => out.extend(factors),
        _ => out.push(term),
    }
}

/// The frame of a composition: the leftmost frame-carrying member, or `None`
/// when every member is frame agnostic.
fn combined_frame<'a>(terms: impl Iterator<Item = &'a Term>) -> Option<Frame> {
    terms.filter_map(Term::frame).next()
}

fn combine_frames(lhs: Option<Frame>, rhs: Option<Frame>) -> Option<Frame> {
    lhs.or(rhs)
}

/// `x / m`.
pub(crate) fn per_length(dimension: Dimension) -> Dimension {
    dimension
        .div(&base_dimension(Base::Length))
        .unwrap_or_else(Dimension::dimensionless)
}

/// `x / s`.
pub(crate) fn per_time(dimension: Dimension) -> Dimension {
    dimension
        .div(&base_dimension(Base::Time))
        .unwrap_or_else(Dimension::dimensionless)
}

/// `x / m²`.
pub(crate) fn per_square_length(dimension: Dimension) -> Dimension {
    per_length(per_length(dimension))
}

fn base_dimension(base: Base) -> Dimension {
    Dimension::from_exponents(Base::ALL.map(|candidate| {
        if candidate == base {
            Rational::integer(1)
        } else {
            Rational::zero()
        }
    }))
}

fn measure_dimension(measure: Option<&str>) -> Dimension {
    let length = base_dimension(Base::Length);
    match measure {
        Some("dA") | Some("dS") | Some("da") | None => {
            length.mul(&length).unwrap_or_else(Dimension::dimensionless)
        }
        Some("dV") | Some("dv") => length
            .mul(&length)
            .and_then(|area| area.mul(&length))
            .unwrap_or_else(Dimension::dimensionless),
        Some("dl") | Some("ds") => length,
        Some("dt") => base_dimension(Base::Time),
        Some(_) => length.mul(&length).unwrap_or_else(Dimension::dimensionless),
    }
}

fn shape_of(statics: Statics) -> Shape {
    statics.shape()
}

fn dimension_product(lhs: Dimension, rhs: Dimension) -> Result<Dimension, Diagnostic> {
    lhs.mul(&rhs).ok_or_else(dimension_overflow)
}

fn dimension_quotient(lhs: Dimension, rhs: Dimension) -> Result<Dimension, Diagnostic> {
    lhs.div(&rhs).ok_or_else(dimension_overflow)
}

fn dimension_power(lhs: Dimension, exponent: Rational) -> Result<Dimension, Diagnostic> {
    lhs.pow(exponent).ok_or_else(dimension_overflow)
}

fn dimension_overflow() -> Diagnostic {
    diagnostic("dimension exponents overflowed the exact rational range")
}

/// `+` requires equal dimensions and equal forms.
pub(crate) fn sum_shape(lhs: Shape, rhs: Shape) -> Result<Shape, Diagnostic> {
    if lhs.dimension != rhs.dimension {
        return Err(diagnostic(format!(
            "cannot add quantities with dimensions `{}` and `{}`",
            lhs.dimension, rhs.dimension
        )));
    }
    if lhs.form != rhs.form {
        return Err(diagnostic(format!(
            "cannot add a {} to a {}: topological forms must agree",
            rhs.form, lhs.form
        )));
    }
    Ok(Shape {
        dimension: lhs.dimension,
        form: lhs.form,
    })
}

/// The topological form of a product.
fn product_form(lhs: Shape, rhs: Shape) -> Result<Form, Diagnostic> {
    match (lhs.form, rhs.form) {
        (Form::Point, other) | (other, Form::Point) => Ok(other),
        (Form::Edge, Form::Edge) => Ok(Form::Edge),
        (Form::Symmetric2, Form::Edge) | (Form::Edge, Form::Symmetric2) => Ok(Form::Edge),
        (Form::Symmetric2, Form::Symmetric2) => Ok(Form::Symmetric2),
        (Form::Face, Form::Face) => Ok(Form::Face),
        (left, right) => Err(diagnostic(format!(
            "cannot multiply a {left} by a {right} without a contraction operator"
        ))),
    }
}

pub(crate) fn product_shape(lhs: Shape, rhs: Shape) -> Result<Shape, Diagnostic> {
    Ok(Shape {
        dimension: dimension_product(lhs.dimension, rhs.dimension)?,
        form: product_form(lhs, rhs)?,
    })
}

/// `*` needs equal dimensions and equal forms.
pub(crate) fn quotient_shape(lhs: Shape, rhs: Shape) -> Result<Shape, Diagnostic> {
    if rhs.form != Form::Point {
        return Err(diagnostic(format!(
            "cannot divide by a {}: only scalar (Point) divisors are supported",
            rhs.form
        )));
    }
    Ok(Shape {
        dimension: dimension_quotient(lhs.dimension, rhs.dimension)?,
        form: lhs.form,
    })
}

/// `%` needs two dimensionless scalar operands.
pub(crate) fn modulo_shape(lhs: Shape, rhs: Shape) -> Result<Shape, Diagnostic> {
    if lhs.form != Form::Point || rhs.form != Form::Point {
        return Err(diagnostic(format!(
            "modulo needs scalar operands, found a {} and a {}",
            lhs.form, rhs.form
        )));
    }
    if lhs.dimension != Dimension::dimensionless() || rhs.dimension != Dimension::dimensionless() {
        return Err(diagnostic(format!(
            "modulo needs dimensionless operands, found `{}` and `{}`",
            lhs.dimension, rhs.dimension
        )));
    }
    Ok(Shape {
        dimension: Dimension::dimensionless(),
        form: Form::Point,
    })
}

/// `x[i]`: a vector (`Edge`) indexed by a dimensionless scalar, giving a
/// scalar of the vector's dimension.
pub(crate) fn index_shape(base: Shape, index: Shape) -> Result<Shape, Diagnostic> {
    match base.form {
        Form::Edge => {}
        Form::Point => {
            return Err(diagnostic(
                "cannot index a scalar: only a vector can be indexed",
            ));
        }
        other => {
            return Err(diagnostic(format!(
                "cannot index a {other}: only a vector can be indexed"
            )));
        }
    }
    if index.form != Form::Point {
        return Err(diagnostic(format!(
            "an index must be a scalar, found a {}",
            index.form
        )));
    }
    if index.dimension != Dimension::dimensionless() {
        return Err(diagnostic(format!(
            "an index must be dimensionless, found `{}`",
            index.dimension
        )));
    }
    Ok(Shape {
        dimension: base.dimension,
        form: Form::Point,
    })
}

pub(crate) fn power_shape(base: Shape, exponent: Rational) -> Result<Shape, Diagnostic> {
    if exponent.is_zero() {
        return Ok(Shape {
            dimension: Dimension::dimensionless(),
            form: Form::Point,
        });
    }
    let form = match base.form {
        Form::Point => Form::Point,
        Form::Symmetric2 => Form::Symmetric2,
        Form::Edge if exponent.is_one() => Form::Edge,
        other => {
            return Err(diagnostic(format!(
                "cannot raise a {other} to the power {exponent}"
            )));
        }
    };
    Ok(Shape {
        dimension: dimension_power(base.dimension, exponent)?,
        form,
    })
}

fn dot_form(lhs: Shape, rhs: Shape) -> Result<Form, Diagnostic> {
    match (lhs.form, rhs.form) {
        (Form::Point, Form::Point) => Ok(Form::Point),
        (Form::Point, other) | (other, Form::Point) => Ok(other),
        (Form::Edge, Form::Edge) => Ok(Form::Point),
        (Form::Symmetric2, Form::Edge) | (Form::Edge, Form::Symmetric2) => Ok(Form::Edge),
        (Form::Face, Form::Edge) | (Form::Edge, Form::Face) => Ok(Form::Edge),
        (Form::Symmetric2, Form::Symmetric2) => Ok(Form::Symmetric2),
        (Form::Face, Form::Face) => Ok(Form::Point),
        (left, right) => Err(diagnostic(format!(
            "the dot product of a {left} and a {right} is not defined"
        ))),
    }
}

pub(crate) fn dot_shape(lhs: Shape, rhs: Shape) -> Result<Shape, Diagnostic> {
    Ok(Shape {
        dimension: dimension_product(lhs.dimension, rhs.dimension)?,
        form: dot_form(lhs, rhs)?,
    })
}

/// `×` multiplies dimensions like the vector product; between two vectors of
/// the same dimension it preserves that dimension.
pub(crate) fn cross_shape(lhs: Shape, rhs: Shape) -> Result<Shape, Diagnostic> {
    match (lhs.form, rhs.form) {
        (Form::Edge, Form::Edge) | (Form::Point, Form::Edge) | (Form::Edge, Form::Point) => {}
        (left, right) => {
            return Err(diagnostic(format!(
                "the cross product needs vectors, found a {left} and a {right}"
            )));
        }
    }
    Ok(Shape {
        dimension: dimension_product(lhs.dimension, rhs.dimension)?,
        form: Form::Edge,
    })
}

/// `grad`: 0-form → 1-form, and the velocity gradient 1-form → Symmetric2.
/// A 2-form has no gradient: its exterior derivative is the divergence.
pub(crate) fn gradient_shape(input: Shape) -> Result<Shape, Diagnostic> {
    let form = match input.form {
        Form::Point => Form::Edge,
        Form::Edge => Form::Symmetric2,
        Form::Face => {
            return Err(diagnostic(
                "grad of a Face is not legal: the exterior derivative of a 2-form is a 3-form, use div",
            ));
        }
        Form::Cell => {
            return Err(diagnostic(
                "grad of a Cell is not legal: a volume has no outgoing 4-form",
            ));
        }
        Form::Symmetric2 => {
            return Err(diagnostic(
                "grad of a Symmetric2 tensor is not part of the exterior-derivative chain",
            ));
        }
    };
    Ok(Shape {
        dimension: per_length(input.dimension),
        form,
    })
}

/// `div`: 1-form → 0-form (a vector field), 2-form → 3-form (a flux), and the
/// divergence of a symmetric stress tensor → 1-form (a force density).
pub(crate) fn divergence_shape(input: Shape) -> Result<Shape, Diagnostic> {
    let form = match input.form {
        Form::Edge => Form::Point,
        Form::Face => Form::Cell,
        Form::Symmetric2 => Form::Edge,
        Form::Point => {
            return Err(diagnostic(
                "div of a Point is not legal: a scalar has no outgoing flux, use grad",
            ));
        }
        Form::Cell => {
            return Err(diagnostic(
                "div of a Cell is not legal: the boundary of a volume is a Face",
            ));
        }
    };
    Ok(Shape {
        dimension: per_length(input.dimension),
        form,
    })
}

/// `curl`: 1-form → 2-form (`∇ · (∇ × F) ≡ 0` statically).
pub(crate) fn curl_shape(input: Shape) -> Result<Shape, Diagnostic> {
    match input.form {
        Form::Edge => Ok(Shape {
            dimension: per_length(input.dimension),
            form: Form::Face,
        }),
        Form::Point => Err(diagnostic(
            "curl of a Point is not legal: a scalar has no circulation, use grad",
        )),
        other => Err(diagnostic(format!(
            "curl of a {other} is not legal: curl maps a 1-form (Edge) to a 2-form (Face)"
        ))),
    }
}

pub(crate) fn partial_shape(input: Shape, var: &str) -> Shape {
    Shape {
        dimension: match var {
            "x" | "y" | "z" => per_length(input.dimension),
            _ => per_time(input.dimension),
        },
        form: input.form,
    }
}

pub(crate) fn material_derivative_shape(input: Shape) -> Shape {
    partial_shape(input, "t")
}

pub(crate) fn transpose_shape(input: Shape) -> Result<Shape, Diagnostic> {
    match input.form {
        Form::Point | Form::Edge | Form::Symmetric2 => Ok(input),
        other => Err(diagnostic(format!(
            "transpose of a {other} is not defined: only Point, Edge and Symmetric2 terms have a transpose"
        ))),
    }
}

pub(crate) fn magnitude_shape(input: Shape) -> Shape {
    Shape {
        dimension: input.dimension,
        form: Form::Point,
    }
}

pub(crate) fn integral_shape(integrand: Shape, measure: Option<&str>) -> Shape {
    Shape {
        dimension: integrand
            .dimension
            .mul(&measure_dimension(measure))
            .unwrap_or_else(Dimension::dimensionless),
        form: Form::Point,
    }
}

fn apply_shape(function: &str, args: &[Term]) -> Result<Shape, Diagnostic> {
    match function {
        "min" | "max" => {
            let mut shapes = args.iter().map(Term::statics);
            let first = shapes
                .next()
                .ok_or_else(|| diagnostic(format!("`{function}` needs at least one argument")))?;
            let mut shape = shape_of(first);
            for statics in shapes {
                let other = shape_of(statics);
                if other.dimension != shape.dimension || other.form != shape.form {
                    return Err(diagnostic(format!(
                        "`{function}` arguments must share one type, found `{}` and `{}`",
                        statics.dimension, statics.form
                    )));
                }
                shape = other;
            }
            Ok(shape)
        }
        "exp" | "log" | "ln" | "sin" | "cos" | "tanh" | "atan" | "erf" => {
            if args.len() != 1 {
                return Err(diagnostic(format!(
                    "`{function}` takes exactly one argument"
                )));
            }
            let statics = args[0].statics();
            let valid_dim = if matches!(function, "sin" | "cos") {
                statics.dimension == Dimension::dimensionless()
                    || statics.dimension == Dimension::ratio(physis_core::RatioKind::Angle)
            } else {
                statics.dimension == Dimension::dimensionless()
            };
            if !valid_dim || statics.form != Form::Point {
                return Err(diagnostic(format!(
                    "`{function}` needs a dimensionless scalar, found `{}`",
                    statics
                )));
            }
            Ok(Shape {
                dimension: Dimension::dimensionless(),
                form: Form::Point,
            })
        }
        _ => Err(diagnostic(format!(
            "unsupported function `{function}`: no dimensional rule is known"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{Form, Frame, Statics, Term};
    use physis_core::{Base, Dimension, Quantity, Rational, parse_unit};

    fn scalar_temperature() -> Term {
        Term::symbol(
            "T",
            Statics::new(
                Dimension::base(Base::Temperature),
                Form::Point,
                Some(Frame::Eulerian),
            ),
        )
    }

    fn velocity() -> Term {
        Term::symbol(
            "v",
            Statics::new(
                parse_unit("m/s").unwrap().dimension().to_owned(),
                Form::Edge,
                Some(Frame::Eulerian),
            ),
        )
    }

    #[test]
    fn gradient_divides_by_length() {
        let gradient = scalar_temperature().grad().expect("grad of a scalar");
        assert_eq!(gradient.form(), Form::Edge);
        assert_eq!(
            gradient.dimension(),
            *parse_unit("K/m").unwrap().dimension()
        );
    }

    #[test]
    fn divergence_divides_by_length() {
        let divergence = velocity().divergence().expect("div of a vector");
        assert_eq!(divergence.form(), Form::Point);
        assert_eq!(
            divergence.dimension(),
            *parse_unit("1/s").unwrap().dimension()
        );
    }

    #[test]
    fn grad_of_a_face_is_rejected() {
        let flux = Term::symbol(
            "q",
            Statics::new(*parse_unit("W/m²").unwrap().dimension(), Form::Face, None),
        );
        let error = flux.grad().expect_err("grad of a Face must fail");
        assert!(error.message.contains("Face"));
    }

    #[test]
    fn adding_mismatched_dimensions_is_rejected() {
        let error = scalar_temperature()
            .add(velocity())
            .expect_err("K + m/s must fail");
        assert!(error.message.contains('K'));
    }

    #[test]
    fn literals_carry_their_unit_dimension() {
        let pressure = Term::constant(Quantity::new(101_325.0, parse_unit("Pa").unwrap()));
        assert_eq!(
            pressure.dimension(),
            *parse_unit("kg/(m*s²)").unwrap().dimension()
        );
        assert_eq!(pressure.form(), Form::Point);
        assert_eq!(pressure.frame(), None);
    }

    #[test]
    fn powers_scale_dimensions_exactly() {
        let length = Term::constant(Quantity::new(2.0, parse_unit("m").unwrap()));
        let square = length.pow(Rational::integer(2)).expect("m^2");
        assert_eq!(square.dimension(), *parse_unit("m²").unwrap().dimension());
    }
}
