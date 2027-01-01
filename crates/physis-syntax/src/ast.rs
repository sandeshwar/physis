//! AST nodes for the declaration forms in the language reference.
//!
//! Declarations, bindings, law statements and expression nodes carry their
//! source [`Span`]. [`PartialEq`] ignores spans so that structural equality
//! and formatter round-trip tests keep comparing the shape of the tree rather
//! than where it appeared. Checker diagnostics use the span of the offending
//! expression when one is known, falling back to the statement or declaration.
//!
//! [`Span`]: crate::Span

pub mod blocks;

use crate::Span;
use blocks::Block;

/// A top-level declaration.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Experiment(Experiment),
    Domain(Domain),
    Material(Material),
    Species(Species),
    Field(Field),
    Body(Body),
    Population(Population),
    Law(Law),
    Reaction(Reaction),
    Couple(Couple),
    Solve(Solve),
    Function(Function),
    Block(Block),
}

impl Item {
    /// The source span of the whole declaration.
    pub fn span(&self) -> Span {
        match self {
            Item::Experiment(item) => item.span,
            Item::Domain(item) => item.span,
            Item::Material(item) => item.span,
            Item::Species(item) => item.span,
            Item::Field(item) => item.span,
            Item::Body(item) => item.span,
            Item::Population(item) => item.span,
            Item::Law(item) => item.span,
            Item::Reaction(item) => item.span,
            Item::Couple(item) => item.span,
            Item::Solve(item) => item.span,
            Item::Function(item) => item.span,
            Item::Block(item) => item.span(),
        }
    }
}

/// A standalone built-in simulation, e.g. `experiment wave { grid: 128 }`.
#[derive(Debug, Clone)]
pub struct Experiment {
    pub model: String,
    pub entries: Vec<Binding>,
    pub span: Span,
}

impl PartialEq for Experiment {
    fn eq(&self, other: &Self) -> bool {
        self.model == other.model && self.entries == other.entries
    }
}

/// The textual body of an angle-bracketed dimension literal (`<kg/m³>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dimension {
    pub text: String,
}

impl Dimension {
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }
}

/// A named type, optionally applied to one argument (`Vector<m/s>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeRef {
    pub name: String,
    pub arg: Option<String>,
}

/// A declaration attribute, e.g. `adaptive: 2mm..5cm`.
#[derive(Debug, Clone, PartialEq)]
pub struct Attribute {
    pub name: String,
    pub value: Expr,
}

/// `domain Tank : Volume3D<m> [box: ..., adaptive: ...]`
#[derive(Debug, Clone)]
pub struct Domain {
    pub name: String,
    pub ty: TypeRef,
    pub embedded_in: Option<String>,
    pub attributes: Vec<Attribute>,
    pub span: Span,
}

impl PartialEq for Domain {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.ty == other.ty
            && self.embedded_in == other.embedded_in
            && self.attributes == other.attributes
    }
}

/// `name: value` inside a material, species or body.
///
/// A material or phase binding may carry an explicit reference frame, as in
/// `k: 45.0<W/(m*K)> [frame: lagrangian]`.
#[derive(Debug, Clone)]
pub struct Binding {
    pub name: String,
    pub value: Expr,
    pub frame: Option<Frame>,
    pub span: Span,
}

impl PartialEq for Binding {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.value == other.value && self.frame == other.frame
    }
}

/// `constitutive k = k0 * (T / T_ref)` inside a material or phase.
#[derive(Debug, Clone)]
pub struct Constitutive {
    pub target: String,
    pub value: Expr,
    pub span: Span,
}

impl PartialEq for Constitutive {
    fn eq(&self, other: &Self) -> bool {
        self.target == other.target && self.value == other.value
    }
}

/// `phase Solid { rho: 900.0<kg/m³>, ... }` inside a material.
#[derive(Debug, Clone)]
pub struct Phase {
    pub name: String,
    pub entries: Vec<Binding>,
    pub constitutive: Vec<Constitutive>,
    pub span: Span,
}

impl PartialEq for Phase {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.entries == other.entries
            && self.constitutive == other.constitutive
    }
}

/// `material Water { rho0: 998.0<kg/m³>, ... phase Solid { ... } }`
#[derive(Debug, Clone)]
pub struct Material {
    pub name: String,
    pub entries: Vec<Binding>,
    pub phases: Vec<Phase>,
    pub constitutive: Vec<Constitutive>,
    pub span: Span,
}

impl PartialEq for Material {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.entries == other.entries
            && self.phases == other.phases
            && self.constitutive == other.constitutive
    }
}

/// `species O2 in O2_blood { ... }`
#[derive(Debug, Clone)]
pub struct Species {
    pub name: String,
    pub relation: Option<String>,
    pub domain: Option<String>,
    pub entries: Vec<Binding>,
    pub span: Span,
}

impl PartialEq for Species {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.relation == other.relation
            && self.domain == other.domain
            && self.entries == other.entries
    }
}

/// `Reaction<A -> B>`, naming the source and target species of a reaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReactionType {
    pub source: String,
    pub target: String,
}

/// `Scalar<K> @Cell`
#[derive(Debug, Clone, PartialEq)]
pub struct FieldType {
    pub name: String,
    pub unit: Option<Dimension>,
    pub marker: Option<String>,
    pub reaction: Option<ReactionType>,
}

/// The reference frame declared on a field, as in `[frame: lagrangian]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    Eulerian,
    Lagrangian,
}

impl Frame {
    /// The lowercase spelling used in source.
    pub fn as_str(self) -> &'static str {
        match self {
            Frame::Eulerian => "eulerian",
            Frame::Lagrangian => "lagrangian",
        }
    }
}

/// `field T : Scalar<K> @Cell over Tank = 293.15<K>`
#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub ty: FieldType,
    pub frame: Option<Frame>,
    pub over: Option<String>,
    pub init: Option<Expr>,
    pub span: Span,
}

impl PartialEq for Field {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.ty == other.ty
            && self.frame == other.frame
            && self.over == other.over
            && self.init == other.init
    }
}

/// A member of a `body` or `population` block.
#[derive(Debug, Clone, PartialEq)]
pub enum Member {
    Field(Field),
    Property(Binding),
}

impl Member {
    /// The source span of the member.
    pub fn span(&self) -> Span {
        match self {
            Member::Field(field) => field.span,
            Member::Property(binding) => binding.span,
        }
    }
}

/// `body Sphere : RigidBody<Steel> { ... }`
#[derive(Debug, Clone)]
pub struct Body {
    pub name: String,
    pub ty: TypeRef,
    pub entries: Vec<Member>,
    pub span: Span,
}

impl PartialEq for Body {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.ty == other.ty && self.entries == other.entries
    }
}

/// `population Cells : Agents<...> over Tissue { ... }`
#[derive(Debug, Clone)]
pub struct Population {
    pub name: String,
    pub ty: TypeRef,
    pub over: Option<String>,
    pub entries: Vec<Member>,
    pub span: Span,
}

impl PartialEq for Population {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.ty == other.ty
            && self.over == other.over
            && self.entries == other.entries
    }
}

/// A parameter of a law header, e.g. `m: Water`.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub ty: TypeRef,
}

/// A parameter of a user-defined function, with an optional type annotation.
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionParam {
    pub name: String,
    pub ty: Option<TypeRef>,
}

/// `function average(a: Scalar<m>, b: Scalar<m>) = (a + b) / 2`
#[derive(Debug, Clone)]
pub struct Function {
    pub name: String,
    pub params: Vec<FunctionParam>,
    pub body: Expr,
    pub span: Span,
}

impl PartialEq for Function {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.params == other.params && self.body == other.body
    }
}

/// A set expression over domains, used by `over` and `on` clauses.
#[derive(Debug, Clone, PartialEq)]
pub enum DomainSet {
    Name(String),
    Union(Box<DomainSet>, Box<DomainSet>),
    Inter(Box<DomainSet>, Box<DomainSet>),
    Diff(Box<DomainSet>, Box<DomainSet>),
    Boundary(Box<DomainSet>),
}

/// A statement inside a `law` or `couple` block.
#[derive(Debug, Clone)]
pub enum Stmt {
    Let {
        name: String,
        ty: Option<TypeRef>,
        value: Expr,
        span: Span,
    },
    Equation {
        lhs: Expr,
        rhs: Expr,
        span: Span,
    },
    Assign {
        target: Expr,
        op: AssignOp,
        value: Expr,
        span: Span,
    },
}

impl Stmt {
    /// The source span of the whole statement.
    pub fn span(&self) -> Span {
        match self {
            Stmt::Let { span, .. } | Stmt::Equation { span, .. } | Stmt::Assign { span, .. } => {
                *span
            }
        }
    }
}

impl PartialEq for Stmt {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Stmt::Let {
                    name: left_name,
                    ty: left_ty,
                    value: left_value,
                    ..
                },
                Stmt::Let {
                    name: right_name,
                    ty: right_ty,
                    value: right_value,
                    ..
                },
            ) => left_name == right_name && left_ty == right_ty && left_value == right_value,
            (
                Stmt::Equation {
                    lhs: left_lhs,
                    rhs: left_rhs,
                    ..
                },
                Stmt::Equation {
                    lhs: right_lhs,
                    rhs: right_rhs,
                    ..
                },
            ) => left_lhs == right_lhs && left_rhs == right_rhs,
            (
                Stmt::Assign {
                    target: left_target,
                    op: left_op,
                    value: left_value,
                    ..
                },
                Stmt::Assign {
                    target: right_target,
                    op: right_op,
                    value: right_value,
                    ..
                },
            ) => left_target == right_target && left_op == right_op && left_value == right_value,
            _ => false,
        }
    }
}

/// The assignment operator of a [`Stmt::Assign`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Set,
    Add,
    Sub,
}

/// `law FluidThermal(m: Water) over Tank conserves energy { ... }`
#[derive(Debug, Clone)]
pub struct Law {
    pub name: String,
    pub params: Vec<Param>,
    pub over: Option<DomainSet>,
    pub conserves: Vec<String>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

impl PartialEq for Law {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.params == other.params
            && self.over == other.over
            && self.conserves == other.conserves
            && self.body == other.body
    }
}

/// A term on one side of a reaction arrow.
#[derive(Debug, Clone, PartialEq)]
pub struct StoichTerm {
    pub coefficient: Option<String>,
    pub species: String,
}

/// `reaction AerobicRespiration over Tissue conserves atoms, energy { ... }`
#[derive(Debug, Clone)]
pub struct Reaction {
    pub name: String,
    pub over: Option<DomainSet>,
    pub conserves: Vec<String>,
    pub reactants: Vec<StoichTerm>,
    pub products: Vec<StoichTerm>,
    pub entries: Vec<Binding>,
    pub span: Span,
}

impl PartialEq for Reaction {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.over == other.over
            && self.conserves == other.conserves
            && self.reactants == other.reactants
            && self.products == other.products
            && self.entries == other.entries
    }
}

/// `couple FluidSolid on S = ∂(Tank ∩ Sphere) { ... }`
#[derive(Debug, Clone)]
pub struct Couple {
    pub name: String,
    pub surface: String,
    pub on: DomainSet,
    pub body: Vec<Stmt>,
    pub span: Span,
}

impl PartialEq for Couple {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.surface == other.surface
            && self.on == other.on
            && self.body == other.body
    }
}

/// One clause of a `solve` block.
#[derive(Debug, Clone, PartialEq)]
pub enum SolveClause {
    Refine { target: String, condition: Expr },
    Setting { name: String, value: Expr },
    Surrogate { target: String, via: Expr },
}

/// `solve ThermalDrop for 5.0<s> { ... }`
#[derive(Debug, Clone)]
pub struct Solve {
    pub name: String,
    pub horizon: Expr,
    pub clauses: Vec<SolveClause>,
    pub span: Span,
}

impl PartialEq for Solve {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.horizon == other.horizon && self.clauses == other.clauses
    }
}

/// A prefix operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Pos,
    Not,
}

/// An infix operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Dot,
    Cross,
    Pow,
    Range,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

/// A call argument: positional or `name: value`.
#[derive(Debug, Clone, PartialEq)]
pub enum Argument {
    Positional(Expr),
    Named { name: String, value: Expr },
}

/// One piece of an interpolated string: literal text or a `{expr}` slot.
#[derive(Debug, Clone, PartialEq)]
pub enum StringPart {
    Literal(String),
    Expr(Expr),
}

/// An expression inside a declaration, with the source span it covers.
#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

impl Expr {
    /// Builds an expression node covering `span`.
    pub fn new(kind: ExprKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// The source span of the whole expression.
    pub fn span(&self) -> Span {
        self.span
    }
}

impl PartialEq for Expr {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
    }
}

/// The shape of an expression node.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    Ident(String),
    Number(String),
    Bool(bool),
    String(String),
    /// A string with `{…}` interpolation slots, e.g. `"T = {T}"`.
    InterpolatedString(Vec<StringPart>),
    Tuple(Vec<Expr>),
    Quantity {
        value: Box<Expr>,
        unit: Dimension,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Argument>,
    },
    Member {
        base: Box<Expr>,
        name: String,
    },
    /// `v[i]`, one component of a vector.
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    /// A restriction such as `v|_S`.
    Restrict {
        base: Box<Expr>,
        surface: String,
    },
    /// `grad(x)` or `∇x`.
    Grad(Box<Expr>),
    /// A bare nabla, as in the advection operator `(v · ∇)v`.
    GradOp,
    /// `∇ · x`.
    Divergence(Box<Expr>),
    /// `∇ × x`.
    Curl(Box<Expr>),
    /// `∂x/∂t` or `d/dt(x)`.
    Partial {
        var: String,
        expr: Box<Expr>,
    },
    /// `D/Dt(x)` or `Dx/Dt`.
    MaterialDerivative(Box<Expr>),
    /// `eulerian(x)` or `lagrangian(x)`: an explicit change of reference frame.
    FrameConversion {
        /// The target frame.
        target: Frame,
        /// The converted expression.
        expr: Box<Expr>,
    },
    /// `∫_S x dA`.
    Integral {
        surface: Option<String>,
        integrand: Box<Expr>,
        measure: Option<String>,
    },
    /// `|x|`.
    Abs(Box<Expr>),
    /// A prefix `where` guard, as in `sleep: where |v| < ...`.
    Where(Box<Expr>),
}
