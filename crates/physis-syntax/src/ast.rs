//! AST nodes for the seven declaration forms in the language reference.
//!
//! Spans live on [`crate::ParseError`] rather than on AST nodes so that two
//! spellings of the same construct (for example `grad(T)` and `∇T`) compare
//! equal regardless of where they appear in the file.

/// A top-level declaration.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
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
#[derive(Debug, Clone, PartialEq)]
pub struct Domain {
    pub name: String,
    pub ty: TypeRef,
    pub embedded_in: Option<String>,
    pub attributes: Vec<Attribute>,
}

/// `name: value` inside a material, species or body.
#[derive(Debug, Clone, PartialEq)]
pub struct Binding {
    pub name: String,
    pub value: Expr,
}

/// `material Water { rho0: 998.0<kg/m³>, ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub name: String,
    pub entries: Vec<Binding>,
}

/// `species O2 in O2_blood { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Species {
    pub name: String,
    pub relation: Option<String>,
    pub domain: Option<String>,
    pub entries: Vec<Binding>,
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
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub name: String,
    pub ty: FieldType,
    pub frame: Option<Frame>,
    pub over: Option<String>,
    pub init: Option<Expr>,
}

/// A member of a `body` or `population` block.
#[derive(Debug, Clone, PartialEq)]
pub enum Member {
    Field(Field),
    Property(Binding),
}

/// `body Sphere : RigidBody<Steel> { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Body {
    pub name: String,
    pub ty: TypeRef,
    pub entries: Vec<Member>,
}

/// `population Cells : Agents<...> over Tissue { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Population {
    pub name: String,
    pub ty: TypeRef,
    pub over: Option<String>,
    pub entries: Vec<Member>,
}

/// A parameter of a law header, e.g. `m: Water`.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub ty: TypeRef,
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
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let {
        name: String,
        ty: Option<TypeRef>,
        value: Expr,
    },
    Equation {
        lhs: Expr,
        rhs: Expr,
    },
    Assign {
        target: Expr,
        op: AssignOp,
        value: Expr,
    },
}

/// The assignment operator of a [`Stmt::Assign`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Set,
    Add,
    Sub,
}

/// `law FluidThermal(m: Water) over Tank conserves energy { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Law {
    pub name: String,
    pub params: Vec<Param>,
    pub over: Option<DomainSet>,
    pub conserves: Vec<String>,
    pub body: Vec<Stmt>,
}

/// A term on one side of a reaction arrow.
#[derive(Debug, Clone, PartialEq)]
pub struct StoichTerm {
    pub coefficient: Option<String>,
    pub species: String,
}

/// `reaction AerobicRespiration over Tissue conserves atoms, energy { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Reaction {
    pub name: String,
    pub over: Option<DomainSet>,
    pub conserves: Vec<String>,
    pub reactants: Vec<StoichTerm>,
    pub products: Vec<StoichTerm>,
    pub entries: Vec<Binding>,
}

/// `couple FluidSolid on S = ∂(Tank ∩ Sphere) { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Couple {
    pub name: String,
    pub surface: String,
    pub on: DomainSet,
    pub body: Vec<Stmt>,
}

/// One clause of a `solve` block.
#[derive(Debug, Clone, PartialEq)]
pub enum SolveClause {
    Refine { target: String, condition: Expr },
    Setting { name: String, value: Expr },
    Surrogate { target: String, via: Expr },
}

/// `solve ThermalDrop for 5.0<s> { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Solve {
    pub name: String,
    pub horizon: Expr,
    pub clauses: Vec<SolveClause>,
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

/// An expression inside a declaration.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Ident(String),
    Number(String),
    Bool(bool),
    String(String),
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
