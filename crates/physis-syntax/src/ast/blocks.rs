//! Building blocks: `import`, `object` and `scene`.

use super::{Argument, Binding, Expr};
use crate::Span;

/// A declaration of a building-block module.
#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    Import(Import),
    Object(Object),
    Scene(Scene),
}

impl Block {
    /// The source span of the whole declaration.
    pub fn span(&self) -> Span {
        match self {
            Block::Import(item) => item.span,
            Block::Object(item) => item.span,
            Block::Scene(item) => item.span,
        }
    }
}

/// `import "hammer.phys"`
#[derive(Debug, Clone)]
pub struct Import {
    pub path: String,
    pub span: Span,
}

impl PartialEq for Import {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
    }
}

/// `object Hammer(length: 30<cm>) { ... }`. Every parameter has a default.
#[derive(Debug, Clone)]
pub struct Object {
    pub name: String,
    pub params: Vec<Binding>,
    pub entries: Vec<ObjectEntry>,
    pub span: Span,
}

impl PartialEq for Object {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.params == other.params && self.entries == other.entries
    }
}

/// `let inner = radius - wall`
#[derive(Debug, Clone)]
pub struct Let {
    pub name: String,
    pub value: Expr,
    pub span: Span,
}

impl PartialEq for Let {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.value == other.value
    }
}

/// A statement inside an `object`.
#[derive(Debug, Clone, PartialEq)]
pub enum ObjectEntry {
    Let(Let),
    Piece(PieceDecl),
    Part(PartDecl),
    Connect(Connect),
    /// `hinge lid.bottom to back.top { gap: 1<mm>, axis: (1, 0, 0), length: 30<cm> }`
    Hinge(Connect),
}

/// `piece head { shape: box(10<cm>, 3<cm>, 3<cm>), material: structural_steel }`
#[derive(Debug, Clone)]
pub struct PieceDecl {
    pub name: String,
    pub entries: Vec<Binding>,
    pub span: Span,
}

impl PartialEq for PieceDecl {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.entries == other.entries
    }
}

/// `part tool = Hammer(length: 40<cm>)`
#[derive(Debug, Clone)]
pub struct PartDecl {
    pub name: String,
    pub object: String,
    pub args: Vec<Argument>,
    pub span: Span,
}

impl PartialEq for PartDecl {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.object == other.object && self.args == other.args
    }
}

/// `connect head.bottom to handle.top { glue: pmma, thickness: 0.2<mm> }`, or a
/// hinge between two parts of an object.
#[derive(Debug, Clone)]
pub struct Connect {
    /// The new part, with its side last.
    pub part: Vec<String>,
    /// Where it goes, with the side last.
    pub base: Vec<String>,
    pub entries: Vec<Binding>,
    pub span: Span,
}

impl PartialEq for Connect {
    fn eq(&self, other: &Self) -> bool {
        self.part == other.part && self.base == other.base && self.entries == other.entries
    }
}

/// `scene Drop for 2<s> { ... }`
#[derive(Debug, Clone)]
pub struct Scene {
    pub name: String,
    pub duration: Expr,
    pub entries: Vec<SceneEntry>,
    pub span: Span,
}

impl PartialEq for Scene {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.duration == other.duration && self.entries == other.entries
    }
}

/// A statement inside a `scene`.
#[derive(Debug, Clone, PartialEq)]
pub enum SceneEntry {
    Let(Let),
    Setting(Binding),
    Place(Place),
    Hinge(Hinge),
    Assume(Assume),
}

/// `place tool = Hammer() { at: (0, 0, 50)<cm>, head.temperature: 333<K> }`
#[derive(Debug, Clone)]
pub struct Place {
    pub item: PartDecl,
    pub entries: Vec<Placement>,
    pub span: Span,
}

impl PartialEq for Place {
    fn eq(&self, other: &Self) -> bool {
        self.item == other.item && self.entries == other.entries
    }
}

/// `head.temperature: 333<K>`: a setting of the object or of one of its pieces.
#[derive(Debug, Clone)]
pub struct Placement {
    /// The piece, and last the setting.
    pub path: Vec<String>,
    pub value: Expr,
    pub span: Span,
}

impl PartialEq for Placement {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path && self.value == other.value
    }
}

/// `hinge door to post { at: (0, 0, 1)<m>, axis: (0, 0, 1), length: 5<cm> }`
#[derive(Debug, Clone)]
pub struct Hinge {
    /// The object that turns, and maybe a side of one of its pieces.
    pub part: Vec<String>,
    /// The object that holds it, or `floor`.
    pub base: String,
    pub entries: Vec<Binding>,
    pub span: Span,
}

impl PartialEq for Hinge {
    fn eq(&self, other: &Self) -> bool {
        self.part == other.part && self.base == other.base && self.entries == other.entries
    }
}

/// `assume restitution of structural_steel and oak_along_grain: 0.5`
#[derive(Debug, Clone)]
pub struct Assume {
    pub property: String,
    pub material: String,
    /// The other material, for friction and bounce.
    pub other: Option<String>,
    pub value: Expr,
    pub span: Span,
}

impl PartialEq for Assume {
    fn eq(&self, other: &Self) -> bool {
        self.property == other.property
            && self.material == other.material
            && self.other == other.other
            && self.value == other.value
    }
}
