//! Dimensional, topological and reference-frame consistency checks.
//!
//! The checker runs over a parsed module before any numerical code is
//! generated. It reports, for each declaration in source order,
//!
//! - dimensional mismatches in laws, `let` annotations and declared field units;
//! - conservation claims that no divergence or time-derivative term supports;
//! - stoichiometric imbalances in reactions (atoms, mass and charge);
//! - Eulerian/Lagrangian frame mistakes;
//! - illegal differential-operator forms and inconsistent `couple` interfaces;
//! - references to domains, materials, bodies and fields that do not exist.
//!
//! Diagnostics carry the source span of the offending statement or declaration
//! and name the declaration in their message. [`check`] returns the plain
//! [`Diagnostic`] stream the rest of the compiler consumes; [`diagnose`]
//! additionally exposes a typed [`DiagnosticKind`] for tests and tooling.

mod balance;
mod bindings;
mod body;
mod conservation;
pub mod experiment;
mod geometry;
mod interface;
mod names;
mod population;
mod stoichiometry;
mod units;
mod world;

use physis_core::Dimension;
use physis_syntax::ast::blocks::Block;
use physis_syntax::{Item, Span};

pub use self::geometry::domain_bounds_si;
use self::world::World;
use crate::calculus::Form;
use crate::{Diagnostic, Severity};

/// The category of a checker diagnostic.
///
/// Tests match on these variants instead of message text, so wording can
/// improve without breaking the negative corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagnosticKind {
    /// A declaration or binding is ambiguous.
    DuplicateName { name: String },
    /// An unknown experiment, invalid setting or incompatible combination.
    Experiment { detail: String },
    /// Building blocks and other declarations in one module.
    MixedModule,
    /// Two values that must agree carry different canonical dimensions.
    DimensionMismatch {
        /// The dimension found on the declared or left side.
        left: Dimension,
        /// The dimension found on the annotated or right side.
        right: Dimension,
    },
    /// A unit expression does not parse.
    UnitNotParseable {
        /// The offending unit text.
        unit: String,
    },
    /// A dimensional or algebraic error discovered while typing an expression.
    Dimensional {
        /// The underlying explanation.
        detail: String,
    },
    /// A `conserves` clause has no matching divergence or conserved density.
    ConservationMissing {
        /// The claimed invariant.
        quantity: String,
    },
    /// A `conserves` clause only has divergences of the wrong quantity.
    ConservationFluxMismatch {
        /// The claimed invariant.
        quantity: String,
        /// The flux dimensions that were found instead.
        found: Vec<Dimension>,
    },
    /// A `conserves` clause has its flux divergence with the same sign as the
    /// conserved-density time derivative.
    ConservationSign {
        /// The claimed invariant.
        quantity: String,
    },
    /// A `conserves` clause is balanced by a source or sink with no flux
    /// divergence, so it is not a strict conservation law.
    ConservationSource {
        /// The claimed invariant.
        quantity: String,
    },
    /// A reaction claims a conservation invariant that stoichiometry cannot
    /// establish or that the checker does not support.
    ReactionConservation {
        /// The claimed invariant.
        quantity: String,
    },
    /// A reaction claims a balance the checker cannot verify, such as molar
    /// mass for an element without a tabulated atomic weight.
    UnverifiableBalance {
        /// The claimed invariant.
        quantity: String,
        /// Why the balance cannot be verified.
        detail: String,
    },
    /// A material binding is physically inadmissible, such as a negative
    /// density or heat capacity.
    MaterialProperty {
        /// The binding name.
        binding: String,
        /// Why the value was rejected.
        detail: String,
    },
    /// A species binding is malformed or unsupported, such as a non-integer
    /// charge or the unsupported `atoms` binding.
    SpeciesProperty {
        /// The binding name.
        binding: String,
        /// Why the binding was rejected.
        detail: String,
    },
    /// A `conserves` clause has a non-zero boundary term that the checker
    /// cannot prove cancels.
    ConservationBoundary {
        /// The claimed invariant.
        quantity: String,
        /// The boundary surface, when one is written.
        surface: Option<String>,
    },
    /// A `conserves` clause matches divergences whose named flux symbols are
    /// not the same, or a boundary flux that is not the divergence flux.
    ConservationFluxSymbol {
        /// The claimed invariant.
        quantity: String,
        /// The flux symbol expected from the divergence.
        expected: String,
        /// The conflicting flux symbol that was found.
        found: String,
    },
    /// A conservation claim the checker has no dimension table for.
    UnknownConservation {
        /// The claimed invariant.
        quantity: String,
    },
    /// A reaction does not balance one element.
    AtomImbalance {
        /// The element symbol.
        element: String,
        /// Reactant atom count.
        reactants: i128,
        /// Product atom count.
        products: i128,
    },
    /// A reaction does not balance mass (in micrograms per mole).
    MassImbalance {
        /// Reactant molar mass.
        reactants: i128,
        /// Product molar mass.
        products: i128,
    },
    /// A reaction does not balance electric charge.
    ChargeImbalance {
        /// Reactant charge.
        reactants: i128,
        /// Product charge.
        products: i128,
    },
    /// A species has no formula in the builtin or declared table.
    UnknownSpecies {
        /// The species name as written.
        name: String,
    },
    /// A stoichiometric coefficient is not an integer.
    BadCoefficient {
        /// The coefficient text as written.
        text: String,
    },
    /// A term mixes Eulerian and Lagrangian quantities, or uses the wrong
    /// derivative for the frame.
    FrameViolation {
        /// The underlying explanation.
        detail: String,
    },
    /// An operand form is illegal for a differential operator, or a term's
    /// static type disagrees with its operands.
    TopologicalForm {
        /// The underlying explanation.
        detail: String,
    },
    /// The two sides of a `couple` equation disagree across the boundary.
    CoupleDimensionMismatch {
        /// Left-hand dimension.
        left: Dimension,
        /// Right-hand dimension.
        right: Dimension,
    },
    /// A `couple`'s named surface is not declared as a boundary.
    CoupleSurfaceNotBoundary {
        /// The surface name as written.
        surface: String,
    },
    /// A `couple`'s surface names an entity the couple body never references.
    CoupleSurfaceUnrelatedEntity {
        /// The domain or body named by the surface.
        entity: String,
    },
    /// A `couple` body references an entity its surface does not name.
    CoupleSurfaceMissingEntity {
        /// The domain or body referenced by the couple body.
        entity: String,
    },
    /// A boundary intersection names the same entity on both sides, as in
    /// `∂(A ∩ A)`.
    CoupleSurfaceSelfIntersection {
        /// The repeated entity.
        entity: String,
    },
    /// Two sides of a flux-continuity couple carry opposite signs.
    CoupleFluxSignMismatch {
        /// Whether the left-hand side is negated.
        left_negated: bool,
        /// Whether the right-hand side is negated.
        right_negated: bool,
    },
    /// Two sides of a flux-continuity couple carry different topological forms.
    CoupleFluxFormMismatch {
        /// Left-hand form.
        left: Form,
        /// Right-hand form.
        right: Form,
    },
    /// A flux-continuity couple's boundary flux dimension does not match the
    /// conserved flux the adjacency law declares with `conserves`.
    CoupleFluxMismatch {
        /// The conserved quantity.
        quantity: String,
        /// The law that declares the conserved flux.
        law: String,
        /// The conserved flux dimension the law declares.
        expected: Dimension,
        /// The boundary flux dimension found in the couple.
        found: Dimension,
    },
    /// A flux-continuity couple's boundary flux uses symbols that do not match
    /// the divergence flux of the conservation law on that side.
    CoupleFluxSymbolMismatch {
        /// The conserved quantity.
        quantity: String,
        /// The law that declares the conserved flux.
        law: String,
        /// The symbols the law's divergence uses for the flux.
        expected: String,
        /// The symbols found in the couple's boundary flux.
        found: String,
    },
    /// A traction binding does not carry force per area.
    CoupleTractionMismatch {
        /// The dimension a traction must have (`Pa`).
        expected: Dimension,
        /// The dimension that was found instead.
        found: Dimension,
    },
    /// A traction binding is not a vector (Force-per-area / Traction).
    CoupleTractionFormMismatch {
        /// The form that was found instead of a vector.
        found: Form,
    },
    /// A restricted boundary variable is not declared.
    UndeclaredBoundaryVariable {
        /// The variable name as written.
        name: String,
    },
    /// A law over a set difference mentions a field restricted to the removed set.
    RemovedSetReference {
        /// The field name as written.
        field: String,
        /// The removed domain the field belongs to.
        domain: String,
    },
    /// A referenced entity is not declared.
    UndefinedReference {
        /// The name as written.
        name: String,
    },
    /// A `timestep` setting names an unknown method.
    UnknownTimestepMethod {
        /// The method name as written.
        name: String,
    },
    /// A recognised solve setting does not have the shape the checker expects.
    InvalidSolveSetting {
        /// The setting name as written.
        setting: String,
    },
    /// A domain type or body shape name is not a known geometry.
    UnknownGeometryType {
        /// The name as written.
        name: String,
    },
    /// A `box:` attribute does not have one range per space dimension.
    DomainBoxArity {
        /// The domain whose box is malformed.
        domain: String,
        /// How many components its type needs.
        expected: usize,
        /// How many the attribute has.
        found: usize,
    },
    /// A domain attribute has the wrong shape or an out-of-range value.
    DomainAttribute {
        /// The attribute name, e.g. `adaptive` or `inflow`.
        attribute: String,
        /// Why the value was rejected.
        detail: String,
    },
    /// A material or species binding carries the wrong dimension.
    BindingDimension {
        /// The binding name.
        binding: String,
        /// The dimension its property requires.
        expected: Dimension,
        /// The dimension found on the value.
        found: Dimension,
    },
    /// A declaration binding or property carries the wrong kind of value, such
    /// as a number where a string label or formula is expected.
    BindingType {
        /// The binding name.
        binding: String,
        /// What kind of value the property requires.
        expected: String,
    },
    /// A material declares the same phase more than once.
    DuplicatePhase {
        /// The phase name as written.
        phase: String,
    },
    /// A constitutive equation's expression has the wrong dimension for its
    /// target binding.
    ConstitutiveDimension {
        /// The target binding named by the equation.
        target: String,
        /// The dimension the target binding carries.
        expected: Dimension,
        /// The dimension found on the right-hand side.
        found: Dimension,
    },
    /// A reaction's `rate` names a rate law the checker does not know.
    UnknownRateLaw {
        /// The rate-law name as written.
        name: String,
    },
    /// A reaction's `rate` law is malformed or has a missing argument.
    RateLaw {
        /// Why the rate law was rejected.
        detail: String,
    },
    /// A body shape call does not have one coordinate per space dimension.
    ShapeArity {
        /// The body whose shape is malformed.
        body: String,
        /// The shape type name.
        shape: String,
        /// How many coordinates the shape needs.
        expected: usize,
        /// How many it has.
        found: usize,
    },
    /// A body shape call omits a required argument.
    MissingShapeArgument {
        /// The body whose shape is incomplete.
        body: String,
        /// The shape type name.
        shape: String,
        /// The missing argument name.
        argument: String,
    },
    /// A `SoftBody` omits the `<Material>` type argument.
    MissingBodyMaterial {
        /// The body missing its material.
        body: String,
    },
    /// A `SoftBody` omits its `shape` property.
    MissingBodyShape {
        /// The body missing its shape.
        body: String,
    },
    /// A body's shape region is not contained in a domain's box.
    BodyOutsideDomain {
        /// The body that escapes.
        body: String,
        /// The domain whose box it escapes.
        domain: String,
    },
    /// A body property has the wrong shape, dimension or value.
    BodyProperty {
        /// The property name, e.g. `gravity` or `yield_stress`.
        property: String,
        /// Why the value was rejected.
        detail: String,
    },
    /// A population omits its species, or names an undeclared species.
    PopulationSpecies {
        /// The species name as written, when one was supplied.
        name: Option<String>,
    },
    /// A population property is missing or malformed.
    PopulationProperty {
        /// The property name, e.g. `count`, `birth` or `death`.
        property: String,
        /// Why the value was rejected.
        detail: String,
    },
}

/// A checker diagnostic with its declaration name and typed category.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckDiagnostic {
    /// The declaration the diagnostic came from.
    pub declaration: String,
    /// The typed category.
    pub kind: DiagnosticKind,
    /// The compiler-facing diagnostic.
    pub diagnostic: Diagnostic,
}

impl CheckDiagnostic {
    fn error(declaration: &str, kind: DiagnosticKind, detail: impl Into<String>) -> Self {
        Self::new(declaration, kind, Severity::Error, detail)
    }

    fn warning(declaration: &str, kind: DiagnosticKind, detail: impl Into<String>) -> Self {
        Self::new(declaration, kind, Severity::Warning, detail)
    }

    fn new(
        declaration: &str,
        kind: DiagnosticKind,
        severity: Severity,
        detail: impl Into<String>,
    ) -> Self {
        let detail = detail.into();
        let message = format!("{declaration}: {detail}");
        Self {
            declaration: declaration.to_string(),
            kind,
            diagnostic: Diagnostic {
                span: Span::new(0, 0),
                severity,
                message,
            },
        }
    }

    /// Fills an unset span with the enclosing declaration or statement.
    pub(crate) fn fill_span(&mut self, span: Span) {
        if self.diagnostic.span.start == self.diagnostic.span.end {
            self.diagnostic.span = span;
        }
    }
}

/// Type-checks a module and returns every diagnostic it finds.
///
/// Diagnostics are ordered by declaration, in source order.
pub fn check(items: &[Item]) -> Vec<Diagnostic> {
    diagnose(items)
        .into_iter()
        .map(|found| found.diagnostic)
        .collect()
}

/// Type-checks a module and returns typed diagnostics.
pub fn diagnose(items: &[Item]) -> Vec<CheckDiagnostic> {
    let world = World::from_items(items);
    let mut diagnostics = Vec::new();
    let mut names = names::Declarations::default();
    for item in items {
        let before = diagnostics.len();
        names.check(item, &mut diagnostics);
        diagnostics.extend(units::check_item_units(item));
        match item {
            Item::Experiment(model) => {
                if items.len() != 1 {
                    diagnostics.push(CheckDiagnostic::error(
                        &model.model,
                        DiagnosticKind::Experiment {
                            detail: "mixed module".into(),
                        },
                        "an experiment must be the only declaration in the module",
                    ));
                }
                if let Err(errors) = experiment::compile(model) {
                    diagnostics.extend(errors);
                }
            }
            // Their contents are checked by building them, which needs the
            // imported files and the materials library.
            Item::Block(block) => {
                if items.iter().any(|item| !matches!(item, Item::Block(_))) {
                    let name = match block {
                        Block::Import(import) => &import.path,
                        Block::Object(object) => &object.name,
                        Block::Scene(scene) => &scene.name,
                    };
                    diagnostics.push(CheckDiagnostic::error(
                        name,
                        DiagnosticKind::MixedModule,
                        "`import`, `object` and `scene` cannot share a module with other declarations",
                    ));
                }
            }
            Item::Domain(domain) => {
                diagnostics.extend(balance::check_domain(&world, domain));
            }
            Item::Material(material) => {
                diagnostics.extend(bindings::check_material(&world, material));
            }
            Item::Species(species) => {
                diagnostics.extend(bindings::check_species(&world, species));
            }
            Item::Field(field) => {
                diagnostics.extend(balance::check_field(
                    &world,
                    &field.name,
                    field,
                    crate::calculus::Frame::Eulerian,
                ));
            }
            Item::Body(body) => {
                diagnostics.extend(balance::check_body_declaration(&world, body));
                diagnostics.extend(balance::check_body(&world, &body.name, &body.entries));
                diagnostics.extend(balance::check_body_geometry(&world, body));
                diagnostics.extend(body::check_body_properties(&world, body));
            }
            Item::Population(population) => {
                diagnostics.extend(balance::check_body(
                    &world,
                    &population.name,
                    &population.entries,
                ));
                diagnostics.extend(population::check_population(&world, population));
            }
            Item::Law(law) => diagnostics.extend(balance::check_law(&world, law)),
            Item::Reaction(reaction) => {
                diagnostics.extend(bindings::check_reaction(&world, reaction));
                diagnostics.extend(stoichiometry::check_reaction(&world, reaction));
            }
            Item::Couple(couple) => diagnostics.extend(interface::check_couple(&world, couple)),
            Item::Solve(solve) => diagnostics.extend(interface::check_solve(&world, solve)),
            Item::Function(function) => {
                diagnostics.extend(balance::check_function(&world, function));
            }
        }
        for diagnostic in &mut diagnostics[before..] {
            diagnostic.fill_span(item.span());
        }
    }
    diagnostics
}
