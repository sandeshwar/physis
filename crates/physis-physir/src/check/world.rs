//! The declaration index the checks resolve names against.

use std::collections::{BTreeMap, BTreeSet};

use crate::calculus::{Form, Scope, Statics};
use crate::check::geometry::{DomainBox, box_attribute, coordinate_unit, domain_space, parse_box};
use crate::check::{CheckDiagnostic, DiagnosticKind};
use physis_core::{Dimension, parse_unit};
use physis_syntax::ast::{
    Body, DomainSet, Expr, ExprKind, Field, Item, Law, Member, Population, Species, Stmt,
    StringPart, TypeRef,
};

/// The atom counts, charge and molar mass of a chemical species.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SpeciesInfo {
    /// Elements and how many atoms of each one molecule carries.
    pub(crate) atoms: BTreeMap<String, i128>,
    /// Net electric charge in elementary units.
    pub(crate) charge: i128,
    /// Molar mass in micrograms per mole, or `None` when an element has no
    /// tabulated atomic mass.
    pub(crate) molar_mass: Option<i128>,
}

impl SpeciesInfo {
    fn from_atoms(atoms: BTreeMap<String, i128>, charge: i128) -> Self {
        let molar_mass = atoms.iter().try_fold(0_i128, |total, (element, count)| {
            let mass = atomic_mass(element)?;
            total.checked_add(count.checked_mul(mass)?)
        });
        Self {
            atoms,
            charge,
            molar_mass,
        }
    }
}

/// Where a field lives, for the `over A \ B` restriction check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FieldSite {
    /// The domain named after `over`, with `self` already resolved.
    pub(crate) domain: Option<String>,
    /// The canonical dimension of the field, when its unit parses.
    pub(crate) dimension: Option<Dimension>,
}

/// Every declaration in a module, indexed by name.
#[derive(Debug, Clone)]
pub(crate) struct World {
    /// Declared domains.
    pub(crate) domains: BTreeSet<String>,
    /// Well-formed `box:` attributes, by domain name.
    pub(crate) boxes: BTreeMap<String, DomainBox>,
    /// Declared materials.
    pub(crate) materials: BTreeSet<String>,
    /// Declared rigid or soft bodies.
    pub(crate) bodies: BTreeSet<String>,
    /// Declared populations.
    pub(crate) populations: BTreeSet<String>,
    /// Declared laws.
    pub(crate) laws: BTreeSet<String>,
    /// The law declarations themselves, for cross-checking couples against
    /// their conservation claims.
    pub(crate) law_decls: Vec<Law>,
    /// Declared reactions.
    pub(crate) reactions: BTreeSet<String>,
    /// Declared species names, including those without a formula.
    pub(crate) declared_species: BTreeSet<String>,
    /// Builtin and declared species.
    pub(crate) species: BTreeMap<String, SpeciesInfo>,
    /// Fields and the domain they are restricted to.
    pub(crate) fields: BTreeMap<String, FieldSite>,
    /// Law-local `let` bindings, which a `couple` may refer to across the
    /// interface (for example `sigma` in a traction balance).
    pub(crate) law_locals: BTreeMap<String, Statics>,
    /// The symbolic scope used to translate expressions.
    pub(crate) scope: Scope,
}

impl World {
    /// Indexes every declaration in `items`.
    pub(crate) fn from_items(items: &[Item]) -> Self {
        let mut world = World {
            domains: BTreeSet::new(),
            boxes: BTreeMap::new(),
            materials: BTreeSet::new(),
            bodies: BTreeSet::new(),
            populations: BTreeSet::new(),
            laws: BTreeSet::new(),
            law_decls: Vec::new(),
            reactions: BTreeSet::new(),
            declared_species: BTreeSet::new(),
            species: builtin_species(),
            fields: BTreeMap::new(),
            law_locals: BTreeMap::new(),
            scope: Scope::from_items(items),
        };
        for item in items {
            match item {
                Item::Domain(domain) => {
                    world.domains.insert(domain.name.clone());
                    world.declare_domain_box(domain);
                }
                Item::Material(material) => {
                    world.materials.insert(material.name.clone());
                }
                Item::Species(species) => {
                    world.declare_species(species);
                }
                Item::Field(field) => {
                    world.declare_field(&field.name, field, field.over.clone());
                }
                Item::Body(body) => {
                    world.bodies.insert(body.name.clone());
                    world.declare_body_fields(body);
                }
                Item::Population(population) => {
                    world.populations.insert(population.name.clone());
                    world.declare_population_fields(population);
                }
                Item::Law(law) => {
                    world.laws.insert(law.name.clone());
                    world.law_decls.push(law.clone());
                }
                Item::Reaction(reaction) => {
                    world.reactions.insert(reaction.name.clone());
                }
                _ => {}
            }
        }
        for item in items {
            if let Item::Law(law) = item {
                world.declare_law_locals(law);
            }
        }
        world
    }

    /// Indexes the `let` locals of a law so a `couple` can resolve terms that
    /// the law declared across the interface.
    fn declare_law_locals(&mut self, law: &Law) {
        let mut scope = self.scope.for_law(law);
        for stmt in &law.body {
            let Stmt::Let {
                name, ty, value, ..
            } = stmt
            else {
                continue;
            };
            let statics = ty
                .as_ref()
                .and_then(|ty| statics_from_type_ref(ty).ok())
                .or_else(|| scope.translate(value).ok().map(|term| term.statics()));
            if let Some(statics) = statics {
                scope.define_local(name.clone(), statics);
                self.law_locals.insert(name.clone(), statics);
            }
        }
    }

    /// Indexes a domain's `box:` attribute when both the type name and the box
    /// are well formed. Malformed boxes are reported by [`super::balance`].
    fn declare_domain_box(&mut self, domain: &physis_syntax::ast::Domain) {
        let Some(space) = domain_space(&domain.ty.name) else {
            return;
        };
        let Some(value) = box_attribute(domain) else {
            return;
        };
        if let Ok(found) = parse_box(value, space, &coordinate_unit(domain)) {
            self.boxes.insert(domain.name.clone(), found);
        }
    }

    /// Every declared box, in domain name order.
    pub(crate) fn boxes(&self) -> impl Iterator<Item = (&String, &DomainBox)> {
        self.boxes.iter()
    }

    /// Whether `name` denotes a domain or a body, both of which may appear in
    /// domain-set expressions such as `∂(Tank ∩ Sphere)`.
    pub(crate) fn is_spatial_entity(&self, name: &str) -> bool {
        self.domains.contains(name) || self.bodies.contains(name) || self.populations.contains(name)
    }

    /// The field site named `name` (qualified or not).
    pub(crate) fn field_site(&self, name: &str) -> Option<&FieldSite> {
        self.fields.get(name)
    }

    /// Whether `name` was declared by a `species` item.
    pub(crate) fn declares_species(&self, name: &str) -> bool {
        self.declared_species.contains(name)
    }

    /// Every declared field with its canonical dimension.
    pub(crate) fn field_dimensions(&self) -> impl Iterator<Item = (&String, Dimension)> + '_ {
        self.fields
            .iter()
            .filter_map(|(name, site)| site.dimension.map(|dimension| (name, dimension)))
    }

    /// A species by exact name, then by stripping `_domain` suffixes used for
    /// field spellings such as `O2_tissue`. A suffix is only stripped when it
    /// names a declared domain, body or population, so an arbitrary spelling
    /// such as `Glucose_bogus` does not silently alias `Glucose`.
    pub(crate) fn species(&self, name: &str) -> Option<&SpeciesInfo> {
        if let Some(species) = self.species.get(name) {
            return Some(species);
        }
        let mut candidate = name;
        while let Some((base, suffix)) = candidate.rsplit_once('_') {
            if !self.suffix_names_entity(suffix) {
                break;
            }
            if let Some(species) = self.species.get(base) {
                return Some(species);
            }
            candidate = base;
        }
        None
    }

    fn suffix_names_entity(&self, suffix: &str) -> bool {
        self.domains
            .iter()
            .chain(self.bodies.iter())
            .chain(self.populations.iter())
            .any(|name| name.eq_ignore_ascii_case(suffix))
    }

    fn declare_species(&mut self, species: &Species) {
        self.declared_species.insert(species.name.clone());
        let Some(atoms) = species_formula(species) else {
            return;
        };
        // An invalid charge is reported by `bindings::check_species`; the
        // species stays in the table with a zero charge so atom and mass
        // balances can still be checked.
        let charge = species_charge(species).ok().flatten().unwrap_or(0);
        self.species
            .insert(species.name.clone(), SpeciesInfo::from_atoms(atoms, charge));
    }

    fn declare_field(&mut self, qualified: &str, field: &Field, domain: Option<String>) {
        let dimension = if field.ty.reaction.is_some() {
            None
        } else {
            match &field.ty.unit {
                Some(unit) => parse_unit(&unit.text).ok().map(|unit| *unit.dimension()),
                None => Some(Dimension::dimensionless()),
            }
        };
        let site = FieldSite { domain, dimension };
        self.fields.insert(qualified.to_string(), site.clone());
        if qualified != field.name {
            self.fields.insert(field.name.clone(), site);
        }
    }

    fn declare_body_fields(&mut self, body: &Body) {
        for member in &body.entries {
            if let Member::Field(field) = member {
                let domain = match field.over.as_deref() {
                    None | Some("self") => Some(body.name.clone()),
                    Some(other) => Some(other.to_string()),
                };
                self.declare_field(&format!("{}.{}", body.name, field.name), field, domain);
            }
        }
    }

    fn declare_population_fields(&mut self, population: &Population) {
        for member in &population.entries {
            if let Member::Field(field) = member {
                let domain = match field.over.as_deref() {
                    None | Some("self") => Some(population.name.clone()),
                    Some(other) => Some(other.to_string()),
                };
                self.declare_field(
                    &format!("{}.{}", population.name, field.name),
                    field,
                    domain,
                );
            }
        }
    }
}

/// The builtin species table. The energy carriers use their real ionic
/// formulas at physiological pH: ATP is ATP^4- (`C10H12N5O13P3`), ADP is
/// ADP^3- (`C10H12N5O10P2`), inorganic phosphate is HPO4^2- (`HO4P`) and the
/// proton is H+. ATP hydrolysis,
/// `ATP + H2O -> ADP + Pi + H`, therefore balances atoms, mass and charge;
/// a lumped `Glucose + 6 O2 -> 6 CO2 + 6 H2O + 32 ATP` does not.
fn builtin_species() -> BTreeMap<String, SpeciesInfo> {
    let mut species = BTreeMap::new();
    let mut insert = |name: &str, formula: &str, charge: i128| {
        if let Some(atoms) = parse_formula(formula) {
            species.insert(name.to_string(), SpeciesInfo::from_atoms(atoms, charge));
        }
    };
    insert("Glucose", "C6H12O6", 0);
    insert("O2", "O2", 0);
    insert("CO2", "CO2", 0);
    insert("H2O", "H2O", 0);
    insert("ATP", "C10H12N5O13P3", -4);
    insert("ADP", "C10H12N5O10P2", -3);
    insert("Pi", "HO4P", -2);
    insert("H", "H", 1);
    species
}

/// Parses a chemical formula such as `C6H12O6` into element counts.
pub(crate) fn parse_formula(text: &str) -> Option<BTreeMap<String, i128>> {
    let mut counts: BTreeMap<String, i128> = BTreeMap::new();
    let mut chars = text.chars().peekable();
    while let Some(first) = chars.next() {
        if !first.is_ascii_uppercase() {
            return None;
        }
        let mut element = String::from(first);
        if let Some(next) = chars.peek().copied()
            && next.is_ascii_lowercase()
            && let Some(next) = chars.next()
        {
            element.push(next);
        }
        let mut digits = String::new();
        while let Some(digit) = chars.peek().copied() {
            if digit.is_ascii_digit() {
                digits.push(digit);
                chars.next();
            } else {
                break;
            }
        }
        let count = if digits.is_empty() {
            1
        } else {
            digits.parse::<i128>().ok()?
        };
        let entry = counts.entry(element).or_insert(0_i128);
        *entry = entry.checked_add(count)?;
    }
    if counts.is_empty() {
        None
    } else {
        Some(counts)
    }
}

/// The standard atomic weights used for mass balance, in micrograms per mole.
pub(crate) fn atomic_mass(element: &str) -> Option<i128> {
    Some(match element {
        "H" => 1_008_000,
        "C" => 12_011_000,
        "N" => 14_007_000,
        "O" => 15_999_000,
        "P" => 30_974_000,
        "S" => 32_060_000,
        "Na" => 22_990_000,
        "K" => 39_098_000,
        "Ca" => 40_078_000,
        "Mg" => 24_305_000,
        "Cl" => 35_453_000,
        "Fe" => 55_845_000,
        "Zn" => 65_380_000,
        "Cu" => 63_546_000,
        "Mn" => 54_938_000,
        "Co" => 58_933_000,
        "Se" => 78_971_000,
        "I" => 126_904_000,
        _ => return None,
    })
}

fn species_formula(species: &Species) -> Option<BTreeMap<String, i128>> {
    species.entries.iter().find_map(|binding| {
        if binding.name != "formula" {
            return None;
        }
        match &binding.value.kind {
            ExprKind::String(text) | ExprKind::Ident(text) => parse_formula(text),
            _ => None,
        }
    })
}

fn species_charge(species: &Species) -> Result<Option<i128>, String> {
    for binding in &species.entries {
        if binding.name == "charge" {
            return dimensionless_integer(&binding.value).map(Some);
        }
    }
    Ok(None)
}

/// Evaluates a dimensionless expression to an integer, e.g. `1`, `1.0`,
/// `1<1>` or `-2 + 1`. Used for species charges.
pub(crate) fn dimensionless_integer(expr: &Expr) -> Result<i128, String> {
    let value = dimensionless_number(expr)?;
    if !value.is_finite() {
        return Err("must be finite".to_string());
    }
    if value.fract() != 0.0 {
        return Err(format!("must be an integer, found `{value}`"));
    }
    if value < i128::MIN as f64 || value > i128::MAX as f64 {
        return Err(format!("is out of range for an integer, found `{value}`"));
    }
    Ok(value as i128)
}

fn dimensionless_number(expr: &Expr) -> Result<f64, String> {
    match &expr.kind {
        ExprKind::Number(text) => text
            .parse::<f64>()
            .map_err(|_| format!("`{text}` is not a number")),
        ExprKind::Quantity { value, unit } => {
            let unit = parse_unit(&unit.text)
                .map_err(|_| format!("unit `{}` is not parseable", unit.text))?;
            if !unit.dimension().is_dimensionless() {
                return Err(format!(
                    "must be dimensionless, found `{}`",
                    unit.dimension()
                ));
            }
            Ok(dimensionless_number(value)? * unit.scale())
        }
        ExprKind::Unary {
            op: physis_syntax::ast::UnaryOp::Neg,
            expr,
        } => Ok(-dimensionless_number(expr)?),
        ExprKind::Unary {
            op: physis_syntax::ast::UnaryOp::Pos,
            expr,
        } => dimensionless_number(expr),
        ExprKind::Binary { op, lhs, rhs } => {
            let left = dimensionless_number(lhs)?;
            let right = dimensionless_number(rhs)?;
            match op {
                physis_syntax::ast::BinOp::Add => Ok(left + right),
                physis_syntax::ast::BinOp::Sub => Ok(left - right),
                physis_syntax::ast::BinOp::Mul => Ok(left * right),
                physis_syntax::ast::BinOp::Div => {
                    if right == 0.0 {
                        Err("divides by zero".to_string())
                    } else {
                        Ok(left / right)
                    }
                }
                physis_syntax::ast::BinOp::Pow => {
                    if right.fract() != 0.0 || !right.is_finite() {
                        return Err("must use an integer exponent".to_string());
                    }
                    if !(-i32::MAX as f64..=i32::MAX as f64).contains(&right) {
                        return Err("has an out-of-range exponent".to_string());
                    }
                    Ok(left.powi(right as i32))
                }
                _ => Err("must use `+`, `-`, `*`, `/` or `^`".to_string()),
            }
        }
        ExprKind::Ident(name) => Err(format!(
            "must be a constant expression; `{name}` is not a value"
        )),
        _ => Err("must be a dimensionless numeric expression".to_string()),
    }
}

/// Flattens a domain-set expression into the names it mentions.
pub(crate) fn domain_names(set: &DomainSet) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    collect_domain_names(set, &mut names);
    names
}

fn collect_domain_names(set: &DomainSet, names: &mut BTreeSet<String>) {
    match set {
        DomainSet::Name(name) => {
            names.insert(name.clone());
        }
        DomainSet::Union(lhs, rhs) | DomainSet::Inter(lhs, rhs) | DomainSet::Diff(lhs, rhs) => {
            collect_domain_names(lhs, names);
            collect_domain_names(rhs, names);
        }
        DomainSet::Boundary(inner) => collect_domain_names(inner, names),
    }
}

/// The names on the right of every set difference in `set`.
pub(crate) fn removed_names(set: &DomainSet) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    collect_removed(set, &mut names);
    names
}

fn collect_removed(set: &DomainSet, names: &mut BTreeSet<String>) {
    match set {
        DomainSet::Name(_) => {}
        DomainSet::Diff(lhs, rhs) => {
            collect_removed(lhs, names);
            collect_domain_names(rhs, names);
            collect_removed(rhs, names);
        }
        DomainSet::Union(lhs, rhs) | DomainSet::Inter(lhs, rhs) => {
            collect_removed(lhs, names);
            collect_removed(rhs, names);
        }
        DomainSet::Boundary(inner) => collect_removed(inner, names),
    }
}

/// Collects identifier and dotted member references in value expressions,
/// keeping resolved dotted member paths (such as `Water.T_ref`) intact instead
/// of also inserting their owner prefix (`Water`).
pub(crate) fn value_references<'a>(
    scope: &crate::calculus::Scope,
    expressions: impl IntoIterator<Item = &'a Expr>,
) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for expr in expressions {
        collect_value_references(scope, expr, &mut names);
    }
    names
}

fn collect_value_references(
    scope: &crate::calculus::Scope,
    expr: &Expr,
    names: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Ident(name) => {
            names.insert(name.clone());
        }
        ExprKind::Member { .. } => {
            if let Some(dotted) = dotted_name(expr) {
                if scope.translate(expr).is_err() {
                    names.insert(dotted);
                }
            } else if let ExprKind::Member { base, .. } = &expr.kind {
                collect_value_references(scope, base, names);
            }
        }
        ExprKind::Number(_) | ExprKind::Bool(_) | ExprKind::String(_) | ExprKind::GradOp => {}
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                if let StringPart::Expr(expr) = part {
                    collect_value_references(scope, expr, names);
                }
            }
        }
        ExprKind::Tuple(items) => {
            for item in items {
                collect_value_references(scope, item, names);
            }
        }
        ExprKind::Quantity { value, .. } => collect_value_references(scope, value, names),
        ExprKind::Unary { expr, .. }
        | ExprKind::Grad(expr)
        | ExprKind::Divergence(expr)
        | ExprKind::Curl(expr)
        | ExprKind::MaterialDerivative(expr)
        | ExprKind::FrameConversion { expr, .. }
        | ExprKind::Abs(expr)
        | ExprKind::Where(expr) => collect_value_references(scope, expr, names),
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_value_references(scope, lhs, names);
            collect_value_references(scope, rhs, names);
        }
        ExprKind::Call { callee, args } => {
            collect_value_references(scope, callee, names);
            for arg in args {
                match arg {
                    physis_syntax::ast::Argument::Positional(expr)
                    | physis_syntax::ast::Argument::Named { value: expr, .. } => {
                        collect_value_references(scope, expr, names);
                    }
                }
            }
        }
        ExprKind::Restrict { base, .. } | ExprKind::Partial { expr: base, .. } => {
            collect_value_references(scope, base, names);
        }
        ExprKind::Index { base, index } => {
            collect_value_references(scope, base, names);
            collect_value_references(scope, index, names);
        }
        ExprKind::Integral {
            integrand, measure, ..
        } => {
            collect_value_references(scope, integrand, names);
            if let Some(measure) = measure {
                names.insert(measure.clone());
            }
        }
    }
}

/// Every identifier and dotted member path mentioned by `expr`.
pub(crate) fn expressions_identifiers<'a>(
    expressions: impl IntoIterator<Item = &'a Expr>,
) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for expr in expressions {
        collect_identifiers(expr, &mut names);
    }
    names
}

fn collect_identifiers(expr: &Expr, names: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Ident(name) => {
            names.insert(name.clone());
        }
        ExprKind::Member { base, .. } => {
            if let Some(dotted) = dotted_name(expr) {
                names.insert(dotted);
            }
            collect_identifiers(base, names);
        }
        ExprKind::Number(_) | ExprKind::Bool(_) | ExprKind::String(_) | ExprKind::GradOp => {}
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                if let StringPart::Expr(expr) = part {
                    collect_identifiers(expr, names);
                }
            }
        }
        ExprKind::Tuple(items) => {
            for item in items {
                collect_identifiers(item, names);
            }
        }
        ExprKind::Quantity { value, .. } => collect_identifiers(value, names),
        ExprKind::Unary { expr, .. }
        | ExprKind::Grad(expr)
        | ExprKind::Divergence(expr)
        | ExprKind::Curl(expr)
        | ExprKind::MaterialDerivative(expr)
        | ExprKind::FrameConversion { expr, .. }
        | ExprKind::Abs(expr)
        | ExprKind::Where(expr) => collect_identifiers(expr, names),
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_identifiers(lhs, names);
            collect_identifiers(rhs, names);
        }
        ExprKind::Call { callee, args } => {
            collect_identifiers(callee, names);
            for arg in args {
                match arg {
                    physis_syntax::ast::Argument::Positional(expr) => {
                        collect_identifiers(expr, names)
                    }
                    physis_syntax::ast::Argument::Named { value, .. } => {
                        collect_identifiers(value, names)
                    }
                }
            }
        }
        ExprKind::Restrict { base, .. } | ExprKind::Partial { expr: base, .. } => {
            collect_identifiers(base, names);
        }
        ExprKind::Index { base, index } => {
            collect_identifiers(base, names);
            collect_identifiers(index, names);
        }
        ExprKind::Integral {
            integrand, measure, ..
        } => {
            collect_identifiers(integrand, names);
            if let Some(measure) = measure {
                names.insert(measure.clone());
            }
        }
    }
}

/// The base expression of every `x|_S` restriction in `expr`.
pub(crate) fn restricted_variables<'a>(
    expressions: impl IntoIterator<Item = &'a Expr>,
) -> Vec<&'a Expr> {
    let mut found = Vec::new();
    for expr in expressions {
        collect_restricted(expr, &mut found);
    }
    found
}

fn collect_restricted<'a>(expr: &'a Expr, found: &mut Vec<&'a Expr>) {
    if let ExprKind::Restrict { base, .. } = &expr.kind {
        found.push(base);
    }
    match &expr.kind {
        ExprKind::Tuple(items) => {
            for item in items {
                collect_restricted(item, found);
            }
        }
        ExprKind::Quantity { value, .. } => collect_restricted(value, found),
        ExprKind::Unary { expr, .. }
        | ExprKind::Grad(expr)
        | ExprKind::Divergence(expr)
        | ExprKind::Curl(expr)
        | ExprKind::MaterialDerivative(expr)
        | ExprKind::FrameConversion { expr, .. }
        | ExprKind::Abs(expr)
        | ExprKind::Where(expr)
        | ExprKind::Restrict { base: expr, .. }
        | ExprKind::Partial { expr, .. } => collect_restricted(expr, found),
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_restricted(lhs, found);
            collect_restricted(rhs, found);
        }
        ExprKind::Call { callee, args } => {
            collect_restricted(callee, found);
            for arg in args {
                match arg {
                    physis_syntax::ast::Argument::Positional(expr) => {
                        collect_restricted(expr, found)
                    }
                    physis_syntax::ast::Argument::Named { value, .. } => {
                        collect_restricted(value, found)
                    }
                }
            }
        }
        ExprKind::Member { base, .. } => collect_restricted(base, found),
        ExprKind::Index { base, index } => {
            collect_restricted(base, found);
            collect_restricted(index, found);
        }
        ExprKind::Integral {
            integrand, measure, ..
        } => {
            collect_restricted(integrand, found);
            let _ = measure;
        }
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                if let StringPart::Expr(expr) = part {
                    collect_restricted(expr, found);
                }
            }
        }
        ExprKind::Ident(_)
        | ExprKind::Number(_)
        | ExprKind::Bool(_)
        | ExprKind::String(_)
        | ExprKind::GradOp => {}
    }
}

/// The final dotted name of a member chain, e.g. `Sphere.T_s`.
pub(crate) fn dotted_name(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(name) => Some(name.clone()),
        ExprKind::Member { base, name } => Some(format!("{}.{}", dotted_name(base)?, name)),
        _ => None,
    }
}

/// The topological form a type name denotes, if any.
pub(crate) fn form_of(name: &str) -> Option<Form> {
    Form::from_name(name)
}

/// Why a `let` annotation cannot be turned into static properties.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AnnotationError {
    /// The unit argument does not parse.
    Unit(String),
    /// The type name does not denote a known form.
    Form(String),
}

impl AnnotationError {
    /// The checker diagnostic this annotation failure becomes.
    pub(crate) fn into_kind(self) -> DiagnosticKind {
        match self {
            AnnotationError::Unit(unit) => DiagnosticKind::UnitNotParseable { unit },
            AnnotationError::Form(detail) => DiagnosticKind::TopologicalForm { detail },
        }
    }
}

/// Statics from a `let` annotation such as `Vector<m/s>`.
pub(crate) fn statics_from_type_ref(ty: &TypeRef) -> Result<Statics, AnnotationError> {
    let dimension = match &ty.arg {
        Some(text) => *parse_unit(text)
            .map_err(|_| AnnotationError::Unit(text.clone()))?
            .dimension(),
        None => Dimension::dimensionless(),
    };
    let form = form_of(&ty.name).ok_or_else(|| {
        AnnotationError::Form(format!(
            "cannot determine the topological form of type `{}`",
            ty.name
        ))
    })?;
    Ok(Statics::new(dimension, form, None))
}

/// Builds an error diagnostic.
pub(crate) fn error(
    declaration: &str,
    kind: DiagnosticKind,
    detail: impl Into<String>,
) -> CheckDiagnostic {
    CheckDiagnostic::error(declaration, kind, detail)
}

/// Builds a warning diagnostic.
pub(crate) fn warning(
    declaration: &str,
    kind: DiagnosticKind,
    detail: impl Into<String>,
) -> CheckDiagnostic {
    CheckDiagnostic::warning(declaration, kind, detail)
}

#[cfg(test)]
mod tests {
    use super::parse_formula;

    #[test]
    fn parse_formula_returns_none_on_overflow() {
        let huge = format!("H{}", i128::MAX);
        assert!(parse_formula(&format!("{huge}H1")).is_none());
    }
}
