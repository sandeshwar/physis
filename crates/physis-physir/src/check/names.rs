//! Reject ambiguous bindings before the checker and solver can select
//! different values from a map and a source-ordered list.

use std::collections::BTreeSet;

use physis_syntax::ast::blocks::Block;
use physis_syntax::ast::{Item, Member, SolveClause, Stmt};

use super::{CheckDiagnostic, DiagnosticKind};

/// A species and its concentration field may share a name.
#[derive(Default)]
pub(super) struct Declarations<'a>(BTreeSet<(&'static str, &'a str)>);

impl<'a> Declarations<'a> {
    pub(super) fn check(&mut self, item: &'a Item, diagnostics: &mut Vec<CheckDiagnostic>) {
        let (kind, name) = match item {
            Item::Experiment(_) => return,
            Item::Function(f) => ("function", &f.name),
            Item::Domain(d) => ("domain", &d.name),
            Item::Material(m) => ("material", &m.name),
            Item::Species(s) => ("species", &s.name),
            Item::Field(f) => ("field", &f.name),
            Item::Body(b) => ("body", &b.name),
            Item::Population(p) => ("population", &p.name),
            Item::Law(l) => ("law", &l.name),
            Item::Reaction(r) => ("reaction", &r.name),
            Item::Couple(c) => ("couple", &c.name),
            Item::Solve(s) => ("solve", &s.name),
            Item::Block(Block::Import(_)) => return,
            Item::Block(Block::Object(o)) => ("object", &o.name),
            Item::Block(Block::Scene(s)) => ("scene", &s.name),
        };
        if !self.0.insert((kind, name)) {
            diagnostics.push(duplicate(name, kind, name));
        }

        let mut seen = BTreeSet::new();
        let mut declare = |binding: &'a String| {
            if !seen.insert(binding) {
                diagnostics.push(duplicate(name, "binding", binding));
            }
        };
        match item {
            Item::Domain(d) => d.attributes.iter().for_each(|a| declare(&a.name)),
            Item::Material(m) => m.entries.iter().for_each(|e| declare(&e.name)),
            Item::Species(s) => s.entries.iter().for_each(|e| declare(&e.name)),
            Item::Reaction(r) => r.entries.iter().for_each(|e| declare(&e.name)),
            Item::Body(b) => b.entries.iter().for_each(|e| declare(member_name(e))),
            Item::Population(p) => p.entries.iter().for_each(|e| declare(member_name(e))),
            Item::Law(l) => {
                l.params.iter().for_each(|p| declare(&p.name));
                l.body.iter().filter_map(local_name).for_each(declare);
            }
            Item::Couple(c) => c.body.iter().filter_map(local_name).for_each(declare),
            Item::Solve(s) => {
                for clause in &s.clauses {
                    if let SolveClause::Setting { name, .. } = clause {
                        declare(name);
                    }
                }
            }
            Item::Field(_) | Item::Experiment(_) | Item::Function(_) | Item::Block(_) => {}
        }
    }
}

fn local_name(stmt: &Stmt) -> Option<&String> {
    match stmt {
        Stmt::Let { name, .. } => Some(name),
        _ => None,
    }
}

fn member_name(member: &Member) -> &String {
    match member {
        Member::Field(field) => &field.name,
        Member::Property(binding) => &binding.name,
    }
}

fn duplicate(declaration: &str, kind: &str, name: &str) -> CheckDiagnostic {
    CheckDiagnostic::error(
        declaration,
        DiagnosticKind::DuplicateName {
            name: name.to_owned(),
        },
        format!("duplicate {kind} `{name}`"),
    )
}
