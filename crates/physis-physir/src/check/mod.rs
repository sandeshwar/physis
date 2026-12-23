//! Dimensional, topological and reference-frame consistency checks.

use physis_syntax::Item;

use crate::Diagnostic;

/// The semantic checker for a parsed module.
#[derive(Debug, Default)]
pub struct Checker;

/// Type-checks a module and returns every diagnostic it finds.
pub fn check(_items: &[Item]) -> Vec<Diagnostic> {
    // TODO(stage1): SI dimension, tensor form, frame and stoichiometry checks.
    unimplemented!("PhysIR checker")
}
