//! Symbolic simplification, symmetry exploitation and adjoint generation.

use physis_syntax::Item;

use crate::Diagnostic;

/// The symbolic transformation pass over a parsed module.
#[derive(Debug, Default)]
pub struct Calculus;

/// Runs the symbolic pass and returns any diagnostics it raises.
pub fn check(_items: &[Item]) -> Vec<Diagnostic> {
    // TODO(stage1): simplification, symmetry and adjoint generation.
    unimplemented!("PhysIR calculus pass")
}
