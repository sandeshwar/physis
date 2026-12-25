//! Symbolic simplification, symmetry exploitation and adjoint generation.
//!
//! This module is the typed symbolic layer of PhysIR. [`Term`] is the value
//! level of `physis-syntax`: every node carries a physical [`Dimension`], a
//! discrete topological [`Form`] and a reference [`Frame`]. [`Scope`] builds
//! the symbol table from a parsed module and translates any expression (or a
//! whole [`Law`](physis_syntax::ast::Law)) into terms, reporting constructs it
//! cannot type as diagnostics instead of panicking.
//!
//! On top of that tree the module provides
//!
//! - [`simplify`], which folds literals through [`physis_core::Quantity`],
//!   canonicalises sums and products and applies the exact exterior-derivative
//!   identities ([`curl_of_grad`], [`div_of_curl`], [`grad_of_grad`]);
//! - [`divergence_form`], the boundary-flux structure a conservation law
//!   should claim, ready for the `conserves` checker;
//! - [`check_frames`] and [`check_forms`], which enforce the frame and
//!   topological rules of blueprint sections 5.1 and 5.3.
//!
//! ```
//! use physis_physir::calculus::{Scope, simplify};
//! use physis_syntax::parse;
//!
//! let items = parse("field T : Scalar<K> @Cell over Tank = 293.15<K>").unwrap();
//! let scope = Scope::from_items(&items);
//! let law = parse("law FluidThermal over Tank conserves energy { ∂T/∂t == 0<K/s> }").unwrap();
//! let physis_syntax::Item::Law(law) = &law[0] else { unreachable!() };
//! let equations = scope.translate_law(law).expect("a well-typed thermal balance");
//! assert!(equations[0].lhs.dimension().to_string().contains('K'));
//! let _ = simplify(&equations[0].lhs);
//! ```

mod analysis;
mod scope;
mod simplify;
mod term;

use physis_syntax::Item;
use physis_syntax::Span;

pub use analysis::{DivergenceForm, check_equation, check_forms, check_frames, divergence_form};
pub use scope::{Equation, Scope, Symbol};
pub use simplify::{curl_of_grad, div_of_curl, grad_of_grad, simplify};
pub use term::{FieldFormError, Form, Frame, Statics, Term, TermKind, field_form};

use crate::{Diagnostic, Severity};

/// A diagnostic raised deep inside expression translation.
///
/// Statements and declarations fill in the span of the enclosing construct
/// when these reach the caller; the individual expression nodes do not carry
/// spans yet, so the message still names the offending construct.
pub(crate) fn diagnostic(message: impl Into<String>) -> Diagnostic {
    Diagnostic {
        span: Span::new(0, 0),
        severity: Severity::Error,
        message: message.into(),
    }
}

/// The symbolic transformation pass over a parsed module.
#[derive(Debug, Default)]
pub struct Calculus;

/// Runs the symbolic pass and returns any diagnostics it raises.
///
/// Every law is translated against the fields, bodies and materials declared
/// in `items`; translation diagnostics, frame violations and illegal operator
/// pairs are all reported. Terms that translate cleanly are also simplified, so
/// that a malformed reduction cannot escape the pass.
pub fn check(items: &[Item]) -> Vec<Diagnostic> {
    let scope = Scope::from_items(items);
    let mut diagnostics = Vec::new();
    for item in items {
        let Item::Law(law) = item else {
            continue;
        };
        let before = diagnostics.len();
        match scope.for_law(law).translate_law(law) {
            Ok(equations) => {
                for equation in &equations {
                    diagnostics.extend(check_equation(
                        &simplify(&equation.lhs),
                        &simplify(&equation.rhs),
                    ));
                    diagnostics.extend(check_forms(&equation.lhs));
                    diagnostics.extend(check_forms(&equation.rhs));
                }
            }
            Err(errors) => diagnostics.extend(errors),
        }
        for diagnostic in &mut diagnostics[before..] {
            if diagnostic.span.start == diagnostic.span.end {
                diagnostic.span = law.span;
            }
        }
    }
    diagnostics
}
