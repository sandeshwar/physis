use crate::ast::Item;

/// Renders a module back to canonical Physis source.
pub fn format(items: &[Item]) -> String {
    // TODO(stage1): canonical printer sharing layout rules with the parser.
    let _ = items;
    unimplemented!("Physis formatter")
}
