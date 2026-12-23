use crate::ParseError;
use crate::ast::Item;

/// Parses a complete Physis module.
///
/// All errors are collected so the caller can report every syntax problem in
/// one pass rather than stopping at the first.
pub fn parse(source: &str) -> Result<Vec<Item>, Vec<ParseError>> {
    // TODO(stage1): recursive-descent parser over the lexer's token stream.
    let _ = source;
    unimplemented!("Physis parser")
}
