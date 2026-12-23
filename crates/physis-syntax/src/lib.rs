//! Lexer, AST, parser and formatter for Physis source files.

pub mod ast;
pub mod format;
pub mod lexer;
pub mod parser;

pub use ast::Item;
pub use format::format;
pub use parser::parse;

/// A half-open byte range in the source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }
}

/// A syntax error anchored to the source range that caused it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub span: Span,
    pub message: String,
}
