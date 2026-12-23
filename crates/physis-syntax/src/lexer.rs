//! Tokenizer for Physis source.

use crate::Span;

// TODO(stage1): token kinds, Unicode/ASCII operator folding and the scanner.

/// A token kind produced by the lexer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Placeholder,
}

/// A token with its source span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}
