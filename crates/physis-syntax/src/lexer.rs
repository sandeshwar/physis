//! Tokenizer for Physis source.

use crate::{ParseError, Span};

/// A token kind produced by the lexer.
///
/// Words such as `domain`, `material`, `grad` and `cross` are lexed as
/// [`TokenKind::Ident`]; the parser treats them contextually so a material may
/// be named `Water` and a field may be named `T`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Ident(String),
    Number(String),
    Str(String),
    RawStr(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Semicolon,
    Dot,
    DotDot,
    Eq,
    EqEq,
    Arrow,
    PlusEq,
    MinusEq,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    Backslash,
    At,
    Bar,
    BarBar,
    Amp,
    AmpAmp,
    Lt,
    Gt,
    Le,
    Ge,
    NotEq,
    Bang,
    Underscore,
    Nabla,
    Partial,
    Integral,
    MiddleDot,
    Times,
    Equiv,
    Inter,
    Union,
    Eof,
    Error,
}

/// A token with its source span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Splits source into tokens plus any lexical errors.
///
/// The returned stream always ends with a single [`TokenKind::Eof`] token, so
/// the parser can rely on a sentinel instead of bounds checks.
pub fn lex(source: &str) -> (Vec<Token>, Vec<ParseError>) {
    let mut tokens = Vec::new();
    let mut errors = Vec::new();
    let mut i = 0;

    while i < source.len() {
        let Some(ch) = source[i..].chars().next() else {
            break;
        };

        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }

        if ch == '/' && starts_with(source, i, "//") {
            i = find_line_end(source, i);
            continue;
        }

        if ch == '/' && starts_with(source, i, "/*") {
            match source[i + 2..].find("*/") {
                Some(offset) => i = i + 2 + offset + 2,
                None => {
                    errors.push(error(
                        i,
                        source.len(),
                        "unterminated block comment".to_string(),
                    ));
                    i = source.len();
                }
            }
            continue;
        }

        if let Some((content_start, hashes)) = raw_string_prefix(source, i) {
            let start = i;
            let (value, end, terminated) = match raw_string_end(source, content_start, hashes) {
                Some(end) => (
                    source
                        .get(content_start..end - 1 - hashes)
                        .unwrap_or_default()
                        .to_string(),
                    end,
                    true,
                ),
                None => (
                    source.get(content_start..).unwrap_or_default().to_string(),
                    source.len(),
                    false,
                ),
            };
            if !terminated {
                errors.push(error(start, end, "unterminated raw string".to_string()));
            }
            tokens.push(Token {
                kind: TokenKind::RawStr(value),
                span: Span::new(start, end),
            });
            i = end;
            continue;
        }

        if ch == '"' {
            let start = i;
            let mut j = i + ch.len_utf8();
            let mut value = String::new();
            let mut terminated = false;
            while j < source.len() {
                let Some(c) = source[j..].chars().next() else {
                    break;
                };
                match c {
                    '"' => {
                        j += c.len_utf8();
                        terminated = true;
                        break;
                    }
                    '\\' => {
                        let escape_at = j + c.len_utf8();
                        if let Some(escaped) = source[escape_at..].chars().next() {
                            let decoded = match escaped {
                                'n' => Some('\n'),
                                't' => Some('\t'),
                                'r' => Some('\r'),
                                '"' => Some('"'),
                                '\\' => Some('\\'),
                                '{' => Some('{'),
                                '}' => Some('}'),
                                _ => None,
                            };
                            if let Some(decoded) = decoded {
                                value.push(decoded);
                                j = escape_at + escaped.len_utf8();
                                continue;
                            }
                        }
                        value.push(c);
                        j = escape_at;
                    }
                    '{' => {
                        let expression_start = j + c.len_utf8();
                        if let Some(end) = interpolation_end(source, expression_start) {
                            value.push('{');
                            value.push_str(&source[expression_start..end]);
                            value.push('}');
                            j = end + 1;
                        } else {
                            value.push('{');
                            j = source.len();
                        }
                    }
                    other => {
                        value.push(other);
                        j += other.len_utf8();
                    }
                }
            }
            if terminated {
                tokens.push(Token {
                    kind: TokenKind::Str(value),
                    span: Span::new(start, j),
                });
            } else {
                errors.push(error(
                    start,
                    source.len(),
                    "unterminated string".to_string(),
                ));
                tokens.push(Token {
                    kind: TokenKind::Str(value),
                    span: Span::new(start, source.len()),
                });
            }
            i = j;
            continue;
        }

        if ch.is_ascii_digit() {
            let start = i;
            i = scan_number(source, i);
            let text = source.get(start..i).unwrap_or_default().to_string();
            if !text.parse::<f64>().is_ok_and(f64::is_finite) {
                errors.push(error(
                    start,
                    i,
                    "numeric literal must be finite".to_string(),
                ));
            }
            tokens.push(Token {
                kind: TokenKind::Number(text),
                span: Span::new(start, i),
            });
            continue;
        }

        if ch.is_alphabetic() || ch == '_' {
            let start = i;
            i += ch.len_utf8();
            while i < source.len() {
                let Some(c) = source[i..].chars().next() else {
                    break;
                };
                if c.is_alphanumeric() || c == '_' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            let text = source.get(start..i).unwrap_or_default().to_string();
            tokens.push(Token {
                kind: TokenKind::Ident(text),
                span: Span::new(start, i),
            });
            continue;
        }

        let start = i;
        let (kind, width) = match ch {
            '(' => (TokenKind::LParen, 1),
            ')' => (TokenKind::RParen, 1),
            '{' => (TokenKind::LBrace, 1),
            '}' => (TokenKind::RBrace, 1),
            '[' => (TokenKind::LBracket, 1),
            ']' => (TokenKind::RBracket, 1),
            ',' => (TokenKind::Comma, 1),
            ':' => (TokenKind::Colon, 1),
            ';' => (TokenKind::Semicolon, 1),
            '@' => (TokenKind::At, 1),
            '^' => (TokenKind::Caret, 1),
            '\\' => (TokenKind::Backslash, 1),
            '*' => (TokenKind::Star, 1),
            '∇' => (TokenKind::Nabla, ch.len_utf8()),
            '∂' => (TokenKind::Partial, ch.len_utf8()),
            '∫' => (TokenKind::Integral, ch.len_utf8()),
            '·' => (TokenKind::MiddleDot, ch.len_utf8()),
            '×' => (TokenKind::Times, ch.len_utf8()),
            '≡' => (TokenKind::Equiv, ch.len_utf8()),
            '∩' => (TokenKind::Inter, ch.len_utf8()),
            '∪' => (TokenKind::Union, ch.len_utf8()),
            '.' => {
                if starts_with(source, i, "..") {
                    (TokenKind::DotDot, 2)
                } else {
                    (TokenKind::Dot, 1)
                }
            }
            '=' => {
                if starts_with(source, i, "==") {
                    (TokenKind::EqEq, 2)
                } else {
                    (TokenKind::Eq, 1)
                }
            }
            '+' => {
                if starts_with(source, i, "+=") {
                    (TokenKind::PlusEq, 2)
                } else {
                    (TokenKind::Plus, 1)
                }
            }
            '-' => {
                if starts_with(source, i, "-=") {
                    (TokenKind::MinusEq, 2)
                } else if starts_with(source, i, "->") {
                    (TokenKind::Arrow, 2)
                } else {
                    (TokenKind::Minus, 1)
                }
            }
            '|' => {
                if starts_with(source, i, "||") {
                    (TokenKind::BarBar, 2)
                } else {
                    (TokenKind::Bar, 1)
                }
            }
            '&' => {
                if starts_with(source, i, "&&") {
                    (TokenKind::AmpAmp, 2)
                } else {
                    (TokenKind::Amp, 1)
                }
            }
            '<' => {
                if starts_with(source, i, "<=") {
                    (TokenKind::Le, 2)
                } else {
                    (TokenKind::Lt, 1)
                }
            }
            '>' => {
                if starts_with(source, i, ">=") {
                    (TokenKind::Ge, 2)
                } else {
                    (TokenKind::Gt, 1)
                }
            }
            '!' => {
                if starts_with(source, i, "!=") {
                    (TokenKind::NotEq, 2)
                } else {
                    (TokenKind::Bang, 1)
                }
            }
            '/' => (TokenKind::Slash, 1),
            '%' => (TokenKind::Percent, 1),
            _ => (TokenKind::Error, ch.len_utf8()),
        };

        if kind == TokenKind::Error && ch != '_' {
            errors.push(error(
                start,
                start + width,
                format!("unexpected character `{ch}`"),
            ));
        }
        i = start + width;
        tokens.push(Token {
            kind,
            span: Span::new(start, i),
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(source.len(), source.len()),
    });
    (tokens, errors)
}

fn starts_with(source: &str, at: usize, needle: &str) -> bool {
    source
        .get(at..)
        .is_some_and(|rest| rest.starts_with(needle))
}

fn raw_string_prefix(source: &str, at: usize) -> Option<(usize, usize)> {
    if source.as_bytes().get(at) != Some(&b'r') {
        return None;
    }
    let mut quote = at + 1;
    let mut hashes = 0;
    while source.as_bytes().get(quote) == Some(&b'#') {
        hashes += 1;
        quote += 1;
    }
    (source.as_bytes().get(quote) == Some(&b'"')).then_some((quote + 1, hashes))
}

fn raw_string_end(source: &str, content_start: usize, hashes: usize) -> Option<usize> {
    let mut index = content_start;
    while index < source.len() {
        if source.as_bytes().get(index) == Some(&b'"') {
            let mut after = index + 1;
            let mut matched = 0;
            while matched < hashes && source.as_bytes().get(after) == Some(&b'#') {
                matched += 1;
                after += 1;
            }
            if matched == hashes {
                return Some(after);
            }
        }
        let ch = source[index..].chars().next()?;
        index += ch.len_utf8();
    }
    None
}

/// Finds the `}` that closes an interpolation whose expression starts at
/// `start`, skipping nested braces and string literals.
pub(crate) fn interpolation_end(source: &str, start: usize) -> Option<usize> {
    enum Frame {
        Code(usize),
        Text,
    }
    let mut frames = vec![Frame::Code(1)];
    let mut index = start;
    while index < source.len() {
        let ch = source[index..].chars().next()?;
        if matches!(frames.last(), Some(Frame::Text)) {
            match ch {
                '\\' => {
                    index += ch.len_utf8();
                    if let Some(escaped) = source[index..].chars().next() {
                        index += escaped.len_utf8();
                    }
                }
                '"' => {
                    frames.pop();
                    index += ch.len_utf8();
                }
                '{' => {
                    frames.push(Frame::Code(1));
                    index += ch.len_utf8();
                }
                _ => index += ch.len_utf8(),
            }
            continue;
        }
        if ch == 'r'
            && !source[..index]
                .chars()
                .next_back()
                .is_some_and(|previous| previous.is_alphanumeric() || previous == '_')
            && let Some((content_start, hashes)) = raw_string_prefix(source, index)
        {
            index = raw_string_end(source, content_start, hashes)?;
            continue;
        }
        match ch {
            '"' => {
                frames.push(Frame::Text);
                index += ch.len_utf8();
            }
            '{' => {
                if let Some(Frame::Code(depth)) = frames.last_mut() {
                    *depth += 1;
                }
                index += ch.len_utf8();
            }
            '}' => {
                let closes = if let Some(Frame::Code(depth)) = frames.last_mut() {
                    *depth -= 1;
                    *depth == 0
                } else {
                    false
                };
                if closes {
                    frames.pop();
                    if frames.is_empty() {
                        return Some(index);
                    }
                }
                index += ch.len_utf8();
            }
            _ => index += ch.len_utf8(),
        }
    }
    None
}

fn find_line_end(source: &str, mut at: usize) -> usize {
    while at < source.len() {
        let Some(ch) = source[at..].chars().next() else {
            break;
        };
        at += ch.len_utf8();
        if ch == '\n' {
            break;
        }
    }
    at
}

fn scan_number(source: &str, start: usize) -> usize {
    let mut i = start;
    while i < source.len() {
        let Some(ch) = source[i..].chars().next() else {
            break;
        };
        if ch.is_ascii_digit() {
            i += 1;
        } else {
            break;
        }
    }

    if starts_with(source, i, ".") && !starts_with(source, i, "..") {
        let after_dot = i + 1;
        let has_digit = source
            .get(after_dot..)
            .and_then(|rest| rest.chars().next())
            .is_some_and(|c| c.is_ascii_digit());
        if has_digit {
            i = after_dot;
            while i < source.len() {
                let Some(ch) = source[i..].chars().next() else {
                    break;
                };
                if ch.is_ascii_digit() {
                    i += 1;
                } else {
                    break;
                }
            }
        }
    }

    let exponent_at = i;
    let has_exponent = source
        .get(exponent_at..)
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| c == 'e' || c == 'E');
    if has_exponent {
        let mut j = exponent_at + 1;
        if let Some('+' | '-') = source.get(j..).and_then(|rest| rest.chars().next()) {
            j += 1;
        }
        let digit_start = j;
        while j < source.len() {
            let Some(ch) = source[j..].chars().next() else {
                break;
            };
            if ch.is_ascii_digit() {
                j += 1;
            } else {
                break;
            }
        }
        if j > digit_start {
            i = j;
        }
    }

    i
}

fn error(start: usize, end: usize, message: String) -> ParseError {
    ParseError {
        span: Span::new(start, end),
        message,
    }
}
