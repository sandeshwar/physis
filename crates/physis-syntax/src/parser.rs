//! Recursive-descent parser for Physis source.
//!
//! The parser is deliberately tolerant: a broken declaration records a
//! [`ParseError`] and resynchronises at the next top-level keyword so a file
//! with several mistakes reports all of them in one pass.

mod blocks;

use crate::ast::{
    Argument, AssignOp, Attribute, BinOp, Binding, Body, Constitutive, Couple, Dimension, Domain,
    DomainSet, Expr, ExprKind, Field, FieldType, Frame, Function, FunctionParam, Item, Law,
    Material, Member, Param, Phase, Population, Reaction, ReactionType, Solve, SolveClause,
    Species, Stmt, StoichTerm, StringPart, TypeRef, UnaryOp,
};
use crate::lexer::{self, Token, TokenKind};
use crate::{ParseError, Span};

// Binding powers. Higher binds tighter.
const P_OR: u8 = 1;
const P_AND: u8 = 2;
const P_CMP: u8 = 3;
const P_RANGE: u8 = 4;
const P_ADD: u8 = 5;
const P_MUL: u8 = 6;
const P_UNARY: u8 = 7;
const P_POW: u8 = 8;
const MAX_DEPTH: usize = 128;

/// Parses a complete Physis module.
///
/// All errors are collected so the caller can report every syntax problem in
/// one pass rather than stopping at the first.
pub fn parse(source: &str) -> Result<Vec<Item>, Vec<ParseError>> {
    let (tokens, lex_errors) = lexer::lex(source);
    let mut parser = Parser::new(source, tokens);
    parser.errors.extend(lex_errors);

    let mut items = Vec::new();
    while !parser.check(&TokenKind::Eof) {
        match parser.parse_item() {
            Ok(item) => items.push(item),
            Err(error) => {
                parser.errors.push(error);
                parser.synchronize_item();
            }
        }
    }

    if parser.errors.is_empty() {
        Ok(items)
    } else {
        Err(parser.errors)
    }
}

struct Parser<'a> {
    source: &'a str,
    tokens: Vec<Token>,
    pos: usize,
    prev_end: usize,
    last_span: Span,
    errors: Vec<ParseError>,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(source: &'a str, tokens: Vec<Token>) -> Self {
        Self {
            source,
            tokens,
            pos: 0,
            prev_end: 0,
            last_span: Span::new(0, 0),
            errors: Vec::new(),
            depth: 0,
        }
    }

    fn enter_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        if self.depth >= MAX_DEPTH {
            return Err(self.error_here("expression nesting exceeds maximum depth"));
        }
        self.depth += 1;
        let result = f(self);
        self.depth -= 1;
        result
    }

    // ----- token helpers -------------------------------------------------

    fn peek(&self) -> &Token {
        let index = self.pos.min(self.tokens.len().saturating_sub(1));
        match self.tokens.get(index) {
            Some(token) => token,
            None => &EOF_TOKEN,
        }
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn peek_n(&self, n: usize) -> &TokenKind {
        let index = (self.pos + n).min(self.tokens.len().saturating_sub(1));
        match self.tokens.get(index) {
            Some(token) => &token.kind,
            None => &TokenKind::Eof,
        }
    }

    fn bump(&mut self) -> Token {
        let index = self.pos;
        let token = match self.tokens.get(index) {
            Some(token) => token.clone(),
            None => EOF_TOKEN.clone(),
        };
        if index + 1 < self.tokens.len() {
            self.pos += 1;
        }
        self.prev_end = token.span.end;
        self.last_span = token.span;
        token
    }

    fn check(&self, kind: &TokenKind) -> bool {
        self.peek_kind() == kind
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn check_word(&self, word: &str) -> bool {
        matches!(self.peek_kind(), TokenKind::Ident(text) if text == word)
    }

    fn eat_word(&mut self, word: &str) -> bool {
        if self.check_word(word) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, what: &str) -> Result<Token, ParseError> {
        if self.check(kind) {
            Ok(self.bump())
        } else {
            Err(self.error_here(format!("expected {what}")))
        }
    }

    fn expect_word(&mut self, word: &str) -> Result<Token, ParseError> {
        if self.check_word(word) {
            Ok(self.bump())
        } else {
            Err(self.error_here(format!("expected `{word}`")))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<String, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::Ident(name) => {
                self.bump();
                Ok(name)
            }
            _ => Err(self.error_here(format!("expected {what}"))),
        }
    }

    fn error_at(&self, span: Span, message: impl Into<String>) -> ParseError {
        ParseError {
            span,
            message: message.into(),
        }
    }

    fn error_here(&self, message: impl Into<String>) -> ParseError {
        let span = if self.check(&TokenKind::Eof) && self.last_span.start < self.last_span.end {
            self.last_span
        } else {
            self.peek().span
        };
        self.error_at(span, message)
    }

    fn is_adjacent(&self) -> bool {
        self.peek().span.start == self.prev_end
    }

    fn at_eof(&self) -> bool {
        self.check(&TokenKind::Eof)
    }

    // ----- error recovery ------------------------------------------------

    fn synchronize_item(&mut self) {
        let mut depth = 0i32;
        loop {
            match self.peek_kind().clone() {
                TokenKind::Eof => return,
                TokenKind::Ident(word) if depth == 0 && is_item_start(&word) => return,
                TokenKind::LBrace => {
                    depth += 1;
                    self.bump();
                }
                TokenKind::RBrace => {
                    depth = (depth - 1).max(0);
                    self.bump();
                }
                _ => {
                    self.bump();
                }
            }
        }
    }

    fn recover_statement(&mut self) {
        loop {
            match self.peek_kind() {
                TokenKind::Eof | TokenKind::RBrace | TokenKind::Semicolon => return,
                _ => {
                    self.bump();
                }
            }
        }
    }

    // ----- items ---------------------------------------------------------

    fn parse_item(&mut self) -> Result<Item, ParseError> {
        let word = match self.peek_kind().clone() {
            TokenKind::Ident(word) => word,
            _ => return Err(self.error_here("expected a declaration")),
        };
        match word.as_str() {
            "experiment" => {
                let start = self.bump().span.start;
                let model = self.expect_ident("an experiment model")?;
                self.expect(&TokenKind::LBrace, "`{`")?;
                let entries = self.parse_bindings(false)?;
                self.expect(&TokenKind::RBrace, "`}`")?;
                Ok(Item::Experiment(crate::ast::Experiment {
                    model,
                    entries,
                    span: Span::new(start, self.last_span.end),
                }))
            }
            "domain" => self.parse_domain().map(Item::Domain),
            "material" => self.parse_material().map(Item::Material),
            "species" => self.parse_species().map(Item::Species),
            "field" => self.parse_field().map(Item::Field),
            "body" => self.parse_body().map(Item::Body),
            "population" => self.parse_population().map(Item::Population),
            "law" => self.parse_law().map(Item::Law),
            "reaction" => self.parse_reaction().map(Item::Reaction),
            "couple" => self.parse_couple().map(Item::Couple),
            "solve" => self.parse_solve().map(Item::Solve),
            "function" | "fn" => self.parse_function().map(Item::Function),
            "import" => self.parse_import().map(Item::Block),
            "object" => self.parse_object().map(Item::Block),
            "scene" => self.parse_scene().map(Item::Block),
            other => Err(self.error_here(format!("unknown declaration `{other}`"))),
        }
    }

    fn parse_domain(&mut self) -> Result<Domain, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("domain")?;
        let name = self.expect_ident("a domain name")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        let ty = self.parse_type_ref()?;
        let embedded_in = if self.eat_word("embedded_in") {
            Some(self.expect_ident("an embedding domain")?)
        } else {
            None
        };
        let attributes = self.parse_attributes()?;
        Ok(Domain {
            name,
            ty,
            embedded_in,
            attributes,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_attributes(&mut self) -> Result<Vec<Attribute>, ParseError> {
        let mut attributes = Vec::new();
        if !self.eat(&TokenKind::LBracket) {
            return Ok(attributes);
        }
        while !self.check(&TokenKind::RBracket) && !self.at_eof() {
            let name = self.expect_ident("an attribute name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let value = self.parse_expr()?;
            attributes.push(Attribute { name, value });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, "`]`")?;
        Ok(attributes)
    }

    fn parse_material(&mut self) -> Result<Material, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("material")?;
        let name = self.expect_ident("a material name")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut entries = Vec::new();
        let mut phases = Vec::new();
        let mut constitutive = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.at_eof() {
            if self.check_word("phase") && matches!(self.peek_n(1), TokenKind::Ident(_)) {
                phases.push(self.parse_phase()?);
            } else if self.at_constitutive() {
                constitutive.push(self.parse_constitutive()?);
            } else {
                entries.push(self.parse_binding(true)?);
            }
            self.eat(&TokenKind::Comma);
            self.eat(&TokenKind::Semicolon);
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Material {
            name,
            entries,
            phases,
            constitutive,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_phase(&mut self) -> Result<Phase, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("phase")?;
        let name = self.expect_ident("a phase name")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut entries = Vec::new();
        let mut constitutive = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.at_eof() {
            if self.at_constitutive() {
                constitutive.push(self.parse_constitutive()?);
            } else {
                entries.push(self.parse_binding(true)?);
            }
            self.eat(&TokenKind::Comma);
            self.eat(&TokenKind::Semicolon);
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Phase {
            name,
            entries,
            constitutive,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn at_constitutive(&self) -> bool {
        self.check_word("constitutive")
            && matches!(self.peek_n(1), TokenKind::Ident(_))
            && matches!(self.peek_n(2), TokenKind::Eq)
    }

    fn parse_constitutive(&mut self) -> Result<Constitutive, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("constitutive")?;
        let target = self.expect_ident("a binding name")?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let value = self.parse_expr()?;
        Ok(Constitutive {
            target,
            value,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_bindings(&mut self, allow_frame: bool) -> Result<Vec<Binding>, ParseError> {
        let mut entries = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.at_eof() {
            entries.push(self.parse_binding(allow_frame)?);
            self.eat(&TokenKind::Comma);
            self.eat(&TokenKind::Semicolon);
        }
        Ok(entries)
    }

    fn parse_binding(&mut self, allow_frame: bool) -> Result<Binding, ParseError> {
        let start = self.peek().span.start;
        let name = self.expect_ident("a field name")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        let value = self.parse_expr()?;
        let frame = if allow_frame {
            self.parse_binding_frame()?
        } else {
            None
        };
        Ok(Binding {
            name,
            value,
            frame,
            span: Span::new(start, self.last_span.end),
        })
    }

    /// Whether the parser is looking at `[frame: …]`. A postfix index never
    /// has a colon after its identifier, so this cannot shadow `x[i]`.
    fn at_frame_attribute(&self) -> bool {
        self.check(&TokenKind::LBracket)
            && matches!(self.peek_n(1), TokenKind::Ident(name) if name == "frame")
            && matches!(self.peek_n(2), TokenKind::Colon)
    }

    fn parse_binding_frame(&mut self) -> Result<Option<Frame>, ParseError> {
        if !self.at_frame_attribute() {
            return Ok(None);
        }
        self.bump();
        self.bump();
        self.bump();
        let value_span = self.peek().span;
        let value = self.expect_ident("`eulerian` or `lagrangian`")?;
        self.expect(&TokenKind::RBracket, "`]`")?;
        match value.as_str() {
            "eulerian" => Ok(Some(Frame::Eulerian)),
            "lagrangian" => Ok(Some(Frame::Lagrangian)),
            other => Err(self.error_at(
                value_span,
                format!("unknown frame `{other}`: expected `eulerian` or `lagrangian`"),
            )),
        }
    }

    fn parse_species(&mut self) -> Result<Species, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("species")?;
        let name = self.expect_ident("a species name")?;
        let mut relation = None;
        let mut domain = None;
        if self.check_word("in") || self.check_word("over") {
            if let TokenKind::Ident(word) = self.peek_kind().clone() {
                relation = Some(word);
            }
            self.bump();
            domain = Some(self.expect_ident("a domain name")?);
        }
        let entries = if self.eat(&TokenKind::LBrace) {
            let entries = self.parse_bindings(false)?;
            self.expect(&TokenKind::RBrace, "`}`")?;
            entries
        } else {
            Vec::new()
        };
        Ok(Species {
            name,
            relation,
            domain,
            entries,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_field(&mut self) -> Result<Field, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("field")?;
        self.parse_field_body(start)
    }

    fn parse_field_body(&mut self, start: usize) -> Result<Field, ParseError> {
        let name = self.expect_ident("a field name")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        let ty = self.parse_field_type()?;
        let frame = self.parse_field_frame()?;
        let over = if self.eat_word("over") {
            Some(self.expect_ident("a domain name")?)
        } else {
            None
        };
        let init = if self.eat(&TokenKind::Eq) {
            Some(self.parse_expr()?)
        } else {
            None
        };
        Ok(Field {
            name,
            ty,
            frame,
            over,
            init,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_field_frame(&mut self) -> Result<Option<Frame>, ParseError> {
        if !self.eat(&TokenKind::LBracket) {
            return Ok(None);
        }
        let attribute = self.expect_ident("a field attribute name")?;
        if attribute != "frame" {
            return Err(self.error_here(format!("unknown field attribute `{attribute}`")));
        }
        self.expect(&TokenKind::Colon, "`:`")?;
        let value_span = self.peek().span;
        let value = self.expect_ident("`eulerian` or `lagrangian`")?;
        self.expect(&TokenKind::RBracket, "`]`")?;
        match value.as_str() {
            "eulerian" => Ok(Some(Frame::Eulerian)),
            "lagrangian" => Ok(Some(Frame::Lagrangian)),
            other => Err(self.error_at(
                value_span,
                format!("unknown frame `{other}`: expected `eulerian` or `lagrangian`"),
            )),
        }
    }

    fn parse_field_type(&mut self) -> Result<FieldType, ParseError> {
        let name = self.expect_ident("a field type")?;
        let mut unit = None;
        let mut reaction = None;
        if self.check(&TokenKind::Lt) {
            if name == "Reaction" {
                reaction = Some(self.parse_reaction_type()?);
            } else {
                unit = Some(self.parse_dimension_literal()?);
            }
        }
        let marker = if self.eat(&TokenKind::At) {
            Some(self.expect_ident("a topological marker")?)
        } else {
            None
        };
        Ok(FieldType {
            name,
            unit,
            marker,
            reaction,
        })
    }

    fn parse_reaction_type(&mut self) -> Result<ReactionType, ParseError> {
        self.expect(&TokenKind::Lt, "`<` starting a reaction type")?;
        let source = self.expect_ident("a source species")?;
        self.expect(&TokenKind::Arrow, "`->`")?;
        let target = self.expect_ident("a target species")?;
        self.expect(&TokenKind::Gt, "`>`")?;
        Ok(ReactionType { source, target })
    }

    fn parse_type_ref(&mut self) -> Result<TypeRef, ParseError> {
        let name = self.expect_ident("a type name")?;
        let arg = if self.check(&TokenKind::Lt) {
            Some(self.parse_dimension_literal()?.text)
        } else {
            None
        };
        Ok(TypeRef { name, arg })
    }

    fn parse_body(&mut self) -> Result<Body, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("body")?;
        let name = self.expect_ident("a body name")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        let ty = self.parse_type_ref()?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let entries = self.parse_members()?;
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Body {
            name,
            ty,
            entries,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_population(&mut self) -> Result<Population, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("population")?;
        let name = self.expect_ident("a population name")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        let ty = self.parse_type_ref()?;
        let over = if self.eat_word("over") {
            Some(self.expect_ident("a domain name")?)
        } else {
            None
        };
        let entries = if self.eat(&TokenKind::LBrace) {
            let entries = self.parse_members()?;
            self.expect(&TokenKind::RBrace, "`}`")?;
            entries
        } else {
            Vec::new()
        };
        Ok(Population {
            name,
            ty,
            over,
            entries,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_members(&mut self) -> Result<Vec<Member>, ParseError> {
        let mut entries = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.at_eof() {
            if self.check_word("field") {
                entries.push(Member::Field(self.parse_field()?));
            } else {
                let start = self.peek().span.start;
                let name = self.expect_ident("a property name")?;
                self.expect(&TokenKind::Colon, "`:`")?;
                let value = self.parse_expr()?;
                entries.push(Member::Property(Binding {
                    name,
                    value,
                    frame: None,
                    span: Span::new(start, self.last_span.end),
                }));
            }
            self.eat(&TokenKind::Comma);
            self.eat(&TokenKind::Semicolon);
        }
        Ok(entries)
    }

    fn parse_law(&mut self) -> Result<Law, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("law")?;
        let name = self.expect_ident("a law name")?;
        let params = self.parse_params()?;
        let over = if self.eat_word("over") {
            Some(self.parse_domain_set()?)
        } else {
            None
        };
        let conserves = if self.eat_word("conserves") {
            self.parse_name_list()?
        } else {
            Vec::new()
        };
        self.expect(&TokenKind::LBrace, "`{`")?;
        let body = self.parse_statements()?;
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Law {
            name,
            params,
            over,
            conserves,
            body,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_params(&mut self) -> Result<Vec<Param>, ParseError> {
        let mut params = Vec::new();
        if !self.eat(&TokenKind::LParen) {
            return Ok(params);
        }
        while !self.check(&TokenKind::RParen) && !self.at_eof() {
            let name = self.expect_ident("a parameter name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let ty = self.parse_type_ref()?;
            params.push(Param { name, ty });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(params)
    }

    fn parse_function(&mut self) -> Result<Function, ParseError> {
        let start = self.peek().span.start;
        self.bump();
        let name = self.expect_ident("a function name")?;
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut params = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.at_eof() {
            let param_name = self.expect_ident("a parameter name")?;
            let ty = if self.eat(&TokenKind::Colon) {
                if self.check(&TokenKind::Lt) {
                    let unit = self.parse_dimension_literal()?;
                    Some(TypeRef {
                        name: "Scalar".to_string(),
                        arg: Some(unit.text),
                    })
                } else {
                    Some(self.parse_type_ref()?)
                }
            } else {
                None
            };
            params.push(FunctionParam {
                name: param_name,
                ty,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let body = self.parse_expr()?;
        Ok(Function {
            name,
            params,
            body,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_name_list(&mut self) -> Result<Vec<String>, ParseError> {
        let mut names = vec![self.expect_ident("a conserved quantity")?];
        while self.eat(&TokenKind::Comma) {
            if self.check(&TokenKind::LBrace) {
                break;
            }
            names.push(self.expect_ident("a conserved quantity")?);
        }
        Ok(names)
    }

    fn parse_statements(&mut self) -> Result<Vec<Stmt>, ParseError> {
        let mut body = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.at_eof() {
            match self.parse_statement() {
                Ok(stmt) => body.push(stmt),
                Err(error) => {
                    self.errors.push(error);
                    self.recover_statement();
                }
            }
            self.eat(&TokenKind::Comma);
            self.eat(&TokenKind::Semicolon);
        }
        Ok(body)
    }

    fn parse_statement(&mut self) -> Result<Stmt, ParseError> {
        let start = self.peek().span.start;
        if self.eat_word("let") {
            let name = self.expect_ident("a binding name")?;
            let ty = if self.eat(&TokenKind::Colon) {
                Some(self.parse_type_ref()?)
            } else {
                None
            };
            self.expect(&TokenKind::Eq, "`=`")?;
            let value = self.parse_expr()?;
            return Ok(Stmt::Let {
                name,
                ty,
                value,
                span: Span::new(start, self.last_span.end),
            });
        }

        let lhs = self.parse_expr_bp(P_CMP + 1)?;
        match self.peek_kind().clone() {
            TokenKind::EqEq | TokenKind::Equiv => {
                self.bump();
                let rhs = self.parse_expr()?;
                Ok(Stmt::Equation {
                    lhs,
                    rhs,
                    span: Span::new(start, self.last_span.end),
                })
            }
            TokenKind::Eq => {
                self.bump();
                let value = self.parse_expr()?;
                Ok(Stmt::Assign {
                    target: lhs,
                    op: AssignOp::Set,
                    value,
                    span: Span::new(start, self.last_span.end),
                })
            }
            TokenKind::PlusEq => {
                self.bump();
                let value = self.parse_expr()?;
                Ok(Stmt::Assign {
                    target: lhs,
                    op: AssignOp::Add,
                    value,
                    span: Span::new(start, self.last_span.end),
                })
            }
            TokenKind::MinusEq => {
                self.bump();
                let value = self.parse_expr()?;
                Ok(Stmt::Assign {
                    target: lhs,
                    op: AssignOp::Sub,
                    value,
                    span: Span::new(start, self.last_span.end),
                })
            }
            _ => Err(self.error_here("expected `==` or an assignment")),
        }
    }

    fn parse_reaction(&mut self) -> Result<Reaction, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("reaction")?;
        let name = self.expect_ident("a reaction name")?;
        let over = if self.eat_word("over") {
            Some(self.parse_domain_set()?)
        } else {
            None
        };
        let conserves = if self.eat_word("conserves") {
            self.parse_name_list()?
        } else {
            Vec::new()
        };
        self.expect(&TokenKind::LBrace, "`{`")?;
        let (reactants, products) = self.parse_stoichiometry()?;
        let entries = self.parse_bindings(false)?;
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Reaction {
            name,
            over,
            conserves,
            reactants,
            products,
            entries,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_stoichiometry(&mut self) -> Result<(Vec<StoichTerm>, Vec<StoichTerm>), ParseError> {
        let mut reactants = vec![self.parse_stoich_term()?];
        while self.eat(&TokenKind::Plus) {
            reactants.push(self.parse_stoich_term()?);
        }
        self.expect(&TokenKind::Arrow, "`->`")?;
        let mut products = vec![self.parse_stoich_term()?];
        while self.eat(&TokenKind::Plus) {
            products.push(self.parse_stoich_term()?);
        }
        Ok((reactants, products))
    }

    fn parse_stoich_term(&mut self) -> Result<StoichTerm, ParseError> {
        let coefficient = match self.peek_kind().clone() {
            TokenKind::Number(value) => {
                self.bump();
                Some(value)
            }
            _ => None,
        };
        let species = self.expect_ident("a species name")?;
        Ok(StoichTerm {
            coefficient,
            species,
        })
    }

    fn parse_couple(&mut self) -> Result<Couple, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("couple")?;
        let name = self.expect_ident("a coupling name")?;
        self.expect_word("on")?;
        let surface = self.expect_ident("a surface name")?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let on = self.parse_domain_set()?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let body = self.parse_statements()?;
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Couple {
            name,
            surface,
            on,
            body,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_solve(&mut self) -> Result<Solve, ParseError> {
        let start = self.peek().span.start;
        self.expect_word("solve")?;
        let name = self.expect_ident("a solve block name")?;
        self.expect_word("for")?;
        let horizon = self.parse_expr()?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut clauses = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.at_eof() {
            clauses.push(self.parse_solve_clause()?);
            self.eat(&TokenKind::Comma);
            self.eat(&TokenKind::Semicolon);
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Solve {
            name,
            horizon,
            clauses,
            span: Span::new(start, self.last_span.end),
        })
    }

    fn parse_solve_clause(&mut self) -> Result<SolveClause, ParseError> {
        if self.eat_word("refine") {
            let target = self.expect_ident("a refinement target")?;
            self.expect_word("where")?;
            let condition = self.parse_expr()?;
            return Ok(SolveClause::Refine { target, condition });
        }
        if self.eat_word("surrogate") {
            let target = self.expect_ident("a surrogate target")?;
            self.expect_word("via")?;
            let via = self.parse_expr()?;
            return Ok(SolveClause::Surrogate { target, via });
        }
        let name = self.expect_ident("a solve setting")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        let value = self.parse_expr()?;
        Ok(SolveClause::Setting { name, value })
    }

    // ----- domain sets ---------------------------------------------------

    fn parse_domain_set(&mut self) -> Result<DomainSet, ParseError> {
        let mut lhs = self.parse_domain_union()?;
        while self.eat(&TokenKind::Backslash) {
            let rhs = self.parse_domain_union()?;
            lhs = DomainSet::Diff(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_domain_union(&mut self) -> Result<DomainSet, ParseError> {
        let mut lhs = self.parse_domain_atom()?;
        loop {
            if self.eat(&TokenKind::Inter) {
                let rhs = self.parse_domain_atom()?;
                lhs = DomainSet::Inter(Box::new(lhs), Box::new(rhs));
            } else if self.eat(&TokenKind::Union) {
                let rhs = self.parse_domain_atom()?;
                lhs = DomainSet::Union(Box::new(lhs), Box::new(rhs));
            } else {
                return Ok(lhs);
            }
        }
    }

    fn parse_domain_atom(&mut self) -> Result<DomainSet, ParseError> {
        self.enter_depth(|parser| {
            if parser.eat(&TokenKind::Partial) {
                let inner = parser.parse_domain_atom()?;
                return Ok(DomainSet::Boundary(Box::new(inner)));
            }
            if parser.eat(&TokenKind::LParen) {
                let inner = parser.parse_domain_set()?;
                parser.expect(&TokenKind::RParen, "`)`")?;
                return Ok(inner);
            }
            let name = parser.expect_ident("a domain name")?;
            Ok(DomainSet::Name(name))
        })
    }

    // ----- dimensions ----------------------------------------------------

    fn parse_dimension_literal(&mut self) -> Result<Dimension, ParseError> {
        let open = self.expect(&TokenKind::Lt, "`<` starting a dimension")?;
        let mut depth = 0i32;
        loop {
            match self.peek_kind().clone() {
                TokenKind::Eof
                | TokenKind::LBrace
                | TokenKind::RBrace
                | TokenKind::Comma
                | TokenKind::Semicolon => {
                    return Err(self.error_at(open.span, "unterminated dimension literal"));
                }
                TokenKind::LParen => {
                    depth += 1;
                    self.bump();
                }
                TokenKind::RParen => {
                    depth -= 1;
                    self.bump();
                }
                TokenKind::Gt if depth == 0 => {
                    let close = self.bump();
                    let text = self
                        .source
                        .get(open.span.end..close.span.start)
                        .unwrap_or_default()
                        .trim()
                        .to_string();
                    if text.is_empty() {
                        return Err(self.error_at(open.span, "empty dimension literal"));
                    }
                    return Ok(Dimension::new(text));
                }
                _ => {
                    self.bump();
                }
            }
        }
    }

    // ----- expressions ---------------------------------------------------

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_expr_bp(0)
    }

    fn parse_expr_bp(&mut self, min_bp: u8) -> Result<Expr, ParseError> {
        self.enter_depth(|parser| parser.parse_expr_bp_inner(min_bp))
    }

    fn parse_expr_bp_inner(&mut self, min_bp: u8) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_prefix()?;
        loop {
            if P_MUL >= min_bp
                && matches!(&lhs.kind, ExprKind::Number(_))
                && self.check(&TokenKind::LParen)
            {
                let rhs = self.parse_expr_bp(P_MUL + 1)?;
                let span = Span::new(lhs.span.start, rhs.span.end);
                lhs = Expr::new(
                    ExprKind::Binary {
                        op: BinOp::Mul,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    span,
                );
                continue;
            }
            let Some((op, bp, right_assoc)) = self.peek_infix() else {
                break;
            };
            if bp < min_bp {
                break;
            }
            self.bump();
            let next_bp = if right_assoc { bp } else { bp + 1 };
            let rhs = self.parse_expr_bp(next_bp)?;
            let span = Span::new(lhs.span.start, rhs.span.end);
            lhs = Expr::new(
                ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            );
        }
        Ok(lhs)
    }

    fn peek_infix(&self) -> Option<(BinOp, u8, bool)> {
        let info = match self.peek_kind() {
            TokenKind::BarBar => (BinOp::Or, P_OR, false),
            TokenKind::AmpAmp => (BinOp::And, P_AND, false),
            TokenKind::EqEq | TokenKind::Equiv => (BinOp::Eq, P_CMP, false),
            TokenKind::NotEq => (BinOp::Ne, P_CMP, false),
            TokenKind::Lt => (BinOp::Lt, P_CMP, false),
            TokenKind::Le => (BinOp::Le, P_CMP, false),
            TokenKind::Gt => (BinOp::Gt, P_CMP, false),
            TokenKind::Ge => (BinOp::Ge, P_CMP, false),
            TokenKind::DotDot => (BinOp::Range, P_RANGE, false),
            TokenKind::Plus => (BinOp::Add, P_ADD, false),
            TokenKind::Minus => (BinOp::Sub, P_ADD, false),
            TokenKind::Star => (BinOp::Mul, P_MUL, false),
            TokenKind::Slash => (BinOp::Div, P_MUL, false),
            TokenKind::Percent => (BinOp::Mod, P_MUL, false),
            TokenKind::MiddleDot => (BinOp::Dot, P_MUL, false),
            TokenKind::Times => (BinOp::Cross, P_MUL, false),
            TokenKind::Caret => (BinOp::Pow, P_POW, true),
            _ => return None,
        };
        Some(info)
    }

    fn parse_prefix(&mut self) -> Result<Expr, ParseError> {
        let start = self.peek().span.start;
        match self.peek_kind().clone() {
            TokenKind::Minus => {
                self.bump();
                let expr = self.parse_expr_bp(P_UNARY)?;
                Ok(Expr::new(
                    ExprKind::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(expr),
                    },
                    Span::new(start, self.last_span.end),
                ))
            }
            TokenKind::Plus => {
                self.bump();
                let expr = self.parse_expr_bp(P_UNARY)?;
                Ok(Expr::new(
                    ExprKind::Unary {
                        op: UnaryOp::Pos,
                        expr: Box::new(expr),
                    },
                    Span::new(start, self.last_span.end),
                ))
            }
            TokenKind::Bang => {
                self.bump();
                let expr = self.parse_expr_bp(P_UNARY)?;
                Ok(Expr::new(
                    ExprKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(expr),
                    },
                    Span::new(start, self.last_span.end),
                ))
            }
            TokenKind::Nabla => self.parse_nabla(),
            TokenKind::Partial => self.parse_partial(),
            TokenKind::Integral => self.parse_integral(),
            TokenKind::Ident(word)
                if is_ascii_integral(&word)
                    && !self.next_is_adjacent_lparen()
                    && self.starts_primary_at(1) =>
            {
                self.parse_ascii_integral(&word)
            }
            TokenKind::Bar => {
                self.bump();
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::Bar, "`|`")?;
                Ok(Expr::new(
                    ExprKind::Abs(Box::new(expr)),
                    Span::new(start, self.last_span.end),
                ))
            }
            TokenKind::Ident(word) if word == "where" => {
                self.bump();
                let expr = self.parse_expr_bp(P_OR)?;
                Ok(Expr::new(
                    ExprKind::Where(Box::new(expr)),
                    Span::new(start, self.last_span.end),
                ))
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_nabla(&mut self) -> Result<Expr, ParseError> {
        let start = self.peek().span.start;
        self.bump();
        if self.eat(&TokenKind::MiddleDot) {
            let expr = self.parse_expr_bp(P_UNARY)?;
            return Ok(Expr::new(
                ExprKind::Divergence(Box::new(expr)),
                Span::new(start, self.last_span.end),
            ));
        }
        if self.eat(&TokenKind::Times) {
            let expr = self.parse_expr_bp(P_UNARY)?;
            return Ok(Expr::new(
                ExprKind::Curl(Box::new(expr)),
                Span::new(start, self.last_span.end),
            ));
        }
        if !self.starts_primary() {
            return Ok(Expr::new(
                ExprKind::GradOp,
                Span::new(start, self.last_span.end),
            ));
        }
        let expr = self.parse_expr_bp(P_UNARY)?;
        Ok(Expr::new(
            ExprKind::Grad(Box::new(expr)),
            Span::new(start, self.last_span.end),
        ))
    }

    fn parse_partial(&mut self) -> Result<Expr, ParseError> {
        let start = self.peek().span.start;
        self.bump();
        if self.eat(&TokenKind::Slash) {
            self.expect(&TokenKind::Partial, "`∂`")?;
            let var = self.expect_ident("a derivative variable")?;
            if !self.starts_primary() {
                return Err(self.error_here("expected an expression after `∂/∂`"));
            }
            let expr = self.parse_expr_bp(P_UNARY)?;
            return Ok(Expr::new(
                ExprKind::Partial {
                    var,
                    expr: Box::new(expr),
                },
                Span::new(start, self.last_span.end),
            ));
        }
        let numerator = self.parse_expr_bp(P_UNARY)?;
        self.expect(&TokenKind::Slash, "`/`")?;
        self.expect(&TokenKind::Partial, "`∂`")?;
        let var = self.expect_ident("a derivative variable")?;
        Ok(Expr::new(
            ExprKind::Partial {
                var,
                expr: Box::new(numerator),
            },
            Span::new(start, self.last_span.end),
        ))
    }

    fn parse_integral(&mut self) -> Result<Expr, ParseError> {
        let start = self.peek().span.start;
        self.bump();
        let surface = self.parse_integral_surface()?;
        self.finish_integral(surface, start)
    }

    fn parse_ascii_integral(&mut self, word: &str) -> Result<Expr, ParseError> {
        let start = self.peek().span.start;
        self.bump();
        let surface = match word.strip_prefix("integral_") {
            Some(name) => Some(name.to_string()),
            None => self.parse_integral_surface()?,
        };
        self.finish_integral(surface, start)
    }

    fn parse_integral_surface(&mut self) -> Result<Option<String>, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::Ident(name) if name.starts_with('_') && name.len() > 1 => {
                self.bump();
                Ok(Some(name[1..].to_string()))
            }
            TokenKind::Ident(name) if name == "_" => {
                self.bump();
                Ok(Some(self.expect_ident("a surface name")?))
            }
            _ => Ok(None),
        }
    }

    fn finish_integral(
        &mut self,
        surface: Option<String>,
        start: usize,
    ) -> Result<Expr, ParseError> {
        let integrand = self.parse_expr()?;
        let measure = match self.peek_kind().clone() {
            TokenKind::Ident(name) if is_measure(&name) => {
                self.bump();
                Some(name)
            }
            _ => None,
        };
        Ok(Expr::new(
            ExprKind::Integral {
                surface,
                integrand: Box::new(integrand),
                measure,
            },
            Span::new(start, self.last_span.end),
        ))
    }

    fn parse_postfix(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_primary()?;
        let start = expr.span.start;
        loop {
            if self.eat(&TokenKind::Dot) {
                let name = self.expect_ident("a member name")?;
                let span = Span::new(start, self.last_span.end);
                expr = Expr::new(
                    ExprKind::Member {
                        base: Box::new(expr),
                        name,
                    },
                    span,
                );
                continue;
            }
            if !self.at_frame_attribute() && self.eat(&TokenKind::LBracket) {
                let index = self.parse_expr()?;
                self.expect(&TokenKind::RBracket, "`]`")?;
                let span = Span::new(start, self.last_span.end);
                expr = Expr::new(
                    ExprKind::Index {
                        base: Box::new(expr),
                        index: Box::new(index),
                    },
                    span,
                );
                continue;
            }
            if self.check(&TokenKind::LParen)
                && self.is_adjacent()
                && !matches!(&expr.kind, ExprKind::Number(_))
            {
                let args = self.parse_call_args()?;
                let span = Span::new(start, self.last_span.end);
                expr = reshape_call(expr, args, span);
                continue;
            }
            if self.check(&TokenKind::Bar)
                && let Some((consume, surface)) = self.restriction_surface()
            {
                self.bump();
                for _ in 0..consume {
                    self.bump();
                }
                let span = Span::new(start, self.last_span.end);
                expr = Expr::new(
                    ExprKind::Restrict {
                        base: Box::new(expr),
                        surface,
                    },
                    span,
                );
                continue;
            }
            return Ok(expr);
        }
    }

    fn restriction_surface(&self) -> Option<(usize, String)> {
        match self.peek_n(1) {
            TokenKind::Ident(name) if name.starts_with('_') && name.len() > 1 => {
                Some((1, name[1..].to_string()))
            }
            TokenKind::Ident(name) if name == "_" => match self.peek_n(2) {
                TokenKind::Ident(surface) => Some((2, surface.clone())),
                _ => None,
            },
            _ => None,
        }
    }

    fn parse_call_args(&mut self) -> Result<Vec<Argument>, ParseError> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut args = Vec::new();
        if self.eat(&TokenKind::RParen) {
            return Ok(args);
        }
        loop {
            if self.check(&TokenKind::RParen) || self.at_eof() {
                break;
            }
            let named = matches!(
                (self.peek_kind(), self.peek_n(1)),
                (TokenKind::Ident(_), TokenKind::Colon)
            );
            if named {
                let name = self.expect_ident("an argument name")?;
                self.expect(&TokenKind::Colon, "`:`")?;
                let value = self.parse_expr()?;
                args.push(Argument::Named { name, value });
            } else {
                let value = self.parse_expr()?;
                args.push(Argument::Positional(value));
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::Number(text) => {
                let token = self.bump();
                let span = token.span;
                let mut expr = Expr::new(ExprKind::Number(text), span);
                if let Some(unit) = self.parse_quantity_suffix()? {
                    expr = Expr::new(
                        ExprKind::Quantity {
                            value: Box::new(expr),
                            unit,
                        },
                        Span::new(span.start, self.last_span.end),
                    );
                }
                Ok(expr)
            }
            TokenKind::Str(text) => {
                let token = self.bump();
                match self.raw_string_content(token.span) {
                    Some(raw) if raw_contains_interpolation(raw) => {
                        self.parse_interpolated_string(raw, token.span)
                    }
                    _ => Ok(Expr::new(ExprKind::String(text), token.span)),
                }
            }
            TokenKind::RawStr(text) => {
                let token = self.bump();
                Ok(Expr::new(ExprKind::String(text), token.span))
            }
            TokenKind::Ident(name) => {
                let token = self.bump();
                self.parse_word_primary(name, token.span)
            }
            TokenKind::LParen => self.parse_group_or_tuple(),
            _ => Err(self.error_here("expected an expression")),
        }
    }

    fn raw_string_content(&self, span: Span) -> Option<&'a str> {
        let quote_end = span.end.checked_sub(1)?;
        if self.source.as_bytes().get(span.start) != Some(&b'"')
            || self.source.as_bytes().get(quote_end) != Some(&b'"')
        {
            return None;
        }
        self.source.get(span.start + 1..quote_end)
    }

    fn parse_interpolated_string(&self, raw: &str, token_span: Span) -> Result<Expr, ParseError> {
        let raw_offset = token_span.start + 1;
        let mut parts = Vec::new();
        let mut literal = String::new();
        let mut index = 0;
        while index < raw.len() {
            let Some(ch) = raw[index..].chars().next() else {
                break;
            };
            match ch {
                '\\' => {
                    let escape_at = index + ch.len_utf8();
                    if let Some(escaped) = raw[escape_at..].chars().next() {
                        if let Some(decoded) = decode_escape(escaped) {
                            literal.push(decoded);
                            index = escape_at + escaped.len_utf8();
                        } else {
                            literal.push(ch);
                            index = escape_at;
                        }
                    } else {
                        literal.push(ch);
                        index = escape_at;
                    }
                }
                '{' => {
                    if !literal.is_empty() {
                        parts.push(StringPart::Literal(std::mem::take(&mut literal)));
                    }
                    let expression_start = index + ch.len_utf8();
                    let expression_end = lexer::interpolation_end(raw, expression_start)
                        .ok_or_else(|| {
                            self.error_at(
                                Span::new(raw_offset + expression_start, token_span.end),
                                "unterminated string interpolation",
                            )
                        })?;
                    let expression = self.parse_expression_fragment(
                        &raw[expression_start..expression_end],
                        raw_offset + expression_start,
                    )?;
                    parts.push(StringPart::Expr(expression));
                    index = expression_end + 1;
                }
                other => {
                    literal.push(other);
                    index += other.len_utf8();
                }
            }
        }
        if !literal.is_empty() {
            parts.push(StringPart::Literal(literal));
        }
        Ok(Expr::new(ExprKind::InterpolatedString(parts), token_span))
    }

    fn parse_expression_fragment(&self, source: &str, offset: usize) -> Result<Expr, ParseError> {
        let (mut tokens, mut errors) = lexer::lex(source);
        for token in &mut tokens {
            token.span = Span::new(token.span.start + offset, token.span.end + offset);
        }
        for error in &mut errors {
            error.span = Span::new(error.span.start + offset, error.span.end + offset);
        }
        if let Some(error) = errors.into_iter().next() {
            return Err(error);
        }
        let mut parser = Parser::new(self.source, tokens);
        parser.depth = self.depth;
        let expr = parser.parse_expr()?;
        if !parser.check(&TokenKind::Eof) {
            return Err(parser.error_here("expected the end of the interpolated expression"));
        }
        Ok(expr)
    }

    fn parse_word_primary(&mut self, name: String, span: Span) -> Result<Expr, ParseError> {
        if name == "true" {
            return Ok(Expr::new(ExprKind::Bool(true), span));
        }
        if name == "false" {
            return Ok(Expr::new(ExprKind::Bool(false), span));
        }
        if self.is_ascii_derivative(&name) {
            return self.parse_ascii_derivative(&name, span);
        }
        if name.len() > 1
            && name.starts_with('D')
            && self.check(&TokenKind::Slash)
            && matches!(self.peek_n(1), TokenKind::Ident(word) if word == "Dt")
        {
            self.bump();
            self.bump();
            let inner = name.get(1..).unwrap_or_default().to_string();
            return Ok(Expr::new(
                ExprKind::MaterialDerivative(Box::new(Expr::new(
                    ExprKind::Ident(inner),
                    Span::new(span.start + 1, span.end),
                ))),
                Span::new(span.start, self.last_span.end),
            ));
        }
        Ok(Expr::new(ExprKind::Ident(name), span))
    }

    fn is_ascii_derivative(&self, name: &str) -> bool {
        let expected = match name {
            "d" => "dt",
            "D" => "Dt",
            _ => return false,
        };
        self.check(&TokenKind::Slash)
            && matches!(self.peek_n(1), TokenKind::Ident(word) if word == expected)
            && matches!(self.peek_n(2), TokenKind::LParen)
    }

    fn parse_ascii_derivative(&mut self, name: &str, span: Span) -> Result<Expr, ParseError> {
        self.bump();
        self.bump();
        let args = self.parse_call_args()?;
        let expr = single_positional(args)
            .ok_or_else(|| self.error_here("derivative takes exactly one argument"))?;
        let span = Span::new(span.start, self.last_span.end);
        if name == "d" {
            Ok(Expr::new(
                ExprKind::Partial {
                    var: "t".to_string(),
                    expr: Box::new(expr),
                },
                span,
            ))
        } else {
            Ok(Expr::new(
                ExprKind::MaterialDerivative(Box::new(expr)),
                span,
            ))
        }
    }

    fn parse_group_or_tuple(&mut self) -> Result<Expr, ParseError> {
        let open = self.expect(&TokenKind::LParen, "`(`")?;
        let start = open.span.start;
        if self.eat(&TokenKind::RParen) {
            return Ok(Expr::new(
                ExprKind::Tuple(Vec::new()),
                Span::new(start, self.last_span.end),
            ));
        }
        let first = self.parse_expr()?;
        let mut grouped = false;
        let mut expr = if self.eat(&TokenKind::Comma) {
            let mut items = vec![first];
            while !self.check(&TokenKind::RParen) && !self.at_eof() {
                items.push(self.parse_expr()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            Expr::new(ExprKind::Tuple(items), Span::new(start, self.last_span.end))
        } else {
            grouped = true;
            first
        };
        self.expect(&TokenKind::RParen, "`)`")?;
        if !grouped {
            expr.span = Span::new(start, self.last_span.end);
        }

        if let Some(unit) = self.parse_bracket_unit_suffix()? {
            let span = Span::new(expr.span.start, self.last_span.end);
            expr = Expr::new(
                ExprKind::Quantity {
                    value: Box::new(expr),
                    unit,
                },
                span,
            );
        }

        if grouped && is_advection_group(&expr) && self.starts_primary() {
            let rhs = self.parse_expr_bp(P_UNARY)?;
            let span = Span::new(start, rhs.span.end);
            expr = Expr::new(
                ExprKind::Binary {
                    op: BinOp::Mul,
                    lhs: Box::new(expr),
                    rhs: Box::new(rhs),
                },
                span,
            );
        }
        Ok(expr)
    }

    fn parse_quantity_suffix(&mut self) -> Result<Option<Dimension>, ParseError> {
        if let Some(unit) = self.parse_bracket_unit_suffix()? {
            return Ok(Some(unit));
        }
        if self.is_adjacent()
            && let TokenKind::Ident(name) = self.peek_kind().clone()
            && is_bare_unit(&name)
        {
            self.bump();
            return Ok(Some(Dimension::new(name)));
        }
        Ok(None)
    }

    fn parse_bracket_unit_suffix(&mut self) -> Result<Option<Dimension>, ParseError> {
        if self.check(&TokenKind::Lt) && self.is_adjacent() {
            return self.parse_dimension_literal().map(Some);
        }
        Ok(None)
    }

    fn starts_primary(&self) -> bool {
        self.starts_primary_at(0)
    }

    fn starts_primary_at(&self, offset: usize) -> bool {
        matches!(
            self.peek_n(offset),
            TokenKind::Ident(_)
                | TokenKind::Number(_)
                | TokenKind::Str(_)
                | TokenKind::RawStr(_)
                | TokenKind::LParen
                | TokenKind::Nabla
                | TokenKind::Partial
                | TokenKind::Integral
                | TokenKind::Bar
        )
    }

    fn next_is_adjacent_lparen(&self) -> bool {
        let Some(current) = self.tokens.get(self.pos) else {
            return false;
        };
        let Some(next) = self.tokens.get(self.pos + 1) else {
            return false;
        };
        matches!(next.kind, TokenKind::LParen) && next.span.start == current.span.end
    }
}

const EOF_TOKEN: Token = Token {
    kind: TokenKind::Eof,
    span: Span { start: 0, end: 0 },
};

fn is_item_start(word: &str) -> bool {
    matches!(
        word,
        "domain"
            | "experiment"
            | "material"
            | "species"
            | "field"
            | "body"
            | "population"
            | "law"
            | "reaction"
            | "couple"
            | "solve"
            | "function"
            | "fn"
            | "import"
            | "object"
            | "scene"
    )
}

fn is_ascii_integral(word: &str) -> bool {
    word == "integral"
        || word
            .strip_prefix("integral_")
            .is_some_and(|surface| !surface.is_empty())
}

fn is_measure(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some('d')) && chars.next().is_some()
}

fn is_bare_unit(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    if !name.chars().next().is_some_and(char::is_alphabetic) {
        return false;
    }
    if !name.chars().all(char::is_alphanumeric) {
        return false;
    }
    !matches!(
        name,
        "in" | "over"
            | "where"
            | "conserves"
            | "on"
            | "for"
            | "via"
            | "refine"
            | "surrogate"
            | "embedded_in"
            | "true"
            | "false"
    )
}

fn is_advection_group(expr: &Expr) -> bool {
    matches!(
        &expr.kind,
        ExprKind::Binary {
            op: BinOp::Dot,
            rhs,
            ..
        } if matches!(&rhs.kind, ExprKind::GradOp)
    ) || matches!(&expr.kind, ExprKind::GradOp)
}

fn single_positional(args: Vec<Argument>) -> Option<Expr> {
    let mut exprs = Vec::new();
    for arg in args {
        match arg {
            Argument::Positional(expr) => exprs.push(expr),
            Argument::Named { .. } => return None,
        }
    }
    if exprs.len() == 1 { exprs.pop() } else { None }
}

fn reshape_call(callee: Expr, args: Vec<Argument>, span: Span) -> Expr {
    if let ExprKind::Ident(name) = &callee.kind {
        let mut positional = Vec::new();
        let mut all_positional = true;
        for arg in &args {
            match arg {
                Argument::Positional(expr) => positional.push(expr),
                Argument::Named { .. } => {
                    all_positional = false;
                    break;
                }
            }
        }
        if all_positional {
            match (name.as_str(), positional.len()) {
                ("grad", 1) => {
                    return Expr::new(ExprKind::Grad(Box::new(positional[0].clone())), span);
                }
                ("div", 1) => {
                    return Expr::new(ExprKind::Divergence(Box::new(positional[0].clone())), span);
                }
                ("curl", 1) => {
                    return Expr::new(ExprKind::Curl(Box::new(positional[0].clone())), span);
                }
                ("eulerian", 1) => {
                    return Expr::new(
                        ExprKind::FrameConversion {
                            target: Frame::Eulerian,
                            expr: Box::new(positional[0].clone()),
                        },
                        span,
                    );
                }
                ("lagrangian", 1) => {
                    return Expr::new(
                        ExprKind::FrameConversion {
                            target: Frame::Lagrangian,
                            expr: Box::new(positional[0].clone()),
                        },
                        span,
                    );
                }
                ("dot", 2) => {
                    return Expr::new(
                        ExprKind::Binary {
                            op: BinOp::Dot,
                            lhs: Box::new(positional[0].clone()),
                            rhs: Box::new(positional[1].clone()),
                        },
                        span,
                    );
                }
                ("cross", 2) => {
                    return Expr::new(
                        ExprKind::Binary {
                            op: BinOp::Cross,
                            lhs: Box::new(positional[0].clone()),
                            rhs: Box::new(positional[1].clone()),
                        },
                        span,
                    );
                }
                _ => {}
            }
        }
    }
    Expr::new(
        ExprKind::Call {
            callee: Box::new(callee),
            args,
        },
        span,
    )
}

/// Whether the raw content of a string literal contains an unescaped `{`.
fn raw_contains_interpolation(raw: &str) -> bool {
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                chars.next();
            }
            '{' => return true,
            _ => {}
        }
    }
    false
}

fn decode_escape(ch: char) -> Option<char> {
    match ch {
        'n' => Some('\n'),
        't' => Some('\t'),
        'r' => Some('\r'),
        '"' => Some('"'),
        '\\' => Some('\\'),
        '{' => Some('{'),
        '}' => Some('}'),
        _ => None,
    }
}
