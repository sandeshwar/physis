//! Parsing of `import`, `object` and `scene`.

use super::Parser;
use crate::ast::Binding;
use crate::ast::blocks::{
    Assume, Block, Connect, Hinge, Import, Let, Object, ObjectEntry, PartDecl, PieceDecl, Place,
    Placement, Scene, SceneEntry,
};
use crate::lexer::TokenKind;
use crate::{ParseError, Span};

impl Parser<'_> {
    pub(super) fn parse_import(&mut self) -> Result<Block, ParseError> {
        let start = self.bump().span.start;
        let path = match self.peek_kind().clone() {
            TokenKind::Str(path) | TokenKind::RawStr(path) => path,
            _ => return Err(self.error_here("expected the path of a file in quotes")),
        };
        self.bump();
        let span = self.since(start);
        Ok(Block::Import(Import { path, span }))
    }

    pub(super) fn parse_object(&mut self) -> Result<Block, ParseError> {
        let start = self.bump().span.start;
        let name = self.expect_ident("an object name")?;
        let mut params = Vec::new();
        if self.eat(&TokenKind::LParen) {
            while !self.check(&TokenKind::RParen) && !self.at_eof() {
                params.push(self.parse_param_default()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)`")?;
        }
        let entries = self.parse_block(|parser| {
            let word = match parser.peek_kind().clone() {
                TokenKind::Ident(word) => word,
                _ => String::new(),
            };
            match word.as_str() {
                "let" => parser.parse_let().map(ObjectEntry::Let),
                "piece" => parser.parse_piece().map(ObjectEntry::Piece),
                "part" => parser.parse_part("part").map(ObjectEntry::Part),
                "connect" => parser.parse_connect().map(ObjectEntry::Connect),
                "hinge" => parser.parse_connect().map(ObjectEntry::Hinge),
                _ => {
                    Err(parser.error_here("expected `piece`, `part`, `connect`, `hinge` or `let`"))
                }
            }
        })?;
        Ok(Block::Object(Object {
            name,
            params,
            entries,
            span: self.since(start),
        }))
    }

    pub(super) fn parse_scene(&mut self) -> Result<Block, ParseError> {
        let start = self.bump().span.start;
        let name = self.expect_ident("a scene name")?;
        self.expect_word("for")?;
        let duration = self.parse_expr()?;
        let entries = self.parse_block(|parser| {
            // A setting may be called like a statement, as in `place: ...`.
            let statement = !matches!(parser.peek_n(1), TokenKind::Colon);
            if statement && parser.check_word("let") {
                parser.parse_let().map(SceneEntry::Let)
            } else if statement && parser.check_word("place") {
                parser.parse_place().map(SceneEntry::Place)
            } else if statement && parser.check_word("hinge") {
                parser.parse_hinge().map(SceneEntry::Hinge)
            } else if statement && parser.check_word("assume") {
                parser.parse_assume().map(SceneEntry::Assume)
            } else {
                parser.parse_binding(false).map(SceneEntry::Setting)
            }
        })?;
        Ok(Block::Scene(Scene {
            name,
            duration,
            entries,
            span: self.since(start),
        }))
    }

    fn since(&self, start: usize) -> Span {
        Span::new(start, self.last_span.end)
    }

    /// `{ entry entry ... }`, with optional commas or semicolons between them.
    fn parse_block<T>(
        &mut self,
        entry: impl Fn(&mut Self) -> Result<T, ParseError>,
    ) -> Result<Vec<T>, ParseError> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut entries = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.at_eof() {
            entries.push(entry(self)?);
            self.eat(&TokenKind::Comma);
            self.eat(&TokenKind::Semicolon);
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(entries)
    }

    fn parse_param_default(&mut self) -> Result<Binding, ParseError> {
        let start = self.peek().span.start;
        let name = self.expect_ident("a parameter name")?;
        self.expect(&TokenKind::Colon, "`:` and a default value")?;
        let value = self.parse_expr()?;
        Ok(Binding {
            name,
            value,
            frame: None,
            span: self.since(start),
        })
    }

    fn parse_let(&mut self) -> Result<Let, ParseError> {
        let start = self.bump().span.start;
        let name = self.expect_ident("a name")?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let value = self.parse_expr()?;
        let span = self.since(start);
        Ok(Let { name, value, span })
    }

    fn parse_piece(&mut self) -> Result<PieceDecl, ParseError> {
        let start = self.bump().span.start;
        let name = self.expect_ident("a piece name")?;
        let entries = self.parse_block(|parser| parser.parse_binding(false))?;
        let span = self.since(start);
        Ok(PieceDecl {
            name,
            entries,
            span,
        })
    }

    /// `part name = Object(...)`; `place` starts the same way.
    fn parse_part(&mut self, what: &str) -> Result<PartDecl, ParseError> {
        let start = self.bump().span.start;
        let name = self.expect_ident(&format!("a name after `{what}`"))?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let object = self.expect_ident("the name of an object")?;
        let args = if self.check(&TokenKind::LParen) {
            self.parse_call_args()?
        } else {
            Vec::new()
        };
        Ok(PartDecl {
            name,
            object,
            args,
            span: self.since(start),
        })
    }

    fn parse_path(&mut self, what: &str) -> Result<Vec<String>, ParseError> {
        let mut path = vec![self.expect_ident(what)?];
        while self.eat(&TokenKind::Dot) {
            path.push(self.expect_ident(what)?);
        }
        Ok(path)
    }

    /// `connect A to B { ... }`; a `hinge` in an object reads the same.
    fn parse_connect(&mut self) -> Result<Connect, ParseError> {
        let start = self.bump().span.start;
        let part = self.parse_path("a piece or side")?;
        self.expect_word("to")?;
        let base = self.parse_path("a piece or side")?;
        let entries = self.parse_block(|parser| parser.parse_binding(false))?;
        Ok(Connect {
            part,
            base,
            entries,
            span: self.since(start),
        })
    }

    fn parse_place(&mut self) -> Result<Place, ParseError> {
        let start = self.peek().span.start;
        let item = self.parse_part("place")?;
        let entries = self.parse_block(|parser| {
            let start = parser.peek().span.start;
            let path = parser.parse_path("a setting")?;
            parser.expect(&TokenKind::Colon, "`:`")?;
            let value = parser.parse_expr()?;
            let span = parser.since(start);
            Ok(Placement { path, value, span })
        })?;
        Ok(Place {
            item,
            entries,
            span: self.since(start),
        })
    }

    fn parse_hinge(&mut self) -> Result<Hinge, ParseError> {
        let start = self.bump().span.start;
        let part = self.parse_path("an object or a side of it")?;
        self.expect_word("to")?;
        let base = self.expect_ident("an object or `floor`")?;
        let entries = self.parse_block(|parser| parser.parse_binding(false))?;
        Ok(Hinge {
            part,
            base,
            entries,
            span: self.since(start),
        })
    }

    fn parse_assume(&mut self) -> Result<Assume, ParseError> {
        let start = self.bump().span.start;
        let property = self.expect_ident("a property")?;
        self.expect_word("of")?;
        let material = self.expect_ident("a material")?;
        let other = if self.eat_word("and") {
            Some(self.expect_ident("the other material")?)
        } else {
            None
        };
        self.expect(&TokenKind::Colon, "`:`")?;
        let value = self.parse_expr()?;
        Ok(Assume {
            property,
            material,
            other,
            value,
            span: self.since(start),
        })
    }
}
