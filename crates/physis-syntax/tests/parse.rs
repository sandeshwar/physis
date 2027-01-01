use physis_syntax::Span;
use physis_syntax::ast::{AssignOp, BinOp, Expr, ExprKind, Frame, Item, Stmt, StringPart};
use physis_syntax::{format, parse};

fn expr(kind: ExprKind) -> Expr {
    Expr::new(kind, Span::new(0, 0))
}

const HOT_SPHERE: &str = include_str!("../../../examples/hot_sphere_2d.phys");
const CAPILLARY: &str = include_str!("../../../examples/capillary_o2.phys");

fn parse_module(source: &str) -> Vec<Item> {
    parse(source).unwrap_or_else(|errors| panic!("unexpected parse errors: {errors:#?}"))
}

#[test]
fn examples_parse_and_round_trip_through_formatter() {
    for (name, source, expected_items) in [
        ("hot_sphere_2d", HOT_SPHERE, 12),
        ("capillary_o2", CAPILLARY, 9),
    ] {
        let items = parse_module(source);
        assert_eq!(items.len(), expected_items, "{name}: item count");

        let formatted = format(&items);
        let reparsed = parse(&formatted).unwrap_or_else(|errors| {
            panic!("{name}: formatted output failed: {errors:#?}\n{formatted}")
        });
        assert_eq!(reparsed, items, "{name}: AST round-trip");
        assert_eq!(format(&reparsed), formatted, "{name}: format is idempotent");
    }
}

#[test]
fn every_byte_prefix_parses_without_panicking() {
    for source in [HOT_SPHERE, CAPILLARY] {
        let bytes = source.as_bytes();
        for length in 0..=bytes.len() {
            let prefix = String::from_utf8_lossy(&bytes[..length]);
            let _ = parse(&prefix);
        }
    }
}

#[test]
fn material_phases_round_trip_through_the_formatter() {
    let source = "\
material Water {
    rho0: 998.0<kg/m³>
    phase Solid {
        rho: 920.0<kg/m³>,
        cp: 2100.0<J/(kg*K)>
    }
    phase Gas {
        rho: 1.2<kg/m³>
    }
}
";
    let items = parse_module(source);
    assert_eq!(items.len(), 1);
    match &items[0] {
        Item::Material(material) => {
            assert_eq!(material.entries.len(), 1);
            assert_eq!(material.phases.len(), 2);
            assert_eq!(material.phases[0].name, "Solid");
            assert_eq!(material.phases[0].entries.len(), 2);
            assert_eq!(material.phases[1].name, "Gas");
            assert_eq!(material.phases[1].entries.len(), 1);
        }
        other => panic!("unexpected item: {other:?}"),
    }

    let formatted = format(&items);
    assert!(formatted.contains("    phase Solid {"), "{formatted}");
    assert!(
        formatted.contains("        rho: 920.0<kg/m³>,"),
        "{formatted}"
    );
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn constitutive_equations_round_trip_through_the_formatter() {
    let source = "\
material Steel {
    rho: 7850.0<kg/m³>,
    k0: 45.0<W/(m*K)>,
    T_ref: 293.15<K>,
    constitutive k = k0 * (1.0 - 0.001<1/K> * (T - T_ref))
    phase Solid {
        cp: 490.0<J/(kg*K)>,
        constitutive cp = 490.0<J/(kg*K)> * (1.0 + 0.001<1/K> * (T - T_ref))
    }
}
";
    let items = parse_module(source);
    assert_eq!(items.len(), 1);
    match &items[0] {
        Item::Material(material) => {
            assert_eq!(material.entries.len(), 3);
            assert_eq!(material.constitutive.len(), 1);
            assert_eq!(material.constitutive[0].target, "k");
            assert_eq!(material.phases.len(), 1);
            assert_eq!(material.phases[0].constitutive.len(), 1);
            assert_eq!(material.phases[0].constitutive[0].target, "cp");
        }
        other => panic!("unexpected item: {other:?}"),
    }

    let formatted = format(&items);
    assert!(formatted.contains("    constitutive k = "), "{formatted}");
    assert!(
        formatted.contains("        constitutive cp = "),
        "{formatted}"
    );
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn function_declarations_round_trip_through_the_formatter() {
    let source = "\
function speed(d: Scalar<m>, t: Scalar<s>) = d / t
fn area(r: <m>) = 3 * r ^ 2
fn average(a, b) = (a + b) / 2
";
    let items = parse_module(source);
    assert_eq!(items.len(), 3);

    let formatted = format(&items);
    assert!(
        formatted.contains("function speed(d: Scalar<m>, t: Scalar<s>) = d / t"),
        "{formatted}"
    );
    assert!(
        formatted.contains("function area(r: Scalar<m>) = "),
        "{formatted}"
    );
    assert!(
        formatted.contains("function average(a, b) = "),
        "{formatted}"
    );

    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn string_literals_and_escapes_parse_and_round_trip() {
    assert_eq!(
        parse_initializer(r#""hello""#),
        expr(ExprKind::String("hello".to_string()))
    );
    assert_eq!(
        parse_initializer(r#""a\nb\tc\"d\\e\{f\}""#),
        expr(ExprKind::String("a\nb\tc\"d\\e{f}".to_string()))
    );
    let items = parse_module("material Water { title: \"Hot \\{water\\}\" }\n");
    let formatted = format(&items);
    assert!(
        formatted.contains(r#"title: "Hot \{water\}""#),
        "{formatted}"
    );
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn raw_string_literals_parse_and_round_trip() {
    assert_eq!(
        parse_initializer(r#"r"line\n{T}""#),
        expr(ExprKind::String(r"line\n{T}".to_string()))
    );
    assert_eq!(
        parse_initializer(r###"r#"a "quote" and \n and {T}"#"###),
        expr(ExprKind::String(r#"a "quote" and \n and {T}"#.to_string()))
    );
    assert_eq!(
        parse_initializer(r####"r##"contains "# and "quote""##"####),
        expr(ExprKind::String(r##"contains "# and "quote""##.to_string()))
    );

    let items = parse_module("material M { title: r#\"C:\\data\\{T}\"# }\n");
    let formatted = format(&items);
    assert!(
        formatted.contains(r#"title: "C:\\data\\\{T\}""#),
        "{formatted}"
    );
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn an_unterminated_raw_string_is_a_parse_error() {
    let errors = parse("material M { title: r#\"unterminated\" }\n")
        .expect_err("an unclosed raw string must fail to parse");
    assert!(
        errors
            .iter()
            .any(|error| error.message.contains("unterminated raw string")),
        "{errors:#?}"
    );
}

#[test]
fn a_number_before_a_group_is_implicit_multiplication() {
    let items = parse_module("fn scaled(x) = 2(x + 1) / 4\n");
    let formatted = format(&items);
    assert!(
        formatted.contains("function scaled(x) = 2 * (x + 1) / 4"),
        "{formatted}"
    );
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);

    let spaced = parse_module("fn spaced(x) = 2 (x)\n");
    assert!(
        format(&spaced).contains("function spaced(x) = 2 * x"),
        "{}",
        format(&spaced)
    );

    let quantity = parse_module("fn mass() = 2<m>\n");
    assert!(
        format(&quantity).contains("function mass() = 2<m>"),
        "{}",
        format(&quantity)
    );
}

#[test]
fn a_function_requires_an_expression_body() {
    let errors = parse("function f(x: Scalar<m>) =\n").expect_err("expected a parse error");
    assert!(!errors.is_empty());
}

#[test]
fn interpolated_strings_parse_and_round_trip() {
    assert_eq!(
        parse_initializer(r#""T = {T} K""#),
        expr(ExprKind::InterpolatedString(vec![
            StringPart::Literal("T = ".to_string()),
            StringPart::Expr(expr(ExprKind::Ident("T".to_string()))),
            StringPart::Literal(" K".to_string()),
        ]))
    );
    assert_eq!(
        parse_initializer(r#""a{"b"}c""#),
        expr(ExprKind::InterpolatedString(vec![
            StringPart::Literal("a".to_string()),
            StringPart::Expr(expr(ExprKind::String("b".to_string()))),
            StringPart::Literal("c".to_string()),
        ]))
    );
    let items = parse_module("material Water { title: \"Hot {phase} at {T} K\" }\n");
    let formatted = format(&items);
    assert!(
        formatted.contains(r#"title: "Hot {phase} at {T} K""#),
        "{formatted}"
    );
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn unterminated_string_interpolation_is_a_parse_error() {
    let errors = parse("material M { title: \"a {T\" }\n")
        .expect_err("an unclosed interpolation must fail to parse");
    assert!(
        errors
            .iter()
            .any(|error| error.message.contains("unterminated string")),
        "{errors:#?}"
    );
}

#[test]
fn malformed_snippets_report_errors_with_spans() {
    let cases = [
        ("unclosed braces", "material Water { rho0: 1.0<K>"),
        (
            "missing equality",
            "law L over Tank conserves momentum { ∇ · v }",
        ),
        (
            "stray operator",
            "field T : Scalar<K> @Cell over Tank = * 3<K>",
        ),
        (
            "unterminated dimension",
            "field T : Scalar<K over Tank = 1<K",
        ),
    ];

    for (name, snippet) in cases {
        let errors = parse(snippet).expect_err(&format!("{name}: expected a parse error"));
        assert!(!errors.is_empty(), "{name}: no errors");
        for error in &errors {
            assert!(
                error.span.start <= snippet.len() && error.span.end <= snippet.len(),
                "{name}: span {:?} outside 0..{}",
                error.span,
                snippet.len()
            );
            assert!(
                error.span.start < error.span.end,
                "{name}: empty diagnostic span {:?}",
                error.span
            );
        }
    }
}

#[test]
fn three_mistakes_yield_three_errors() {
    let source = "\
field A : Scalar<K> @Cell over Tank = * 1<K>
field B : Scalar<K> @Cell over Tank = * 1<K>
field C : Scalar<K> @Cell over Tank = * 1<K>
";
    let errors = parse(source).expect_err("expected three errors");
    assert_eq!(errors.len(), 3, "errors: {errors:#?}");
}

fn parse_initializer(expression: &str) -> Expr {
    let source = format!("field F : Scalar<K> @Cell over D = {expression}\n");
    let items = parse_module(&source);
    match items.into_iter().next() {
        Some(Item::Field(field)) => field.init.expect("field initializer"),
        other => panic!("unexpected first item: {other:?}"),
    }
}

#[test]
fn reaction_type_round_trips_through_the_formatter() {
    let items = parse_module("field rx : Reaction<Glucose -> ATP>\n");
    let Some(Item::Field(field)) = items.first() else {
        panic!("expected a field, got {items:?}");
    };
    let reaction = field.ty.reaction.as_ref().expect("reaction type");
    assert_eq!(reaction.source, "Glucose");
    assert_eq!(reaction.target, "ATP");

    let formatted = format(&items);
    assert!(
        formatted.contains("field rx : Reaction<Glucose -> ATP>"),
        "{formatted}"
    );
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn a_reaction_type_requires_an_arrow() {
    let errors = parse("field rx : Reaction<Glucose - ATP>\n")
        .expect_err("expected a parse error for a missing arrow");
    assert!(!errors.is_empty());
}

#[test]
fn expression_nodes_carry_the_spans_of_new_syntax() {
    fn initializer_text(expression: &str) -> String {
        let source = format!("field F : Scalar<K> @Cell over D = {expression}\n");
        let items = parse_module(&source);
        let Some(Item::Field(field)) = items.first() else {
            panic!("expected a field");
        };
        let span = field.init.as_ref().expect("field initializer").span();
        source[span.start..span.end].to_string()
    }

    assert_eq!(initializer_text("v[0]"), "v[0]");
    assert_eq!(initializer_text("eulerian(T)"), "eulerian(T)");
    assert_eq!(initializer_text("\"T = {T}\""), "\"T = {T}\"");
    assert_eq!(initializer_text("5 % 2"), "5 % 2");
}

#[test]
fn ascii_and_unicode_operators_produce_equal_asts() {
    assert_eq!(parse_initializer("grad(T)"), parse_initializer("∇T"));
    assert_eq!(parse_initializer("cross(a, b)"), parse_initializer("a × b"));
    assert_eq!(parse_initializer("dot(a, b)"), parse_initializer("a · b"));
    assert_eq!(parse_initializer("d/dt(T)"), parse_initializer("∂T/∂t"));
}

#[test]
fn member_assignment_statements_round_trip_through_the_formatter() {
    let source = "\
law Accumulate over Tank {
    m.rho0 = 1000.0<kg/m³>
    Sphere.ext_force += ∫_S traction dA
    Sphere.ext_force -= ∫_S traction dA
}
couple Interface on S = ∂(Tank ∩ Sphere) {
    Sphere.ext_torque += ∫_S ((x - Sphere.pos) × traction) dA
}
";
    let items = parse_module(source);
    let Item::Law(law) = &items[0] else {
        panic!("expected a law");
    };
    let operators: Vec<AssignOp> = law
        .body
        .iter()
        .map(|statement| match statement {
            Stmt::Assign { op, .. } => *op,
            other => panic!("expected an assignment, got {other:?}"),
        })
        .collect();
    assert_eq!(operators, vec![AssignOp::Set, AssignOp::Add, AssignOp::Sub]);
    let Stmt::Assign { target, .. } = &law.body[1] else {
        unreachable!();
    };
    assert!(
        matches!(&target.kind, ExprKind::Member { name, .. } if name == "ext_force"),
        "{target:?}"
    );

    let formatted = format(&items);
    assert!(formatted.contains("Sphere.ext_force += "), "{formatted}");
    assert!(formatted.contains("Sphere.ext_force -= "), "{formatted}");
    assert!(formatted.contains("Sphere.ext_torque += "), "{formatted}");
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn indexing_parses_and_round_trips_through_the_formatter() {
    assert_eq!(
        parse_initializer("v[i]"),
        expr(ExprKind::Index {
            base: Box::new(expr(ExprKind::Ident("v".to_string()))),
            index: Box::new(expr(ExprKind::Ident("i".to_string()))),
        })
    );
    assert_eq!(
        parse_initializer("v[0][1]"),
        expr(ExprKind::Index {
            base: Box::new(expr(ExprKind::Index {
                base: Box::new(expr(ExprKind::Ident("v".to_string()))),
                index: Box::new(expr(ExprKind::Number("0".to_string()))),
            })),
            index: Box::new(expr(ExprKind::Number("1".to_string()))),
        })
    );

    let source = "law L over Tank { v[0] + v[i + 1] == 0<m/s> }\n";
    let items = parse_module(source);
    let formatted = format(&items);
    assert!(formatted.contains("v[0] + v[i + 1]"), "{formatted}");
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn modulo_parses_with_multiplicative_precedence_and_round_trips() {
    assert_eq!(
        parse_initializer("a % b + 1"),
        expr(ExprKind::Binary {
            op: BinOp::Add,
            lhs: Box::new(expr(ExprKind::Binary {
                op: BinOp::Mod,
                lhs: Box::new(expr(ExprKind::Ident("a".to_string()))),
                rhs: Box::new(expr(ExprKind::Ident("b".to_string()))),
            })),
            rhs: Box::new(expr(ExprKind::Number("1".to_string()))),
        })
    );
    let items = parse_module("field F : Scalar<K> @Cell over D = 5 % 2\n");
    let formatted = format(&items);
    assert!(formatted.contains("5 % 2"), "{formatted}");
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn ascii_integral_spellings_produce_the_unicode_ast() {
    for (ascii, unicode) in [
        ("integral p", "∫ p"),
        ("integral p dA", "∫ p dA"),
        ("integral_S p", "∫_S p"),
        ("integral_S (p * v) dA", "∫_S (p * v) dA"),
        ("integral _S p dV", "∫ _S p dV"),
    ] {
        assert_eq!(
            parse_initializer(ascii),
            parse_initializer(unicode),
            "`{ascii}` must match `{unicode}`"
        );
    }
}

#[test]
fn integral_call_syntax_stays_an_ordinary_call() {
    let call = parse_initializer("integral(T)");
    assert!(matches!(&call.kind, ExprKind::Call { .. }));
}

#[test]
fn ascii_integral_round_trips_through_the_formatter() {
    let source = "field F : Scalar<K> @Cell over D = integral_S (p * v) dA\n";
    let items = parse_module(source);
    let formatted = format(&items);
    let reparsed = parse_module(&formatted);
    assert_eq!(
        reparsed, items,
        "formatted output must parse to the same AST"
    );
    assert_eq!(
        format(&reparsed),
        formatted,
        "formatting must be idempotent"
    );
    assert!(
        formatted.contains('∫'),
        "canonical output is Unicode: {formatted}"
    );
}

#[test]
fn explicit_frame_attributes_round_trip_through_the_formatter() {
    let source = "\
domain Tank : Volume2D<m>
field T : Scalar<K> @Cell [frame: eulerian] over Tank = 293.15<K>
material Steel { rho: 7850.0<kg/m³> }
body Sphere : RigidBody<Steel> {
    field T_s : Scalar<K> @Cell [frame: lagrangian] over self = 600.0<K>
}
";
    let items = parse_module(source);
    let frames: Vec<Option<Frame>> = items
        .iter()
        .filter_map(|item| match item {
            Item::Field(field) => Some(field.frame),
            Item::Body(body) => body.entries.iter().find_map(|entry| match entry {
                physis_syntax::ast::Member::Field(field) => Some(field.frame),
                _ => None,
            }),
            _ => None,
        })
        .collect();
    assert_eq!(frames, vec![Some(Frame::Eulerian), Some(Frame::Lagrangian)]);

    let formatted = format(&items);
    assert!(formatted.contains("field T : Scalar<K> @Cell [frame: eulerian] over Tank"));
    assert!(
        formatted.contains("field T_s : Scalar<K> @Cell [frame: lagrangian] over self"),
        "{formatted}"
    );
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn an_unknown_frame_is_a_parse_error() {
    for source in [
        "field T : Scalar<K> @Cell [frame: comoving] over Tank\n",
        "field T : Scalar<K> @Cell [motion: eulerian] over Tank\n",
        "material Steel { k: 45.0<W/(m*K)> [frame: comoving] }\n",
    ] {
        let errors = parse(source).expect_err("unknown frame must fail to parse");
        assert!(!errors.is_empty());
    }
}

#[test]
fn binding_frame_attributes_round_trip_through_the_formatter() {
    let source = "\
material Steel {
    k: 45.0<W/(m*K)> [frame: lagrangian]
    phase Solid {
        rho: 7850.0<kg/m³> [frame: eulerian],
        mu: 1.0e-3<Pa*s>
    }
}
";
    let items = parse_module(source);
    let frames: Vec<Option<Frame>> = match &items[0] {
        Item::Material(material) => {
            let mut frames: Vec<Option<Frame>> = material
                .entries
                .iter()
                .map(|binding| binding.frame)
                .collect();
            frames.extend(
                material.phases[0]
                    .entries
                    .iter()
                    .map(|binding| binding.frame),
            );
            frames
        }
        other => panic!("unexpected item: {other:?}"),
    };
    assert_eq!(
        frames,
        vec![Some(Frame::Lagrangian), Some(Frame::Eulerian), None]
    );

    let formatted = format(&items);
    assert!(
        formatted.contains("k: 45.0<W/(m*K)> [frame: lagrangian]"),
        "{formatted}"
    );
    assert!(
        formatted.contains("rho: 7850.0<kg/m³> [frame: eulerian]"),
        "{formatted}"
    );
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn lexer_records_byte_spans_for_every_token() {
    let source = "field T : Scalar<K> @Cell over Tank = 293.15<K>\n";
    let (tokens, errors) = physis_syntax::lexer::lex(source);
    assert!(errors.is_empty());
    assert!(tokens.len() > 1);
    for token in &tokens {
        assert!(token.span.start <= token.span.end);
        assert!(token.span.end <= source.len());
    }
    assert_eq!(
        tokens.last().map(|token| &token.kind),
        Some(&physis_syntax::lexer::TokenKind::Eof)
    );
}

#[test]
fn lexer_handles_comments_strings_and_unicode_operators() {
    use physis_syntax::lexer::{TokenKind, lex};

    let source = "// line comment ∇\n/* block comment × */ \"a\\\"b\" ∇ ∂ ∫ · × ≡ ∩ ∪";
    let (tokens, errors) = lex(source);
    assert!(errors.is_empty(), "errors: {errors:#?}");
    let kinds: Vec<TokenKind> = tokens.into_iter().map(|token| token.kind).collect();
    assert!(kinds.contains(&TokenKind::Str("a\"b".to_string())));
    for expected in [
        TokenKind::Nabla,
        TokenKind::Partial,
        TokenKind::Integral,
        TokenKind::MiddleDot,
        TokenKind::Times,
        TokenKind::Equiv,
        TokenKind::Inter,
        TokenKind::Union,
    ] {
        assert!(kinds.contains(&expected), "missing {expected:?}");
    }

    let (_, string_errors) = lex("\"unterminated");
    assert_eq!(string_errors.len(), 1);
    let (_, comment_errors) = lex("/* unterminated");
    assert_eq!(comment_errors.len(), 1);
}

#[test]
fn all_seven_declaration_forms_parse() {
    let source = "\
domain D : Volume2D<m> [adaptive: 1mm..10m]
material M { rho: 1.0<kg/m³> }
species S in D { charge: 0 }
field f : Scalar<K> @Cell over D = 1<K>
body B : RigidBody<M> { pos: (0, 0)<m> }
population P : Agents<Cell> over D { count: 100 }
law L over D conserves mass { ∇ · v == 0<1/s> }
reaction R over D conserves atoms { A -> B rate: k }
couple C on X = ∂(D ∩ D) { a == b }
solve S2 for 1<s> { target : gpu_auto(precision: f32) }
";
    let items = parse_module(source);
    let kinds: Vec<&str> = items
        .iter()
        .map(|item| match item {
            Item::Domain(_) => "domain",
            Item::Material(_) => "material",
            Item::Species(_) => "species",
            Item::Field(_) => "field",
            Item::Body(_) => "body",
            Item::Population(_) => "population",
            Item::Law(_) => "law",
            Item::Reaction(_) => "reaction",
            Item::Couple(_) => "couple",
            Item::Solve(_) => "solve",
            Item::Function(_) => "function",
            Item::Experiment(_) => "experiment",
            Item::Block(_) => "block",
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "domain",
            "material",
            "species",
            "field",
            "body",
            "population",
            "law",
            "reaction",
            "couple",
            "solve"
        ]
    );
}

#[test]
fn hot_sphere_has_complete_declaration_bodies() {
    let items = parse_module(HOT_SPHERE);

    let laws: Vec<&physis_syntax::ast::Law> = items
        .iter()
        .filter_map(|item| match item {
            Item::Law(law) => Some(law),
            _ => None,
        })
        .collect();
    assert_eq!(laws.len(), 3);
    assert_eq!(laws[0].name, "FluidMomentum");
    assert_eq!(laws[0].body.len(), 4);
    assert!(laws[0].conserves.is_empty());

    let couples: Vec<&physis_syntax::ast::Couple> = items
        .iter()
        .filter_map(|item| match item {
            Item::Couple(couple) => Some(couple),
            _ => None,
        })
        .collect();
    assert_eq!(couples.len(), 1);
    assert_eq!(couples[0].body.len(), 6, "couple statements must not merge");

    let bodies: Vec<&physis_syntax::ast::Body> = items
        .iter()
        .filter_map(|item| match item {
            Item::Body(body) => Some(body),
            _ => None,
        })
        .collect();
    assert_eq!(bodies[0].entries.len(), 5);

    let solves: Vec<&physis_syntax::ast::Solve> = items
        .iter()
        .filter_map(|item| match item {
            Item::Solve(solve) => Some(solve),
            _ => None,
        })
        .collect();
    assert_eq!(solves[0].clauses.len(), 4);
}

#[test]
fn reaction_stoichiometry_has_the_blueprint_coefficients() {
    let items = parse_module(CAPILLARY);
    let reaction = items
        .iter()
        .find_map(|item| match item {
            Item::Reaction(reaction) => Some(reaction),
            _ => None,
        })
        .expect("reaction declaration");
    assert_eq!(reaction.conserves, ["atoms"]);
    let coefficients: Vec<Option<&str>> = reaction
        .reactants
        .iter()
        .map(|term| term.coefficient.as_deref())
        .collect();
    assert_eq!(coefficients, [None, Some("6")]);
    assert_eq!(reaction.products.len(), 2);
    assert_eq!(reaction.entries.len(), 1);
}

#[test]
fn frame_conversions_round_trip_as_calculus_nodes() {
    let source = "\
domain Tank : Volume2D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Conversions over Tank {
    eulerian(T) == 0<K>
    lagrangian(T) == 0<K>
}
";
    let items = parse_module(source);
    let Item::Law(law) = &items[2] else {
        panic!("expected a law");
    };
    let targets: Vec<Frame> = law
        .body
        .iter()
        .filter_map(|stmt| match stmt {
            physis_syntax::ast::Stmt::Equation { lhs, .. } => match &lhs.kind {
                ExprKind::FrameConversion { target, .. } => Some(*target),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(targets, vec![Frame::Eulerian, Frame::Lagrangian]);

    let formatted = format(&items);
    assert!(formatted.contains("eulerian(T)"), "{formatted}");
    assert!(formatted.contains("lagrangian(T)"), "{formatted}");
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items);
    assert_eq!(format(&reparsed), formatted);
}

#[test]
fn field_partial_eq_includes_frame() {
    let eulerian = parse_module("field T : Scalar<K> [frame: eulerian]");
    let lagrangian = parse_module("field T : Scalar<K> [frame: lagrangian]");
    assert_ne!(eulerian, lagrangian);
}

#[test]
fn formatter_round_trips_expression_quantities_measureless_integrals_and_single_tuples() {
    use physis_syntax::Span;
    use physis_syntax::ast::{Expr, ExprKind, Item, Stmt};

    let source = "\
domain Tank : Volume2D<m>
law RoundTrip over Tank {
    (x)<m> == (f(x))<m>
    (a.b)<m> == (a[0])<m>
    (u|_S)<m> == (1, )<m>
    (∫_S f) + g == 0<1>
}
";
    let items = parse_module(source);
    let formatted = format(&items);
    let reparsed = parse_module(&formatted);
    assert_eq!(reparsed, items, "formatted:\n{formatted}");

    let single = Expr::new(
        ExprKind::Tuple(vec![Expr::new(
            ExprKind::Number("1".to_string()),
            Span::new(0, 1),
        )]),
        Span::new(0, 1),
    );
    let mut synthetic = parse_module("law L over Tank { 0 == 0 }");
    let Item::Law(law) = &mut synthetic[0] else {
        panic!("expected law");
    };
    let Stmt::Equation { lhs, .. } = &mut law.body[0] else {
        panic!("expected equation");
    };
    *lhs = single;
    let formatted = format(&synthetic);
    assert!(formatted.contains("(1,)"), "{formatted}");
    assert_eq!(parse_module(&formatted), synthetic);
}

#[test]
fn parser_rejects_excessive_nesting_depth() {
    let depth = 200;
    let mut source = String::from("law Deep over Tank { ");
    source.extend(std::iter::repeat_n('(', depth));
    source.push('1');
    source.extend(std::iter::repeat_n(')', depth));
    source.push_str(" == 1 }\n");
    let errors = parse(&source).expect_err("deep nesting must fail cleanly");
    assert!(
        errors.iter().any(|err| err.message.contains("depth")),
        "{errors:#?}"
    );
}
