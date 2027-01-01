//! Property-style fuzz over the new expression grammar.
//!
//! Prefixes and deterministic corrupted variants of snippets exercising
//! indexing, modulo, strings, interpolation, raw strings, frame conversions,
//! functions, phases, constitutive equations and member assignment must
//! survive parse, check and format without panicking or hitting `todo!()`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use physis_physir::check::{check, diagnose};
use physis_syntax::lexer::{TokenKind, lex};
use physis_syntax::{format, parse};

const SEEDS: &[(&str, &str)] = &[
    (
        "blocks",
        r#"import "cup.phys"
object Pair(size: 2<cm>, of: pmma) {
    let half = size / 2
    piece a { shape: box(size, size, size), material: of }
    part b = Ball(half, of: of)
    connect b.c.top to a.top { glue: of, thickness: 1<mm>, shift: (half, -half), turn: 9<deg> }
}
scene S for 1<s> {
    floor: pmma
    place p = Pair() { at: (0, 0, 1)<m>, a.temperature: 300<K> }
    hinge p.a.top to floor { axis: (0, 1, 0), length: 1<cm>, shift: (1, 2)<mm> }
    assume restitution of pmma and pmma: 0.5
}
"#,
    ),
    (
        "indexing",
        r#"domain Tank : Volume3D<m>
field v : Scalar<m> @Cell over Tank = v[0] + v[i + 1]
"#,
    ),
    (
        "modulo",
        r#"domain Tank : Volume3D<m>
field F : Scalar<K> @Cell over Tank = 5 % 2
"#,
    ),
    (
        "interpolated_string",
        r#"domain Tank : Volume3D<m>
material Water {
    title: "Hot {phase} at {T} K",
    rho0: 998.0<kg/m³>
}
"#,
    ),
    (
        "raw_string",
        r###"domain Tank : Volume3D<m>
material Steel {
    title: r#"C:\data\{T} "quoted""#,
    rho0: 7850.0<kg/m³>
}
"###,
    ),
    (
        "frame_conversion",
        r#"domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Eulerianize over Tank {
    ∂(eulerian(T))/∂t == 0<K/s>
}
law Lagrangianize over Tank {
    D/Dt(lagrangian(T)) == 0<K/s>
}
"#,
    ),
    (
        "functions",
        r#"domain Tank : Volume3D<m>
function speed(d: Scalar<m>, t: Scalar<s>) = d / t
fn area(r: <m>) = 3 * r ^ 2
law Flow over Tank {
    speed(2<m>, 4<s>) == 0.5<m/s>
    area(2<m>) == 12<m>
}
"#,
    ),
    (
        "phases_and_constitutive",
        r#"material Steel {
    rho: 7850.0<kg/m³>,
    k0: 45.0<W/(m*K)>,
    T_ref: 293.15<K>,
    constitutive k = k0 * (1.0 - 0.001<1/K> * (T - T_ref))
    phase Solid {
        cp: 490.0<J/(kg*K)>,
        constitutive cp = 490.0<J/(kg*K)> * (1.0 + 0.001<1/K> * (T - T_ref))
    }
}
"#,
    ),
    (
        "member_assignment",
        r#"domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³> }
body Sphere : RigidBody<Water> { field T_s : Scalar<K> @Cell over self = 600.0<K> }
law Accumulate over Tank {
    m.rho0 = 1000.0<kg/m³>
    Sphere.ext_force += ∫_S traction dA
    Sphere.ext_force -= ∫_S traction dA
}
couple Interface on S = ∂(Tank ∩ Sphere) {
    Sphere.ext_torque += ∫_S ((x - Sphere.pos) × traction) dA
}
"#,
    ),
];

const CORRUPTIONS: &[&str] = &[
    "",
    "[",
    "]",
    "%",
    "\"",
    "r#\"",
    "{",
    "}",
    "(",
    ")",
    "=",
    "+=",
    ".",
    "#",
    "@",
    ",",
    "fn",
    "phase",
    "constitutive",
    "eulerian(",
    "r#\"unterminated",
];

const CHARS: &[char] = &[
    '"', '\\', '{', '}', 'r', '#', '[', ']', '(', ')', '%', '=', '+', '-', '.', ',', ':', '@', '<',
    '>', '/', '*', '^', '|', 'm', '0', '1', 'T', 'x', ' ', '\n', '∂', '∇', '∫', '×', 'é', '😀',
    '³', '½', 'f', 'n', 'e', 'u', 'l', 'o', 'a',
];

const TOKENS: &[&str] = &[
    "domain",
    "field",
    "law",
    "material",
    "body",
    "phase",
    "constitutive",
    "function",
    "fn",
    "eulerian",
    "lagrangian",
    "over",
    "self",
    "Tank",
    "v",
    "T",
    "x",
    "1",
    "2<m>",
    "998.0<kg/m³>",
    "\"{T}\"",
    "r#\"x\"#",
    "[",
    "]",
    "(",
    ")",
    "{",
    "}",
    ".",
    "%",
    "+",
    "-",
    "*",
    "/",
    "^",
    "=",
    "+=",
    "-=",
    ",",
    ":",
    "@",
    "<",
    ">",
    "∂",
    "∫",
    "∩",
    "×",
    "·",
    "∇",
    "|",
    "->",
    "_S",
    "dA",
    " ",
    "\n",
];

/// A tiny deterministic xorshift generator so the fuzz is reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        self.0 = state;
        state
    }

    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

fn exercise(source: &str) {
    let Ok(items) = parse(source) else {
        return;
    };
    let _ = check(&items);
    let _ = diagnose(&items);
    let formatted = format(&items);
    if let Ok(reparsed) = parse(&formatted) {
        let _ = check(&reparsed);
        let _ = diagnose(&reparsed);
        let _ = format(&reparsed);
    }
}

fn check_variant(seed: &str, label: &str, variant: &str) {
    let outcome = catch_unwind(AssertUnwindSafe(|| exercise(variant)));
    if let Err(payload) = outcome {
        let message = panic_message(payload.as_ref());
        assert!(
            !message.contains("not yet implemented"),
            "{seed}: {label} hit todo!(): {message}\nsource:\n{variant}"
        );
        panic!("{seed}: {label} panicked: {message}\nsource:\n{variant}");
    }
}

fn char_boundary(source: &str, index: usize) -> usize {
    let mut boundary = index.min(source.len());
    while boundary > 0 && !source.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

#[test]
fn every_prefix_and_corruption_of_new_syntax_survives_parse_check_format() {
    let mut variants = 0usize;

    for (seed_name, seed) in SEEDS {
        parse(seed).unwrap_or_else(|errors| {
            panic!("{seed_name}: seed must parse: {errors:#?}\n{seed}");
        });

        for length in 0..=seed.len() {
            let prefix = &seed[..char_boundary(seed, length)];
            check_variant(seed_name, "prefix", prefix);
            variants += 1;
        }

        let (tokens, _) = lex(seed);
        for token in tokens
            .iter()
            .filter(|token| token.kind != TokenKind::Eof && token.span.start < token.span.end)
        {
            let mut deleted = String::with_capacity(seed.len());
            deleted.push_str(&seed[..token.span.start]);
            deleted.push_str(&seed[token.span.end..]);
            check_variant(seed_name, "delete-token", &deleted);
            variants += 1;

            for corruption in CORRUPTIONS {
                let mut replaced = String::with_capacity(
                    seed.len() - (token.span.end - token.span.start) + corruption.len(),
                );
                replaced.push_str(&seed[..token.span.start]);
                replaced.push_str(corruption);
                replaced.push_str(&seed[token.span.end..]);
                check_variant(
                    seed_name,
                    &format!("replace-token-with-{corruption:?}"),
                    &replaced,
                );
                variants += 1;
            }
        }
    }

    eprintln!("syntax fuzz: {variants} prefix/corruption variants exercised");
    assert!(
        variants > 1_000,
        "expected a broad sweep, only ran {variants}"
    );
}

#[test]
fn mutated_seed_chars_survive_parse_check_format() {
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF1);
    let mut parsed = 0usize;

    for iteration in 0..4_000usize {
        let (_, seed) = SEEDS[iteration % SEEDS.len()];
        let mut chars: Vec<char> = seed.chars().collect();
        let edits = 1 + rng.below(4);
        for _ in 0..edits {
            let position = if chars.is_empty() {
                0
            } else {
                rng.below(chars.len())
            };
            match rng.below(3) {
                0 if !chars.is_empty() => {
                    chars.remove(position);
                }
                1 => chars.insert(position, CHARS[rng.below(CHARS.len())]),
                _ if !chars.is_empty() => {
                    chars[position] = CHARS[rng.below(CHARS.len())];
                }
                _ => {}
            }
        }
        let mutated: String = chars.into_iter().collect();
        if parse(&mutated).is_ok() {
            parsed += 1;
        }
        check_variant("char-mutation", "seed", &mutated);
    }

    eprintln!("syntax fuzz: {parsed} of 4000 char mutations parsed");
    assert!(
        parsed > 100,
        "char mutations should still reach the checker"
    );
}

#[test]
fn random_token_sequences_survive_parse_check_format() {
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);

    for _ in 0..20_000usize {
        let length = 1 + rng.below(12);
        let mut source = String::new();
        for _ in 0..length {
            source.push_str(TOKENS[rng.below(TOKENS.len())]);
        }
        check_variant("random-tokens", "random", &source);
    }
}

#[test]
fn random_character_soup_survives_parse_check_format() {
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_1234);

    for _ in 0..50_000usize {
        let length = 1 + rng.below(24);
        let mut source = String::new();
        for _ in 0..length {
            source.push(CHARS[rng.below(CHARS.len())]);
        }
        check_variant("character-soup", "random", &source);
    }
}

#[test]
fn cyclic_member_references_are_reported_without_recursing() {
    for (name, source) in [
        (
            "self reference",
            "domain Tank : Volume3D<m>\nmaterial M { a: M.a }\nlaw L over Tank { M.a == 0 }\n",
        ),
        (
            "mutual reference",
            "domain Tank : Volume3D<m>\nmaterial M { rho0: M.k, k: M.rho0 }\nlaw L over Tank { M.rho0 == 0 }\n",
        ),
    ] {
        let items = parse(source).unwrap_or_else(|errors| panic!("{name}: {errors:#?}"));
        let diagnostics = diagnose(&items);
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.diagnostic.message.contains("recursive member")),
            "{name}: expected a recursive-member diagnostic, got {diagnostics:#?}"
        );
    }
}
