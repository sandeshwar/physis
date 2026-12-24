//! Deterministic mutation sweep over every reference example.
//!
//! Malformed programs may fail to parse or produce checker diagnostics, but
//! nothing in the parser, checker or its typed diagnostics may panic.

use std::panic::{AssertUnwindSafe, catch_unwind};

use physis_physir::check::{check, diagnose};
use physis_syntax::lexer::{TokenKind, lex};
use physis_syntax::parse;

const EXAMPLES: &[(&str, &str)] = &[
    (
        "capillary_o2",
        include_str!("../../../examples/capillary_o2.phys"),
    ),
    (
        "conduction_2d",
        include_str!("../../../examples/conduction_2d.phys"),
    ),
    (
        "hot_sphere_2d",
        include_str!("../../../examples/hot_sphere_2d.phys"),
    ),
    (
        "hot_sphere_3d",
        include_str!("../../../examples/hot_sphere_3d.phys"),
    ),
    (
        "soft_block_2d",
        include_str!("../../../examples/soft_block_2d.phys"),
    ),
    (
        "tissue_oxygen_2d",
        include_str!("../../../examples/tissue_oxygen_2d.phys"),
    ),
    (
        "tissue_oxygen_3d",
        include_str!("../../../examples/tissue_oxygen_3d.phys"),
    ),
];

const KEYWORDS: &[&str] = &[
    "domain",
    "field",
    "law",
    "material",
    "body",
    "species",
    "reaction",
    "couple",
    "solve",
    "conserves",
    "energy",
    "momentum",
    "mass",
    "over",
    "where",
    "refine",
    "let",
    "timestep",
    "shape",
    "pos",
    "vel",
    "gravity",
];

const REPLACEMENTS: &[&str] = &[
    "domain",
    "law",
    "field",
    "conserves",
    "where",
    "nonsense",
    "123",
    "",
];

const TRUNCATE_STEP: usize = 7;
const DELETIONS_PER_EXAMPLE: usize = 40;
const DUPLICATIONS_PER_EXAMPLE: usize = 10;
const REPLACEMENTS_PER_EXAMPLE: usize = 40;

/// A tiny deterministic xorshift generator so the sweep is reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        self.0 = state;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
}

fn byte_boundary(source: &str, index: usize) -> usize {
    let mut boundary = index.min(source.len());
    while boundary > 0 && !source.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

fn delete_token(source: &str, rng: &mut Rng) -> Option<String> {
    let (tokens, _) = lex(source);
    let deletable: Vec<_> = tokens
        .iter()
        .filter(|token| token.kind != TokenKind::Eof && token.span.start < token.span.end)
        .collect();
    if deletable.is_empty() {
        return None;
    }
    let token = deletable[rng.below(deletable.len())];
    let mut mutated = String::with_capacity(source.len());
    mutated.push_str(&source[..token.span.start]);
    mutated.push_str(&source[token.span.end..]);
    Some(mutated)
}

fn duplicate_line(source: &str, rng: &mut Rng) -> Option<String> {
    let lines: Vec<&str> = source.split_inclusive('\n').collect();
    if lines.is_empty() {
        return None;
    }
    let index = rng.below(lines.len());
    let mut mutated = String::with_capacity(source.len() + lines[index].len());
    for (current, line) in lines.iter().enumerate() {
        mutated.push_str(line);
        if current == index {
            mutated.push_str(line);
        }
    }
    Some(mutated)
}

fn replace_keyword(source: &str, rng: &mut Rng) -> Option<String> {
    let (tokens, _) = lex(source);
    let keyword_tokens: Vec<_> = tokens
        .iter()
        .filter(|token| match &token.kind {
            TokenKind::Ident(name) => KEYWORDS.contains(&name.as_str()),
            _ => false,
        })
        .collect();
    if keyword_tokens.is_empty() {
        return None;
    }
    let token = keyword_tokens[rng.below(keyword_tokens.len())];
    let replacement = REPLACEMENTS[rng.below(REPLACEMENTS.len())];
    let mut mutated = String::with_capacity(source.len() + replacement.len());
    mutated.push_str(&source[..token.span.start]);
    mutated.push_str(replacement);
    mutated.push_str(&source[token.span.end..]);
    Some(mutated)
}

fn truncate_at(source: &str, index: usize) -> String {
    source[..byte_boundary(source, index)].to_owned()
}

fn mutations(source: &str, seed: u64) -> Vec<(String, String)> {
    let mut rng = Rng::new(seed);
    let mut generated = Vec::new();

    for index in 0..DELETIONS_PER_EXAMPLE {
        if let Some(mutated) = delete_token(source, &mut rng) {
            generated.push((format!("delete-token #{index}"), mutated));
        }
    }
    for index in 0..DUPLICATIONS_PER_EXAMPLE {
        if let Some(mutated) = duplicate_line(source, &mut rng) {
            generated.push((format!("duplicate-line #{index}"), mutated));
        }
    }
    for index in 0..REPLACEMENTS_PER_EXAMPLE {
        if let Some(mutated) = replace_keyword(source, &mut rng) {
            generated.push((format!("replace-keyword #{index}"), mutated));
        }
    }
    for index in (0..=source.len()).step_by(TRUNCATE_STEP) {
        generated.push((format!("truncate-at-{index}"), truncate_at(source, index)));
    }
    generated.push(("truncate-empty".to_owned(), String::new()));

    generated
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

#[test]
fn mutated_examples_check_without_panicking() {
    let mut sweep_size = 0usize;
    let mut parsed_count = 0usize;
    let mut diagnosed_count = 0usize;

    for (example, source) in EXAMPLES {
        let seed = source
            .bytes()
            .fold(0x9E37_79B9_7F4A_7C15u64, |state, byte| {
                state.wrapping_mul(31).wrapping_add(u64::from(byte))
            });
        for (label, mutated) in mutations(source, seed) {
            sweep_size += 1;
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                if let Ok(items) = parse(&mutated) {
                    let diagnostics = check(&items);
                    let _ = diagnose(&items);
                    (true, diagnostics.len())
                } else {
                    (false, 0)
                }
            }));
            match outcome {
                Ok((parsed, diagnostic_count)) => {
                    if parsed {
                        parsed_count += 1;
                        if diagnostic_count > 0 {
                            diagnosed_count += 1;
                        }
                    }
                }
                Err(payload) => panic!(
                    "{example}: {label} panicked: {}\nsource:\n{mutated}",
                    panic_message(payload)
                ),
            }
        }
    }

    eprintln!(
        "mutation sweep: {sweep_size} mutations, {parsed_count} parsed, \
         {diagnosed_count} produced checker diagnostics"
    );
    assert!(
        sweep_size > 1_000,
        "the deterministic sweep should cover every example, only ran {sweep_size} mutations"
    );
    assert!(
        parsed_count > 200 && diagnosed_count > 0,
        "mutations should reach the checker: {parsed_count} parsed, {diagnosed_count} diagnosed"
    );
}
