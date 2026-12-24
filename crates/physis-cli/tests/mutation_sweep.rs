//! Sample of deterministic mutations run through the CLI `check` command.
//!
//! The CLI must report parse or checker diagnostics and exit 0 or 1; it must
//! never crash or panic on malformed input.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use physis_syntax::lexer::{TokenKind, lex};

const EXE: &str = env!("CARGO_BIN_EXE_physis");
const SAMPLE_SIZE: usize = 20;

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
    "couple",
    "solve",
    "conserves",
    "energy",
    "momentum",
    "where",
    "refine",
    "let",
];

const REPLACEMENTS: &[&str] = &["domain", "law", "conserves", "nonsense", "123", ""];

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

fn delete_token(source: &str, rng: &mut Rng) -> String {
    let (tokens, _) = lex(source);
    let deletable: Vec<_> = tokens
        .iter()
        .filter(|token| token.kind != TokenKind::Eof && token.span.start < token.span.end)
        .collect();
    if deletable.is_empty() {
        return String::new();
    }
    let token = deletable[rng.below(deletable.len())];
    format!(
        "{}{}",
        &source[..token.span.start],
        &source[token.span.end..]
    )
}

fn duplicate_line(source: &str, rng: &mut Rng) -> String {
    let lines: Vec<&str> = source.split_inclusive('\n').collect();
    if lines.is_empty() {
        return source.to_owned();
    }
    let index = rng.below(lines.len());
    let mut mutated = String::with_capacity(source.len() + lines[index].len());
    for (current, line) in lines.iter().enumerate() {
        mutated.push_str(line);
        if current == index {
            mutated.push_str(line);
        }
    }
    mutated
}

fn replace_keyword(source: &str, rng: &mut Rng) -> String {
    let (tokens, _) = lex(source);
    let keyword_tokens: Vec<_> = tokens
        .iter()
        .filter(|token| match &token.kind {
            TokenKind::Ident(name) => KEYWORDS.contains(&name.as_str()),
            _ => false,
        })
        .collect();
    if keyword_tokens.is_empty() {
        return source.to_owned();
    }
    let token = keyword_tokens[rng.below(keyword_tokens.len())];
    let replacement = REPLACEMENTS[rng.below(REPLACEMENTS.len())];
    format!(
        "{}{}{}",
        &source[..token.span.start],
        replacement,
        &source[token.span.end..]
    )
}

fn truncate_at(source: &str, index: usize) -> String {
    source[..byte_boundary(source, index)].to_owned()
}

fn seed_for(source: &str) -> u64 {
    source
        .bytes()
        .fold(0x9E37_79B9_7F4A_7C15u64, |state, byte| {
            state.wrapping_mul(31).wrapping_add(u64::from(byte))
        })
}

fn sample_mutations() -> Vec<(String, String)> {
    let mut rngs: Vec<Rng> = EXAMPLES
        .iter()
        .map(|(_, source)| Rng::new(seed_for(source)))
        .collect();
    let mut sampled = Vec::with_capacity(SAMPLE_SIZE);
    for index in 0..SAMPLE_SIZE {
        let example_index = index % EXAMPLES.len();
        let (example, source) = EXAMPLES[example_index];
        let rng = &mut rngs[example_index];
        let (kind, mutated) = match (index / EXAMPLES.len()) % 4 {
            0 => ("delete-token", delete_token(source, rng)),
            1 => ("duplicate-line", duplicate_line(source, rng)),
            2 => ("replace-keyword", replace_keyword(source, rng)),
            _ => {
                let point = rng.below(source.len() + 1);
                ("truncate", truncate_at(source, point))
            }
        };
        sampled.push((format!("{example}: {kind}"), mutated));
    }
    sampled
}

struct TempPhys {
    path: PathBuf,
}

impl TempPhys {
    fn new(source: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "physis-cli-mutation-{}-{id}.phys",
            std::process::id()
        ));
        fs::write(&path, source).expect("the fixture is writable");
        Self { path }
    }
}

impl Drop for TempPhys {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn check(path: &Path) -> Output {
    Command::new(EXE)
        .args(["check", path.to_str().expect("utf-8 path")])
        .output()
        .expect("the physis binary runs")
}

#[test]
fn sampled_mutations_exit_with_diagnostics_not_a_panic() {
    let sampled = sample_mutations();
    assert_eq!(sampled.len(), SAMPLE_SIZE, "the sample must be complete");

    for (label, source) in sampled {
        let fixture = TempPhys::new(&source);
        let output = check(&fixture.path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            matches!(output.status.code(), Some(0) | Some(1)),
            "{label}: `physis check` exited with {:?}\nstderr:\n{stderr}",
            output.status.code()
        );
        assert!(
            !stderr.contains("panicked"),
            "{label}: `physis check` panicked:\n{stderr}"
        );
    }
}
