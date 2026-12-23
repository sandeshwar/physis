use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use physis_physir::{Severity, check::check as check_items};
use physis_syntax::{ParseError, format, parse};

#[derive(Debug, Parser)]
#[command(
    name = "physis",
    version,
    about = "Compiler and runtime for the Physis language"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Type-check a Physis module
    Check { file: PathBuf },
    /// Reformat a Physis module
    Fmt { file: PathBuf },
    /// Run the simulation described by a Physis module
    Run {
        file: PathBuf,
        /// Number of time steps to advance
        #[arg(long, default_value_t = 1)]
        steps: u32,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let status = match &cli.command {
        Command::Check { file } => check(file),
        Command::Fmt { file } => fmt(file),
        Command::Run { file, .. } => {
            eprintln!("physis: run {}: not implemented yet", file.display());
            2
        }
    };
    ExitCode::from(status)
}

fn check(path: &Path) -> u8 {
    let source = match read_source(path) {
        Ok(source) => source,
        Err(status) => return status,
    };
    match parse(&source) {
        Ok(items) => {
            let diagnostics = check_items(&items);
            if diagnostics.is_empty() {
                println!("ok: {} items", items.len());
                return 0;
            }
            let mut failed = false;
            for diagnostic in &diagnostics {
                let severity = match diagnostic.severity {
                    Severity::Error => {
                        failed = true;
                        "error"
                    }
                    Severity::Warning => "warning",
                };
                eprintln!("{}: {severity}: {}", path.display(), diagnostic.message);
            }
            u8::from(failed)
        }
        Err(errors) => {
            eprint!("{}", render_diagnostics(path, &source, &errors));
            1
        }
    }
}

fn fmt(path: &Path) -> u8 {
    let source = match read_source(path) {
        Ok(source) => source,
        Err(status) => return status,
    };
    match parse(&source) {
        Ok(items) => {
            print!("{}", format(&items));
            0
        }
        Err(errors) => {
            eprint!("{}", render_diagnostics(path, &source, &errors));
            1
        }
    }
}

fn read_source(path: &Path) -> Result<String, u8> {
    fs::read_to_string(path).map_err(|error| {
        eprintln!("physis: {}: {error}", path.display());
        2
    })
}

fn render_diagnostics(path: &Path, source: &str, errors: &[ParseError]) -> String {
    let mut rendered = String::new();
    for error in errors {
        let (line, column) = line_column(source, error.span.start);
        rendered.push_str(&format!(
            "{}:{line}:{column}: error: {}\n",
            path.display(),
            error.message
        ));
    }
    rendered
}

fn line_column(source: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(source.len());
    let mut line = 1;
    let mut column = 1;
    for (index, ch) in source.char_indices() {
        if index >= clamped {
            break;
        }
        if ch == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}
