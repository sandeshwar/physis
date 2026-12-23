use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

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
    let invocation = match &cli.command {
        Command::Check { file } => format!("check {}", file.display()),
        Command::Fmt { file } => format!("fmt {}", file.display()),
        Command::Run { file, steps } => format!("run {} --steps {}", file.display(), steps),
    };
    eprintln!("physis: {invocation}: not implemented yet");
    ExitCode::from(2)
}
