//! physis-distributed-worker: one rank of the process transport.
//!
//! Spawned by physis_distributed::process (see that module for the
//! full protocol). Line-based stdin/stdout, flush per message:
//!
//! - GRID <global_len> <rank> <ranks> <steps>
//!   replies INIT <start> <end> using Decomposition1d (shared with
//!   the parent from the halo module, so ranges cannot drift).
//! - VALUES <v0> <v1> ... (chunk, local_len values)
//!   replies READY <local_len>.
//! - STEP <left_halo> <right_halo>
//!   applies the FIXED diffusion stencil below once to the held
//!   chunk (edge cells use the supplied halos; the parent handles
//!   periodic wrap by supplying wrap values for edge ranks) and
//!   replies VALUES <new v0> <new v1> ... .
//! - INIT (sent on its own) replies INIT <start> <end> if GRID seen.
//! - QUIT exits 0. EOF exits 0. Malformed input replies ERR <msg>
//!   and keeps running; the parent treats any unexpected reply as
//!   WorkerFailed and terminates this process.
//!
//! The stencil is fixed because arbitrary closures cannot be
//! serialized across a pipe: next = 0.25 * (left + right) + 0.5 *
//! center. Values are formatted with {:.17e} for exact round-trip.

use std::io::{BufRead, BufReader, Write};

use physis_distributed::halo::Decomposition1d;

fn diffusion_step(left: f64, center: f64, right: f64) -> f64 {
    0.25 * (left + right) + 0.5 * center
}

fn send_line(out: &mut impl Write, line: &str) -> bool {
    writeln!(out, "{line}").is_ok() && out.flush().is_ok()
}

fn format_values(values: &[f64]) -> String {
    let mut line = String::from("VALUES");
    for value in values {
        line.push_str(&format!(" {value:.17e}"));
    }
    line
}

fn parse_grid(tokens: &[&str]) -> Option<(Decomposition1d, usize)> {
    if tokens.len() != 5 {
        return None;
    }
    let global_len: usize = tokens[1].parse().ok()?;
    let rank: usize = tokens[2].parse().ok()?;
    let ranks: usize = tokens[3].parse().ok()?;
    // Steps parsed for protocol validation; the parent drives the
    // actual step count one STEP at a time.
    let _steps: usize = tokens[4].parse().ok()?;
    let decomposition = Decomposition1d::new(global_len, ranks).ok()?;
    if rank >= ranks {
        return None;
    }
    Some((decomposition, rank))
}

fn main() {
    let stdin = std::io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    let mut decomposition: Option<Decomposition1d> = None;
    let mut rank: Option<usize> = None;
    let mut chunk: Vec<f64> = Vec::new();
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match tokens[0] {
            "GRID" => match parse_grid(&tokens) {
                Some((decomp, this_rank)) => {
                    let (start, end) = decomp.local_range(this_rank);
                    decomposition = Some(decomp);
                    rank = Some(this_rank);
                    chunk.clear();
                    if !send_line(&mut out, &format!("INIT {start} {end}")) {
                        break;
                    }
                }
                None => {
                    if !send_line(
                        &mut out,
                        "ERR malformed GRID (expected GRID <global_len> <rank> <ranks> <steps> with valid decomposition)",
                    ) {
                        break;
                    }
                }
            },
            "INIT" => match (decomposition, rank) {
                (Some(decomp), Some(this_rank)) => {
                    let (start, end) = decomp.local_range(this_rank);
                    if !send_line(&mut out, &format!("INIT {start} {end}")) {
                        break;
                    }
                }
                _ => {
                    if !send_line(&mut out, "ERR INIT before GRID") {
                        break;
                    }
                }
            },
            "VALUES" => {
                let parsed: Option<Vec<f64>> = tokens[1..]
                    .iter()
                    .map(|token| token.parse::<f64>())
                    .collect::<Result<Vec<f64>, _>>()
                    .ok();
                match parsed {
                    Some(values) => match decomposition {
                        Some(decomp) => {
                            let this_rank = rank.expect("rank set with decomposition");
                            if values.len() == decomp.local_len(this_rank) {
                                chunk = values;
                                let len = chunk.len();
                                if !send_line(&mut out, &format!("READY {len}")) {
                                    break;
                                }
                            } else if !send_line(
                                &mut out,
                                "ERR VALUES length does not match GRID local_len",
                            ) {
                                break;
                            }
                        }
                        None => {
                            chunk = values;
                            let len = chunk.len();
                            if !send_line(&mut out, &format!("READY {len}")) {
                                break;
                            }
                        }
                    },
                    None => {
                        if !send_line(&mut out, "ERR unparseable float in VALUES") {
                            break;
                        }
                    }
                }
            }
            "STEP" => {
                let parsed: Option<(f64, f64)> = if tokens.len() == 3 {
                    match (tokens[1].parse::<f64>(), tokens[2].parse::<f64>()) {
                        (Ok(left), Ok(right)) => Some((left, right)),
                        _ => None,
                    }
                } else {
                    None
                };
                match parsed {
                    Some((left_halo, right_halo)) if !chunk.is_empty() => {
                        let mut next = Vec::with_capacity(chunk.len());
                        for j in 0..chunk.len() {
                            let left = if j == 0 { left_halo } else { chunk[j - 1] };
                            let right = if j + 1 == chunk.len() {
                                right_halo
                            } else {
                                chunk[j + 1]
                            };
                            next.push(diffusion_step(left, chunk[j], right));
                        }
                        chunk = next;
                        if !send_line(&mut out, &format_values(&chunk)) {
                            break;
                        }
                    }
                    Some(_) => {
                        if !send_line(&mut out, "ERR STEP before VALUES (empty chunk)") {
                            break;
                        }
                    }
                    None => {
                        if !send_line(
                            &mut out,
                            "ERR malformed STEP (expected STEP <left_halo> <right_halo>)",
                        ) {
                            break;
                        }
                    }
                }
            }
            "QUIT" => break,
            other => {
                if !send_line(&mut out, &format!("ERR unknown command {other}")) {
                    break;
                }
            }
        }
    }
}
