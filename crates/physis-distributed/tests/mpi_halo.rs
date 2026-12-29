//! MPI halo exchange versus the serial stencil, measured under
//! `mpirun`.
//!
//! Protocol ( deliberately boring, so failures are legible):
//!
//! - `mpi_halo_matches_serial` is the in-MPI test. It returns
//!   immediately unless the `mpi` feature is on *and* the parent
//!   test set `PHYSI_MPI_TEST_CHILD=1`, so plain `cargo test` (with
//!   or without `--features mpi`) passes without `mpirun`. Inside
//!   the child it inits MPI, asserts the world size is exactly 3,
//!   takes the global values `0..30`, splits them with
//!   `Decomposition1d`, runs 10 periodic diffusion steps exchanging
//!   one-cell halos with `MpiContext::halo_exchange_1d`, and writes
//!   its chunk (one `{:?}` f64 per line) to `$PHYSI_MPI_OUT/rank<N>.txt`.
//! - `mpi_halo_under_mpirun` is the parent test. It locates the
//!   current test binary via `std::env::current_exe`, runs
//!   `mpirun -n 3 <exe> mpi_halo_matches_serial --exact --nocapture`
//!   with the child/out env vars exported (`-x`), skips gracefully
//!   if `mpirun` cannot be run at all, asserts exit success, then
//!   reads `rank0..2.txt`, concatenates them in rank order, and
//!   asserts bitwise equality with an independently coded serial
//!   periodic diffusion loop over the same initial values.

#[cfg(feature = "mpi")]
const CHILD_ENV: &str = "PHYSI_MPI_TEST_CHILD";
#[cfg(feature = "mpi")]
const OUT_ENV: &str = "PHYSI_MPI_OUT";
#[cfg(feature = "mpi")]
const GLOBAL_LEN: usize = 30;
#[cfg(feature = "mpi")]
const STEPS: usize = 10;
#[cfg(feature = "mpi")]
const RANKS: i32 = 3;

#[cfg(feature = "mpi")]
fn diffusion(left: f64, center: f64, right: f64) -> f64 {
    0.25 * (left + right) + 0.5 * center
}

#[cfg(feature = "mpi")]
fn initial_values() -> Vec<f64> {
    (0..GLOBAL_LEN).map(|i| i as f64).collect()
}

/// Independent serial reference: same initial values, same stencil
/// expression, same periodic indexing, computed on the whole array.
#[cfg(feature = "mpi")]
fn serial_reference() -> Vec<f64> {
    let mut current = initial_values();
    let n = current.len();
    for _ in 0..STEPS {
        let mut next = Vec::with_capacity(n);
        for i in 0..n {
            let left = current[(i + n - 1) % n];
            let right = current[(i + 1) % n];
            next.push(diffusion(left, current[i], right));
        }
        current = next;
    }
    current
}

#[cfg(feature = "mpi")]
fn run_child() {
    use std::path::Path;

    use physis_distributed::{Decomposition1d, mpi::MpiContext};

    let out_dir = std::env::var_os(OUT_ENV).expect("PHYSI_MPI_OUT must be set in the MPI child");
    let ctx = MpiContext::init().expect("MPI_Init");
    let size = ctx.size().expect("MPI_Comm_size");
    if size < 2 {
        // Nothing meaningful to exchange; the parent protocol
        // (mpirun -n 3) never lands here. Dropping ctx finalizes.
        return;
    }
    assert_eq!(
        size, RANKS,
        "mpi child expects exactly {RANKS} ranks from the parent's mpirun -n {RANKS}"
    );
    let rank = ctx.rank().expect("MPI_Comm_rank");
    let decomposition =
        Decomposition1d::new(GLOBAL_LEN, size as usize).expect("valid decomposition");
    let (start, end) = decomposition.local_range(rank as usize);
    let mut chunk = initial_values()[start..end].to_vec();
    for _ in 0..STEPS {
        let (left_halo, right_halo) = ctx.halo_exchange_1d(&chunk).expect("halo exchange");
        let mut next = Vec::with_capacity(chunk.len());
        for j in 0..chunk.len() {
            let left = if j == 0 { left_halo } else { chunk[j - 1] };
            let right = if j + 1 == chunk.len() {
                right_halo
            } else {
                chunk[j + 1]
            };
            next.push(diffusion(left, chunk[j], right));
        }
        chunk = next;
    }
    let path = Path::new(&out_dir).join(format!("rank{rank}.txt"));
    let mut text = String::new();
    for value in &chunk {
        text.push_str(&format!("{value:?}\n"));
    }
    std::fs::write(&path, text).expect("write rank chunk file");
    eprintln!(
        "mpi_halo child rank={rank} size={size} wrote {} cells to {}",
        chunk.len(),
        path.display()
    );
    ctx.shutdown();
}

#[test]
fn mpi_halo_matches_serial() {
    #[cfg(feature = "mpi")]
    {
        if std::env::var_os(CHILD_ENV).is_some() {
            run_child();
        }
    }
}

/// Locate mpirun: the Homebrew install first, then PATH.
#[cfg(feature = "mpi")]
fn find_mpirun() -> Option<std::path::PathBuf> {
    let homebrew = std::path::PathBuf::from("/opt/homebrew/bin/mpirun");
    if homebrew.exists() {
        return Some(homebrew);
    }
    Some(std::path::PathBuf::from("mpirun"))
}

#[test]
fn mpi_halo_under_mpirun() {
    #[cfg(feature = "mpi")]
    {
        use std::process::Command;

        if std::env::var_os(CHILD_ENV).is_some() {
            return;
        }
        let exe = std::env::current_exe().expect("current test binary path");
        let out_dir = std::env::temp_dir().join(format!("physis-mpi-halo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).expect("create MPI output dir");
        let Some(mpirun) = find_mpirun() else {
            eprintln!("skipping mpi_halo_under_mpirun: no mpirun found");
            let _ = std::fs::remove_dir_all(&out_dir);
            return;
        };
        let mut command = Command::new(&mpirun);
        command
            .arg("-n")
            .arg(RANKS.to_string())
            .arg("-x")
            .arg(CHILD_ENV)
            .arg("-x")
            .arg(OUT_ENV)
            .arg(&exe)
            .arg("mpi_halo_matches_serial")
            .arg("--exact")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .env(OUT_ENV, &out_dir);
        let output = match command.output() {
            Ok(output) => output,
            Err(err) => {
                eprintln!(
                    "skipping mpi_halo_under_mpirun: cannot run {}: {err}",
                    mpirun.display()
                );
                let _ = std::fs::remove_dir_all(&out_dir);
                return;
            }
        };
        eprintln!("mpirun {} status: {}", mpirun.display(), output.status);
        eprintln!(
            "mpirun stdout:\n{}",
            String::from_utf8_lossy(&output.stdout)
        );
        eprintln!(
            "mpirun stderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.status.success(),
            "mpirun -n {RANKS} mpi_halo_matches_serial failed with {}",
            output.status
        );
        let mut gathered = Vec::new();
        for rank in 0..RANKS {
            let path = out_dir.join(format!("rank{rank}.txt"));
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
            for line in text.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                gathered.push(line.trim().parse::<f64>().expect("parse f64 chunk value"));
            }
        }
        let expected = serial_reference();
        eprintln!(
            "mpi_halo_under_mpirun: gathered {} values vs serial {}, first={:?} last={:?}",
            gathered.len(),
            expected.len(),
            gathered.first(),
            gathered.last()
        );
        assert_eq!(gathered.len(), expected.len());
        assert_eq!(
            gathered, expected,
            "MPI halo result must match the serial reference bitwise"
        );
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
