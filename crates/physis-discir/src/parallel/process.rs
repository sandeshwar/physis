//! Pipe transport for local or externally launched processes. Each child owns one slab for the whole run.
//! The coordinator forwards only two rows per stage. A fixed-size protocol
//! and separate send and receive rounds allow rows wider than a pipe buffer.
use super::{Slab, invalid};
use std::{
    io::{self, Read, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{Mutex, mpsc},
    thread,
    time::Duration,
};

// Reject banners and mismatched worker versions before reading any floating
// point data. In particular, never silently reinterpret launcher diagnostics.
const READY: &[u8] = b"PHYSIS-DIFFUSION-1\n";

fn write_values(out: &mut impl Write, bytes: &mut [u8], values: &[f64]) -> io::Result<()> {
    for row in values.chunks_exact(bytes.len() / 8) {
        for (x, bin) in row.iter().zip(bytes.chunks_exact_mut(8)) {
            bin.copy_from_slice(&x.to_le_bytes());
        }
        out.write_all(bytes)?;
    }
    out.flush()
}

fn read_values(input: &mut impl Read, bytes: &mut [u8], values: &mut [f64]) -> io::Result<()> {
    for row in values.chunks_exact_mut(bytes.len() / 8) {
        input.read_exact(bytes)?;
        for (x, bin) in row.iter_mut().zip(bytes.chunks_exact(8)) {
            *x = f64::from_le_bytes(bin.try_into().unwrap());
        }
    }
    Ok(())
}

struct Rank {
    input: ChildStdin,
    output: ChildStdout,
    rows: usize,
    low: Vec<u8>,
    high: Vec<u8>,
}

// Keep process handles separate from the blocking pipes. A watchdog can
// terminate a stalled direct launcher while the coordinator is in read/write.
#[derive(Default)]
struct Group {
    children: Vec<Child>,
    expired: bool,
}

impl Group {
    fn terminate(&mut self) {
        for child in &mut self.children {
            let _ = child.kill();
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.terminate();
        for child in &mut self.children {
            let _ = child.wait();
        }
    }
}

type Input = io::Result<(Slab, Vec<f64>)>;

pub(super) fn distributed(
    inputs: impl ExactSizeIterator<Item = Input>,
    command: &dyn Fn(usize) -> Command,
    timeout: Option<Duration>,
) -> io::Result<Vec<Vec<f64>>> {
    let group = Mutex::new(Group::default());
    let Some(limit) = timeout else {
        return coordinate(inputs, command, &group, false);
    };
    if limit.is_zero() || std::time::Instant::now().checked_add(limit).is_none() {
        return Err(invalid(
            "launcher timeout must be positive and representable",
        ));
    }
    thread::scope(|scope| {
        let (done, notified) = mpsc::channel::<()>();
        let guard = &group;
        let watchdog = thread::Builder::new().spawn_scoped(scope, move || {
            if let Err(mpsc::RecvTimeoutError::Timeout) = notified.recv_timeout(limit) {
                let mut g = guard.lock().unwrap();
                g.expired = true;
                g.terminate();
            }
        })?;
        let result = coordinate(inputs, command, &group, true);
        drop(done);
        watchdog
            .join()
            .map_err(|_| io::Error::other("diffusion watchdog panicked"))?;
        if group.lock().unwrap().expired {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "diffusion launchers exceeded the job timeout",
            ));
        }
        result
    })
}

fn coordinate(
    inputs: impl ExactSizeIterator<Item = Input>,
    command: &dyn Fn(usize) -> Command,
    group: &Mutex<Group>,
    watched: bool,
) -> io::Result<Vec<Vec<f64>>> {
    let single = inputs.len() == 1;
    let mut ranks = vec![];
    let mut bytes = vec![];
    let mut stages = 0;
    for input in inputs {
        let (s, cells) = input?;
        if !valid_size(s.width, cells.len()) {
            return Err(invalid("process slab exceeds the worker size limit"));
        }
        if !single {
            stages = u64::from(s.steps) * if s.heun { 2 } else { 1 };
        }
        bytes.resize(8 * s.width, 0);
        let mut cmd = command(ranks.len());
        cmd.arg("--worker-v1")
            .args([
                s.width.to_string(),
                s.rows.to_string(),
                s.steps.to_string(),
                s.ax.to_string(),
                s.ay.to_string(),
                s.periodic_x.to_string(),
                s.reflect_bottom.to_string(),
                s.reflect_top.to_string(),
                s.heun.to_string(),
                single.to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let (input, output) = {
            let mut g = group.lock().unwrap();
            if g.expired {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let mut child = cmd.spawn()?;
            let pipes = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
            g.children.push(child);
            pipes
        };
        let mut rank = Rank {
            input,
            output,
            rows: s.rows,
            low: vec![0; bytes.len()],
            high: vec![0; bytes.len()],
        };
        write_values(&mut rank.input, &mut bytes, &cells)?;
        ranks.push(rank);
    }
    for (id, rank) in ranks.iter_mut().enumerate() {
        let mut greeting = [0; READY.len()];
        rank.output
            .read_exact(&mut greeting)
            .map_err(|e| io::Error::new(e.kind(), format!("rank {id} startup: {e}")))?;
        if greeting != READY {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected worker greeting from rank {id}"),
            ));
        }
    }
    let count = ranks.len();
    for _ in 0..stages {
        for r in &mut ranks {
            let out = &mut r.output;
            out.read_exact(&mut r.low)?;
            out.read_exact(&mut r.high)?;
        }
        for i in 0..count {
            // Transfer neighbouring rows as opaque bytes with no decoding.
            // Split borrows so even the two-rank case can use one neighbour twice.
            let (before, rest) = ranks.split_at_mut(i);
            let (rank, after) = rest.split_first_mut().unwrap();
            let previous = before.last().or_else(|| after.last()).unwrap();
            let next = after.first().or_else(|| before.first()).unwrap();
            rank.input.write_all(&previous.high)?;
            rank.input.write_all(&next.low)?;
        }
    }
    let mut results = Vec::with_capacity(count);
    for rank in &mut ranks {
        let mut values = vec![0.; rank.rows * (bytes.len() / 8)];
        read_values(&mut rank.output, &mut bytes, &mut values)?;
        results.push(values);
    }
    drop(ranks);
    for i in 0..count {
        // Do not block the watchdog on the group lock while waiting for a
        // launcher that sent its final bytes but failed to exit.
        let status = loop {
            let mut g = group.lock().unwrap();
            if !watched {
                break g.children[i].wait()?;
            }
            if let Some(status) = g.children[i].try_wait()? {
                break status;
            }
            drop(g);
            thread::sleep(Duration::from_millis(1));
        };
        if !status.success() {
            return Err(io::Error::other(format!(
                "diffusion rank {i} exited with {status}"
            )));
        }
    }
    Ok(results)
}

fn valid_size(width: usize, count: usize) -> bool {
    (1..=1 << 26).contains(&count) && width <= 1 << 22
}

/// Entry point for the matching private pipe protocol in physis-diffusion.
#[doc(hidden)]
pub fn worker_main(args: &[String]) -> io::Result<()> {
    let [width, rows, steps, ax, ay, px, bottom, top, heun, single] = args else {
        return Err(invalid("bad diffusion worker arguments"));
    };
    let parse = || invalid("invalid diffusion worker parameter");
    let single: bool = single.parse().map_err(|_| parse())?;
    let s = Slab {
        width: width.parse().map_err(|_| parse())?,
        rows: rows.parse().map_err(|_| parse())?,
        steps: steps.parse().map_err(|_| parse())?,
        ax: ax.parse().map_err(|_| parse())?,
        ay: ay.parse().map_err(|_| parse())?,
        periodic_x: px.parse().map_err(|_| parse())?,
        reflect_bottom: bottom.parse().map_err(|_| parse())?,
        reflect_top: top.parse().map_err(|_| parse())?,
        heun: heun.parse().map_err(|_| parse())?,
    };
    let count = s.width.checked_mul(s.rows).ok_or_else(parse)?;
    if !valid_size(s.width, count)
        || ![s.ax, s.ay].into_iter().all(|v| v > 0. && v.is_normal())
        || s.ax + s.ay > 0.5
    {
        return Err(invalid("invalid diffusion worker size or coefficients"));
    }
    let mut bytes = vec![0; 8 * s.width];
    let mut cells = vec![0.; count];
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    read_values(&mut input, &mut bytes, &mut cells)?;
    output.write_all(READY)?;
    output.flush()?;
    let result = s.solve(cells, |low, high| {
        if single {
            std::mem::swap(low, high);
            return Ok(());
        }
        write_values(&mut output, &mut bytes, low)?;
        write_values(&mut output, &mut bytes, high)?;
        read_values(&mut input, &mut bytes, low)?;
        read_values(&mut input, &mut bytes, high)
    })?;
    write_values(&mut output, &mut bytes, &result)
}
