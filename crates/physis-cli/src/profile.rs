//! Optional per-command telemetry. Solver stdout stays machine readable.
use std::time::Instant;
#[cfg(target_os = "linux")]
use std::{
    collections::BTreeMap,
    sync::mpsc::{Sender, channel},
    thread::{self, JoinHandle},
    time::Duration,
};

pub(super) struct Profile {
    start: Instant,
    #[cfg(target_os = "linux")]
    start_ticks: Option<u64>,
    #[cfg(target_os = "linux")]
    sampler: Option<(Sender<()>, JoinHandle<Samples>)>,
}

impl Profile {
    pub fn start() -> Self {
        #[cfg(target_os = "linux")]
        let sampler = {
            let (tx, rx) = channel();
            thread::Builder::new()
                .name("physis-profile".into())
                .spawn(move || {
                    let mut samples = Samples::default();
                    loop {
                        samples.record();
                        if !matches!(
                            rx.recv_timeout(Duration::from_millis(10)),
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                        ) {
                            break;
                        }
                    }
                    samples
                })
                .ok()
                .map(|handle| (tx, handle))
        };
        Self {
            #[cfg(target_os = "linux")]
            sampler,
            #[cfg(target_os = "linux")]
            start_ticks: ticks(),
            start: Instant::now(),
        }
    }
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct Samples {
    // Bin by exact reported KiB rather than keeping the complete trace.
    counts: BTreeMap<u64, u64>,
    total: u64,
}

#[cfg(target_os = "linux")]
fn memory(status: &str, key: &str) -> Option<u64> {
    status
        .lines()
        .find_map(|l| l.strip_prefix(key))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[cfg(target_os = "linux")]
impl Samples {
    fn record(&mut self) {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status")
            && let Some(rss) = memory(&status, "VmRSS:")
        {
            *self.counts.entry(rss).or_default() += 1;
            self.total += 1;
        }
    }
    fn median(&self) -> Option<f64> {
        let find = |rank| {
            let mut n = 0;
            for (&value, &count) in &self.counts {
                n += count;
                if rank < n {
                    return Some(value as f64);
                }
            }
            None
        };
        Some((find(self.total.saturating_sub(1) / 2)? + find(self.total / 2)?) / 2.)
    }
}

#[cfg(target_os = "linux")]
fn ticks() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/stat").ok()?;
    // comm may contain spaces and parentheses. Fields 14 and 15 are the
    // process user and system times, summed across all threads.
    let mut fields = s.rsplit_once(')')?.1.split_whitespace();
    fields
        .nth(11)?
        .parse::<u64>()
        .ok()?
        .checked_add(fields.next()?.parse().ok()?)
}

#[cfg(target_os = "linux")]
fn clock_rate() -> Option<f64> {
    let output = std::process::Command::new("/usr/bin/getconf")
        .arg("CLK_TCK")
        .output()
        .ok()?;
    let rate = std::str::from_utf8(&output.stdout)
        .ok()?
        .trim()
        .parse::<f64>()
        .ok()?;
    (output.status.success() && rate > 0. && rate.is_finite()).then_some(rate)
}

impl Drop for Profile {
    fn drop(&mut self) {
        let seconds = self.start.elapsed().as_secs_f64();
        let mut report = format!(r#"{{"wall_seconds":{seconds:.9}"#);
        #[cfg(target_os = "linux")]
        {
            let stop = ticks();
            let mut samples = self
                .sampler
                .take()
                .and_then(|(tx, handle)| {
                    let _ = tx.send(());
                    handle.join().ok()
                })
                .unwrap_or_default();
            samples.record();
            if let Some(median) = samples.median() {
                report.push_str(&format!(
                    r#","rss_samples":{},"median_rss_kib":{median}"#,
                    samples.total
                ));
            }
            if let Ok(status) = std::fs::read_to_string("/proc/self/status")
                && let Some(peak) = memory(&status, "VmHWM:")
            {
                // Linux can update RSS counters in batches around thread exit.
                // Keep any larger resident set we observed while sampling.
                let peak = peak.max(samples.counts.last_key_value().map_or(0, |(&rss, _)| rss));
                report.push_str(&format!(r#","peak_rss_kib":{peak}"#));
            }
            if let (Some(begin), Some(end), Some(hz)) = (self.start_ticks, stop, clock_rate()) {
                let cpu = end.saturating_sub(begin) as f64 / hz;
                report.push_str(&format!(r#","cpu_seconds":{cpu:.6}"#));
                // A single scheduler tick can dominate short commands.
                if seconds * hz >= 10. {
                    report.push_str(&format!(r#","avg_cpu_cores":{:.4}"#, cpu / seconds));
                }
            }
        }
        report.push('}');
        eprintln!("{report}");
    }
}
