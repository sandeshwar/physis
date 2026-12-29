//! Contributor-style integration test for the domain registry.
//!
//! `DecayDomain` (and `GrowthDomain`) are defined entirely in this
//! test file — no core code — then registered into an empty
//! `DomainRegistry` and exercised only through registry dispatch.

use physis_runtime::registry::{DomainExtension, DomainRegistry, RegistryError};

/// Parse a `rate:` (and optional `steps:`) line from `source`.
fn parse_rate_steps(source: &str, domain: &str) -> Result<(f64, usize), RegistryError> {
    let mut rate: Option<f64> = None;
    let mut steps: usize = 5;
    for line in source.lines() {
        let line = line.trim();
        if let Some(value) = line.strip_prefix("rate:") {
            rate = value
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|r| r.is_finite() && *r >= 0.0);
        } else if let Some(value) = line.strip_prefix("steps:") {
            steps = value.trim().parse::<usize>().unwrap_or(steps);
        }
    }
    rate.ok_or_else(|| RegistryError::failed(domain, "missing or invalid rate:"))
        .map(|rate| (rate, steps))
}

struct DecayDomain;

impl DomainExtension for DecayDomain {
    fn domain_id(&self) -> &str {
        "decay"
    }

    fn describe(&self) -> &str {
        "analytic exponential decay"
    }

    fn check_source(&self, source: &str) -> Result<(), RegistryError> {
        parse_rate_steps(source, self.domain_id())?;
        Ok(())
    }

    fn run_source(&self, source: &str) -> Result<String, RegistryError> {
        let (rate, steps) = parse_rate_steps(source, self.domain_id())?;
        let mut out = String::from("decay:");
        for step in 0..=steps {
            let t = step as f64;
            out.push_str(&format!("\nt={step} value={:.6}", (-rate * t).exp()));
        }
        Ok(out)
    }
}

struct GrowthDomain;

impl DomainExtension for GrowthDomain {
    fn domain_id(&self) -> &str {
        "growth"
    }

    fn describe(&self) -> &str {
        "analytic exponential growth"
    }

    fn check_source(&self, source: &str) -> Result<(), RegistryError> {
        parse_rate_steps(source, self.domain_id())?;
        Ok(())
    }

    fn run_source(&self, source: &str) -> Result<String, RegistryError> {
        let (rate, steps) = parse_rate_steps(source, self.domain_id())?;
        let mut out = String::from("growth:");
        for step in 0..=steps {
            let t = step as f64;
            out.push_str(&format!("\nt={step} value={:.6}", (rate * t).exp()));
        }
        Ok(out)
    }
}

#[test]
fn contributor_decay_domain_via_registry_only() {
    let mut registry = DomainRegistry::new();
    registry.register(Box::new(DecayDomain)).unwrap();

    registry.check("decay", "rate: 0.5").unwrap();
    let trace = registry.run("decay", "rate: 0.5").unwrap();
    assert!(trace.starts_with("decay:"), "trace: {trace}");
    assert!(trace.contains("t=0 value=1.000000"), "trace: {trace}");
    assert!(trace.contains("t=2 value=0.367879"), "trace: {trace}");

    // Missing rate is an extension failure naming the decay domain.
    let err = registry.check("decay", "steps: 3").unwrap_err();
    assert_eq!(
        err,
        RegistryError::failed("decay", "missing or invalid rate:")
    );
    let err = registry.run("decay", "nope").unwrap_err();
    assert!(matches!(err, RegistryError::ExtensionFailed { .. }));
}

#[test]
fn dispatch_isolation_between_two_domains() {
    let mut registry = DomainRegistry::new();
    // Register in reverse id order; ids must still come out sorted.
    registry.register(Box::new(GrowthDomain)).unwrap();
    registry.register(Box::new(DecayDomain)).unwrap();
    assert_eq!(
        registry.ids(),
        vec!["decay".to_owned(), "growth".to_owned()]
    );

    let decay = registry.run("decay", "rate: 0.5\nsteps: 2").unwrap();
    let growth = registry.run("growth", "rate: 0.5\nsteps: 2").unwrap();
    assert!(decay.starts_with("decay:"), "decay: {decay}");
    assert!(!decay.contains("growth:"), "decay: {decay}");
    assert!(decay.contains("t=2 value=0.367879"), "decay: {decay}");
    assert!(growth.starts_with("growth:"), "growth: {growth}");
    assert!(!growth.contains("decay:"), "growth: {growth}");
    // exp(+0.5*2) = e^1 = 2.718282 (rounded to 6dp).
    assert!(growth.contains("t=2 value=2.718282"), "growth: {growth}");

    // Each handler sees only its own domain id on failure.
    let err = registry.check("growth", "steps: 1").unwrap_err();
    assert_eq!(
        err,
        RegistryError::failed("growth", "missing or invalid rate:")
    );
}
