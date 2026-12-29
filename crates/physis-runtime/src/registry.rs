//! In-process domain-extension registry.
//!
//! Physis domains are not loaded dynamically: there is no `dlopen`,
//! plugin ABI, or runtime code loading in this workspace. An
//! extension is ordinary Rust code linked into the same binary. A
//! contributor adds a domain without touching core dispatch by
//! (1) implementing [`DomainExtension`] for a new type, (2) boxing
//! it and registering it in a [`DomainRegistry`], and (3) letting
//! callers dispatch by domain id via
//! [`DomainRegistry::check`] / [`DomainRegistry::run`].
//!
//! ```rust
//! use physis_runtime::registry::{DomainExtension, DomainRegistry, RegistryError};
//!
//! struct Upper;
//!
//! impl DomainExtension for Upper {
//!     fn domain_id(&self) -> &str {
//!         "upper"
//!     }
//!     fn describe(&self) -> &str {
//!         "uppercases source"
//!     }
//!     fn check_source(&self, source: &str) -> Result<(), RegistryError> {
//!         if source.is_empty() {
//!             return Err(RegistryError::failed("upper", "empty source"));
//!         }
//!         Ok(())
//!     }
//!     fn run_source(&self, source: &str) -> Result<String, RegistryError> {
//!         Ok(source.to_uppercase())
//!     }
//! }
//!
//! let mut registry = DomainRegistry::new();
//! registry.register(Box::new(Upper)).unwrap();
//! registry.check("upper", "abc").unwrap();
//! assert_eq!(registry.run("upper", "abc").unwrap(), "ABC");
//! ```
//!
//! # Error contract
//!
//! Implementations should report domain-level failures (bad input,
//! missing parameters, solver failures) as
//! [`RegistryError::ExtensionFailed`] — use
//! [`RegistryError::failed`] so the domain id is filled in — and
//! reserve `Ok` for success. The registry itself produces
//! [`RegistryError::DuplicateDomain`] on registration conflicts and
//! [`RegistryError::UnknownDomain`] when dispatch names an id that
//! was never registered; those pass through unchanged. Extension
//! errors returned from `check`/`run` are likewise passed through
//! untouched.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

/// Errors produced by the domain registry and surfaced by extensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryError {
    /// A domain id was registered twice.
    DuplicateDomain(String),
    /// Dispatch named a domain id that was never registered.
    UnknownDomain(String),
    /// An extension reported a domain-level failure.
    ExtensionFailed {
        /// Id of the domain that failed.
        domain: String,
        /// Human-readable failure description.
        message: String,
    },
}

impl RegistryError {
    /// Build an [`RegistryError::ExtensionFailed`] for `domain`.
    #[must_use]
    pub fn failed(domain: impl Into<String>, message: impl Into<String>) -> Self {
        Self::ExtensionFailed {
            domain: domain.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateDomain(id) => write!(f, "duplicate domain: {id}"),
            Self::UnknownDomain(id) => write!(f, "unknown domain: {id}"),
            Self::ExtensionFailed { domain, message } => {
                write!(f, "domain {domain} failed: {message}")
            }
        }
    }
}

impl Error for RegistryError {}

/// A domain that can be registered in a [`DomainRegistry`].
///
/// Object-safe and `Send + Sync` so a registry can be shared across
/// threads. Implementations should return
/// [`RegistryError::ExtensionFailed`] (see [`RegistryError::failed`])
/// for domain-level failures in `check_source`/`run_source`.
pub trait DomainExtension: Send + Sync {
    /// Unique, non-empty registry id for this domain.
    fn domain_id(&self) -> &str;
    /// Short human-readable description of the domain.
    fn describe(&self) -> &str;
    /// Validate `source` without running it.
    fn check_source(&self, source: &str) -> Result<(), RegistryError>;
    /// Run `source` and return its textual result/trace.
    fn run_source(&self, source: &str) -> Result<String, RegistryError>;
}

/// Registry of domain extensions, keyed and sorted by domain id.
#[derive(Default)]
pub struct DomainRegistry {
    extensions: BTreeMap<String, Box<dyn DomainExtension>>,
}

impl DomainRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            extensions: BTreeMap::new(),
        }
    }

    /// Register `ext` under its [`DomainExtension::domain_id`].
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::ExtensionFailed`] if the id is empty
    /// and [`RegistryError::DuplicateDomain`] if the id is taken.
    pub fn register(&mut self, ext: Box<dyn DomainExtension>) -> Result<(), RegistryError> {
        let id = ext.domain_id().to_owned();
        if id.is_empty() {
            return Err(RegistryError::failed(id, "empty domain id"));
        }
        if self.extensions.contains_key(&id) {
            return Err(RegistryError::DuplicateDomain(id));
        }
        self.extensions.insert(id, ext);
        Ok(())
    }

    /// Look up an extension by id.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::UnknownDomain`] if `id` is absent.
    pub fn get(&self, id: &str) -> Result<&dyn DomainExtension, RegistryError> {
        self.extensions
            .get(id)
            .map(|ext| ext.as_ref() as &dyn DomainExtension)
            .ok_or_else(|| RegistryError::UnknownDomain(id.to_owned()))
    }

    /// Registered domain ids, sorted.
    #[must_use]
    pub fn ids(&self) -> Vec<String> {
        self.extensions.keys().cloned().collect()
    }

    /// Number of registered domains.
    #[must_use]
    pub fn len(&self) -> usize {
        self.extensions.len()
    }

    /// Whether no domain is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.extensions.is_empty()
    }

    /// Dispatch a check to domain `id`.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::UnknownDomain`] if `id` is absent;
    /// otherwise the extension's own result is passed through.
    pub fn check(&self, id: &str, source: &str) -> Result<(), RegistryError> {
        self.get(id)?.check_source(source)
    }

    /// Dispatch a run to domain `id`.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::UnknownDomain`] if `id` is absent;
    /// otherwise the extension's own result is passed through.
    pub fn run(&self, id: &str, source: &str) -> Result<String, RegistryError> {
        self.get(id)?.run_source(source)
    }

    /// `(id, describe)` for every domain, sorted by id.
    #[must_use]
    pub fn describe_all(&self) -> Vec<(String, String)> {
        self.extensions
            .iter()
            .map(|(id, ext)| (id.clone(), ext.describe().to_owned()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{DomainExtension, DomainRegistry, RegistryError};

    struct FakeDomain {
        id: String,
        description: &'static str,
    }

    impl FakeDomain {
        fn new(id: &str) -> Self {
            Self {
                id: id.to_owned(),
                description: "fake domain",
            }
        }

        fn with_description(id: &str, description: &'static str) -> Self {
            Self {
                id: id.to_owned(),
                description,
            }
        }
    }

    impl DomainExtension for FakeDomain {
        fn domain_id(&self) -> &str {
            &self.id
        }

        fn describe(&self) -> &str {
            self.description
        }

        fn check_source(&self, source: &str) -> Result<(), RegistryError> {
            if source.contains("ok:") {
                Ok(())
            } else {
                Err(RegistryError::failed(
                    self.domain_id(),
                    "source must contain an ok: token",
                ))
            }
        }

        fn run_source(&self, source: &str) -> Result<String, RegistryError> {
            self.check_source(source)?;
            Ok(source.replace("in:", "out:"))
        }
    }

    fn registry_with_fake() -> DomainRegistry {
        let mut registry = DomainRegistry::new();
        registry
            .register(Box::new(FakeDomain::new("fake")))
            .unwrap();
        registry
    }

    #[test]
    fn register_and_dispatch_happy_path() {
        let registry = registry_with_fake();
        assert_eq!(registry.len(), 1);
        assert!(!registry.is_empty());
        registry.check("fake", "ok: in: hello").unwrap();
        assert_eq!(
            registry.run("fake", "ok: in: hello").unwrap(),
            "ok: out: hello"
        );
        assert_eq!(registry.get("fake").unwrap().domain_id(), "fake");
        assert_eq!(registry.get("fake").unwrap().describe(), "fake domain");
    }

    #[test]
    fn extension_failure_passes_through() {
        let registry = registry_with_fake();
        let err = registry.check("fake", "no token here").unwrap_err();
        assert_eq!(
            err,
            RegistryError::ExtensionFailed {
                domain: "fake".to_owned(),
                message: "source must contain an ok: token".to_owned(),
            }
        );
        assert!(err.to_string().contains("fake"));
    }

    #[test]
    fn duplicate_rejected() {
        let mut registry = registry_with_fake();
        let err = registry
            .register(Box::new(FakeDomain::new("fake")))
            .unwrap_err();
        assert_eq!(err, RegistryError::DuplicateDomain("fake".to_owned()));
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn unknown_get_check_run_rejected() {
        let registry = registry_with_fake();
        assert_eq!(
            registry.get("nope").err().unwrap(),
            RegistryError::UnknownDomain("nope".to_owned())
        );
        assert_eq!(
            registry.check("nope", "ok: in: x").unwrap_err(),
            RegistryError::UnknownDomain("nope".to_owned())
        );
        assert_eq!(
            registry.run("nope", "ok: in: x").unwrap_err(),
            RegistryError::UnknownDomain("nope".to_owned())
        );
    }

    #[test]
    fn empty_id_rejected() {
        let mut registry = DomainRegistry::new();
        let err = registry
            .register(Box::new(FakeDomain::new("")))
            .unwrap_err();
        assert_eq!(
            err,
            RegistryError::ExtensionFailed {
                domain: String::new(),
                message: "empty domain id".to_owned(),
            }
        );
        assert!(registry.is_empty());
    }

    #[test]
    fn ids_sorted_and_describe_all() {
        let mut registry = DomainRegistry::new();
        registry
            .register(Box::new(FakeDomain::with_description("zeta", "last")))
            .unwrap();
        registry
            .register(Box::new(FakeDomain::with_description("alpha", "first")))
            .unwrap();
        assert_eq!(registry.ids(), vec!["alpha".to_owned(), "zeta".to_owned()]);
        assert_eq!(
            registry.describe_all(),
            vec![
                ("alpha".to_owned(), "first".to_owned()),
                ("zeta".to_owned(), "last".to_owned()),
            ]
        );
    }

    #[test]
    fn default_is_empty() {
        let registry = DomainRegistry::default();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
        assert!(registry.ids().is_empty());
        assert!(registry.describe_all().is_empty());
    }
}
