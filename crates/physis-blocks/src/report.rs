//! What a run did: where the energy went, which values it used, and which
//! effects it computed or left out.

use std::fmt;

/// One hit on the floor that was fast enough to bounce.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// Start of the internal step with the hit, in s. The hit itself is at
    /// most 1 ms later.
    pub time: f64,
    /// Speed towards the floor at the point that hit, in m/s.
    pub speed: f64,
    /// Coefficient of restitution that was used.
    pub restitution: f64,
    /// Energy of motion lost, in J.
    pub energy_lost: f64,
}

/// Where the energy is and where it went, in J.
///
/// Height energy is counted from the origin, so only differences matter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyRecord {
    /// Energy of motion and height at the start.
    pub start: f64,
    /// Energy of motion now, including spin.
    pub kinetic: f64,
    /// Height energy now.
    pub potential: f64,
    /// Lost in the listed hits, including friction during them.
    pub lost_in_hits: f64,
    /// Lost to sliding and to settling below the bounce tolerance.
    pub lost_in_contact: f64,
    /// Heat given to the air. Negative when the air warms the piece.
    pub heat_to_air: f64,
    /// Heat content now minus heat content at the start.
    pub heat_stored: f64,
}

impl EnergyRecord {
    /// Mechanical energy that the record cannot account for, negative for a
    /// gain. It comes from the finite steps of the calculation and should be
    /// close to zero.
    #[must_use]
    pub fn unexplained_motion(&self) -> f64 {
        self.start - self.kinetic - self.potential - self.lost_in_hits - self.lost_in_contact
    }

    /// Heat that the record cannot account for, as above. When the piece has a
    /// single temperature this is zero by construction.
    #[must_use]
    pub fn unexplained_heat(&self) -> f64 {
        -self.heat_stored - self.heat_to_air
    }
}

/// Where a value came from.
#[derive(Clone, Debug, PartialEq)]
pub enum Origin {
    /// The library, with this source.
    Library(String),
    /// Supplied with [`Scene::assume`](crate::Scene::assume).
    Assumed,
}

/// A value that affected the result.
#[derive(Clone, Debug, PartialEq)]
pub struct UsedValue {
    /// The material, or both materials of a pair.
    pub of: String,
    /// Name of the property.
    pub name: String,
    /// The value.
    pub value: f64,
    /// Published spread, or `None` for an assumed value.
    pub spread: Option<f64>,
    /// Unit of the value and the spread.
    pub unit: String,
    /// Where it came from.
    pub origin: Origin,
}

/// How an effect was treated.
#[derive(Clone, Debug, PartialEq)]
pub enum Treatment {
    /// Computed, in this way.
    Computed(String),
    /// Left out, because the estimate is within the tolerance.
    Negligible {
        /// Estimated size, chosen to err on the large side.
        estimate: f64,
        /// Largest size that may be left out.
        tolerance: f64,
        /// Unit of both, or empty for a fraction.
        unit: &'static str,
    },
    /// Left out although it may matter, for this reason.
    NotAvailable(String),
}

/// A physical effect and how it was treated.
#[derive(Clone, Debug, PartialEq)]
pub struct Effect {
    /// The effect in plain words.
    pub name: &'static str,
    /// Computed or left out.
    pub treatment: Treatment,
}

/// Summary of a run so far. It prints as text.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// Where the energy went.
    pub energy: EnergyRecord,
    /// Hits in order of time.
    pub hits: Vec<Hit>,
    /// Values that affected the result.
    pub values: Vec<UsedValue>,
    /// Effects that were computed or left out.
    pub effects: Vec<Effect>,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let energy = &self.energy;
        writeln!(f, "energy (J):")?;
        for (name, value) in [
            ("motion and height at the start", energy.start),
            ("motion now", energy.kinetic),
            ("height now", energy.potential),
            ("lost in hits", energy.lost_in_hits),
            ("lost to sliding and settling", energy.lost_in_contact),
            ("unexplained", energy.unexplained_motion()),
            ("heat given to the air", energy.heat_to_air),
            ("change in heat content", energy.heat_stored),
            ("unexplained heat", energy.unexplained_heat()),
        ] {
            writeln!(f, "  {name}: {value:.6}")?;
        }
        writeln!(f, "hits:")?;
        for hit in &self.hits {
            writeln!(
                f,
                "  {:.3} s: {:.3} m/s, restitution {}, {:.6} J lost",
                hit.time, hit.speed, hit.restitution, hit.energy_lost
            )?;
        }
        writeln!(f, "values used:")?;
        for value in &self.values {
            write!(f, "  {} {}: {}", value.of, value.name, value.value)?;
            if let Some(spread) = value.spread {
                write!(f, " ± {spread}")?;
            }
            if value.unit != "-" {
                write!(f, " {}", value.unit)?;
            }
            match &value.origin {
                Origin::Library(source) => writeln!(f, " ({source})")?,
                Origin::Assumed => writeln!(f, " (ASSUMED)")?,
            }
        }
        writeln!(f, "effects:")?;
        for effect in &self.effects {
            write!(f, "  {}: ", effect.name)?;
            match &effect.treatment {
                Treatment::Computed(how) => writeln!(f, "computed, {how}")?,
                Treatment::Negligible {
                    estimate,
                    tolerance,
                    unit,
                } => writeln!(
                    f,
                    "left out, at most {estimate:.2e}{unit} (tolerance {tolerance}{unit})"
                )?,
                Treatment::NotAvailable(why) => writeln!(f, "NOT AVAILABLE, {why}")?,
            }
        }
        Ok(())
    }
}
