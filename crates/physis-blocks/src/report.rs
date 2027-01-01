//! What a run did: where the energy went, which values it used, and which
//! effects it computed or left out.

use std::fmt;

/// One hit that was fast enough to bounce.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    /// When it happened, in s.
    pub time: f64,
    /// What hit what: `floor`, the name of an object of one piece, or
    /// `object/piece`.
    pub between: [String; 2],
    /// Where, in m.
    pub position: [f64; 3],
    /// Speed at which the surfaces met, in m/s.
    pub speed: f64,
    /// Coefficient of restitution that was used. It is below the value for the two
    /// materials where the whole bounce would have created energy.
    pub restitution: f64,
    /// Push between the two, in N s.
    pub impulse: f64,
    /// Highest force in N, estimated from the stiffness of both surfaces, or
    /// `None` if a material has no stiffness. It errs on the large side when an
    /// object bends.
    pub force: Option<f64>,
    /// How long the push lasts in s, for half a sine wave with this force.
    pub duration: Option<f64>,
    /// Whether the pressure was high enough to leave a dent. The dent limits the
    /// force, but the shape stays as it was.
    pub dented: bool,
    /// How deep the dent is in m, in both surfaces together. The shape stays as it
    /// was.
    pub dent: Option<f64>,
    /// Energy of motion lost, in J, friction during the hit included.
    pub energy_lost: f64,
}

/// What happens to a piece or a layer of glue when its load reaches its limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// It breaks in two.
    Breaks,
    /// A metal starts to yield on one side. At about 1.5 times that, a bar of it
    /// bends for good; see [`Bend`]. Of a wall, only the load is reported.
    Bends,
    /// It is crushed along its length. Only the load is reported.
    Crushes,
}

/// Highest load so far of one piece or layer of glue.
#[derive(Clone, Debug, PartialEq)]
pub struct Load {
    /// `object/piece`, or the layer between two of them.
    pub of: String,
    /// What it would do at a load of 1.
    pub failure: Failure,
    /// Load as a fraction of the published strength. It is above 1 if a hit was
    /// too weak to open a crack all the way.
    pub share: f64,
    /// The same fraction for the strongest and for the weakest material within
    /// the published spread.
    pub range: [f64; 2],
    /// When it was reached, in s.
    pub time: f64,
    /// How far a hit cracked it, as a part of the energy that a crack all the
    /// way through needs. The next hit finds it whole again.
    pub cracked: f64,
}

/// Something that broke.
#[derive(Clone, Debug, PartialEq)]
pub struct Break {
    /// The load that would have been reached, and when.
    pub load: Load,
    /// Where a piece broke, in m from its middle, or `None` for glue.
    pub at: Option<[f64; 3]>,
    /// What hit what, or `None` under a steady load.
    pub hit: Option<[String; 2]>,
    /// Names of the two parts, or of the whole if a cracked wall still holds
    /// together, by itself or by its glue.
    pub into: Vec<String>,
    /// Energy of motion lost, in J.
    pub energy_lost: f64,
    /// The part of it that the crack itself needed, or `None` if only the
    /// strength counted.
    pub crack_energy: Option<f64>,
}

/// A metal bar that bent for good.
#[derive(Clone, Debug, PartialEq)]
pub struct Bend {
    /// The load that would have been reached if the metal did not yield, and when.
    pub load: Load,
    /// Where it bent, in m from the middle of the piece, or `None` where it was
    /// bent already.
    pub at: Option<[f64; 3]>,
    /// By how much, in rad.
    pub angle: f64,
    /// What hit what, or `None` under a steady load.
    pub hit: Option<[String; 2]>,
    /// Energy of motion in J that it took from a hit. Under a steady load the
    /// weight gives the energy by sinking.
    pub energy: f64,
}

/// What a hinge holds and carries.
#[derive(Clone, Debug, PartialEq)]
pub struct Hanging {
    /// The two objects, or `floor` and the object.
    pub between: [String; 2],
    /// Where its middle is now, in m.
    pub position: [f64; 3],
    /// Direction of its pin now, with a length of 1.
    pub axis: [f64; 3],
    /// Highest force so far in N, averaged over 0.05 s and without hits. Nothing
    /// here compares it with what a real hinge can carry.
    pub force: f64,
    /// When that was, in s.
    pub time: f64,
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
    /// Lost in the listed hits.
    pub lost_in_hits: f64,
    /// Lost to sliding and to settling below the bounce tolerance.
    pub lost_in_contact: f64,
    /// Lost in hits that broke something, up to the moment it broke.
    pub lost_in_breaks: f64,
    /// Used to bend metal for good.
    pub lost_in_bends: f64,
    /// Lost to the drag of the air.
    pub lost_to_air: f64,
    /// Heat given to the air. Negative when the air warms the objects.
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
        self.start
            - self.kinetic
            - self.potential
            - self.lost_in_hits
            - self.lost_in_contact
            - self.lost_in_breaks
            - self.lost_in_bends
            - self.lost_to_air
    }

    /// Heat that the record cannot account for, as above. When every object has
    /// a single temperature this is zero by construction.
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
    /// Supplied with [`Scene::assume`](crate::Scene::assume) or
    /// [`Scene::assume_between`](crate::Scene::assume_between).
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
    /// Name of the object.
    pub of: String,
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
    /// What broke, in order of time.
    pub breaks: Vec<Break>,
    /// What bent for good, in order of time.
    pub bends: Vec<Bend>,
    /// Highest load of each piece and layer of glue that could be checked.
    pub loads: Vec<Load>,
    /// Hinges and the highest force on each.
    pub hinges: Vec<Hanging>,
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
            ("lost while breaking", energy.lost_in_breaks),
            ("used to bend metal", energy.lost_in_bends),
            ("lost to the air", energy.lost_to_air),
            ("unexplained", energy.unexplained_motion()),
            ("heat given to the air", energy.heat_to_air),
            ("change in heat content", energy.heat_stored),
            ("unexplained heat", energy.unexplained_heat()),
        ] {
            writeln!(f, "  {name}: {value:.6}")?;
        }
        writeln!(f, "hits:")?;
        for hit in &self.hits {
            write!(
                f,
                "  {:.3} s: {} and {} at {:.3} m/s, restitution {}, {:.4} N s, {:.6} J lost",
                hit.time,
                hit.between[1],
                hit.between[0],
                hit.speed,
                (1e4 * hit.restitution).round() / 1e4,
                hit.impulse,
                hit.energy_lost
            )?;
            if let (Some(force), Some(duration)) = (hit.force, hit.duration) {
                let dent = match hit.dent {
                    Some(deep) => format!(", dented by {:.3} mm", 1e3 * deep),
                    None if hit.dented => ", dented".to_string(),
                    None => String::new(),
                };
                write!(f, ", about {force:.0} N for {:.3} ms{dent}", 1e3 * duration)?;
            }
            writeln!(f)?;
        }
        if !self.breaks.is_empty() {
            writeln!(f, "broken:")?;
        }
        for broken in &self.breaks {
            write!(f, "  {:.3} s: {}", broken.load.time, broken.load.of)?;
            if let Some([x, y, z]) = broken.at {
                write!(f, " at ({x:.3}, {y:.3}, {z:.3}) m from its middle")?;
            }
            match &broken.hit {
                Some([a, b]) => write!(f, ", when {b} and {a} hit")?,
                None => write!(f, ", under a steady load")?,
            }
            if let Some(energy) = broken.crack_energy {
                write!(f, ", {energy:.4} J for the crack")?;
            }
            write!(
                f,
                ", {:.2} times its strength ({:.2} to {:.2}), ",
                broken.load.share, broken.load.range[0], broken.load.range[1],
            )?;
            match &broken.into[..] {
                [whole] => writeln!(f, "but {whole} holds together")?,
                parts => writeln!(f, "into {}", parts.join(" and "))?,
            }
        }
        if !self.bends.is_empty() {
            writeln!(f, "bent for good:")?;
        }
        for bend in &self.bends {
            write!(f, "  {:.3} s: {}", bend.load.time, bend.load.of)?;
            if let Some([x, y, z]) = bend.at {
                write!(f, " at ({x:.3}, {y:.3}, {z:.3}) m from its middle")?;
            }
            write!(f, " by {:.1}°", bend.angle.to_degrees())?;
            match &bend.hit {
                Some([a, b]) => writeln!(f, ", when {b} and {a} hit, {:.4} J", bend.energy)?,
                None => writeln!(f, ", under a steady load")?,
            }
        }
        if !self.loads.is_empty() {
            writeln!(f, "highest loads, as a part of the strength:")?;
        }
        for load in &self.loads {
            let kind = match load.failure {
                Failure::Breaks => "breaking",
                Failure::Bends => "bending for good",
                Failure::Crushes => "crushing",
            };
            write!(
                f,
                "  {}: {:.3} of {kind} ({:.3} to {:.3}) at {:.3} s",
                load.of, load.share, load.range[0], load.range[1], load.time
            )?;
            if load.cracked > 0.0 {
                write!(
                    f,
                    ", but the hit gave only {:.2} of the energy for a crack",
                    load.cracked
                )?;
            }
            writeln!(f)?;
        }
        if !self.hinges.is_empty() {
            writeln!(f, "hinges, with the highest force apart from hits:")?;
        }
        for hinge in &self.hinges {
            let [a, b] = &hinge.between;
            writeln!(
                f,
                "  {b} on {a}: {:.3} N at {:.3} s",
                hinge.force, hinge.time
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
        for (index, effect) in self.effects.iter().enumerate() {
            if index == 0 || self.effects[index - 1].of != effect.of {
                writeln!(f, "effects on {}:", effect.of)?;
            }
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
