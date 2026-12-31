//! Lists the physical effects on an object: which were computed, which were
//! estimated and small enough to leave out, and which are not available yet.

use physis_materials::MaterialError;
use physis_materials::registry::MaterialLibrary;

use crate::heat::{Cooling, UNIFORM_BIOT};
use crate::report::{Effect, Treatment};
use crate::vector::norm;
use crate::{Object, Shape, Surroundings, Tolerances};

/// Drag coefficient that no sphere, box or cylinder exceeds by much: that of a
/// long flat plate facing the flow.
const HIGHEST_DRAG: f64 = 2.0;

/// How the temperature of an object is worked out.
pub(crate) enum HeatFlow<'a> {
    /// It stays as it was.
    Off,
    Piece(&'a Cooling),
    /// Several pieces, with heat flowing through the glue.
    Pieces,
}

pub(crate) struct Facts<'a> {
    pub object: &'a Object,
    pub surroundings: &'a Surroundings,
    pub tolerances: &'a Tolerances,
    pub materials: &'a MaterialLibrary,
    pub heat: HeatFlow<'a>,
    /// Largest difference between the temperatures of its pieces and the air at
    /// the start, in K.
    pub difference: f64,
    pub top_speed: f64,
    pub touched: bool,
    /// Energy of motion lost so far in the whole scene, in J.
    pub lost: f64,
}

pub(crate) fn list(facts: &Facts<'_>) -> Vec<Effect> {
    let mut effects = Vec::new();
    let mut add = |name, treatment| {
        effects.push(Effect {
            of: facts.object.name().to_string(),
            name,
            treatment,
        });
    };
    add(
        "falling, turning and sliding",
        Treatment::Computed("as a rigid body".to_string()),
    );
    if !facts.object.layers().is_empty() {
        add(
            "stretching or failing of the glue",
            Treatment::NotAvailable("glue cannot break yet".to_string()),
        );
    }
    if facts.surroundings.air.is_some() {
        add("drag and lift of the air", air_forces(facts));
        add("heat exchange with the air", heat_exchange(facts));
    } else {
        add(
            "air",
            Treatment::Computed("none, because the surroundings have no air".to_string()),
        );
    }
    if facts.object.layers().is_empty() {
        // A single piece has no other source of heat than the air.
        if facts.surroundings.air.is_some() {
            add("change of size with temperature", expansion(facts));
        }
    } else {
        add(
            "heat flow through the glue",
            match facts.heat {
                HeatFlow::Pieces => Treatment::Computed(
                    "between the pieces it holds together, but not from its edge to the air".into(),
                ),
                _ => judge(facts.difference, facts.tolerances.temperature, " K"),
            },
        );
        add("change of size with temperature", expansion(facts));
    }
    if facts.touched {
        add(
            "bouncing",
            Treatment::Computed(format!(
                "except rebounds below {} m",
                facts.tolerances.rebound_height
            )),
        );
        add("warming by hits and sliding", warming(facts));
        add(
            "heat into whatever it touches",
            Treatment::NotAvailable("heat flows only through glue so far".to_string()),
        );
        add(
            "denting and breaking",
            Treatment::NotAvailable("the force of a hit is not computed yet".to_string()),
        );
        let shapes = || facts.object.pieces().map(|(_, piece)| piece.shape());
        if shapes().any(|shape| !matches!(shape, Shape::Box { .. })) {
            add(
                "rolling resistance",
                Treatment::NotAvailable("the library has no values for it".to_string()),
            );
        }
        if shapes().any(|shape| matches!(shape, Shape::Cylinder { .. })) {
            add(
                "rolling on a round side",
                Treatment::Computed(
                    "on 64 flat faces, so it slows down sooner than a real cylinder".into(),
                ),
            );
        }
    }
    effects
}

/// Leave an effect out if it is small enough, and otherwise say that it is
/// missing.
fn judge(estimate: f64, tolerance: f64, unit: &'static str) -> Treatment {
    if estimate <= tolerance {
        Treatment::Negligible {
            estimate,
            tolerance,
            unit,
        }
    } else {
        Treatment::NotAvailable(format!(
            "it may reach {estimate:.2e}{unit}, above the tolerance of {tolerance}{unit}"
        ))
    }
}

/// Largest drag plus buoyancy, compared with the weight.
fn air_forces(facts: &Facts<'_>) -> Treatment {
    let Some(air) = facts.surroundings.air else {
        return Treatment::Computed("no air".to_string());
    };
    let density = match facts
        .materials
        .get("dry_air")
        .and_then(|record| record.require_at("density", air.temperature_k))
    {
        Ok(density) => density,
        Err(error) => return Treatment::NotAvailable(error.to_string()),
    };
    // No shadow of a rounded or box shape exceeds half its surface.
    let shapes = || facts.object.pieces().map(|(_, piece)| piece.shape());
    let shadow: f64 = shapes().map(|shape| 0.5 * shape.surface_area()).sum();
    let drag = 0.5 * density * facts.top_speed.powi(2) * HIGHEST_DRAG * shadow;
    let weight = facts.object.mass() * norm(facts.surroundings.gravity);
    if weight == 0.0 {
        return Treatment::NotAvailable("without gravity there is no weight to compare".into());
    }
    let volume: f64 = shapes().map(|shape| shape.volume()).sum();
    let lift = density * volume / facts.object.mass();
    judge(
        drag / weight + lift,
        facts.tolerances.fraction,
        " of the weight",
    )
}

fn heat_exchange(facts: &Facts<'_>) -> Treatment {
    match facts.heat {
        HeatFlow::Piece(cooling) => {
            let biot = cooling.setup().biot();
            Treatment::Computed(if biot <= UNIFORM_BIOT {
                format!("with one temperature (Biot number {biot:.2e})")
            } else {
                format!("with the temperature inside resolved (Biot number {biot:.2e})")
            })
        }
        HeatFlow::Pieces => {
            Treatment::Computed("with the temperature inside each piece resolved".to_string())
        }
        HeatFlow::Off => judge(facts.difference, facts.tolerances.temperature, " K"),
    }
}

fn expansion(facts: &Facts<'_>) -> Treatment {
    match highest(facts, "thermal_expansion", f64::abs) {
        Ok(expansion) => judge(
            expansion * facts.difference,
            facts.tolerances.fraction,
            " of the length",
        ),
        Err(error) => Treatment::NotAvailable(error.to_string()),
    }
}

/// Temperature rise if all lost motion ended up in this object.
fn warming(facts: &Facts<'_>) -> Treatment {
    match highest(facts, "specific_heat", |value| 1.0 / value) {
        Ok(per_heat) => judge(
            facts.lost / facts.object.mass() * per_heat,
            facts.tolerances.temperature,
            " K",
        ),
        Err(error) => Treatment::NotAvailable(error.to_string()),
    }
}

/// The largest result over all materials of the object.
fn highest(facts: &Facts<'_>, name: &str, of: fn(f64) -> f64) -> Result<f64, MaterialError> {
    facts
        .object
        .materials()
        .map(|material| Ok(of(material.require(name)?.value)))
        .try_fold(0.0_f64, |most, next: Result<f64, MaterialError>| {
            Ok(most.max(next?))
        })
}
