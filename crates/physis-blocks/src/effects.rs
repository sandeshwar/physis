//! Lists the physical effects on a piece: which were computed, which were
//! estimated and small enough to leave out, and which are not available yet.

use physis_materials::registry::MaterialLibrary;

use crate::heat::{Cooling, UNIFORM_BIOT};
use crate::report::{Effect, Treatment};
use crate::vector::norm;
use crate::{Piece, Shape, Surroundings, Tolerances};

/// Drag coefficient that no sphere, box or cylinder exceeds by much: that of a
/// long flat plate facing the flow.
const HIGHEST_DRAG: f64 = 2.0;

pub(crate) struct Facts<'a> {
    pub piece: &'a Piece,
    pub surroundings: &'a Surroundings,
    pub tolerances: &'a Tolerances,
    pub materials: &'a MaterialLibrary,
    pub cooling: Option<&'a Cooling>,
    pub start_k: f64,
    pub top_speed: f64,
    pub touched: bool,
    /// Energy of motion lost so far in J.
    pub lost: f64,
}

pub(crate) fn list(facts: &Facts<'_>) -> Vec<Effect> {
    let mut effects = vec![Effect {
        name: "falling, turning and sliding",
        treatment: Treatment::Computed("as a rigid body".to_string()),
    }];
    let mut add = |name, treatment| effects.push(Effect { name, treatment });
    if facts.surroundings.air.is_some() {
        add("drag and lift of the air", air_forces(facts));
        add("heat exchange with the air", heat_exchange(facts));
        add("change of size with temperature", expansion(facts));
    } else {
        add(
            "air",
            Treatment::Computed("none, because the surroundings have no air".to_string()),
        );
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
            "heat into the floor",
            Treatment::NotAvailable("heat across a contact comes with connections".to_string()),
        );
        add(
            "denting and breaking",
            Treatment::NotAvailable("the force of a hit is not computed yet".to_string()),
        );
        match facts.piece.shape() {
            Shape::Box { .. } => {}
            Shape::Sphere { .. } => add("rolling resistance", no_rolling_resistance()),
            Shape::Cylinder { .. } => {
                add("rolling resistance", no_rolling_resistance());
                add(
                    "rolling on a round side",
                    Treatment::Computed(
                        "on 64 flat faces, so it slows down sooner than a real cylinder".into(),
                    ),
                );
            }
        }
    }
    effects
}

fn no_rolling_resistance() -> Treatment {
    Treatment::NotAvailable("the library has no values for it".to_string())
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
    let shadow = 0.5 * facts.piece.shape().surface_area();
    let drag = 0.5 * density * facts.top_speed.powi(2) * HIGHEST_DRAG * shadow;
    let weight = facts.piece.mass() * norm(facts.surroundings.gravity);
    if weight == 0.0 {
        return Treatment::NotAvailable("without gravity there is no weight to compare".into());
    }
    let lift = density * facts.piece.shape().volume() / facts.piece.mass();
    judge(
        drag / weight + lift,
        facts.tolerances.fraction,
        " of the weight",
    )
}

fn heat_exchange(facts: &Facts<'_>) -> Treatment {
    match facts.cooling {
        Some(cooling) => {
            let biot = cooling.setup().biot();
            Treatment::Computed(if biot <= UNIFORM_BIOT {
                format!("with one temperature (Biot number {biot:.2e})")
            } else {
                format!("with the temperature inside resolved (Biot number {biot:.2e})")
            })
        }
        None => judge(difference(facts), facts.tolerances.temperature, " K"),
    }
}

fn difference(facts: &Facts<'_>) -> f64 {
    facts
        .surroundings
        .air
        .map_or(0.0, |air| (facts.start_k - air.temperature_k).abs())
}

fn expansion(facts: &Facts<'_>) -> Treatment {
    match facts.piece.material().require("thermal_expansion") {
        Ok(property) => judge(
            property.value.abs() * difference(facts),
            facts.tolerances.fraction,
            " of the length",
        ),
        Err(error) => Treatment::NotAvailable(error.to_string()),
    }
}

/// Temperature rise if all lost motion ended up in the piece.
fn warming(facts: &Facts<'_>) -> Treatment {
    match facts.piece.material().require("specific_heat") {
        Ok(property) => judge(
            facts.lost / (facts.piece.mass() * property.value),
            facts.tolerances.temperature,
            " K",
        ),
        Err(error) => Treatment::NotAvailable(error.to_string()),
    }
}
