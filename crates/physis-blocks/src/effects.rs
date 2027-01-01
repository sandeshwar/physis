//! Lists the physical effects on an object: which were computed, which were
//! estimated and small enough to leave out, and which are not available yet.

use physis_materials::MaterialError;
use physis_materials::registry::MaterialLibrary;

use crate::drag::{AIR, Drag, HIGHEST_REYNOLDS};
use crate::heat::{Cooling, UNIFORM_BIOT};
use crate::inside::{BAR, bar_axes};
use crate::report::{Effect, Treatment};
use crate::solids::Strength;
use crate::vector::norm;
use crate::walls;
use crate::{BlockError, Object, Shape, Surroundings, Tolerances};

/// Drag coefficient that no shape here exceeds by much: that of a long flat plate
/// facing the flow. An open cup or a half tube facing it has 1.4 to 2.3.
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
    /// Whether heat has passed between it and another object.
    pub shares: bool,
    pub top_speed: f64,
    pub drag: Option<&'a Drag>,
    /// Whether it turns on a hinge.
    pub hinges: usize,
    pub touched: bool,
    /// Energy of motion lost so far in the whole scene, in J.
    pub lost: f64,
    pub strength: &'a Strength,
    /// Why the force of a hit is not known.
    pub no_force: Option<&'a BlockError>,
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
    if facts.hinges > 0 {
        add(
            "turning on a hinge",
            Treatment::Computed("around a pin that both of its ends hold".to_string()),
        );
        add(
            "friction and breaking of a hinge",
            Treatment::NotAvailable(
                "it turns freely and holds any force; the report lists the highest".to_string(),
            ),
        );
    }
    if glued(facts.object) {
        add("breaking of the glue", glue(facts));
        add(
            "stretching of the glue",
            Treatment::NotAvailable("glue holds rigidly until it breaks".to_string()),
        );
    }
    breaking(facts, &mut add);
    walls_hit(facts, &mut add);
    if facts.surroundings.air.is_some() {
        if let Some(drag) = facts.drag {
            add(
                "drag of the air",
                Treatment::Computed(
                    "from speed, size and shape, as an average over the ways it can face".into(),
                ),
            );
            let reynolds = drag.reynolds(facts.top_speed);
            if reynolds > HIGHEST_REYNOLDS {
                add(
                    "sudden drop of the drag at high speed",
                    Treatment::NotAvailable(format!(
                        "the Reynolds number reached {reynolds:.1e}, and above about \
                         {HIGHEST_REYNOLDS:.0e} the real drag can be much lower"
                    )),
                );
            }
            add("lift and buoyancy of the air", air_forces(facts));
        } else {
            add("drag and lift of the air", air_forces(facts));
        }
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
            if glued(facts.object) {
                "heat flow through the glue"
            } else {
                "heat flow between the parts of a bent bar"
            },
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
            if facts.shares {
                Treatment::Computed(
                    "through flat sides that lie on each other, where the contact conductance is \
                     known; the floor has no temperature, so it takes none"
                        .to_string(),
                )
            } else {
                Treatment::NotAvailable(
                    "that needs flat sides that lie on each other, and a contact_conductance of \
                     their materials, which the library does not have; the floor takes none"
                        .to_string(),
                )
            },
        );
        add(
            "denting",
            Treatment::NotAvailable(
                "a dent limits the force of a hit, and the hit tells its depth, but the shape \
                 stays as it was"
                    .to_string(),
            ),
        );
        let shapes = || facts.object.pieces().map(|(_, piece)| piece.shape());
        if shapes().any(|shape| !matches!(shape, Shape::Box { .. })) {
            add(
                "rolling resistance",
                Treatment::NotAvailable("the library has no values for it".to_string()),
            );
        }
        let round = |shape| matches!(shape, Shape::Cylinder { .. }) || walls::is_wall(shape);
        if shapes().any(round) {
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

/// Whether hits on the object could be judged, and otherwise why not.
fn forces(facts: &Facts<'_>) -> Result<(), String> {
    match facts.no_force {
        Some(error) => Err(format!("the force of a hit is not known: {error}")),
        None => Ok(()),
    }
}

/// Whether glue holds the object together, and not only the bends of a bar.
fn glued(object: &Object) -> bool {
    object.layers().iter().any(|layer| !layer.kink)
}

fn glue(facts: &Facts<'_>) -> Treatment {
    let missing = facts.strength.layers.iter().find_map(|l| l.as_ref().err());
    match (forces(facts), missing) {
        (Err(why), _) => Treatment::NotAvailable(why),
        (_, Some(error)) => Treatment::NotAvailable(error.to_string()),
        _ => Treatment::Computed(
            "where the load reaches the tensile strength of the glue; it counts as stuck \
             perfectly to the pieces"
                .to_string(),
        ),
    }
}

fn crack_energy(facts: &Facts<'_>) -> Treatment {
    let strength = facts.strength;
    let mut missing: Vec<String> = Vec::new();
    let layers = strength.glue_cracks.iter().zip(facts.object.layers());
    let glue_cracks = layers
        .filter(|(_, layer)| !layer.kink)
        .map(|(crack, _)| crack);
    let pieces = strength.pieces.iter().zip(&strength.cracks);
    let pieces = facts.object.pieces().zip(pieces);
    // Only what can break needs it.
    let errors = pieces
        .filter(|((_, piece), (limits, _))| {
            (!bar_axes(piece.shape()).is_empty() || walls::is_wall(piece.shape()))
                && limits.as_ref().is_ok_and(|l| !l.ductile)
        })
        .map(|(_, (_, crack))| crack)
        .chain(glue_cracks)
        .filter_map(|crack| crack.as_ref().err());
    for error in errors {
        let error = error.to_string();
        if !missing.contains(&error) {
            missing.push(error);
        }
    }
    if missing.is_empty() {
        Treatment::Computed(
            "a hit breaks something only if it can open the crack all the way; under a steady \
             load only the strength counts"
                .to_string(),
        )
    } else {
        Treatment::NotAvailable(format!(
            "only strength counts there, so a hard hit can leave too many parts: {}",
            missing.join("; ")
        ))
    }
}

/// One entry for each way in which the pieces are treated.
fn breaking(facts: &Facts<'_>, add: &mut impl FnMut(&'static str, Treatment)) {
    let (mut stocky, mut bends, mut breaks) = (Vec::new(), Vec::new(), Vec::new());
    let mut missing = Vec::new();
    for ((name, piece), limits) in facts.object.pieces().zip(&facts.strength.pieces) {
        let list = match limits {
            // See `walls_hit`.
            _ if bar_axes(piece.shape()).is_empty() && walls::is_wall(piece.shape()) => continue,
            _ if bar_axes(piece.shape()).is_empty() => &mut stocky,
            Ok(limits) if limits.ductile => &mut bends,
            Ok(_) => &mut breaks,
            Err(error) => {
                missing.push(format!("{name}: {error}"));
                continue;
            }
        };
        list.push(name);
    }
    if !missing.is_empty() {
        add(
            "breaking of pieces",
            Treatment::NotAvailable(missing.join("; ")),
        );
    }
    if !breaks.is_empty() {
        add(
            "breaking of pieces",
            match forces(facts) {
                Ok(()) => Treatment::Computed(format!(
                    "as bars that bend, stretch and twist: {}",
                    breaks.join(", ")
                )),
                Err(why) => Treatment::NotAvailable(why),
            },
        );
    }
    let hollow = facts
        .object
        .pieces()
        .any(|(_, piece)| walls::is_wall(piece.shape()));
    if !breaks.is_empty() || hollow || glued(facts.object) {
        add("energy that a crack needs", crack_energy(facts));
    }
    if !bends.is_empty() {
        let names = bends.join(", ");
        let twice = facts.hinges > 1;
        add(
            "bending of metal for good",
            match forces(facts) {
                Err(why) => Treatment::NotAvailable(why),
                Ok(()) if twice => Treatment::NotAvailable(format!(
                    "only its load is worked out, because several hinges hold the object: {names}"
                )),
                Ok(()) => Treatment::Computed(format!(
                    "as bars that bend on, without getting harder, where a whole section yields: \
                     {names}"
                )),
            },
        );
        add(
            "tearing, stretching and twisting of metal for good",
            Treatment::NotAvailable(format!("it bends however far it has to: {names}")),
        );
    }
    if !stocky.is_empty() {
        add(
            "breaking of stocky pieces",
            Treatment::NotAvailable(format!(
                "less than {BAR} times as long as thick, so not a bar: {}",
                stocky.join(", ")
            )),
        );
    }
}

/// Walls of tubes and shards, which are judged only when something hits them.
fn walls_hit(facts: &Facts<'_>, add: &mut impl FnMut(&'static str, Treatment)) {
    const NAME: &str = "walls that give way where they are hit";
    let (mut cracks, mut bends) = (Vec::new(), Vec::new());
    let mut missing: Vec<String> = Vec::new();
    for (part, (name, piece)) in facts.object.pieces().enumerate() {
        if !walls::is_wall(piece.shape()) {
            continue;
        }
        let fit = |ratio| walls::fit(facts.object, part, ratio).map_err(str::to_string);
        let known = match (&facts.strength.pieces[part], facts.strength.poissons[part]) {
            (Err(error), _) => Err(error.to_string()),
            (Ok(_), None) => Err("its Poisson's ratio is not known".to_string()),
            (Ok(limits), Some(ratio)) => fit(ratio).map(|_| limits.ductile),
        };
        match known {
            Ok(false) => cracks.push(name),
            Ok(true) => bends.push(name),
            Err(why) => missing.push(format!("{name}: {why}")),
        }
    }
    if let (false, Err(why)) = (cracks.is_empty() && bends.is_empty(), forces(facts)) {
        add(NAME, Treatment::NotAvailable(why));
        return;
    }
    if !cracks.is_empty() {
        add(
            NAME,
            Treatment::Computed(format!(
                "as thin round shells that bend and crack along or across their axis, from one \
                 edge to the other: {}",
                cracks.join(", ")
            )),
        );
    }
    if !bends.is_empty() {
        add(
            NAME,
            Treatment::NotAvailable(format!(
                "only their load is worked out, and the shape stays as it was: {}",
                bends.join(", ")
            )),
        );
    }
    if !missing.is_empty() {
        add(NAME, Treatment::NotAvailable(missing.join("; ")));
    }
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
        .get(AIR)
        .and_then(|record| record.require_at("density", air.temperature_k))
    {
        Ok(density) => density,
        Err(error) => return Treatment::NotAvailable(error.to_string()),
    };
    // No shadow of a shape exceeds half its surface.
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
