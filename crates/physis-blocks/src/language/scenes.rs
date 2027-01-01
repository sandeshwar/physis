//! Scenes: surroundings, objects at their places, and assumed values.

use crate::{
    Air, Floor, Hinge, Object, PairProperty, Scene, Spot, State, Surroundings, Tolerances,
};
use physis_materials::materials::canonical_unit_for;
use physis_syntax::ast::Expr;
use physis_syntax::ast::blocks::{self as ast, SceneEntry};

use super::objects::{Builder, bindings, needed, settings, split, work_out};
use super::value::{
    ACCELERATION, ANGLE, Fault, HEAT_TRANSFER, Kind, LENGTH, Names, PLAIN, SPEED, SPIN,
    TEMPERATURE, TIME, fault,
};
use super::{Module, Problem, Run};

pub(super) fn build(module: &Module, declared: &ast::Scene) -> Result<Run, Problem> {
    let here = |fault| module.problem(0, &declared.name, fault);
    let mut names = Names::default();
    let mut chosen = Vec::new();
    for entry in &declared.entries {
        match entry {
            SceneEntry::Let(entry) => {
                let value = work_out(&entry.value, &names, &module.library).map_err(here)?;
                names.add(&entry.name, value, entry.span).map_err(here)?;
            }
            SceneEntry::Setting(entry) => chosen.push((&*entry.name, &entry.value, entry.span)),
            SceneEntry::Place(_) | SceneEntry::Hinge(_) | SceneEntry::Assume(_) => {}
        }
    }
    let reader = Reader {
        module,
        names: &names,
    };
    let duration = (reader.number("the duration", TIME, &declared.duration)).map_err(here)?;
    if duration <= 0.0 {
        let message = "a scene must last longer than nothing";
        return Err(here(fault(declared.duration.span, message)));
    }

    let (mut scene, temperature) = (reader.surroundings(declared, chosen)).map_err(here)?;
    for entry in &declared.entries {
        match entry {
            SceneEntry::Place(entry) => {
                let item = &entry.item;
                let object = Builder::new(module).part(0, &declared.name, item, &names)?;
                (reader.place(&mut scene, object, entry, temperature)).map_err(here)?;
            }
            SceneEntry::Assume(entry) => reader.assume(&mut scene, entry).map_err(here)?,
            SceneEntry::Let(_) | SceneEntry::Setting(_) | SceneEntry::Hinge(_) => {}
        }
    }
    // Both objects must be there, wherever they stand in the file.
    for entry in &declared.entries {
        if let SceneEntry::Hinge(entry) = entry {
            reader.hinge(&mut scene, entry).map_err(here)?;
        }
    }
    if scene.count() == 0 {
        return Err(here(fault(declared.span, "the scene has no object")));
    }
    Ok(Run { scene, duration })
}

/// Which object holds a piece of the one with this number: itself, or one of the
/// parts on its hinges.
fn holder(scene: &Scene, index: usize, piece: &str) -> usize {
    let inside = format!("{}/", scene.object(index).name());
    let mut parts = index..scene.count();
    let found = parts.find(|&k| {
        let object = scene.object(k);
        (k == index || object.name().starts_with(&inside)) && object.piece(piece).is_some()
    });
    found.unwrap_or(index)
}

/// Reads settings with the names of a scene.
struct Reader<'a> {
    module: &'a Module,
    names: &'a Names,
}

impl Reader<'_> {
    fn number(&self, what: &str, kind: Kind, expr: &Expr) -> Result<f64, Fault> {
        work_out(expr, self.names, &self.module.library)?.number(what, kind, expr.span)
    }

    fn vector(&self, what: &str, kind: Kind, expr: &Expr) -> Result<[f64; 3], Fault> {
        work_out(expr, self.names, &self.module.library)?.numbers(what, kind, expr.span)
    }

    /// A vector of length 1 in the given direction.
    fn direction(&self, what: &str, expr: &Expr) -> Result<[f64; 3], Fault> {
        let vector = self.vector(what, PLAIN, expr)?;
        let length = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(length.is_finite() && length > 0.0) {
            return Err(fault(expr.span, format!("`{what}` has no direction")));
        }
        Ok(vector.map(|x| x / length))
    }

    /// The empty scene, and the temperature that objects start with.
    fn surroundings(
        &self,
        declared: &ast::Scene,
        chosen: Vec<(&str, &Expr, physis_syntax::Span)>,
    ) -> Result<(Scene, Option<f64>), Fault> {
        let [
            floor,
            floor_height,
            floor_normal,
            gravity,
            air_temperature,
            heat_transfer,
            temperature,
            rebound_tolerance,
            temperature_tolerance,
            relative_tolerance,
        ] = settings(
            "a scene",
            [
                "floor",
                "floor_height",
                "floor_normal",
                "gravity",
                "air_temperature",
                "heat_transfer",
                "temperature",
                "rebound_tolerance",
                "temperature_tolerance",
                "relative_tolerance",
            ],
            chosen.into_iter(),
        )?;

        let mut surroundings = Surroundings::earth();
        if let Some(expr) = gravity {
            // One number pulls down, and three give a direction too.
            let value = work_out(expr, self.names, &self.module.library)?;
            surroundings.gravity = match value.numbers("gravity", ACCELERATION, expr.span) {
                Ok(vector) => vector,
                Err(_) => [0.0, 0.0, -value.number("gravity", ACCELERATION, expr.span)?],
            };
        }
        match floor {
            Some(expr) => {
                let material = work_out(expr, self.names, &self.module.library)?;
                let mut floor = Floor::level(material.word("floor", expr.span)?, 0.0);
                if let Some(expr) = floor_height {
                    floor.offset = self.number("floor_height", LENGTH, expr)?;
                }
                if let Some(expr) = floor_normal {
                    floor.normal = self.direction("floor_normal", expr)?;
                }
                surroundings.floor = Some(floor);
            }
            None => {
                if let Some(expr) = floor_height.or(floor_normal) {
                    return Err(fault(
                        expr.span,
                        "say what the floor is made of: `floor: MATERIAL`",
                    ));
                }
            }
        }
        surroundings.air = match (air_temperature, heat_transfer) {
            (Some(warmth), Some(transfer)) => Some(Air {
                temperature_k: self.number("air_temperature", TEMPERATURE, warmth)?,
                heat_transfer: self.number("heat_transfer", HEAT_TRANSFER, transfer)?,
            }),
            (None, None) => None,
            (Some(expr), None) | (None, Some(expr)) => {
                let message = "air needs both `air_temperature` and `heat_transfer`";
                return Err(fault(expr.span, message));
            }
        };

        let mut tolerances = Tolerances::default();
        for (name, kind, expr, slot) in [
            (
                "rebound_tolerance",
                LENGTH,
                rebound_tolerance,
                &mut tolerances.rebound_height,
            ),
            (
                "temperature_tolerance",
                TEMPERATURE,
                temperature_tolerance,
                &mut tolerances.temperature,
            ),
            (
                "relative_tolerance",
                PLAIN,
                relative_tolerance,
                &mut tolerances.fraction,
            ),
        ] {
            if let Some(expr) = expr {
                *slot = self.number(name, kind, expr)?;
            }
        }
        let temperature = match temperature {
            Some(expr) => Some(self.number("temperature", TEMPERATURE, expr)?),
            None => None,
        };
        let scene = Scene::empty(surroundings, self.module.library.clone(), tolerances);
        let scene = scene.map_err(|error| fault(declared.span, error.to_string()))?;
        Ok((scene, temperature))
    }

    fn place(
        &self,
        scene: &mut Scene,
        object: Object,
        entry: &ast::Place,
        usual: Option<f64>,
    ) -> Result<(), Fault> {
        let whole = entry.entries.iter().filter(|e| e.path.len() == 1);
        let [at, stands_at, turn, around, velocity, spin, temperature] = settings(
            "a placed object",
            [
                "at",
                "stands_at",
                "turn",
                "around",
                "velocity",
                "spin",
                "temperature",
            ],
            whole.map(|e| (&*e.path[0], &e.value, e.span)),
        )?;

        let kelvin = match temperature {
            Some(expr) => self.number("temperature", TEMPERATURE, expr)?,
            None => usual.ok_or_else(|| {
                let name = &entry.item.name;
                let message = format!(
                    "`{name}` needs a temperature, here or as a setting of the whole scene"
                );
                fault(entry.span, message)
            })?,
        };
        let mut start = State::at([0.0; 3], kelvin);
        start.orientation = match (turn, around) {
            (Some(turn), Some(around)) => {
                let (sin, cos) = (0.5 * self.number("turn", ANGLE, turn)?).sin_cos();
                let [x, y, z] = self.direction("around", around)?;
                [cos, sin * x, sin * y, sin * z]
            }
            (None, None) => start.orientation,
            (Some(expr), None) | (None, Some(expr)) => {
                let message = "turning an object needs both `turn` and `around`";
                return Err(fault(expr.span, message));
            }
        };
        start.position = match (at, stands_at) {
            (Some(at), None) => self.vector("at", LENGTH, at)?,
            (None, Some(foot)) => {
                let [x, y, z] = self.vector("stands_at", LENGTH, foot)?;
                [x, y, z - object.lowest(start.orientation)]
            }
            _ => {
                let message = "give either `at`, the place of the balance point, or `stands_at`, \
                               the place below it where the lowest point is";
                return Err(fault(entry.span, message));
            }
        };
        if let Some(expr) = velocity {
            start.velocity = self.vector("velocity", SPEED, expr)?;
        }
        if let Some(expr) = spin {
            start.spin = self.vector("spin", SPIN, expr)?;
        }
        let index =
            (scene.add(object, start)).map_err(|error| fault(entry.span, error.to_string()))?;

        let mut warmed: Vec<&[String]> = Vec::new();
        for setting in &entry.entries {
            let [piece @ .., last] = &*setting.path else {
                continue;
            };
            if piece.is_empty() {
                continue;
            }
            if last != "temperature" {
                let message = "a piece can be given only a `temperature`";
                return Err(fault(setting.span, message));
            }
            if warmed.contains(&piece) {
                let message = format!("`{}` is given twice", setting.path.join("."));
                return Err(fault(setting.span, message));
            }
            warmed.push(piece);
            let kelvin = self.number("temperature", TEMPERATURE, &setting.value)?;
            let piece = piece.join("/");
            let holder = holder(scene, index, &piece);
            (scene.set_temperature(holder, &piece, kelvin))
                .map_err(|error| fault(setting.span, error.to_string()))?;
        }
        Ok(())
    }

    fn hinge(&self, scene: &mut Scene, entry: &ast::Hinge) -> Result<(), Fault> {
        let wrong = |message: String| fault(entry.span, message);
        let known = ["at", "shift", "axis", "length"];
        let [at, shift, axis, length] = settings("a hinge", known, bindings(&entry.entries))?;
        let find = |name: &str| scene.find(name);
        let missing = |name: &str| wrong(format!("there is no object `{name}` in this scene"));
        let (path, side) = split(&entry.part);
        let mut index = find(&path[0]).ok_or_else(|| missing(&path[0]))?;
        let base = match (&*entry.base, find(&entry.base)) {
            ("floor", None) => None,
            ("floor", Some(_)) => {
                let message = "`floor` is also the name of an object here; rename that one";
                return Err(wrong(message.to_string()));
            }
            (name, found) => Some(found.ok_or_else(|| missing(name))?),
        };

        let at = match (at, side) {
            (Some(at), None) if path.len() == 1 && shift.is_none() => {
                self.vector("at", LENGTH, at)?
            }
            (None, Some(side)) => {
                let piece = path[1..].join("/");
                let mut spot = if piece.is_empty() {
                    Spot::on(side)
                } else {
                    index = holder(scene, index, &piece);
                    Spot::of(&piece, side)
                };
                if let Some(shift) = shift {
                    let by = work_out(shift, self.names, &self.module.library)?;
                    spot = spot.shifted(by.numbers("shift", LENGTH, shift.span)?);
                }
                let point = scene.object(index).spot(&spot);
                scene.world_point(index, point.map_err(|error| wrong(error.to_string()))?)
            }
            _ => {
                let name = &path[0];
                let message = format!(
                    "say where the hinge is: either `hinge {name}` with `at`, or a side of a \
                     piece, such as `hinge {name}.PIECE.top`, maybe with a `shift`"
                );
                return Err(wrong(message));
            }
        };
        let hinge = Hinge {
            at,
            axis: self.direction("axis", needed("axis", axis, entry.span)?)?,
            length: self.number("length", LENGTH, needed("length", length, entry.span)?)?,
        };
        (scene.hinge(index, base, hinge)).map_err(|error| wrong(error.to_string()))
    }

    fn assume(&self, scene: &mut Scene, entry: &ast::Assume) -> Result<(), Fault> {
        for material in std::iter::once(&entry.material).chain(&entry.other) {
            if self.module.library.materials.get(material).is_err() {
                let message = format!("there is no material `{material}` in the library");
                return Err(fault(entry.span, message));
            }
        }
        let name = &*entry.property;
        let pairwise = PairProperty::ALL.into_iter().find(|p| p.as_str() == name);
        let result = match (pairwise, &entry.other) {
            (Some(property), Some(other)) => {
                let kind = match property.unit() {
                    "-" => PLAIN,
                    unit => Kind { unit, name: "" },
                };
                let value = self.number(name, kind, &entry.value)?;
                scene.assume_between(&entry.material, other, property, value)
            }
            (Some(_), None) => {
                let message = format!("`{name}` belongs to two materials: `of A and B`");
                return Err(fault(entry.span, message));
            }
            (None, Some(_)) => {
                let message = format!("`{name}` belongs to one material, not to two");
                return Err(fault(entry.span, message));
            }
            (None, None) => {
                let unit = match canonical_unit_for(name) {
                    None | Some("-") => "1",
                    Some(unit) => unit,
                };
                let value = self.number(name, Kind { unit, name: "" }, &entry.value)?;
                scene.assume_of(&entry.material, name, value)
            }
        };
        result.map_err(|error| fault(entry.span, error.to_string()))
    }
}
