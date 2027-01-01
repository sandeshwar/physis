//! Objects: pieces and parts, and how they are connected.

use std::collections::BTreeMap;

use crate::{Glue, Joint, Library, Object, Piece, Shape, Side, Spot, Swivel};
use physis_syntax::Span;
use physis_syntax::ast::blocks::{self as ast, ObjectEntry};
use physis_syntax::ast::{Binding, Expr, ExprKind};

use super::value::{ANGLE, Fault, LENGTH, Names, PLAIN, Value, arguments, evaluate, fault, listed};
use super::{Module, Problem};

pub(super) struct Builder<'a> {
    module: &'a Module,
    /// Files and names of the objects that are being built.
    open: Vec<(usize, &'a str)>,
}

impl<'a> Builder<'a> {
    pub fn new(module: &'a Module) -> Self {
        let open = Vec::new();
        Self { module, open }
    }

    /// Build a declared object with its default parameters.
    pub fn default(&mut self, file: usize, declared: &'a ast::Object) -> Result<Object, Problem> {
        let given = vec![None; declared.params.len()];
        let names = self.parameters(file, declared, &given, (file, &declared.name))?;
        self.object(file, declared, &declared.name, names)
    }

    /// Give each parameter its value: what the user of the object gave, or the
    /// default. A default may use the parameters before it.
    fn parameters(
        &self,
        file: usize,
        declared: &ast::Object,
        given: &[Option<(Value, Span)>],
        user: (usize, &str),
    ) -> Result<Names, Problem> {
        let here = |fault| self.module.problem(file, &declared.name, fault);
        let mut names = Names::default();
        for (param, given) in declared.params.iter().zip(given) {
            let usual = work_out(&param.value, &names, &self.module.library).map_err(here)?;
            let value = match given {
                None => usual,
                Some((value, _)) if value.is_like(&usual) => value.clone(),
                Some((value, span)) => {
                    let message = format!(
                        "`{}` of {} is a value like {}, not {}",
                        param.name,
                        declared.name,
                        usual.describe(),
                        value.describe()
                    );
                    let (file, name) = user;
                    return Err(self.module.problem(file, name, fault(*span, message)));
                }
            };
            names.add(&param.name, value, param.span).map_err(here)?;
        }
        Ok(names)
    }

    fn object(
        &mut self,
        file: usize,
        declared: &'a ast::Object,
        name: &str,
        mut names: Names,
    ) -> Result<Object, Problem> {
        let module = self.module;
        let here = |fault| module.problem(file, &declared.name, fault);
        self.open.push((file, &declared.name));
        let mut assembly = Assembly::new(name);
        for entry in &declared.entries {
            match entry {
                ObjectEntry::Let(entry) => {
                    let value = work_out(&entry.value, &names, &module.library).map_err(here)?;
                    names.add(&entry.name, value, entry.span).map_err(here)?;
                }
                ObjectEntry::Piece(entry) => {
                    let piece = piece(entry, &names, &module.library).map_err(here)?;
                    let piece = Object::from(piece);
                    (assembly.add(&entry.name, piece, entry.span)).map_err(here)?;
                }
                ObjectEntry::Part(entry) => {
                    let part = self.part(file, &declared.name, entry, &names)?;
                    (assembly.add(&entry.name, part, entry.span)).map_err(here)?;
                }
                ObjectEntry::Connect(entry) => {
                    (assembly.connect(entry, &names, &module.library)).map_err(here)?;
                }
                ObjectEntry::Hinge(entry) => {
                    (assembly.hinge(entry, &names, &module.library)).map_err(here)?;
                }
            }
        }
        self.open.pop();
        assembly.finish(declared.span).map_err(here)
    }

    /// Build what `Object(...)` asks for in a file.
    pub fn part(
        &mut self,
        file: usize,
        user: &str,
        entry: &ast::PartDecl,
        names: &Names,
    ) -> Result<Object, Problem> {
        let module = self.module;
        let here = |fault| module.problem(file, user, fault);
        let Some((home, declared)) = module.find(file, &entry.object) else {
            let message = format!(
                "there is no object `{}` in this file or its imports",
                entry.object
            );
            return Err(here(fault(entry.span, message)));
        };
        if self.open.contains(&(home, &declared.name)) {
            let message = format!("`{}` would contain itself", declared.name);
            return Err(here(fault(entry.span, message)));
        }

        let params: Vec<&str> = declared.params.iter().map(|p| &*p.name).collect();
        let args = arguments(&entry.object, &params, &entry.args, entry.span).map_err(here)?;
        let mut given = Vec::new();
        for arg in args {
            given.push(match arg {
                Some(arg) => {
                    let value = work_out(arg, names, &module.library).map_err(here)?;
                    Some((value, arg.span))
                }
                None => None,
            });
        }
        let values = self.parameters(home, declared, &given, (file, user))?;
        let built = self.object(home, declared, &entry.name, values);
        built.map_err(|mut problem| {
            let place = module.files[file].place(entry.span);
            problem.message += &format!(" (building `{}` at {place})", entry.name);
            problem
        })
    }
}

pub(super) fn work_out(expr: &Expr, names: &Names, library: &Library) -> Result<Value, Fault> {
    evaluate(expr, names, &|id| library.materials.get(id).is_ok())
}

/// Sort settings into the order of the known names.
pub(super) fn settings<'a, const N: usize>(
    of: &str,
    known: [&str; N],
    entries: impl Iterator<Item = (&'a str, &'a Expr, Span)>,
) -> Result<[Option<&'a Expr>; N], Fault> {
    let mut found = [None; N];
    for (name, value, span) in entries {
        let Some(index) = known.iter().position(|k| *k == name) else {
            let message = format!("{of} has no setting `{name}`{}", listed(&known));
            return Err(fault(span, message));
        };
        if found[index].replace(value).is_some() {
            return Err(fault(span, format!("`{name}` is given twice")));
        }
    }
    Ok(found)
}

pub(super) fn bindings(entries: &[Binding]) -> impl Iterator<Item = (&str, &Expr, Span)> {
    entries.iter().map(|b| (&*b.name, &b.value, b.span))
}

pub(super) fn needed<'a>(
    what: &str,
    value: Option<&'a Expr>,
    span: Span,
) -> Result<&'a Expr, Fault> {
    value.ok_or_else(|| fault(span, format!("`{what}` is missing")))
}

/// Move a spot, if the file says by how much.
fn shifted(
    spot: Spot,
    what: &str,
    by: Option<&Expr>,
    names: &Names,
    library: &Library,
) -> Result<Spot, Fault> {
    let Some(by) = by else {
        return Ok(spot);
    };
    let value = work_out(by, names, library)?;
    Ok(spot.shifted(value.numbers(what, LENGTH, by.span)?))
}

/// An angle, or zero if none is given.
fn angle(what: &str, value: Option<&Expr>, names: &Names, library: &Library) -> Result<f64, Fault> {
    match value {
        Some(value) => work_out(value, names, library)?.number(what, ANGLE, value.span),
        None => Ok(0.0),
    }
}

fn piece(entry: &ast::PieceDecl, names: &Names, library: &Library) -> Result<Piece, Fault> {
    let known = ["shape", "material"];
    let [form, material] = settings("a piece", known, bindings(&entry.entries))?;
    let form = shape(needed("shape", form, entry.span)?, names, library)?;
    let material = needed("material", material, entry.span)?;
    let id = work_out(material, names, library)?;
    let id = id.word("material", material.span)?;
    Piece::new(form, id, library).map_err(|error| fault(entry.span, error.to_string()))
}

fn shape(expr: &Expr, names: &Names, library: &Library) -> Result<Shape, Fault> {
    const EXPECTED: &str = "a shape is `sphere(radius)`, `cylinder(radius, height)`, \
                            `tube(radius, height, wall)` or `box(x, y, z)`";
    let ExprKind::Call { callee, args } = &expr.kind else {
        return Err(fault(expr.span, EXPECTED));
    };
    let kind = match &callee.kind {
        ExprKind::Ident(kind) => &**kind,
        _ => "",
    };
    let sizes: &[&str] = match kind {
        "sphere" => &["radius"],
        "cylinder" => &["radius", "height"],
        "tube" => &["radius", "height", "wall"],
        "box" => &["x", "y", "z"],
        _ => return Err(fault(expr.span, EXPECTED)),
    };
    let mut lengths = Vec::new();
    for (name, value) in sizes.iter().zip(arguments(kind, sizes, args, expr.span)?) {
        let value = needed(name, value, expr.span)?;
        lengths.push(work_out(value, names, library)?.number(name, LENGTH, value.span)?);
    }
    Ok(match (kind, &lengths[..]) {
        ("sphere", &[radius]) => Shape::Sphere { radius },
        ("cylinder", &[radius, height]) => Shape::Cylinder { radius, height },
        ("tube", &[radius, height, wall]) => Shape::Tube {
            radius,
            height,
            wall,
        },
        ("box", &[x, y, z]) => Shape::Box { size: [x, y, z] },
        _ => return Err(fault(expr.span, EXPECTED)),
    })
}

/// An object while it is put together. The first piece is where it starts, and
/// everything else must be connected to what is there.
struct Assembly<'a> {
    name: &'a str,
    object: Option<Object>,
    /// Parts that are not connected yet.
    loose: BTreeMap<String, (Object, Span)>,
    /// All parts, and how many pieces each one has.
    parts: BTreeMap<String, usize>,
}

impl<'a> Assembly<'a> {
    fn new(name: &'a str) -> Self {
        Self {
            name,
            object: None,
            loose: BTreeMap::new(),
            parts: BTreeMap::new(),
        }
    }

    fn add(&mut self, name: &str, part: Object, span: Span) -> Result<(), Fault> {
        let count = part.pieces().count();
        if self.parts.insert(name.to_string(), count).is_some() {
            return Err(fault(span, format!("there already is a part `{name}`")));
        }
        if self.object.is_none() {
            self.object = Some(Object::new(self.name, name, part));
        } else {
            self.loose.insert(name.to_string(), (part, span));
        }
        Ok(())
    }

    fn connect(
        &mut self,
        entry: &ast::Connect,
        names: &Names,
        library: &Library,
    ) -> Result<(), Fault> {
        let wrong = |message: String| fault(entry.span, message);
        let [glue, thickness, shift, turn] = settings(
            "a connection",
            ["glue", "thickness", "shift", "turn"],
            bindings(&entry.entries),
        )?;

        let (base, part, block) = self.ends(entry)?;
        let glue = needed("glue", glue, entry.span)?;
        let thickness = needed("thickness", thickness, entry.span)?;
        let material = work_out(glue, names, library)?;
        let glue = Glue {
            material: material.word("glue", glue.span)?.to_string(),
            thickness: work_out(thickness, names, library)?.number(
                "thickness",
                LENGTH,
                thickness.span,
            )?,
        };
        let base = shifted(base, "shift", shift, names, library)?;
        let joint = Joint::new(base, part, glue).turned(angle("turn", turn, names, library)?);
        let Some(object) = &mut self.object else {
            return Err(wrong("there is nothing to connect to yet".to_string()));
        };
        (object.glue(&entry.part[0], block, &joint, library))
            .map_err(|error| wrong(error.to_string()))
    }

    fn hinge(
        &mut self,
        entry: &ast::Connect,
        names: &Names,
        library: &Library,
    ) -> Result<(), Fault> {
        let wrong = |message: String| fault(entry.span, message);
        let [gap, axis, length, shift, part_shift, turn, open] = settings(
            "a hinge in an object",
            [
                "gap",
                "axis",
                "length",
                "shift",
                "part_shift",
                "turn",
                "open",
            ],
            bindings(&entry.entries),
        )?;
        let (base, part, block) = self.ends(entry)?;
        let size = |what, value| -> Result<f64, Fault> {
            let value = needed(what, value, entry.span)?;
            work_out(value, names, library)?.number(what, LENGTH, value.span)
        };
        let axis = needed("axis", axis, entry.span)?;
        let swivel = Swivel {
            base: shifted(base, "shift", shift, names, library)?,
            part: shifted(part, "part_shift", part_shift, names, library)?,
            gap: size("gap", gap)?,
            turn: angle("turn", turn, names, library)?,
            axis: work_out(axis, names, library)?.numbers("axis", PLAIN, axis.span)?,
            length: size("length", length)?,
            open: angle("open", open, names, library)?,
        };
        let Some(object) = &mut self.object else {
            return Err(wrong("there is nothing to hang it on yet".to_string()));
        };
        (object.hang(&entry.part[0], block, &swivel)).map_err(|error| wrong(error.to_string()))
    }

    /// Where the base and the new part meet, and the part, which is no longer
    /// loose.
    fn ends(&mut self, entry: &ast::Connect) -> Result<(Spot, Spot, Object), Fault> {
        let wrong = |message: String| fault(entry.span, message);
        let (base, side) = split(&entry.base);
        let side = side.ok_or_else(|| {
            let base = entry.base.join(".");
            wrong(format!("say to which side, for example `{base}.top`"))
        })?;
        let (part, part_side) = split(&entry.part);
        for path in [base, part] {
            self.check_path(path).map_err(wrong)?;
        }
        if self.loose.contains_key(&base[0]) {
            let message = format!(
                "`{}` is not connected yet; connect it before this, or name it second",
                base[0]
            );
            return Err(wrong(message));
        }
        let Some((block, _)) = self.loose.remove(&part[0]) else {
            let message = format!(
                "`{}` is already in place; the part that is added comes first, and rings are not possible",
                part[0]
            );
            return Err(wrong(message));
        };

        let part_side = part_side.unwrap_or(opposite(side));
        let spot = match &part[1..] {
            [] => Spot::on(part_side),
            inner => Spot::of(&inner.join("/"), part_side),
        };
        Ok((Spot::of(&base.join("/"), side), spot, block))
    }

    /// Whether a path names one piece of a part.
    fn check_path(&self, path: &[String]) -> Result<(), String> {
        let name = &path[0];
        let Some(&count) = self.parts.get(name) else {
            return Err(format!("there is no part `{name}` above this line"));
        };
        let built = match (&self.object, self.loose.get(name)) {
            (_, Some((part, _))) => Some((part, "")),
            (Some(object), None) => Some((object, &**name)),
            (None, None) => None,
        };
        let Some((block, prefix)) = built else {
            return Ok(());
        };
        let inner: Vec<String> = (block.pieces())
            .filter_map(|(piece, _)| match prefix {
                "" => Some(piece.to_string()),
                _ => Some(piece.strip_prefix(prefix)?.strip_prefix('/')?.to_string()),
            })
            .collect();
        let rest = path[1..].join("/");
        if count == 1 && rest.is_empty() || count > 1 && inner.contains(&rest) {
            return Ok(());
        }
        if count == 1 {
            return Err(format!("`{name}` is a single piece without `{rest}`"));
        }
        let inner: Vec<String> = (inner.iter())
            .map(|piece| format!("`{name}.{}`", piece.replace('/', ".")))
            .collect();
        Err(format!("name one piece of `{name}`: {}", inner.join(", ")))
    }

    fn finish(self, span: Span) -> Result<Object, Fault> {
        if let Some((name, (_, span))) = self.loose.first_key_value() {
            let message = format!("`{name}` is not connected to the rest");
            return Err(fault(*span, message));
        }
        self.object
            .ok_or_else(|| fault(span, "an object needs at least one piece"))
    }
}

/// Take the side off the end of a path. A single name is always a part.
pub(super) fn split(path: &[String]) -> (&[String], Option<Side>) {
    if let [front @ .., last] = path
        && !front.is_empty()
    {
        let side = match &**last {
            "top" => Some(Side::Top),
            "bottom" => Some(Side::Bottom),
            "right" => Some(Side::Right),
            "left" => Some(Side::Left),
            "back" => Some(Side::Back),
            "front" => Some(Side::Front),
            _ => None,
        };
        if side.is_some() {
            return (front, side);
        }
    }
    (path, None)
}

fn opposite(side: Side) -> Side {
    match side {
        Side::Top => Side::Bottom,
        Side::Bottom => Side::Top,
        Side::Right => Side::Left,
        Side::Left => Side::Right,
        Side::Back => Side::Front,
        Side::Front => Side::Back,
    }
}
