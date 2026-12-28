//! Validate a standalone experiment and reduce constant expressions to SI.
//! No files or devices are opened during checking or compilation.

use super::{CheckDiagnostic, DiagnosticKind};
use physis_core::{Quantity, Unit, parse_unit};
use physis_syntax::{
    Span,
    ast::{BinOp, Experiment, Expr, ExprKind, UnaryOp},
};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Number(f64),
    Tuple(Vec<f64>),
    Flag(bool),
    File(String),
}

/// Ordered parameters preserve the order of bodies and their mesh attributes.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub model: String,
    pub parameters: Vec<(String, Value)>,
}

#[derive(Clone, Copy)]
enum Kind {
    Scalar(&'static str),
    Vector(&'static [&'static str]),
    Integer(u32, u32),
    Boolean,
    Path,
}

fn kind(model: &str, name: &str) -> Option<Kind> {
    use Kind::*;
    Some(match (model, name) {
        ("mesh", "file") | ("collide" | "optics", "mesh") => Path,
        ("exchange", "left" | "right") => Path,
        ("exchange", "overlap") => Boolean,
        ("exchange", "grid" | "left_grid" | "right_grid") => Integer(1, 16384),
        ("exchange", "frames") => Integer(1, 10000),
        ("exchange", "duration") => Scalar("s"),
        ("exchange", "left_capacity" | "right_capacity") => Scalar("J/(m³*K)"),
        ("exchange", "conductance") => Scalar("W/(m³*K)"),
        ("electrothermal", "grid") => Integer(2, 64),
        ("electrothermal", "volume") => Boolean,
        ("electrothermal", "temperature" | "hotspot") => Scalar("K"),
        ("electrothermal", "conductivity") => Scalar("A/(V*m)"),
        ("electrothermal", "coefficient") => Scalar("1/K"),
        ("electrothermal", "thermal") => Scalar("W/(m*K)"),
        ("electrothermal", "capacity") => Scalar("J/(m³*K)"),
        ("electrothermal", "length") => Scalar("m"),
        ("mesh", "grid") => Integer(1, 256),
        ("mesh", "scale") => Scalar("1"),
        ("collide", "sphere") => Vector(&["m", "m", "m", "m", "kg", "m/s", "m/s", "m/s"]),
        ("collide", "box") => Vector(&["m", "m", "m", "m", "m", "m", "kg", "m/s", "m/s", "m/s"]),
        ("collide", "fracture") => Vector(&["1", "1", "1", "1", "m", "N*s"]),
        ("collide", "slider") => Vector(&["1", "1", "1", "1", "1", "m", "m"]),
        ("collide", "link") => Vector(&["1", "1", "m", "N*s"]),
        ("collide", "auto_inertia") => Boolean,
        ("collide", "mesh_mass") => Scalar("kg"),
        ("collide", "mesh_inertia") => Scalar("kg*m²"),
        ("collide", "mesh_position") | ("optics", "origin") => Vector(&["m"; 3]),
        ("collide", "mesh_velocity") => Vector(&["m/s"; 3]),
        ("collide", "mesh_orientation") => Vector(&["1"; 4]),
        ("collide", "mesh_tensor") => Vector(&["kg*m²"; 6]),
        ("frame", "node") => Vector(&["m", "m", "m", "1", "1", "1", "1", "1", "1"]),
        ("frame", "beam") => Vector(&["1", "1", "m²", "m⁴", "m⁴", "m⁴", "1", "1", "1"]),
        ("frame", "load") => Vector(&["1", "N", "N", "N", "N*m", "N*m", "N*m"]),
        ("frame", "shear") => Scalar("Pa"),
        ("frame", "max_factor") => Scalar("1"),
        ("truss", "node") => Vector(&["m", "m", "m", "1", "1", "1", "kg"]),
        ("truss", "bar") => Vector(&["1", "1", "m²"]),
        ("truss", "pulse") => Vector(&["1", "N", "N", "N", "s", "s"]),
        ("truss", "density") => Scalar("kg/m³"),
        ("truss" | "frame", "young") => Scalar("Pa"),
        ("truss", "gravity") => Scalar("m/s²"),
        ("truss", "plastic") => Vector(&["Pa", "Pa"]),
        ("truss", "softening") => Vector(&["1", "m"]),
        ("truss", "fatigue") => Vector(&["Pa", "1", "1"]),
        ("truss", "duration" | "max_dt") => Scalar("s"),
        ("truss", "frames") => Integer(1, 10000),
        ("flood", "grid") => Integer(8, 1024),
        ("flood", "volume") => Boolean,
        ("flood", "upstream" | "downstream" | "island") => Scalar("m"),
        ("flood", "duration") => Scalar("s"),
        ("flood", "frames") => Integer(1, 10000),
        ("splash", "air_density") => Scalar("kg/m³"),
        ("splash", "surface_tension") => Scalar("N/m"),
        ("splash", "contact_angle") => Scalar("rad"),
        ("weather", "profile") => Path,
        ("weather", "ice") => Boolean,
        ("weather", "temperature") => Scalar("K"),
        ("weather", "snow_speed") => Scalar("m/s"),
        ("weather", "sky_temperature") => Scalar("K"),
        ("weather", "sunlight") => Scalar("W/m²"),
        ("weather", "albedo") => Scalar("1"),
        ("blast", "conductivity") => Scalar("W/(m*K)"),
        ("blast", "intermediate_time") => Scalar("s"),
        ("blast", "separated") => Boolean,
        ("blast", "species_diffusion") => Scalar("m²/s"),
        ("blast", "absorption") => Scalar("1/m"),
        ("blast", "background") => Scalar("K"),
        ("collide", "mesh_spin") => Vector(&["rad/s"; 3]),
        ("collide", "floor") => Scalar("m"),
        ("collide", "restitution" | "friction") => Scalar("1"),
        ("collide" | "splash", "gravity") => Scalar("m/s²"),
        ("blast", "smagorinsky") => Scalar("1"),
        ("splash" | "blast", "viscosity") => Scalar("m²/s"),
        ("collide" | "splash" | "blast" | "weather" | "electrothermal", "duration") => Scalar("s"),
        ("collide", "frames") => Integer(1, 100000),
        ("splash" | "weather" | "blast" | "electrothermal", "frames") => Integer(1, 10000),
        ("weather", "grid") => Integer(4, 512),
        ("weather", "dry" | "volume" | "warm_rain") => Boolean,
        ("weather", "humidity") => Scalar("1"),
        ("weather", "lapse_rate") => Scalar("K/m"),
        ("weather", "surface_heat" | "surface_latent") => Scalar("W/m²"),
        ("weather", "mixing") => Scalar("m²/s"),
        ("weather", "mixing_length") => Scalar("m"),
        ("weather", "wind") => Scalar("m/s"),
        ("weather", "rain_evaporation") => Scalar("s"),
        ("blast", "grid") => Integer(8, 128),
        ("blast", "ratio" | "fuel" | "oxidizer") => Scalar("1"),
        ("blast", "combustion" | "finite_rate" | "muscl") => Boolean,
        ("plates", "grid") => Integer(3, 97),
        ("plates" | "electrothermal", "volts") => Scalar("V"),
        ("plates", "gap") => Scalar("m"),
        ("plates", "charge") => Scalar("C/m³"),
        ("plates", "permittivity") => Scalar("1"),
        ("acoustics", "grid") => Integer(16, 1024),
        ("acoustics", "volume" | "optical" | "clear") => Boolean,
        ("acoustics", "speed") => Scalar("m/s"),
        ("acoustics", "length") => Scalar("m"),
        ("acoustics", "stride" | "steps") => Integer(1, 100000),
        ("wave", "grid") => Integer(16, 8192),
        ("wave", "steps") => Integer(1, 100000),
        ("wave" | "optics", "index") | ("optics", "ambient") => Scalar("1"),
        ("optics", "mirror") => Boolean,
        ("optics", "direction") => Vector(&["1"; 3]),
        ("optics", "hits") => Integer(1, 10000),
        _ => return None,
    })
}

fn constant(e: &Expr) -> Result<Quantity, String> {
    let q = match &e.kind {
        ExprKind::Number(n) => Quantity::new(
            n.replace('_', "").parse().map_err(|_| "invalid number")?,
            Unit::dimensionless(),
        ),
        ExprKind::Quantity { value, unit } => {
            let scale = constant(value)?;
            scale
                .mul(&Quantity::new(
                    1.,
                    parse_unit(&unit.text).map_err(|e| e.to_string())?,
                ))
                .map_err(|e| e.to_string())?
        }
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => constant(expr)?,
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => {
            let x = constant(expr)?;
            Quantity::new(-x.value(), x.unit().clone())
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let l = constant(lhs)?;
            let r = constant(rhs)?;
            match op {
                BinOp::Add => l.add(&r),
                BinOp::Sub => l.sub(&r),
                BinOp::Mul => l.mul(&r),
                BinOp::Div if r.value() != 0. => l.div(&r),
                BinOp::Div => return Err("division by zero".into()),
                _ => return Err("use +, -, * or / in an experiment constant".into()),
            }
            .map_err(|e| e.to_string())?
        }
        _ => return Err("expected a numeric constant".into()),
    };
    if !q.value().is_finite() || !q.unit().scale().is_normal() {
        return Err("non-finite or out-of-range constant".into());
    }
    Ok(q)
}

fn scalar(e: &Expr, unit: &str) -> Result<f64, String> {
    let quantity = constant(e)?;
    let expected = parse_unit(unit).map_err(|e| e.to_string())?;
    let value = quantity
        .to_unit(&expected)
        .map_err(|_| format!("expected <{unit}>, found <{}>", quantity.unit().symbol()))?
        .value();
    if !value.is_finite() {
        return Err("value out of range after unit conversion".into());
    }
    Ok(value)
}

fn parameter(model: &str, name: &str, e: &Expr, spec: Kind) -> Result<Value, String> {
    Ok(match spec {
        Kind::Path => match &e.kind {
            ExprKind::String(p) if !p.trim().is_empty() && !p.contains('\0') => {
                Value::File(p.clone())
            }
            _ => return Err("expected a nonempty literal file path".into()),
        },
        Kind::Boolean => match e.kind {
            ExprKind::Bool(b) => Value::Flag(b),
            _ => return Err("expected true or false".into()),
        },
        Kind::Integer(lo, hi) => {
            let n = scalar(e, "1")?;
            if n.fract() != 0. || n < lo as f64 || n > hi as f64 {
                return Err(format!("expected an integer in {lo}..={hi}"));
            }
            Value::Number(n)
        }
        Kind::Scalar(u) => {
            let x = scalar(e, u)?;
            let problem = match name {
                "contact_angle" if !(0.0..=std::f64::consts::PI).contains(&x) => {
                    Some("must be between 0 and π radians")
                }
                "sky_temperature" if !(0.0..=330.).contains(&x) => Some("must be in 0..=330 K"),
                "temperature" if model == "weather" && !(255.0..=310.).contains(&x) => {
                    Some("must be in 255..=310 K")
                }
                "conductivity" if model == "electrothermal" && x <= 0. => Some("must be positive"),
                "density" | "young" | "shear" | "max_factor" | "max_dt" | "intermediate_time"
                | "scale" | "left_capacity" | "right_capacity" | "speed" | "gap" | "duration"
                | "permittivity" | "ambient" | "temperature" | "capacity" | "length"
                    if x <= 0. =>
                {
                    Some("must be positive")
                }
                "conductance" | "mesh_mass" | "mesh_inertia" | "rain_evaporation" | "viscosity"
                | "friction" | "gravity" | "thermal" | "conductivity" | "hotspot"
                | "background" | "surface_tension" | "air_density" | "snow_speed" | "sunlight"
                | "species_diffusion" | "absorption" | "surface_latent" | "mixing"
                | "mixing_length" | "upstream" | "downstream" | "island"
                    if x < 0. =>
                {
                    Some("cannot be negative")
                }
                "lapse_rate" if !(-0.01..=0.015).contains(&x) => {
                    Some("must be in -0.01..=0.015 K/m")
                }
                "restitution" | "albedo" | "smagorinsky" | "fuel" | "oxidizer" | "humidity"
                    if !(0.0..=1.).contains(&x) =>
                {
                    Some("must be between 0 and 1")
                }
                "index" if model == "wave" && x < 1. => Some("must be at least 1"),
                "index" if x <= 0. => Some("must be positive"),
                "ratio" if x <= 1. => Some("must exceed 1"),
                _ => None,
            };
            if let Some(message) = problem {
                return Err(message.into());
            }
            Value::Number(x)
        }
        Kind::Vector(units) => {
            let (tuple, common) = match &e.kind {
                ExprKind::Quantity { value, unit } => (&value.kind, Some(&unit.text)),
                _ => (&e.kind, None),
            };
            let ExprKind::Tuple(xs) = tuple else {
                return Err("expected a tuple".into());
            };
            if xs.len() != units.len() {
                return Err(format!("expected {} components", units.len()));
            }
            let mut values = Vec::new();
            for (x, unit) in xs.iter().zip(units) {
                let value = if let Some(common) = common {
                    let unit_value = parse_unit(common).map_err(|e| e.to_string())?;
                    Quantity::new(scalar(x, "1")?, unit_value)
                        .to_unit(&parse_unit(unit).map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?
                        .value()
                } else {
                    scalar(x, unit)?
                };
                if !value.is_finite() {
                    return Err("non-finite vector component".into());
                }
                values.push(value);
            }
            if model == "frame" {
                let id = |v: f64| v >= 0. && v.fract() == 0.;
                let v = &values;
                let bad = match name {
                    "node" => v[3..].iter().any(|&x| x != 0. && x != 1.),
                    "beam" => {
                        !id(v[0])
                            || !id(v[1])
                            || v[0] == v[1]
                            || v[2..6].iter().any(|&x| x <= 0.)
                            || v[6..].iter().all(|&x| x == 0.)
                    }
                    "load" => !id(v[0]),
                    _ => false,
                };
                if bad {
                    return Err(format!("invalid {name} values for frame"));
                }
            }
            if model == "truss" {
                let v = &values;
                let bad = match name {
                    "node" => v[3..6].iter().any(|&x| x != 0. && x != 1.) || v[6] < 0.,
                    "bar" => {
                        v[..2].iter().any(|&x| x < 0. || x.fract() != 0.)
                            || v[0] == v[1]
                            || v[2] <= 0.
                    }
                    "pulse" => v[0] < 0. || v[0].fract() != 0. || v[4] < 0. || v[5] <= v[4],
                    "plastic" => v[0] <= 0. || v[1] < 0.,
                    "softening" => v[0] < 0. || v[1] <= 0.,
                    "fatigue" => v.iter().any(|x| *x <= 0.),
                    _ => false,
                };
                if bad {
                    return Err(format!("invalid {name} values for truss"));
                }
            }
            if name == "mesh_tensor" && values.iter().any(|v| *v != 0.) {
                let [x, y, z] = [values[0], values[1], values[2]];
                if x.min(y).min(z) <= 0. || x > y + z || y > x + z || z > x + y {
                    return Err("mesh inertia needs positive diagonal moments satisfying the triangle inequalities".into());
                }
            }
            if name == "fracture"
                && (values[0] < 0.
                    || values[0].fract() != 0.
                    || values[1..4].iter().all(|&x| x == 0.)
                    || values[5] <= 0.)
            {
                return Err("expected integer body ID, nonzero plane normal, signed distance and positive break impulse".into());
            }
            if name == "mesh_orientation"
                && (values.iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-12
            {
                return Err("expected a unit quaternion in w,x,y,z order".into());
            }
            if name == "slider"
                && (values[0] == values[1]
                    || values[..2].iter().any(|x| x.fract() != 0. || *x < 0.)
                    || values[2..5].iter().all(|&x| x == 0.)
                    || values[5] > 0.
                    || values[6] < 0.
                    || values[5] >= values[6])
            {
                return Err("expected distinct integer body IDs, a nonzero axis and increasing travel limits containing zero".into());
            }
            if name == "link"
                && (values[0] == values[1]
                    || values[..2].iter().any(|x| x.fract() != 0. || *x < 0.)
                    || values[2] <= 0.
                    || values[3] < 0.)
            {
                return Err("expected two distinct nonnegative integer IDs, positive length and nonnegative break impulse".into());
            }
            if name == "direction" && values.iter().all(|x| *x == 0.) {
                return Err("direction cannot be zero".into());
            }
            if matches!(name, "sphere" | "box") {
                let mass = values.len() - 4;
                if values[3..mass].iter().any(|&x| x <= 0.) || values[mass] < 0. {
                    return Err("sizes must be positive and mass must be nonnegative".into());
                }
                if values[mass] == 0. && values[mass + 1..].iter().any(|&v| v != 0.) {
                    return Err("a fixed body cannot move".into());
                }
            }
            Value::Tuple(values)
        }
    })
}

impl Plan {
    fn enabled(&self, key: &str) -> bool {
        self.parameters
            .iter()
            .any(|(k, v)| k == key && *v == Value::Flag(true))
    }

    /// Apply a command-line override with the same range checks as source.
    pub fn override_count(&mut self, key: &str, count: usize) -> Result<(), String> {
        let Some(Kind::Integer(lo, hi)) = kind(&self.model, key) else {
            return Err(format!("--{key} does not apply to {}", self.model));
        };
        if count < lo as usize || count > hi as usize {
            return Err(format!("--{key} must be in {lo}..={hi}"));
        }
        let mut updated = self.clone();
        updated.parameters.retain(|(k, _)| k != key);
        updated
            .parameters
            .push((key.into(), Value::Number(count as f64)));
        updated.validate()?;
        *self = updated;
        Ok(())
    }

    fn validate(&self) -> Result<(), String> {
        let count = |key: &str| {
            self.parameters
                .iter()
                .filter(|(name, _)| name == key)
                .count()
        };
        if self.model == "exchange" {
            if !self.enabled("overlap") && (count("left_grid") + count("right_grid") > 0) {
                return Err("per-side grids require overlap: true".into());
            }
            for name in [
                "left",
                "right",
                "left_capacity",
                "right_capacity",
                "conductance",
                "duration",
            ] {
                if count(name) == 0 {
                    return Err(format!("exchange requires {name}"));
                }
            }
        }
        if self.model == "frame" {
            let n = count("node");
            if n < 2 || count("beam") == 0 || count("load") == 0 {
                return Err("frame requires at least two nodes, one beam and one load".into());
            }
            for (name, value) in &self.parameters {
                if let Value::Tuple(ids) = value {
                    let end = match name.as_str() {
                        "beam" => 2,
                        "load" => 1,
                        _ => continue,
                    };
                    if ids[..end].iter().any(|&i| i >= n as f64) {
                        return Err(format!("{name} refers to a node outside this frame"));
                    }
                }
            }
        }
        if self.model == "truss" {
            let n = count("node");
            if n < 2 || count("bar") == 0 {
                return Err("truss requires at least two nodes and one bar".into());
            }
            if count("softening") > 0 && count("plastic") == 0 {
                return Err("softening requires plastic".into());
            }
            for (name, value) in &self.parameters {
                if let Value::Tuple(ids) = value {
                    let end = match name.as_str() {
                        "bar" => 2,
                        "pulse" => 1,
                        _ => continue,
                    };
                    if ids[..end].iter().any(|&i| i >= n as f64) {
                        return Err(format!("{name} refers to a node outside this truss"));
                    }
                }
            }
        }
        if self.model == "mesh" && count("file") == 0 {
            return Err("mesh requires a file".into());
        }
        if self.enabled("mirror") && (count("mesh") == 0 || count("index") != 0) {
            return Err("mirror requires a mesh and excludes index".into());
        }
        let number = |key: &str| {
            self.parameters.iter().find_map(|(k, v)| match v {
                Value::Number(x) if k == key => Some(*x),
                _ => None,
            })
        };
        if self.enabled("optical") && (self.enabled("volume") || count("speed") > 0) {
            return Err("optical diffraction is 2D with a fixed vacuum light speed".into());
        }
        if self.model == "acoustics"
            && self.enabled("volume")
            && number("grid").is_some_and(|x| x > 128.)
        {
            return Err("3D acoustics requires grid <= 128".into());
        }
        if self.model == "weather"
            && count("profile") > 0
            && (self.enabled("dry")
                || ["temperature", "lapse_rate", "humidity"]
                    .iter()
                    .any(|key| count(key) > 0))
        {
            return Err("a weather profile replaces temperature, lapse_rate and humidity and cannot combine with dry".into());
        }
        if self.enabled("dry") && number("surface_latent").unwrap_or(0.) > 0. {
            return Err("dry weather cannot supply water through surface_latent".into());
        }
        if count("intermediate_time") > 0 && !self.enabled("finite_rate") {
            return Err("intermediate_time requires finite_rate".into());
        }
        if self.enabled("separated") && !self.enabled("finite_rate") {
            return Err("separated requires finite_rate".into());
        }
        if number("species_diffusion").unwrap_or(0.) > 0.
            && !self.enabled("combustion")
            && !self.enabled("finite_rate")
        {
            return Err("species diffusion requires reacting gas".into());
        }
        if self.enabled("finite_rate") {
            if self.enabled("combustion") {
                return Err("select only one of finite_rate and combustion".into());
            }
            if !self.enabled("separated")
                && number("fuel").unwrap_or(0.4) + number("oxidizer").unwrap_or(0.4) > 1.
            {
                return Err("fuel and oxidizer mass fractions must sum to at most 1".into());
            }
        } else if count("fuel") + count("oxidizer") > 0 {
            return Err("fuel and oxidizer require finite_rate".into());
        }
        if self.model == "weather"
            && self.enabled("volume")
            && self
                .parameters
                .iter()
                .any(|(k, v)| k == "grid" && matches!(v,Value::Number(n) if *n>64.))
        {
            return Err("3D weather supports 4..=64 cells per axis".into());
        }
        if self.model == "collide" {
            let bodies = count("box") + count("sphere") + count("mesh") + count("floor");
            for (k, v) in &self.parameters {
                if matches!(k.as_str(), "slider" | "link")
                    && let Value::Tuple(p) = v
                    && p[..2].iter().any(|&x| x >= bodies as f64)
                {
                    return Err(format!("{k} refers to a body outside this scene"));
                }
            }
            for k in [
                "mesh_mass",
                "mesh_inertia",
                "mesh_position",
                "mesh_velocity",
                "mesh_tensor",
                "mesh_spin",
                "mesh_orientation",
            ] {
                if count(k) != 0 && count(k) != count("mesh") {
                    return Err(format!("supply one {k} per mesh or omit it"));
                }
            }
            let flags = |key: &str| {
                self.parameters
                    .iter()
                    .filter(|(k, _)| k == key)
                    .map(|(_, v)| match v {
                        Value::Number(x) => *x != 0.,
                        Value::Tuple(xs) => xs.iter().any(|x| *x != 0.),
                        _ => false,
                    })
                    .collect::<Vec<_>>()
            };
            let mass = flags("mesh_mass");
            let inertia = flags("mesh_inertia");
            let tensor = flags("mesh_tensor");
            let auto = self.enabled("auto_inertia");
            if auto && (!mass.contains(&true) || !inertia.is_empty() || !tensor.is_empty()) {
                return Err(
                    "automatic inertia requires a positive mesh mass and no manual inertia".into(),
                );
            }
            for (key, value) in &self.parameters {
                if key == "fracture"
                    && let Value::Tuple(p) = value
                {
                    let first_mesh = bodies - count("mesh");
                    let id = p[0] as usize;
                    if !auto || id < first_mesh || mass.get(id - first_mesh) != Some(&true) {
                        return Err(
                            "fracture requires a positive-mass mesh body ID and auto_inertia"
                                .into(),
                        );
                    }
                    if self.parameters.iter().any(|(k, v)| {
                        matches!(k.as_str(), "link" | "slider")
                            && matches!(v, Value::Tuple(xs) if xs[..2].contains(&p[0]))
                    }) {
                        return Err("fracture target cannot have an attached link or slider".into());
                    }
                }
            }
            let spin = flags("mesh_spin");
            let velocity = flags("mesh_velocity");
            for i in 0..count("mesh") {
                let moving = mass.get(i) == Some(&true);
                if inertia.get(i) == Some(&true) && tensor.get(i) == Some(&true) {
                    return Err(format!(
                        "mesh {} cannot have both a tensor and scalar inertia",
                        i + 1
                    ));
                }
                let rotational = (auto && moving)
                    || inertia.get(i) == Some(&true)
                    || tensor.get(i) == Some(&true);
                if !moving && (rotational || velocity.get(i) == Some(&true)) {
                    return Err(format!(
                        "mesh {} needs positive mass for motion or inertia",
                        i + 1
                    ));
                }
                if !rotational && spin.get(i) == Some(&true) {
                    return Err(format!("mesh {} needs positive inertia for spin", i + 1));
                }
            }
        }
        Ok(())
    }
}

/// Check every entry, retaining original error spans for the CLI and editor.
pub fn compile(source: &Experiment) -> Result<Plan, Vec<CheckDiagnostic>> {
    let model = &source.model;
    let error = |span: Span, detail: String| {
        let mut d = CheckDiagnostic::error(
            model,
            DiagnosticKind::Experiment {
                detail: detail.clone(),
            },
            detail,
        );
        d.fill_span(span);
        d
    };
    if !matches!(
        model.as_str(),
        "mesh"
            | "collide"
            | "splash"
            | "flood"
            | "truss"
            | "frame"
            | "weather"
            | "blast"
            | "wave"
            | "plates"
            | "optics"
            | "electrothermal"
            | "acoustics"
            | "exchange"
    ) {
        return Err(vec![error(
            source.span,
            format!("unknown experiment `{model}`"),
        )]);
    }
    let mut plan = Plan {
        model: model.clone(),
        parameters: vec![],
    };
    let mut seen = std::collections::HashSet::new();
    let mut errors = Vec::new();
    for entry in &source.entries {
        let name = entry.name.as_str();
        let Some(spec) = kind(model, name) else {
            errors.push(error(entry.span, format!("unknown parameter `{name}`")));
            continue;
        };
        let repeatable = match model.as_str() {
            "frame" => matches!(name, "node" | "beam" | "load"),
            "truss" => matches!(name, "node" | "bar" | "pulse"),
            "collide" => {
                matches!(name, "box" | "sphere" | "mesh" | "link" | "slider")
                    || name.starts_with("mesh_")
            }
            _ => false,
        };
        if !repeatable && !seen.insert(name) {
            errors.push(error(entry.span, format!("duplicate parameter `{name}`")));
            continue;
        }
        match parameter(model, name, &entry.value, spec) {
            Ok(v) => plan.parameters.push((name.into(), v)),
            Err(reason) => errors.push(error(entry.value.span, format!("`{name}` {reason}"))),
        }
    }
    if errors.is_empty()
        && let Err(reason) = plan.validate()
    {
        errors.push(error(source.span, reason))
    }
    if errors.is_empty() {
        Ok(plan)
    } else {
        Err(errors)
    }
}

impl std::fmt::Display for Plan {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(out, "solver: experiment {}", self.model)?;
        writeln!(
            out,
            "backend: {}",
            if matches!(self.model.as_str(), "wave" | "acoustics") {
                "CPU or GPU"
            } else {
                "CPU"
            }
        )?;
        writeln!(
            out,
            "parameters (SI, unspecified settings use simulation defaults):"
        )?;
        for (name, v) in &self.parameters {
            write!(out, "  {name}: ")?;
            match v {
                Value::Number(x) => writeln!(out, "{x}")?,
                Value::Tuple(xs) => writeln!(out, "{xs:?}")?,
                Value::File(f) => writeln!(out, "{f:?}")?,
                Value::Flag(flag) => writeln!(out, "{flag}")?,
            }
        }
        Ok(())
    }
}
