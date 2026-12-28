//! Link fields, geometry, equations, and time integration into one reusable plan.
use std::collections::HashSet;

use physis_core::parse_unit;
use physis_physir::{
    Severity,
    check::{check, domain_bounds_si},
};
use physis_syntax::{
    Span,
    ast::{
        Argument, BinOp, Domain, DomainSet, Expr, ExprKind, Frame, Item, Solve, SolveClause, Stmt,
        UnaryOp,
    },
};

use crate::{
    DiffusionScheme, Error, Field, Grid, Program,
    expr::Context,
    normalize::{derivative_targets, normalize},
};

/// Check and compile scalar and vector laws for the Cartesian equation solver.
///
/// A grid override sets the number of cells along each axis. Without one,
/// the coarsest declared spacing is used, or 64² / 16³ for a plain box.
///
/// # Errors
///
/// Returns a source-anchored diagnostic for invalid physics, unsupported
/// operators, ambiguous ownership of derivatives or inconsistent settings.
pub fn compile(items: &[Item], cells: Option<usize>) -> Result<Program, Error> {
    if let Some(diagnostic) = check(items)
        .into_iter()
        .find(|d| d.severity == Severity::Error)
    {
        return Err(Error::new(diagnostic.span, diagnostic.message));
    }
    let span = items.first().map_or(Span::new(0, 0), Item::span);
    let mut globals = HashSet::new();
    let mut domain = None;
    let mut solve = None;
    let mut declarations = Vec::new();
    let mut laws = Vec::new();
    for item in items {
        let name = match item {
            Item::Domain(d) => {
                if domain.replace(d).is_some() {
                    return Err(Error::new(
                        d.span,
                        "equation solver requires exactly one domain",
                    ));
                }
                &d.name
            }
            Item::Solve(s) => {
                if solve.replace(s).is_some() {
                    return Err(Error::new(
                        s.span,
                        "equation solver requires exactly one solve block",
                    ));
                }
                &s.name
            }
            Item::Field(field) => {
                declarations.push(field);
                &field.name
            }
            Item::Law(law) => {
                laws.push(law);
                &law.name
            }
            Item::Material(m) => {
                let mut properties = HashSet::new();
                for entry in &m.entries {
                    unique(&mut properties, &entry.name, entry.span)?;
                }
                &m.name
            }
            Item::Function(f) => {
                // PhysIR resolves these operators before looking up ordinary
                // functions. Never inline a different expression at execution.
                if matches!(
                    f.name.as_str(),
                    "grad"
                        | "div"
                        | "curl"
                        | "dot"
                        | "cross"
                        | "abs"
                        | "sqrt"
                        | "transpose"
                        | "eulerian"
                        | "lagrangian"
                ) {
                    return Err(Error::new(
                        f.span,
                        format!("function '{}' shadows a built-in operator", f.name),
                    ));
                }
                &f.name
            }
            _ => {
                return Err(Error::new(
                    item.span(),
                    "the scalar equation solver requires a single domain without bodies, reactions, populations or interfaces",
                ));
            }
        };
        unique(&mut globals, name, item.span())?;
    }
    let domain = domain.ok_or_else(|| Error::new(span, "missing equation domain"))?;
    let solve = solve.ok_or_else(|| Error::new(span, "missing solve block"))?;
    let grid = grid(domain, cells)?;
    // Preserve the established behavior of prescribed vector velocities,
    // including dependence on coordinates, time and evolving scalar fields.
    // Only vectors that occur inside a time derivative need state slots.
    let mut targets = HashSet::new();
    if declarations.iter().any(|f| f.ty.name == "Vector") {
        let scalars = declarations
            .iter()
            .filter(|f| f.ty.name == "Scalar")
            .map(|f| f.name.as_str())
            .collect();
        for &law in &laws {
            let ctx = Context::new(items, grid.dim, &[], Some(law));
            for stmt in &law.body {
                if let Stmt::Equation { lhs, rhs, .. } = stmt {
                    derivative_targets(&ctx.expand(lhs)?, &scalars, &mut targets);
                    derivative_targets(&ctx.expand(rhs)?, &scalars, &mut targets);
                }
            }
        }
    }
    let mut names = Vec::new();
    for f in &declarations {
        if f.ty.name == "Scalar" {
            names.push(f.name.clone());
        } else if f.ty.name == "Vector" && targets.contains(&f.name) {
            names.extend((0..grid.dim).map(|i| format!("{}[{i}]", f.name)));
        }
    }
    // The solver materializes multiple stage arrays and a local coupling
    // matrix. Bound the dense working set before allocating any cell data.
    if names.len() > 256
        || grid
            .shape
            .iter()
            .chain([names.len()].iter())
            .try_fold(1usize, |n, &m| n.checked_mul(m))
            .is_none_or(|n| n > 16_777_216)
    {
        return Err(Error::new(
            domain.span,
            "equation grid is too large (limit 256 scalar fields and 16777216 scalar values)",
        ));
    }
    let global = Context::new(items, grid.dim, &names, None);
    let mut fields = Vec::new();
    for f in declarations {
        if f.over.as_deref() != Some(domain.name.as_str())
            || f.frame == Some(Frame::Lagrangian)
            || f.ty.reaction.is_some()
        {
            return Err(Error::new(
                f.span,
                format!("field '{}' must be Eulerian over '{}'", f.name, domain.name),
            ));
        }
        if matches!(f.name.as_str(), "t" | "x") {
            return Err(Error::new(
                f.span,
                "x and t are reserved for position and time",
            ));
        }
        let values = match (f.ty.name.as_str(), f.ty.marker.as_deref()) {
            ("Scalar", Some("Cell")) => vec![global.initial(f)?],
            ("Vector", Some("Edge")) if targets.contains(&f.name) => global.initial_vector(f)?,
            ("Vector", Some("Edge")) => {
                global.vector(&Expr::new(ExprKind::Ident(f.name.clone()), f.span))?;
                continue;
            }
            _ => {
                return Err(Error::new(
                    f.span,
                    format!(
                        "unsupported field '{}': use Scalar at Cell or Vector at Edge",
                        f.name
                    ),
                ));
            }
        };
        for initial in values {
            if initial.contains_field() {
                return Err(Error::new(
                    f.span,
                    "initial conditions may use coordinates but cannot read other fields",
                ));
            }
            fields.push(Field {
                name: names[fields.len()].clone(),
                unit: f
                    .ty
                    .unit
                    .as_ref()
                    .map_or_else(|| "1".to_owned(), |u| u.text.clone()),
                initial,
            });
        }
    }
    let mut equations = Vec::new();

    for law in laws {
        if !matches!(&law.over, Some(DomainSet::Name(name)) if name == &domain.name) {
            return Err(Error::new(
                law.span,
                format!(
                    "law '{}' must apply over the entire domain '{}'",
                    law.name, domain.name
                ),
            ));
        }
        let mut scope = globals.clone();
        scope.extend(["x", "t"]);
        for param in &law.params {
            unique(&mut scope, &param.name, law.span)?;
        }
        let ctx = Context::new(items, grid.dim, &names, Some(law));
        let start = equations.len();
        for stmt in &law.body {
            let Stmt::Equation { lhs, rhs, span } = stmt else {
                if let Stmt::Let { name, span, .. } = stmt {
                    unique(&mut scope, name, *span)?;
                    continue;
                }
                return Err(Error::new(
                    stmt.span(),
                    "assignments are not evolution equations",
                ));
            };
            let components =
                normalize(&ctx, &ctx.expand(lhs)?, &ctx.expand(rhs)?, *span).map_err(|error| {
                    Error::new(error.span, format!("{}: {}", law.name, error.message))
                })?;
            equations.extend(components);
        }
        if equations.len() == start {
            return Err(Error::new(
                law.span,
                format!("law '{}' has no evolution equation", law.name),
            ));
        }
    }
    if equations.is_empty() {
        return Err(Error::new(
            solve.span,
            "expected a law with a first-order time derivative",
        ));
    }
    let equations = crate::normalize::isolate(equations, &names)?;
    let evolved: HashSet<_> = equations.iter().map(|e| e.field).collect();
    for (id, name) in names.iter().enumerate() {
        if name.contains('[') && !evolved.contains(&id) {
            return Err(Error::new(
                solve.span,
                format!("missing evolution equation for vector component '{name}'"),
            ));
        }
    }
    let mut program = Program {
        grid,
        mask: None,
        fields,
        equations,
        duration: positive(&solve.horizon, "s", None)?,
        courant: 0.5,
        max_dt: None,
        fixed_dt: false,
        diffusion_scheme: DiffusionScheme::default(),
        integrator: crate::Integrator::default(),
    };
    if let Some(region) = domain.attributes.iter().find(|a| a.name == "region") {
        let span = region.value.span;
        let ExprKind::Ident(name) = &region.value.kind else {
            return Err(Error::new(
                span,
                "region requires a prescribed scalar field name",
            ));
        };
        let field = program
            .fields
            .iter()
            .enumerate()
            .find(|(i, f)| &f.name == name && !evolved.contains(i))
            .ok_or_else(|| Error::new(span, "region requires a prescribed scalar field"))?
            .1;
        let mask = crate::runtime::sample_region(&program.grid, &field.initial)
            .map_err(|e| Error::new(span, format!("region '{name}': {e}")))?;
        program = program
            .with_active_mask(mask)
            .map_err(|e| Error::new(span, e))?;
    }
    settings(solve, &mut program)?;
    Ok(program)
}

fn unique<'a>(names: &mut HashSet<&'a str>, name: &'a str, span: Span) -> Result<(), Error> {
    if names.insert(name) {
        Ok(())
    } else {
        Err(Error::new(
            span,
            format!("duplicate or shadowed name '{name}'"),
        ))
    }
}

fn literal(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Number(s) => s.parse().ok(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => Some(-literal(expr)?),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => literal(expr),
        _ => None,
    }
}

/// Read literal settings with explicit physical dimensions. The default unit
/// is used only for bare numbers where the containing declaration gives it.
fn positive(expr: &Expr, target: &str, default: Option<&str>) -> Result<f64, Error> {
    let bad = || {
        Error::new(
            expr.span,
            format!("expected a positive finite value in {target}"),
        )
    };
    let (number, unit) = match &expr.kind {
        ExprKind::Quantity { value, unit } => (value.as_ref(), unit.text.as_str()),
        _ => (expr, default.ok_or_else(bad)?),
    };
    let factor = parse_unit(unit)
        .map_err(|_| bad())?
        .conversion_factor(&parse_unit(target).expect("known SI unit"))
        .ok_or_else(bad)?;
    let value = literal(number).ok_or_else(bad)? * factor;
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(bad())
    }
}

fn grid(d: &Domain, cells: Option<usize>) -> Result<Grid, Error> {
    if !matches!(d.ty.name.as_str(), "Volume2D" | "Volume3D") || d.embedded_in.is_some() {
        return Err(Error::new(
            d.span,
            "equations require one Volume2D or Volume3D domain",
        ));
    }
    let bounds = domain_bounds_si(d)
        .ok_or_else(|| Error::new(d.span, "expected a finite box in length units"))?;
    let dim = bounds.len();
    let mut grid = Grid {
        dim,
        origin: [0.; 3],
        spacing: [1.; 3],
        shape: [1; 3],
        periodic: false,
    };
    let mut max_spacing = None;
    let mut seen = HashSet::new();
    for attr in &d.attributes {
        let v = &attr.value;
        unique(&mut seen, &attr.name, v.span)?;
        match attr.name.as_str() {
            "box" | "region" => {}
            "adaptive" => {
                let ExprKind::Binary {
                    op: BinOp::Range,
                    lhs,
                    rhs,
                } = &v.kind
                else {
                    return Err(Error::new(v.span, "expected an adaptive spacing range"));
                };
                let lo = positive(lhs, "m", d.ty.arg.as_deref())?;
                let hi = positive(rhs, "m", d.ty.arg.as_deref())?;
                if hi < lo {
                    return Err(Error::new(v.span, "inverted adaptive spacing range"));
                }
                max_spacing = Some(hi);
            }
            "boundary" => match &v.kind {
                ExprKind::Ident(id) if id == "periodic" => grid.periodic = true,
                ExprKind::Ident(id) if id == "no_flux" => {}
                _ => return Err(Error::new(v.span, "expected periodic or no_flux boundary")),
            },
            _ => {
                return Err(Error::new(
                    v.span,
                    format!("unsupported equation domain attribute '{}'", attr.name),
                ));
            }
        }
    }
    for (axis, (lo, hi)) in bounds.into_iter().enumerate() {
        let length = hi - lo;
        let n = cells.unwrap_or_else(|| {
            max_spacing.map_or(if dim == 2 { 64 } else { 16 }, |h| {
                (length / h).ceil().max(1.) as usize
            })
        });
        if n == 0 {
            return Err(Error::new(d.span, "grid resolution must be positive"));
        }
        grid.origin[axis] = lo;
        grid.spacing[axis] = length / n as f64;
        grid.shape[axis] = n;
        if !(grid.spacing[axis].is_finite()
            && grid.spacing[axis] > 0.
            && lo + grid.spacing[axis] > lo)
        {
            return Err(Error::new(d.span, "grid spacing is not representable"));
        }
    }
    let volume = grid.spacing.iter().product::<f64>();
    if !volume.is_finite() || volume <= 0. {
        return Err(Error::new(d.span, "non-finite or zero cell volume"));
    }
    Ok(grid)
}

fn settings(solve: &Solve, program: &mut Program) -> Result<(), Error> {
    let mut seen = HashSet::new();
    for setting in &solve.clauses {
        let SolveClause::Setting { name, value } = setting else {
            return Err(Error::new(
                solve.span,
                "adaptive refinement and learned operators are unavailable for general equations",
            ));
        };
        unique(&mut seen, name, value.span)?;
        match name.as_str() {
            "max_dt" => program.max_dt = Some(positive(value, "s", None)?),
            "integrator" => {
                program.integrator = match &value.kind {
                    ExprKind::Ident(id) if id == "explicit" => crate::Integrator::Explicit,
                    ExprKind::Ident(id) if id == "imex" => crate::Integrator::Imex,
                    ExprKind::Ident(id) if id == "newton" => crate::Integrator::Newton,
                    ExprKind::Ident(id) if id == "global_newton" => crate::Integrator::GlobalNewton,
                    ExprKind::Ident(id) if id == "auto" => crate::Integrator::Auto,
                    _ => {
                        return Err(Error::new(
                            value.span,
                            "expected explicit, imex, newton, global_newton or auto for integrator",
                        ));
                    }
                };
            }
            "diffusion_scheme" => {
                program.diffusion_scheme = match &value.kind {
                    ExprKind::Ident(id) if id == "second_order" => DiffusionScheme::SecondOrder,
                    ExprKind::Ident(id) if id == "limited_fourth_order" => {
                        DiffusionScheme::LimitedFourthOrder
                    }
                    _ => {
                        return Err(Error::new(
                            value.span,
                            "expected second_order or limited_fourth_order for diffusion_scheme",
                        ));
                    }
                };
            }
            "timestep" => {
                let bad = || {
                    Error::new(
                        value.span,
                        "expected local_cfl(max_courant: ...) or fixed(dt: ...)",
                    )
                };
                let ExprKind::Call { callee, args } = &value.kind else {
                    return Err(bad());
                };
                let ExprKind::Ident(method) = &callee.kind else {
                    return Err(bad());
                };
                let [Argument::Named { name, value: arg }] = args.as_slice() else {
                    return Err(bad());
                };
                match (method.as_str(), name.as_str()) {
                    ("local_cfl", "max_courant") => {
                        program.courant = positive(arg, "1", Some("1"))?;
                        if program.courant > 1. {
                            return Err(Error::new(arg.span, "max_courant must be at most 1"));
                        }
                    }
                    ("fixed", "dt") => {
                        program.fixed_dt = true;
                        program.max_dt = Some(positive(arg, "s", None)?);
                        program.courant = 1.;
                    }
                    _ => return Err(bad()),
                }
            }
            _ => {
                return Err(Error::new(
                    value.span,
                    format!("unsupported equation solver setting '{name}'"),
                ));
            }
        }
    }
    if matches!(
        program.integrator,
        crate::Integrator::Imex | crate::Integrator::Newton | crate::Integrator::GlobalNewton
    ) && program.diffusion_scheme == DiffusionScheme::LimitedFourthOrder
    {
        return Err(Error::new(
            solve.span,
            "imex, newton or global_newton requires second_order diffusion",
        ));
    }
    if program.fixed_dt && seen.contains("max_dt") {
        return Err(Error::new(
            solve.span,
            "fixed step and max_dt cannot be combined",
        ));
    }
    Ok(())
}
