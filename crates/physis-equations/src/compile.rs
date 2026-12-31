//! Link fields, geometry, equations, and time integration into one reusable plan.
use std::collections::{HashMap, HashSet};

use physis_core::parse_unit;
use physis_physir::{
    Severity,
    check::{check, domain_bounds_si},
};
use physis_syntax::{
    Span,
    ast::{
        Argument, BinOp, Domain, DomainSet, Expr, ExprKind, Frame, Item, Law, Solve, SolveClause,
        Stmt, StringPart, UnaryOp,
    },
};

use crate::{
    AdvectionClassification, DiffusionScheme, ElasticitySpec, Error, Field, Grid, Program, Scalar,
    SpatialAlgebraic, SpatialSpec, TensorClassification, Term,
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
    // Tensor-classified programs (SymTensor fields / symmetric-gradient
    // laws) cannot lower through the scalar/vector pipeline below; they
    // are classified here and either dispatched to the tensor library at
    // run time (isotropic elasticity) or rejected honestly by `run`.
    if let Some(info) = detect_tensor(&declarations, &laws) {
        return compile_tensor(items, solve, &declarations, &laws, grid, info);
    }
    // DAE classification: explicit algebraic laws are eliminated by
    // substitution on expanded expressions before normalization (see
    // `dae_plan`). Ordinary programs get an all-`Normal` plan and are
    // otherwise unchanged.
    let dae = dae_plan(items, &laws, &declarations, grid.dim)?;
    let defined_units: Vec<String> = dae
        .eliminated
        .iter()
        .map(|name| {
            declarations
                .iter()
                .find(|f| f.name == *name)
                .and_then(|f| f.ty.unit.as_ref())
                .map_or_else(|| "1".to_owned(), |u| u.text.clone())
        })
        .collect();
    if !dae.eliminated.is_empty() {
        let gone: HashSet<&str> = dae.eliminated.iter().map(String::as_str).collect();
        declarations.retain(|f| !gone.contains(f.name.as_str()));
    }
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
    // Lower pointwise algebraic residuals (`lhs - rhs`) so the runtime can
    // evaluate them per cell during its coupled Newton solves. The fields
    // keep their state slots (unlike eliminated fields).
    let mut dae_residuals = Vec::with_capacity(dae.pointwise.len());
    for alg in &dae.pointwise {
        let actx = Context::new(items, grid.dim, &names, Some(laws[alg.law_idx]));
        let wrap = |e: Error| Error::new(e.span, format!("{}: {}", alg.law_name, e.message));
        let lhs = actx.scalar(&alg.lhs).map_err(wrap)?;
        let rhs = actx.scalar(&alg.rhs).map_err(wrap)?;
        dae_residuals.push(
            Scalar::Sub(Box::new(lhs), Box::new(rhs))
                .fold(alg.span)
                .map_err(wrap)?,
        );
    }
    // An eliminated field has no state slot, but it is still a result: keep
    // its definition so that it can be evaluated on the solution.
    let mut derived = Vec::new();
    for ((name, unit), definition) in dae
        .eliminated
        .iter()
        .zip(defined_units)
        .zip(&dae.definitions)
    {
        let law = laws[definition.law_idx];
        let lowered = if contains_spatial(&definition.expr) {
            Err(Error::new(
                definition.expr.span,
                format!(
                    "no law reads '{name}', and a definition with a spatial derivative cannot be reported as an output"
                ),
            ))
        } else {
            Context::new(items, grid.dim, &names, Some(law)).scalar(&definition.expr)
        };
        match lowered {
            Ok(value) => derived.push(crate::DerivedField {
                name: name.clone(),
                unit,
                value,
            }),
            // Its effect is in the laws that read it.
            Err(_) if definition.read => {}
            Err(e) => return Err(Error::new(e.span, format!("{}: {}", law.name, e.message))),
        }
    }
    let dae_pointwise_indices: Vec<usize> = dae
        .pointwise_names
        .iter()
        .map(|n| {
            names.iter().position(|x| x == n).ok_or_else(|| {
                Error::new(
                    span,
                    format!("pointwise algebraic field '{n}' has no state slot"),
                )
            })
        })
        .collect::<Result<_, _>>()?;
    let dae_pointwise_names = dae.pointwise_names.clone();
    // Lower the Helmholtz remainder `expr` in (I - a*L_h) z = expr to a
    // Scalar so the runtime can evaluate it per cell at every stage. The
    // field keeps its state slot (unlike eliminated fields).
    let (dae_spatial, dae_spatial_spec) = match &dae.spatial {
        None => (None, None),
        Some(sp) => {
            let actx = Context::new(items, grid.dim, &names, Some(laws[sp.law_idx]));
            let wrap =
                |e: Error| Error::new(e.span, format!("{}: {}", laws[sp.law_idx].name, e.message));
            let expr = actx.scalar(&sp.expr).map_err(wrap)?;
            let index = names.iter().position(|x| x == &sp.field).ok_or_else(|| {
                Error::new(
                    span,
                    format!("spatial algebraic field '{}' has no state slot", sp.field),
                )
            })?;
            (
                Some(SpatialAlgebraic {
                    field: sp.field.clone(),
                    lap_coeff: sp.lap_coeff,
                    dim: grid.dim,
                    shape: grid.shape,
                    spacing: grid.spacing,
                    periodic: grid.periodic,
                }),
                Some(SpatialSpec {
                    index,
                    lap_coeff: sp.lap_coeff,
                    expr,
                }),
            )
        }
    };

    for (law_idx, law) in laws.into_iter().enumerate() {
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
        let mut eliminated_here = 0usize;
        let mut algebraic_here = 0usize;
        for (stmt_idx, stmt) in law.body.iter().enumerate() {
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
            let (expanded_lhs, expanded_rhs) = match &dae.prepared[law_idx][stmt_idx] {
                PreparedStmt::Eliminated => {
                    eliminated_here += 1;
                    continue;
                }
                PreparedStmt::Algebraic => {
                    algebraic_here += 1;
                    continue;
                }
                PreparedStmt::Substituted(l, r) => (l.clone(), r.clone()),
                PreparedStmt::Normal => (ctx.expand(lhs)?, ctx.expand(rhs)?),
            };
            let components =
                normalize(&ctx, &expanded_lhs, &expanded_rhs, *span).map_err(|error| {
                    Error::new(error.span, format!("{}: {}", law.name, error.message))
                })?;
            equations.extend(components);
        }
        if equations.len() == start && eliminated_here == 0 && algebraic_here == 0 {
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
        algebraic_eliminated: dae.eliminated,
        derived,
        dae_pointwise: dae_pointwise_names,
        dae_residuals,
        dae_pointwise_indices,
        dae_spatial,
        dae_spatial_spec,
        tensor_classification: TensorClassification::None,
        elasticity: None,
        advection_classification: AdvectionClassification::None,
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
    program.advection_classification = classify_advection(&program, solve.span);
    Ok(program)
}

/// Classify a normalized single-field program as constant-coefficient
/// linear advection for DG dispatch; see [`AdvectionClassification`]
/// for the detection layer and the full condition list. Detection
/// reads the normalized `Term::Advection`s the compiler already
/// exposes (effective velocity `scale * velocity`, summed over
/// terms), so spelling variants of the same law classify alike and
/// anything outside the pattern keeps `None`.
fn classify_advection(program: &Program, span: Span) -> AdvectionClassification {
    use AdvectionClassification as C;
    let grid = &program.grid;
    if !grid.periodic
        || program.mask.is_some()
        || program.fields.len() != 1
        || !program.algebraic_eliminated.is_empty()
        || !program.dae_pointwise.is_empty()
        || program.dae_spatial.is_some()
    {
        return C::None;
    }
    let [eq] = program.equations.as_slice() else {
        return C::None;
    };
    if eq.field != 0 || eq.source != Scalar::Const(0.0) || eq.terms.is_empty() {
        return C::None;
    }
    let mut velocity = [0.0_f64; 3];
    for term in &eq.terms {
        let Term::Advection {
            scale,
            velocity: term_velocity,
            field,
            ..
        } = term
        else {
            return C::None;
        };
        if *field != 0 {
            return C::None;
        }
        let Ok(scale) = scale.clone().constant(span) else {
            return C::None;
        };
        for (axis, sum) in velocity.iter_mut().enumerate() {
            let Ok(component) = term_velocity[axis].clone().constant(span) else {
                return C::None;
            };
            *sum += scale * component;
            if !sum.is_finite() {
                return C::None;
            }
        }
    }
    if velocity[grid.dim..].iter().any(|v| *v != 0.0) {
        return C::None;
    }
    let active: Vec<usize> = (0..grid.dim)
        .filter(|&axis| velocity[axis] != 0.0)
        .collect();
    match active.as_slice() {
        [axis] => C::DgAdvection1d {
            velocity: velocity[*axis],
            axis: *axis,
        },
        [_, _] if grid.dim == 2 => C::DgAdvection2d {
            velocity: [velocity[0], velocity[1]],
        },
        _ => C::None,
    }
}

/// One law statement after DAE classification. `Normal` statements lower
/// exactly as before; `Substituted` carries expanded expressions with
/// eliminated algebraic fields already replaced; `Eliminated` statements
/// were explicit algebraic laws consumed by substitution.
#[derive(Debug, Clone)]
enum PreparedStmt {
    Normal,
    Eliminated,
    /// Pointwise algebraic law kept for the in-loop per-cell Newton solve;
    /// skipped during equation normalization.
    Algebraic,
    Substituted(Expr, Expr),
}

/// What an eliminated field was defined as.
struct Definition {
    law_idx: usize,
    /// Expanded, with earlier eliminated fields substituted.
    expr: Expr,
    /// Whether another law reads the field.
    read: bool,
}

struct DaePlan {
    eliminated: Vec<String>,
    /// One definition per eliminated field.
    definitions: Vec<Definition>,
    prepared: Vec<Vec<PreparedStmt>>,
    /// Pointwise algebraic field names in declaration order.
    pointwise_names: Vec<String>,
    /// Pointwise algebraic law statements (lhs, rhs expanded, with any
    /// eliminated fields already substituted), in law order.
    pointwise: Vec<PointwiseAlg>,
    /// Spatially-coupled Helmholtz algebraic law, if the single
    /// remaining statement matches the canonical form documented on
    /// [`SpatialAlgebraic`]. Mutually exclusive with `pointwise`.
    spatial: Option<SpatialAlg>,
}

#[derive(Debug, Clone)]
struct SpatialAlg {
    law_idx: usize,
    field: String,
    lap_coeff: f64,
    expr: Expr,
}

#[derive(Debug, Clone)]
struct PointwiseAlg {
    law_idx: usize,
    law_name: String,
    span: Span,
    lhs: Expr,
    rhs: Expr,
}

/// Classify laws as differential (a derivative occurs) or algebraic (no
/// derivative anywhere). A scalar field with no time derivative in any law
/// is an algebraic candidate; fields with no equation at all stay
/// prescribed exactly as before. Explicit algebraic laws
/// (`z == <expr>`, `<expr> == z`, `0 == z - <expr>`, `z - <expr> == 0`, and
/// the additive analogues) for a single candidate field `z` are eliminated
/// by substituting `z := <expr>` (expanded AST expressions) into every
/// remaining law, in dependency order: an expression may depend on
/// already-eliminated fields but not on pending algebraic fields.
/// Remaining algebraic laws that mention a candidate field but admit no
/// such explicit elimination are a compile error directing the caller to
/// `physis_equations::dae::solve_semi_explicit`.
fn dae_plan(
    items: &[Item],
    laws: &[&Law],
    declarations: &[&physis_syntax::ast::Field],
    dim: usize,
) -> Result<DaePlan, Error> {
    let scalar_names: Vec<String> = declarations
        .iter()
        .filter(|f| f.ty.name == "Scalar")
        .map(|f| f.name.clone())
        .collect();
    struct Info {
        expanded: Option<(Expr, Expr)>,
        has_deriv: bool,
    }
    let mut infos: Vec<Vec<Info>> = Vec::with_capacity(laws.len());
    let mut deriv_fields: HashSet<String> = HashSet::new();
    for law in laws {
        let ctx = Context::new(items, dim, &[], Some(law));
        let mut row = Vec::with_capacity(law.body.len());
        for stmt in &law.body {
            let Stmt::Equation { lhs, rhs, .. } = stmt else {
                row.push(Info {
                    expanded: None,
                    has_deriv: false,
                });
                continue;
            };
            match (ctx.expand(lhs), ctx.expand(rhs)) {
                (Ok(el), Ok(er)) => {
                    let hd = contains_partial(&el) || contains_partial(&er);
                    if hd {
                        let mut ids = HashSet::new();
                        collect_derivative_idents(&el, &mut ids);
                        collect_derivative_idents(&er, &mut ids);
                        deriv_fields.extend(ids.into_iter().filter(|n| scalar_names.contains(n)));
                    }
                    row.push(Info {
                        expanded: Some((el, er)),
                        has_deriv: hd,
                    });
                }
                _ => row.push(Info {
                    expanded: None,
                    has_deriv: false,
                }),
            }
        }
        infos.push(row);
    }
    let normal = |infos: &Vec<Vec<Info>>| -> DaePlan {
        DaePlan {
            eliminated: Vec::new(),
            definitions: Vec::new(),
            prepared: infos
                .iter()
                .map(|row| row.iter().map(|_| PreparedStmt::Normal).collect())
                .collect(),
            pointwise_names: Vec::new(),
            pointwise: Vec::new(),
            spatial: None,
        }
    };
    let candidates: HashSet<String> = scalar_names
        .into_iter()
        .filter(|n| !deriv_fields.contains(n))
        .collect();
    struct Alg {
        law_idx: usize,
        stmt_idx: usize,
        law_name: String,
        span: Span,
        lhs: Expr,
        rhs: Expr,
        /// The field this law is solved for, if it is an explicit one.
        subject: Option<String>,
    }
    let mut remaining: Vec<Alg> = Vec::new();
    for (li, row) in infos.iter().enumerate() {
        for (si, info) in row.iter().enumerate() {
            if info.has_deriv {
                continue;
            }
            let Some((el, er)) = &info.expanded else {
                continue;
            };
            let mut ids = idents_of(el);
            ids.extend(idents_of(er));
            if ids.iter().any(|n| candidates.contains(n)) {
                remaining.push(Alg {
                    law_idx: li,
                    stmt_idx: si,
                    law_name: laws[li].name.clone(),
                    span: laws[li].body[si].span(),
                    lhs: el.clone(),
                    rhs: er.clone(),
                    subject: None,
                });
            }
        }
    }
    if remaining.is_empty() {
        return Ok(normal(&infos));
    }
    // Every field each statement reads, to tell an unknown from its input.
    let reads: Vec<((usize, usize), HashSet<String>)> = infos
        .iter()
        .enumerate()
        .flat_map(|(li, row)| {
            row.iter().enumerate().filter_map(move |(si, info)| {
                let (el, er) = info.expanded.as_ref()?;
                let mut ids = idents_of(el);
                ids.extend(idents_of(er));
                Some(((li, si), ids))
            })
        })
        .collect();
    let options: Vec<Vec<String>> = remaining
        .iter()
        .map(|a| {
            explicit_subjects(&a.lhs, &a.rhs, &candidates)
                .into_iter()
                .map(|(z, _)| z)
                .collect()
        })
        .collect();
    let read_elsewhere = |alg: &Alg, name: &str| {
        let here = (alg.law_idx, alg.stmt_idx);
        reads
            .iter()
            .any(|(stmt, ids)| *stmt != here && ids.contains(name))
    };
    let subjects = choose_subjects(&options, |alg, name| {
        read_elsewhere(&remaining[alg], name)
    })
    .map_err(|(alg, first, second)| {
        let a = &remaining[alg];
        Error::new(
            a.span,
            format!(
                "law '{}': cannot tell whether this defines `{first}` or `{second}`, because other laws read both; write the defined field alone against an expression, e.g. `{first} == 1.0 * {second}`",
                a.law_name
            ),
        )
    })?;
    for (a, subject) in remaining.iter_mut().zip(subjects) {
        a.subject = subject;
    }
    // Solving for a field nothing reads must not leave one that is read
    // without a value: `0 == 2 * z - q` would "define" the input `q` and
    // freeze `z`. `w == <expr>` states outright which field it defines.
    let has_value = |name: &str| {
        remaining.iter().any(|b| match &b.subject {
            Some(subject) => subject == name,
            None => idents_of(&b.lhs).contains(name) || idents_of(&b.rhs).contains(name),
        })
    };
    for a in &remaining {
        let Some(subject) = &a.subject else { continue };
        if ident_name(&a.lhs) == Some(subject.as_str()) || read_elsewhere(a, subject) {
            continue;
        }
        let mut mentioned: Vec<String> = idents_of(&a.lhs)
            .union(&idents_of(&a.rhs))
            .filter(|n| candidates.contains(*n))
            .cloned()
            .collect();
        mentioned.sort();
        if let Some(other) = mentioned
            .iter()
            .find(|n| *n != subject && read_elsewhere(a, n) && !has_value(n))
        {
            return Err(Error::new(
                a.span,
                format!(
                    "law '{}': this would be solved for `{subject}`, which nothing else reads, leaving `{other}` without a value; write the defined field alone on the left, e.g. `{other} == <expr>`",
                    a.law_name
                ),
            ));
        }
    }
    // Algebraic fields still awaiting elimination: explicit subjects.
    let pending: HashSet<String> = remaining.iter().filter_map(|a| a.subject.clone()).collect();
    let mut eliminated: Vec<String> = Vec::new();
    let mut definitions: Vec<Definition> = Vec::new();
    let mut eliminated_set: HashSet<String> = HashSet::new();
    let mut eliminated_stmts: HashSet<(usize, usize)> = HashSet::new();
    for _ in 0..=candidates.len() {
        let mut found: Option<(usize, String, Expr)> = None;
        for (i, a) in remaining.iter().enumerate() {
            let Some(subject) = &a.subject else {
                continue;
            };
            if eliminated_set.contains(subject) {
                continue;
            }
            // Substitution rewrites the sides, so solve for the subject again.
            let Some((z, expr)) = explicit_subjects(&a.lhs, &a.rhs, &candidates)
                .into_iter()
                .find(|(z, _)| z == subject)
            else {
                continue;
            };
            if idents_of(&expr)
                .iter()
                .any(|n| pending.contains(n) && !eliminated_set.contains(n))
            {
                continue;
            }
            found = Some((i, z, expr));
            break;
        }
        let Some((i, z, expr)) = found else { break };
        let a = remaining.remove(i);
        let reads =
            |lhs: &Expr, rhs: &Expr| idents_of(lhs).contains(&z) || idents_of(rhs).contains(&z);
        definitions.push(Definition {
            law_idx: a.law_idx,
            expr: expr.clone(),
            read: remaining.iter().any(|r| reads(&r.lhs, &r.rhs))
                || infos.iter().flatten().any(|info| {
                    info.has_deriv && info.expanded.as_ref().is_some_and(|(l, r)| reads(l, r))
                }),
        });
        let map: HashMap<String, Expr> = HashMap::from([(z.clone(), expr)]);
        for r in &mut remaining {
            r.lhs = substitute(&r.lhs, &map);
            r.rhs = substitute(&r.rhs, &map);
        }
        for info in infos.iter_mut().flatten() {
            if info.has_deriv
                && let Some((el, er)) = &mut info.expanded
            {
                *el = substitute(el, &map);
                *er = substitute(er, &map);
            }
        }
        eliminated.push(z.clone());
        eliminated_set.insert(z);
        eliminated_stmts.insert((a.law_idx, a.stmt_idx));
    }
    let mut pointwise_names: Vec<String> = Vec::new();
    let mut pointwise: Vec<PointwiseAlg> = Vec::new();
    let mut pointwise_stmts: HashSet<(usize, usize)> = HashSet::new();
    // Spatially-coupled Helmholtz law: exactly one remaining statement
    // whose `lhs - rhs` additive decomposition is a constant multiple
    // of `z - a*div(grad(z)) - expr` (see `parse_spatial` and
    // `SpatialAlgebraic`). Single-field only this slice; anything else
    // falls through to the pointwise check / library error below.
    let mut spatial: Option<SpatialAlg> = None;
    let mut spatial_stmts: HashSet<(usize, usize)> = HashSet::new();
    if remaining.len() == 1
        && let Some((field, lap_coeff, expr)) = parse_spatial(
            &remaining[0].lhs,
            &remaining[0].rhs,
            &candidates,
            &eliminated_set,
        )
    {
        spatial_stmts.insert((remaining[0].law_idx, remaining[0].stmt_idx));
        spatial = Some(SpatialAlg {
            law_idx: remaining[0].law_idx,
            field,
            lap_coeff,
            expr,
        });
        remaining.clear();
    }
    if !remaining.is_empty() {
        // Pointwise nonlinear algebraic laws: every remaining statement
        // mentions at least one pending algebraic field, contains no
        // spatial operator (grad/div/curl/integral/partial/material
        // derivative) in its expanded tree, and there is exactly one
        // statement per pending algebraic field, so the coupled per-cell
        // Newton system in the runtime is square. Anything else keeps
        // the explicit-library error below.
        let mut pending_fields: HashSet<String> = HashSet::new();
        for a in &remaining {
            pending_fields.extend(
                idents_of(&a.lhs)
                    .union(&idents_of(&a.rhs))
                    .filter(|n| candidates.contains(*n) && !eliminated_set.contains(*n))
                    .cloned(),
            );
        }
        let is_pointwise = !pending_fields.is_empty()
            && remaining.len() == pending_fields.len()
            && remaining.iter().all(|a| {
                !contains_spatial(&a.lhs)
                    && !contains_spatial(&a.rhs)
                    && idents_of(&a.lhs)
                        .union(&idents_of(&a.rhs))
                        .any(|n| pending_fields.contains(n))
            });
        if !is_pointwise {
            let a = &remaining[0];
            return Err(Error::new(
                a.span,
                format!(
                    "law '{}': algebraic law is not explicitly solvable by the compiler: expected an explicit form such as `z == <expr>` or `0 == z - <expr>` for a single algebraic field `z` with no time derivative in any law, or a Helmholtz form `z == <expr> + a * div(grad(z))` with a single field and constant `a`; use the physis_equations::dae::solve_semi_explicit library API for general semi-explicit DAE systems",
                    a.law_name
                ),
            ));
        }
        pointwise_names = declarations
            .iter()
            .filter(|f| f.ty.name == "Scalar" && pending_fields.contains(&f.name))
            .map(|f| f.name.clone())
            .collect();
        for a in &remaining {
            pointwise.push(PointwiseAlg {
                law_idx: a.law_idx,
                law_name: a.law_name.clone(),
                span: a.span,
                lhs: a.lhs.clone(),
                rhs: a.rhs.clone(),
            });
            pointwise_stmts.insert((a.law_idx, a.stmt_idx));
        }
    }
    let mut prepared: Vec<Vec<PreparedStmt>> = infos
        .iter()
        .map(|row| row.iter().map(|_| PreparedStmt::Normal).collect())
        .collect();
    for (li, row) in infos.iter().enumerate() {
        for (si, info) in row.iter().enumerate() {
            if eliminated_stmts.contains(&(li, si)) {
                prepared[li][si] = PreparedStmt::Eliminated;
            } else if pointwise_stmts.contains(&(li, si)) || spatial_stmts.contains(&(li, si)) {
                prepared[li][si] = PreparedStmt::Algebraic;
            } else if info.has_deriv
                && let Some((el, er)) = &info.expanded
            {
                prepared[li][si] = PreparedStmt::Substituted(el.clone(), er.clone());
            }
        }
    }
    Ok(DaePlan {
        eliminated,
        definitions,
        prepared,
        pointwise_names,
        pointwise,
        spatial,
    })
}

fn ident_name(e: &Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Ident(name) => Some(name),
        _ => None,
    }
}

fn is_zero_literal(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Number(s) => s.parse::<f64>() == Ok(0.0),
        ExprKind::Quantity { value, .. } => is_zero_literal(value),
        ExprKind::Unary {
            op: UnaryOp::Neg | UnaryOp::Pos,
            expr,
        } => is_zero_literal(expr),
        _ => false,
    }
}

/// Every field an algebraic statement could be solved for by rearranging it,
/// in the order written: `z == <expr>`, `<expr> == z`, and `0 == a - b`,
/// `0 == a + b`, `0 == -z` in either orientation. Only algebraic candidates
/// qualify, so an evolving field, `t` or a coordinate is never solved for.
/// The defining expression must not mention the field itself.
fn explicit_subjects(lhs: &Expr, rhs: &Expr, candidates: &HashSet<String>) -> Vec<(String, Expr)> {
    let subject = |e: &Expr, other: &Expr| {
        ident_name(e)
            .filter(|z| candidates.contains(*z) && !idents_of(other).contains(*z))
            .map(str::to_owned)
    };
    let mut found: Vec<(String, Expr)> = Vec::new();
    for (a, b) in [(lhs, rhs), (rhs, lhs)] {
        if let Some(z) = subject(a, b) {
            found.push((z, b.clone()));
        }
    }
    for (zero, other) in [(lhs, rhs), (rhs, lhs)] {
        if !is_zero_literal(zero) {
            continue;
        }
        match &other.kind {
            ExprKind::Binary {
                op: op @ (BinOp::Sub | BinOp::Add),
                lhs: a,
                rhs: b,
            } => {
                for (z, rest) in [(a, b), (b, a)] {
                    if let Some(z) = subject(z, rest) {
                        let value = if *op == BinOp::Sub {
                            (**rest).clone()
                        } else {
                            negated(rest, other.span)
                        };
                        found.push((z, value));
                    }
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr,
            } => {
                if let Some(z) = subject(expr, zero) {
                    found.push((z, zero.clone()));
                }
            }
            _ => {}
        }
    }
    found
}

/// Decide which field each algebraic law defines, given the fields it could be
/// solved for. A law with one possibility takes it. With two, a field another
/// law already defines drops out; then the field read elsewhere is the unknown
/// and the other is its input. If neither is read elsewhere the first written
/// wins. If both are, the law is ambiguous: `Err((law, first, second))`.
fn choose_subjects(
    options: &[Vec<String>],
    read_elsewhere: impl Fn(usize, &str) -> bool,
) -> Result<Vec<Option<String>>, (usize, String, String)> {
    let mut chosen: Vec<Option<String>> = vec![None; options.len()];
    let mut claimed: HashSet<&str> = HashSet::new();
    loop {
        let open: Vec<(usize, Vec<&str>)> = (0..options.len())
            .filter(|i| chosen[*i].is_none())
            .map(|i| {
                let free = options[i]
                    .iter()
                    .map(String::as_str)
                    .filter(|z| !claimed.contains(z))
                    .collect::<Vec<_>>();
                (i, free)
            })
            .filter(|(_, free)| !free.is_empty())
            .collect();
        let forced = open.iter().find_map(|(i, free)| match free.as_slice() {
            [only] => Some((*i, *only)),
            _ => None,
        });
        let next = forced.or_else(|| {
            open.iter().find_map(|(i, free)| {
                let mut read = free.iter().filter(|z| read_elsewhere(*i, z));
                match (read.next(), read.next()) {
                    (Some(z), None) => Some((*i, *z)),
                    (None, _) => Some((*i, free[0])),
                    _ => None,
                }
            })
        });
        let Some((i, z)) = next else {
            return match open.first() {
                Some((i, free)) => Err((*i, free[0].to_owned(), free[1].to_owned())),
                None => Ok(chosen),
            };
        };
        claimed.insert(z);
        chosen[i] = Some(z.to_owned());
    }
}

/// Constant numeric factor of an expanded expression in SI (bare numbers
/// are read as already in SI), through negation and constant products or
/// quotients. Material parameters reach here already expanded to their
/// numeric bindings, so a constant parameter is accepted on the same terms.
fn const_factor(e: &Expr) -> Option<f64> {
    match &e.kind {
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => const_factor(expr).map(|v| -v),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => const_factor(expr),
        ExprKind::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        } => Some(const_factor(lhs)? * const_factor(rhs)?).filter(|v| v.is_finite()),
        ExprKind::Binary {
            op: BinOp::Div,
            lhs,
            rhs,
        } => {
            let divisor = const_factor(rhs)?;
            (divisor != 0.0)
                .then(|| const_factor(lhs).map(|v| v / divisor))
                .flatten()
        }
        ExprKind::Number(_) | ExprKind::Quantity { .. } => const_si(e).filter(|v| v.is_finite()),
        _ => None,
    }
}

/// The field inside a Laplacian application: div(grad(z)), or the
/// laplacian(z) / lap(z) call spellings.
fn laplacian_field(e: &Expr) -> Option<String> {
    match &e.kind {
        ExprKind::Divergence(inner) => match &inner.kind {
            ExprKind::Grad(field) => ident_name(field).map(str::to_owned),
            _ => None,
        },
        ExprKind::Call { callee, args }
            if matches!(ident_name(callee), Some("laplacian" | "lap")) && args.len() == 1 =>
        {
            match &args[0] {
                Argument::Positional(arg) => ident_name(arg).map(str::to_owned),
                Argument::Named { .. } => None,
            }
        }
        _ => None,
    }
}

/// (constant factor, field) for a scaled Laplacian leaf such as
/// a * div(grad(z)), div(grad(z)) / a or -div(grad(z)).
fn scaled_laplacian(e: &Expr) -> Option<(f64, String)> {
    match &e.kind {
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => scaled_laplacian(expr).map(|(c, z)| (-c, z)),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => scaled_laplacian(expr),
        ExprKind::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        } => match (const_factor(lhs), laplacian_field(rhs)) {
            (Some(c), Some(z)) => Some((c, z)),
            _ => match (const_factor(rhs), laplacian_field(lhs)) {
                (Some(c), Some(z)) => Some((c, z)),
                _ => None,
            },
        },
        ExprKind::Binary {
            op: BinOp::Div,
            lhs,
            rhs,
        } => {
            let c = const_factor(rhs)?;
            let z = laplacian_field(lhs)?;
            (c != 0.0).then_some((1.0 / c, z))
        }
        _ => laplacian_field(e).map(|z| (1.0, z)),
    }
}

/// (constant factor, field) for a scaled bare-field leaf: z, 2 * z, z / 2.
fn scaled_field(e: &Expr) -> Option<(f64, String)> {
    match &e.kind {
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => scaled_field(expr).map(|(c, z)| (-c, z)),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => scaled_field(expr),
        ExprKind::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        } => match (const_factor(lhs), ident_name(rhs)) {
            (Some(c), Some(z)) => Some((c, z.to_owned())),
            _ => match (const_factor(rhs), ident_name(lhs)) {
                (Some(c), Some(z)) => Some((c, z.to_owned())),
                _ => None,
            },
        },
        ExprKind::Binary {
            op: BinOp::Div,
            lhs,
            rhs,
        } => {
            let c = const_factor(rhs)?;
            let z = ident_name(lhs)?;
            (c != 0.0).then_some((1.0 / c, z.to_owned()))
        }
        _ => ident_name(e).map(|z| (1.0, z.to_owned())),
    }
}

/// Flatten an additive spine into signed leaves (+ keeps the sign,
/// -/negation flip it for the right operand).
fn collect_signed(e: &Expr, sign: f64, out: &mut Vec<(f64, Expr)>) {
    match &e.kind {
        ExprKind::Binary {
            op: BinOp::Add,
            lhs,
            rhs,
        } => {
            collect_signed(lhs, sign, out);
            collect_signed(rhs, sign, out);
        }
        ExprKind::Binary {
            op: BinOp::Sub,
            lhs,
            rhs,
        } => {
            collect_signed(lhs, sign, out);
            collect_signed(rhs, -sign, out);
        }
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => collect_signed(expr, -sign, out),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => collect_signed(expr, sign, out),
        _ => out.push((sign, e.clone())),
    }
}

/// Parse a Helmholtz algebraic law. On the lhs - rhs additive
/// decomposition, every leaf must be a constant multiple of the single
/// algebraic field z, a constant multiple of its Laplacian, or a
/// remainder term mentioning no pending algebraic field and no spatial
/// operator. Returns (z, a, expr) with a != 0 in the canonical residual
/// z - a*div(grad(z)) - expr == 0 (the lhs - rhs tree is divided by its
/// z coefficient, so a nonzero constant coefficient on z and either
/// overall sign are accepted). A zero Laplacian coefficient is the
/// pointwise case and returns None here.
fn parse_spatial(
    lhs: &Expr,
    rhs: &Expr,
    candidates: &HashSet<String>,
    eliminated: &HashSet<String>,
) -> Option<(String, f64, Expr)> {
    let pending: HashSet<&str> = candidates
        .iter()
        .map(String::as_str)
        .filter(|n| !eliminated.contains(*n))
        .collect();
    let mut leaves: Vec<(f64, Expr)> = Vec::new();
    collect_signed(lhs, 1.0, &mut leaves);
    collect_signed(rhs, -1.0, &mut leaves);
    let mut field: Option<String> = None;
    let mut coeff_z = 0.0_f64;
    let mut coeff_lap = 0.0_f64;
    let mut expr_terms: Vec<(f64, Expr)> = Vec::new();
    for (sign, leaf) in leaves {
        // Only a pending algebraic field can be the Helmholtz unknown;
        // a bare differential/prescribed field (or its Laplacian) is a
        // remainder term, handled by the `None` arm below.
        let classified = scaled_laplacian(&leaf)
            .filter(|(_, z)| pending.contains(z.as_str()))
            .map(|(factor, z)| (factor, z, true))
            .or_else(|| {
                scaled_field(&leaf)
                    .filter(|(_, z)| pending.contains(z.as_str()))
                    .map(|(factor, z)| (factor, z, false))
            });
        match classified {
            Some((factor, z, is_lap)) => {
                if !pending.contains(z.as_str()) {
                    return None;
                }
                match &field {
                    None => field = Some(z),
                    Some(existing) if *existing == z => {}
                    Some(_) => return None,
                }
                if is_lap {
                    coeff_lap += sign * factor;
                } else {
                    coeff_z += sign * factor;
                }
            }
            None => {
                let ids = idents_of(&leaf);
                if ids.iter().any(|n| pending.contains(n.as_str())) || contains_spatial(&leaf) {
                    return None;
                }
                expr_terms.push((sign, leaf));
            }
        }
    }
    let field = field?;
    if coeff_z == 0.0 || coeff_lap == 0.0 {
        return None;
    }
    let a = -coeff_lap / coeff_z;
    if !a.is_finite() || a == 0.0 {
        return None;
    }
    let span = lhs.span;
    let mut sum: Option<Expr> = None;
    for (sign, leaf) in expr_terms {
        let term = if sign < 0.0 {
            negated(&leaf, leaf.span)
        } else {
            leaf
        };
        sum = Some(match sum {
            None => term,
            Some(acc) => Expr::new(
                ExprKind::Binary {
                    op: BinOp::Add,
                    lhs: Box::new(acc),
                    rhs: Box::new(term),
                },
                span,
            ),
        });
    }
    let sum = sum.unwrap_or_else(|| Expr::new(ExprKind::Number("0".to_owned()), span));
    let expr = if coeff_z == 1.0 {
        negated(&sum, span)
    } else if coeff_z == -1.0 {
        sum
    } else {
        Expr::new(
            ExprKind::Binary {
                op: BinOp::Div,
                lhs: Box::new(negated(&sum, span)),
                rhs: Box::new(Expr::new(ExprKind::Number(coeff_z.to_string()), span)),
            },
            span,
        )
    };
    Some((field, a, expr))
}

fn negated(e: &Expr, span: Span) -> Expr {
    Expr::new(
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr: Box::new(e.clone()),
        },
        span,
    )
}

fn children(e: &Expr) -> Vec<&Expr> {
    match &e.kind {
        ExprKind::Ident(_)
        | ExprKind::Number(_)
        | ExprKind::Bool(_)
        | ExprKind::String(_)
        | ExprKind::GradOp => Vec::new(),
        ExprKind::InterpolatedString(parts) => parts
            .iter()
            .filter_map(|p| match p {
                StringPart::Expr(x) => Some(x),
                StringPart::Literal(_) => None,
            })
            .collect(),
        ExprKind::Tuple(items) => items.iter().collect(),
        ExprKind::Quantity { value, .. } => vec![value.as_ref()],
        ExprKind::Unary { expr, .. } => vec![expr.as_ref()],
        ExprKind::Binary { lhs, rhs, .. } => vec![lhs.as_ref(), rhs.as_ref()],
        ExprKind::Call { callee, args } => {
            let mut v = vec![callee.as_ref()];
            for a in args {
                v.push(match a {
                    Argument::Positional(x) => x,
                    Argument::Named { value, .. } => value,
                });
            }
            v
        }
        ExprKind::Member { base, .. } => vec![base.as_ref()],
        ExprKind::Index { base, index } => vec![base.as_ref(), index.as_ref()],
        ExprKind::Restrict { base, .. } => vec![base.as_ref()],
        ExprKind::Grad(x)
        | ExprKind::Divergence(x)
        | ExprKind::Curl(x)
        | ExprKind::MaterialDerivative(x)
        | ExprKind::Abs(x)
        | ExprKind::Where(x) => vec![x.as_ref()],
        ExprKind::Partial { expr, .. } => vec![expr.as_ref()],
        ExprKind::FrameConversion { expr, .. } => vec![expr.as_ref()],
        ExprKind::Integral { integrand, .. } => vec![integrand.as_ref()],
    }
}

fn walk(e: &Expr, f: &mut impl FnMut(&Expr)) {
    f(e);
    for c in children(e) {
        walk(c, f);
    }
}

fn idents_of(e: &Expr) -> HashSet<String> {
    let mut out = HashSet::new();
    walk(e, &mut |x| {
        if let ExprKind::Ident(name) = &x.kind {
            out.insert(name.clone());
        }
    });
    out
}

fn contains_partial(e: &Expr) -> bool {
    let mut found = false;
    walk(e, &mut |x| {
        if matches!(
            &x.kind,
            ExprKind::Partial { .. } | ExprKind::MaterialDerivative(_)
        ) {
            found = true;
        }
    });
    found
}

/// True when the expanded expression tree contains a spatial operator
/// (`grad`/`div`/`curl`, a partial or material derivative, or an
/// integral), so a law using it cannot be a per-cell pointwise
/// algebraic law.
fn contains_spatial(e: &Expr) -> bool {
    let mut found = false;
    walk(e, &mut |x| {
        let spatial = matches!(
            &x.kind,
            ExprKind::Grad(_)
                | ExprKind::Divergence(_)
                | ExprKind::Curl(_)
                | ExprKind::GradOp
                | ExprKind::Integral { .. }
                | ExprKind::MaterialDerivative(_)
                | ExprKind::Partial { .. }
        ) || matches!(&x.kind, ExprKind::Call { callee, .. } if matches!(ident_name(callee), Some("grad" | "div" | "curl" | "divergence" | "laplacian")));
        if spatial {
            found = true;
        }
    });
    found
}

fn contains_grad(e: &Expr) -> bool {
    let mut found = false;
    walk(e, &mut |x| {
        if matches!(&x.kind, ExprKind::Grad(_)) {
            found = true;
        }
    });
    found
}

fn collect_derivative_idents(e: &Expr, out: &mut HashSet<String>) {
    match &e.kind {
        ExprKind::Partial { var, expr } if var == "t" => {
            out.extend(idents_of(expr));
        }
        _ => {
            for c in children(e) {
                collect_derivative_idents(c, out);
            }
        }
    }
}

/// Replace identifier references by their substitution expressions,
/// preserving spans and every other node kind.
fn substitute(e: &Expr, map: &HashMap<String, Expr>) -> Expr {
    if let ExprKind::Ident(name) = &e.kind
        && let Some(replacement) = map.get(name)
    {
        return replacement.clone();
    }
    let sub = |x: &Expr| substitute(x, map);
    let boxed = |x: &Expr| Box::new(substitute(x, map));
    let kind = match &e.kind {
        ExprKind::Ident(n) => ExprKind::Ident(n.clone()),
        ExprKind::Number(n) => ExprKind::Number(n.clone()),
        ExprKind::Bool(b) => ExprKind::Bool(*b),
        ExprKind::String(s) => ExprKind::String(s.clone()),
        ExprKind::InterpolatedString(parts) => ExprKind::InterpolatedString(
            parts
                .iter()
                .map(|p| match p {
                    StringPart::Literal(s) => StringPart::Literal(s.clone()),
                    StringPart::Expr(x) => StringPart::Expr(sub(x)),
                })
                .collect(),
        ),
        ExprKind::Tuple(items) => ExprKind::Tuple(items.iter().map(&sub).collect()),
        ExprKind::Quantity { value, unit } => ExprKind::Quantity {
            value: boxed(value),
            unit: unit.clone(),
        },
        ExprKind::Unary { op, expr } => ExprKind::Unary {
            op: *op,
            expr: boxed(expr),
        },
        ExprKind::Binary { op, lhs, rhs } => ExprKind::Binary {
            op: *op,
            lhs: boxed(lhs),
            rhs: boxed(rhs),
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: boxed(callee),
            args: args
                .iter()
                .map(|a| match a {
                    Argument::Positional(x) => Argument::Positional(sub(x)),
                    Argument::Named { name, value } => Argument::Named {
                        name: name.clone(),
                        value: sub(value),
                    },
                })
                .collect(),
        },
        ExprKind::Member { base, name } => ExprKind::Member {
            base: boxed(base),
            name: name.clone(),
        },
        ExprKind::Index { base, index } => ExprKind::Index {
            base: boxed(base),
            index: boxed(index),
        },
        ExprKind::Restrict { base, surface } => ExprKind::Restrict {
            base: boxed(base),
            surface: surface.clone(),
        },
        ExprKind::Grad(x) => ExprKind::Grad(boxed(x)),
        ExprKind::GradOp => ExprKind::GradOp,
        ExprKind::Divergence(x) => ExprKind::Divergence(boxed(x)),
        ExprKind::Curl(x) => ExprKind::Curl(boxed(x)),
        ExprKind::Partial { var, expr } => ExprKind::Partial {
            var: var.clone(),
            expr: boxed(expr),
        },
        ExprKind::MaterialDerivative(x) => ExprKind::MaterialDerivative(boxed(x)),
        ExprKind::FrameConversion { target, expr } => ExprKind::FrameConversion {
            target: *target,
            expr: boxed(expr),
        },
        ExprKind::Integral {
            surface,
            integrand,
            measure,
        } => ExprKind::Integral {
            surface: surface.clone(),
            integrand: boxed(integrand),
            measure: measure.clone(),
        },
        ExprKind::Abs(x) => ExprKind::Abs(boxed(x)),
        ExprKind::Where(x) => ExprKind::Where(boxed(x)),
    };
    Expr::new(kind, e.span)
}

// ---- Tensor classification ----

struct TensorInfo {
    fields: Vec<String>,
    lets: Vec<String>,
}

fn is_tensor_type(name: &str) -> bool {
    matches!(name, "SymTensor" | "Symmetric2")
}

/// Detect tensor laws narrowly so ordinary scalar/vector programs (
/// including vector diffusion `div(k grad(v))`) are unaffected: a declared
/// `SymTensor` field, a `SymTensor`-typed `let`, divergence of a
/// tensor-typed name, or a symmetric-gradient pattern
/// (`transpose(grad(v))` / `(grad(v))^T`) marks the program.
fn detect_tensor(declarations: &[&physis_syntax::ast::Field], laws: &[&Law]) -> Option<TensorInfo> {
    let fields: Vec<String> = declarations
        .iter()
        .filter(|f| is_tensor_type(&f.ty.name))
        .map(|f| f.name.clone())
        .collect();
    let mut tensor_names: HashSet<String> = fields.iter().cloned().collect();
    let mut lets: Vec<String> = Vec::new();
    let mut pattern = false;
    let mut scan = |e: &Expr, tensor_names: &HashSet<String>| {
        walk(e, &mut |x| match &x.kind {
            ExprKind::Call { callee, args }
                if ident_name(callee) == Some("transpose")
                    && args.iter().any(|a| match a {
                        Argument::Positional(v) => contains_grad(v),
                        Argument::Named { value, .. } => contains_grad(value),
                    }) =>
            {
                pattern = true;
            }
            ExprKind::Binary {
                op: BinOp::Pow,
                lhs,
                rhs,
            } if ident_name(rhs) == Some("T") && contains_grad(lhs) => {
                pattern = true;
            }
            ExprKind::Divergence(inner)
                if ident_name(inner).is_some_and(|n| tensor_names.contains(n)) =>
            {
                pattern = true;
            }
            _ => {}
        });
    };
    for law in laws {
        for stmt in &law.body {
            match stmt {
                Stmt::Let {
                    name, ty, value, ..
                } => {
                    if ty.as_ref().is_some_and(|t| is_tensor_type(&t.name)) {
                        tensor_names.insert(name.clone());
                        if !lets.contains(name) {
                            lets.push(name.clone());
                        }
                    }
                    scan(value, &tensor_names);
                }
                Stmt::Equation { lhs, rhs, .. } => {
                    scan(lhs, &tensor_names);
                    scan(rhs, &tensor_names);
                }
                Stmt::Assign { target, value, .. } => {
                    scan(target, &tensor_names);
                    scan(value, &tensor_names);
                }
            }
        }
    }
    if fields.is_empty() && lets.is_empty() && !pattern {
        None
    } else {
        Some(TensorInfo { fields, lets })
    }
}

fn stmt_idents(stmt: &Stmt) -> HashSet<String> {
    let mut out = HashSet::new();
    match stmt {
        Stmt::Let { value, .. } => out.extend(idents_of(value)),
        Stmt::Equation { lhs, rhs, .. } => {
            out.extend(idents_of(lhs));
            out.extend(idents_of(rhs));
        }
        Stmt::Assign { target, value, .. } => {
            out.extend(idents_of(target));
            out.extend(idents_of(value));
        }
    }
    out
}

fn has_vector_derivative(e: &Expr, vectors: &HashSet<String>) -> bool {
    let mut found = false;
    walk(e, &mut |x| {
        if let ExprKind::Partial { var, expr } = &x.kind
            && var == "t"
            && idents_of(expr).iter().any(|n| vectors.contains(n))
        {
            found = true;
        }
    });
    found
}

/// Numeric literal value converted to `target` SI units. Bare numbers are
/// read as already in the target unit.
fn numeric_si(e: &Expr, target: &str) -> Option<f64> {
    match &e.kind {
        ExprKind::Number(s) => s.parse().ok().filter(|v: &f64| v.is_finite()),
        ExprKind::Quantity { value, unit } => {
            let v = numeric_si(value, target)?;
            let factor = parse_unit(&unit.text)
                .ok()?
                .conversion_factor(&parse_unit(target).ok()?)?;
            Some(v * factor)
        }
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => numeric_si(expr, target).map(|v| -v),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => numeric_si(expr, target),
        _ => None,
    }
}

fn const_si(e: &Expr) -> Option<f64> {
    match &e.kind {
        ExprKind::Number(s) => s.parse().ok().filter(|v: &f64| v.is_finite()),
        ExprKind::Quantity { value, unit } => {
            const_si(value).and_then(|v| parse_unit(&unit.text).ok().map(|u| v * u.scale()))
        }
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => const_si(expr).map(|v| -v),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => const_si(expr),
        _ => None,
    }
}

/// Constant vector initial value: a tuple of numeric literals, optionally
/// carrying one quantity unit. Anything coordinate-, time- or
/// field-dependent returns `None`.
fn constant_vector(init: Option<&Expr>, dim: usize) -> Option<Vec<f64>> {
    let init = init?;
    match &init.kind {
        ExprKind::Tuple(items) if items.len() == dim => items.iter().map(const_si).collect(),
        ExprKind::Quantity { value, unit } => {
            let ExprKind::Tuple(items) = &value.kind else {
                return None;
            };
            if items.len() != dim {
                return None;
            }
            let scale = parse_unit(&unit.text).ok()?.scale();
            items
                .iter()
                .map(|x| const_si(x).map(|v| v * scale))
                .collect()
        }
        _ => None,
    }
}

/// Whether a declaration is a scalar temperature field: declared in a
/// kelvin-like unit, or named `temperature` / `temp` / `T` / `theta`.
fn is_temperature_scalar(f: &physis_syntax::ast::Field) -> bool {
    if f.ty.name != "Scalar" {
        return false;
    }
    let kelvin = f.ty.unit.as_ref().is_some_and(|u| {
        matches!(
            u.text.trim(),
            "K" | "kelvin" | "Kelvin" | "°C" | "degC" | "celsius" | "Celsius"
        )
    });
    kelvin
        || matches!(
            f.name.as_str(),
            "temperature" | "temp" | "T" | "theta" | "Temperature"
        )
}

/// Find the temperature field accepted for thermoelastic dispatch: the
/// first scalar temperature field (declaration order) mentioned in a
/// single law statement that also mentions the declared stress field, or
/// defines a `SymTensor`-typed `let`. Identifiers are taken from the raw
/// statement unioned with its `let`-expanded form, so a temperature
/// reached through a local binding still counts. This raw-plus-expanded
/// co-occurrence is the documented accepted pattern; no attempt is made
/// to parse a specific algebraic stress law.
fn thermo_temperature_in(
    items: &[Item],
    dim: usize,
    declarations: &[&physis_syntax::ast::Field],
    laws: &[&Law],
    stress_name: Option<&str>,
) -> Option<String> {
    let candidates: Vec<String> = declarations
        .iter()
        .filter(|f| is_temperature_scalar(f))
        .map(|f| f.name.clone())
        .collect();
    for candidate in &candidates {
        for law in laws {
            let ctx = Context::new(items, dim, &[], Some(law));
            for stmt in &law.body {
                let mut ids = stmt_idents(stmt);
                let exprs: Vec<&Expr> = match stmt {
                    Stmt::Let { value, .. } => vec![value],
                    Stmt::Equation { lhs, rhs, .. } => vec![lhs, rhs],
                    Stmt::Assign { target, value, .. } => vec![target, value],
                };
                for expr in exprs {
                    if let Ok(expanded) = ctx.expand(expr) {
                        ids.extend(idents_of(&expanded));
                    }
                }
                if !ids.contains(candidate) {
                    continue;
                }
                let stress_mention = stress_name.is_some_and(|s| ids.contains(s))
                    || matches!(stmt, Stmt::Let { ty: Some(t), .. } if is_tensor_type(&t.name));
                if stress_mention {
                    return Some(candidate.clone());
                }
            }
        }
    }
    None
}

/// The thermal stresses elasticity dispatch can apply:
/// `coefficient * (temperature - reference) * I`.
struct ThermalStress {
    temperature: String,
    /// In plane stress, where `lambda` is the plane-stress constant, and in
    /// plane strain, where it is the ordinary Lame constant.
    coefficients: [f64; 2],
    reference: f64,
}

impl ThermalStress {
    /// The coefficient of the stress that an expanded expression is, if it is
    /// exactly one of these.
    fn coefficient(&self, e: &Expr) -> Option<f64> {
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs();
        let found = affine_in(e, &self.temperature).filter(|found| found.tensor)?;
        self.coefficients.into_iter().find(|&coefficient| {
            near(found.slope, coefficient) && near(found.constant, -coefficient * self.reference)
        })
    }
}

/// `constant + slope * temperature`, times the identity when `tensor`.
#[derive(Clone, Copy)]
struct Affine {
    constant: f64,
    slope: f64,
    tensor: bool,
}

/// Read an expanded expression as affine in one field, or `None`.
fn affine_in(e: &Expr, field: &str) -> Option<Affine> {
    let scalar = |constant, slope| Affine {
        constant,
        slope,
        tensor: false,
    };
    let scaled = |a: Affine, factor: f64, tensor| Affine {
        constant: a.constant * factor,
        slope: a.slope * factor,
        tensor,
    };
    match &e.kind {
        ExprKind::Number(_) | ExprKind::Quantity { .. } => const_si(e).map(|v| scalar(v, 0.0)),
        ExprKind::Ident(name) if name == field => Some(scalar(0.0, 1.0)),
        ExprKind::Ident(name) if name == "I" => Some(Affine {
            constant: 1.0,
            slope: 0.0,
            tensor: true,
        }),
        ExprKind::Unary { op, expr } => {
            let a = affine_in(expr, field)?;
            match op {
                UnaryOp::Neg => Some(scaled(a, -1.0, a.tensor)),
                UnaryOp::Pos => Some(a),
                _ => None,
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let (a, b) = (affine_in(lhs, field)?, affine_in(rhs, field)?);
            match op {
                BinOp::Add | BinOp::Sub if a.tensor == b.tensor => {
                    let sign = if *op == BinOp::Sub { -1.0 } else { 1.0 };
                    Some(Affine {
                        constant: a.constant + sign * b.constant,
                        slope: a.slope + sign * b.slope,
                        tensor: a.tensor,
                    })
                }
                BinOp::Mul if !(a.tensor && b.tensor) => {
                    let tensor = a.tensor || b.tensor;
                    if a.slope == 0.0 {
                        Some(scaled(b, a.constant, tensor))
                    } else if b.slope == 0.0 {
                        Some(scaled(a, b.constant, tensor))
                    } else {
                        None
                    }
                }
                BinOp::Div if !b.tensor && b.slope == 0.0 && b.constant != 0.0 => {
                    Some(scaled(a, 1.0 / b.constant, a.tensor))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Elasticity dispatch integrates `du/dt = v` and `rho dv/dt = div(sigma)`
/// (or `rho d2u/dt2 = div(sigma)` without a velocity field) with the
/// material's own stress law, plus its own thermal stress. It never reads the
/// statements again, so reject any that says something else instead of
/// dropping it. Returns the coefficient of the thermal stress it declares.
#[allow(clippy::too_many_arguments)]
fn check_elastic_equations(
    items: &[Item],
    laws: &[&Law],
    dim: usize,
    displacement: &str,
    velocity: Option<&str>,
    stress: &str,
    rho: f64,
    thermal: Option<&ThermalStress>,
) -> Result<Option<f64>, Error> {
    let close = |value: Option<f64>, expected: f64| {
        value.is_some_and(|v| (v - expected).abs() <= 1e-9 * expected.abs())
    };
    let time_derivative = |e: &Expr| match &e.kind {
        ExprKind::Partial { var, expr } if var == "t" => Some((**expr).clone()),
        ExprKind::MaterialDerivative(expr) => Some((**expr).clone()),
        _ => None,
    };
    // The rate of the momentum balance: `dv/dt`, or `d2u/dt2`.
    let acceleration = |e: &Expr| {
        time_derivative(e).is_some_and(|inner| match velocity {
            Some(v) => ident_name(&inner) == Some(v),
            None => time_derivative(&inner).is_some_and(|u| ident_name(&u) == Some(displacement)),
        })
    };
    let divergence = |e: &Expr| matches!(&e.kind, ExprKind::Divergence(inner) if ident_name(inner) == Some(stress));
    // `div(sigma) / rho`, however the density is written.
    let specific_force = |e: &Expr| match &e.kind {
        ExprKind::Binary {
            op: BinOp::Div,
            lhs,
            rhs,
        } => divergence(lhs) && close(const_factor(rhs), rho),
        ExprKind::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        } => {
            (divergence(lhs) && close(const_factor(rhs), 1.0 / rho))
                || (divergence(rhs) && close(const_factor(lhs), 1.0 / rho))
        }
        _ => divergence(e) && close(Some(1.0), rho),
    };
    let inertia = |e: &Expr| match &e.kind {
        ExprKind::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        } => {
            (acceleration(lhs) && close(const_factor(rhs), rho))
                || (acceleration(rhs) && close(const_factor(lhs), rho))
        }
        _ => false,
    };
    let ignored = |law: &Law, stmt: &Stmt| {
        Error::new(
            stmt.span(),
            format!(
                "law '{}': elasticity runs only `d/dt({displacement}) == {}` and `d/dt({}) == div({stress}) / rho` with the material's density {rho} kg/m^3; this equation would be ignored (body forces, damping, extra factors, stress laws and other fields are not supported here)",
                law.name,
                velocity.unwrap_or("v"),
                velocity.map_or_else(|| format!("d/dt({displacement})"), str::to_owned),
            ),
        )
    };
    let (mut kinematic, mut momentum) = (0, 0);
    let mut declared = None;
    for law in laws {
        let ctx = Context::new(items, dim, &[], Some(law));
        for (index, stmt) in law.body.iter().enumerate() {
            let (lhs, rhs) = match stmt {
                Stmt::Let { name, value, .. } => {
                    // A used binding is checked where it is used.
                    let used = law
                        .body
                        .iter()
                        .enumerate()
                        .any(|(i, other)| i != index && stmt_idents(other).contains(name));
                    if used {
                        continue;
                    }
                    let value = ctx.expand(value)?;
                    if let Some(found) = thermal.and_then(|t| t.coefficient(&value)) {
                        if *declared.get_or_insert(found) == found {
                            continue;
                        }
                        return Err(Error::new(
                            stmt.span(),
                            format!(
                                "law '{}': `let {name}` states a second, different thermal stress",
                                law.name
                            ),
                        ));
                    }
                    let expected = thermal.map_or_else(
                        || "no thermal stress applies to this program (that needs `alpha` in the material and a temperature field)".to_owned(),
                        |t| format!("the thermal stress applied is `-(3 * lambda + 2 * lame_mu) * alpha * ({0} - t_ref) * I` in plane strain, or `-2 * (lambda + lame_mu) * alpha * ({0} - t_ref) * I` in plane stress", t.temperature),
                    );
                    return Err(Error::new(
                        stmt.span(),
                        format!(
                            "law '{}': `let {name}` is not used by any equation and would be ignored; {expected}",
                            law.name
                        ),
                    ));
                }
                Stmt::Equation { lhs, rhs, .. } => (ctx.expand(lhs)?, ctx.expand(rhs)?),
                Stmt::Assign { .. } => return Err(ignored(law, stmt)),
            };
            let sides = [(&lhs, &rhs), (&rhs, &lhs)];
            if velocity.is_some_and(|v| {
                sides.iter().any(|(a, b)| {
                    time_derivative(a).is_some_and(|d| ident_name(&d) == Some(displacement))
                        && ident_name(b) == Some(v)
                })
            }) {
                kinematic += 1;
            } else if sides.iter().any(|(a, b)| {
                (acceleration(a) && specific_force(b)) || (inertia(a) && divergence(b))
            }) {
                momentum += 1;
            } else {
                return Err(ignored(law, stmt));
            }
        }
    }
    let expected = usize::from(velocity.is_some());
    if momentum != 1 || kinematic != expected {
        return Err(Error::new(
            // Eligibility needs a momentum law, so there is a first one.
            laws[0].span,
            format!(
                "elasticity needs exactly one momentum equation and {expected} kinematic equation(s); found {momentum} and {kinematic}"
            ),
        ));
    }
    Ok(declared)
}

/// Build a tensor-classified program. Isotropic elasticity requires a 2D
/// domain, a vector displacement field (named `u` when present, else the
/// first vector field), a declared symmetric tensor stress field, numeric
/// Lame parameters from a flat material binding (`lambda` plus `lame_mu` /
/// `shear_modulus` / `mu`, all in Pa; `rho`/`rho0` in kg/m³ defaults to 1),
/// a momentum law differentiating a vector field, and a law mentioning
/// the stress field. Anything less falls back to `TensorLaw`. Elastic
/// dispatch additionally supports only constant displacement and zero
/// velocity initial values; other forms are a compile error here.
/// Thermoelastic dispatch (`ThermoElastic2d`) further requires the
/// accepted pattern documented on [`TensorClassification`]: the same flat
/// material binding provides `alpha` / `thermal_expansion` (1/K), and a
/// temperature scalar field is mentioned in a stress statement.
/// Anisotropic dispatch instead requires numeric Voigt coefficients
/// `c11` / `c22` / `c12` / `c66` (Pa, with `c16` / `c26` optional) in a
/// flat material binding, no Lame parameters, and a positive definite
/// stiffness matrix; supplying both stiffness specifications, an
/// indefinite matrix, or `alpha` with the `c..` coefficients on an
/// otherwise dispatchable pattern is a compile error at the material.
/// One `Field` entry is stored per declared field (vector and tensor
/// fields are single entries; `run` fills them with flattened values).
fn compile_tensor(
    items: &[Item],
    solve: &Solve,
    declarations: &[&physis_syntax::ast::Field],
    laws: &[&Law],
    grid: Grid,
    info: TensorInfo,
) -> Result<Program, Error> {
    let stress_decl = declarations.iter().find(|f| is_tensor_type(&f.ty.name));
    let disp_decl = declarations
        .iter()
        .find(|f| f.ty.name == "Vector" && f.name == "u")
        .or_else(|| declarations.iter().find(|f| f.ty.name == "Vector"));
    let mut params: Option<(f64, f64, f64, Option<f64>, f64)> = None;
    // (packed [C11, C22, C12, C66, C16, C26], rho, alpha) from the first
    // flat material binding with all required Voigt coefficients.
    let mut aniso_params: Option<([f64; 6], f64, Option<f64>)> = None;
    let mut aniso_span: Option<Span> = None;
    let mut ambiguous_span: Option<Span> = None;
    for item in items {
        let Item::Material(m) = item else { continue };
        let entry_si = |names: &[&str], target: &str, m: &physis_syntax::ast::Material| {
            names.iter().find_map(|n| {
                m.entries
                    .iter()
                    .find(|b| b.name == *n)
                    .and_then(|b| numeric_si(&b.value, target))
            })
        };
        let lambda = entry_si(&["lambda"], "Pa", m);
        let mu = entry_si(&["lame_mu", "shear_modulus", "mu"], "Pa", m);
        let rho = entry_si(&["rho", "rho0"], "kg/m³", m).unwrap_or(1.0);
        let alpha = entry_si(&["alpha", "thermal_expansion"], "1/K", m);
        let t_ref = entry_si(
            &["t_ref", "reference_temperature", "temp_ref", "T_ref"],
            "K",
            m,
        )
        .unwrap_or(0.0);
        let c11 = entry_si(&["c11"], "Pa", m);
        let c22 = entry_si(&["c22"], "Pa", m);
        let c12 = entry_si(&["c12"], "Pa", m);
        let c66 = entry_si(&["c66"], "Pa", m);
        let c16 = entry_si(&["c16"], "Pa", m);
        let c26 = entry_si(&["c26"], "Pa", m);
        let iso_present = lambda.is_some() && mu.is_some();
        let stiffness_present = [c11, c22, c12, c66, c16, c26].iter().any(Option::is_some);
        if iso_present && stiffness_present && ambiguous_span.is_none() {
            ambiguous_span = Some(m.span);
        }
        if iso_present && params.is_none() {
            params = Some((lambda.unwrap(), mu.unwrap(), rho, alpha, t_ref));
        }
        if let (Some(c11), Some(c22), Some(c12), Some(c66)) = (c11, c22, c12, c66)
            && aniso_params.is_none()
        {
            aniso_params = Some((
                [c11, c22, c12, c66, c16.unwrap_or(0.0), c26.unwrap_or(0.0)],
                rho,
                alpha,
            ));
            aniso_span = Some(m.span);
        }
    }
    let vectors: HashSet<String> = declarations
        .iter()
        .filter(|f| f.ty.name == "Vector")
        .map(|f| f.name.clone())
        .collect();
    let momentum = laws.iter().any(|law| {
        law.body.iter().any(|s| match s {
            Stmt::Equation { lhs, rhs, .. } => {
                has_vector_derivative(lhs, &vectors) || has_vector_derivative(rhs, &vectors)
            }
            _ => false,
        })
    });
    let stress_in_laws = stress_decl.is_some_and(|sd| {
        laws.iter()
            .any(|law| law.body.iter().any(|s| stmt_idents(s).contains(&sd.name)))
    });
    let pattern =
        grid.dim == 2 && disp_decl.is_some() && stress_decl.is_some() && momentum && stress_in_laws;
    if pattern {
        if let Some(span) = ambiguous_span {
            return Err(Error::new(
                span,
                "ambiguous stiffness specification: material provides both Lame parameters (lambda/lame_mu) and anisotropic Voigt stiffness coefficients (c11/c22/c12/c66); specify exactly one stiffness specification",
            ));
        }
        if let Some((_, _, alpha)) = aniso_params
            && alpha.is_some()
        {
            return Err(Error::new(
                aniso_span.expect("anisotropic material span"),
                "anisotropic thermoelasticity is not dispatched: material provides a thermal expansion coefficient (alpha) together with anisotropic Voigt stiffness coefficients (c11/c22/c12/c66); use the isotropic thermoelastic pattern (lambda/lame_mu plus alpha) or remove alpha",
            ));
        }
        if let Some((packed, _, _)) = aniso_params
            && let Err(err) = crate::tensor::validate_stiffness_matrix(
                &crate::tensor::voigt_stiffness_matrix(&packed),
            )
        {
            return Err(Error::new(
                aniso_span.expect("anisotropic material span"),
                format!(
                    "invalid anisotropic stiffness specification: {err}; the Voigt stiffness matrix [C11, C22, C12, C66, C16, C26] must be positive definite"
                ),
            ));
        }
    }
    let eligible_iso = pattern
        && params.is_some_and(|(l, mu, rho, alpha, t_ref)| {
            l.is_finite()
                && mu.is_finite()
                && rho.is_finite()
                && rho > 0.0
                && l + 2.0 * mu > 0.0
                && alpha.is_none_or(|a| a.is_finite())
                && t_ref.is_finite()
        });
    let eligible_aniso = pattern
        && aniso_params.is_some_and(|(packed, rho, _)| {
            rho.is_finite()
                && rho > 0.0
                && packed.iter().all(|v| v.is_finite())
                && crate::tensor::validate_stiffness_matrix(&crate::tensor::voigt_stiffness_matrix(
                    &packed,
                ))
                .is_ok()
        });
    let eligible = eligible_iso || eligible_aniso;
    // Thermoelastic acceptance (see `TensorClassification`): a temperature
    // scalar mentioned in a stress statement, plus a finite alpha binding
    // in the same flat material binding that supplied lambda/mu.
    let temp_name = thermo_temperature_in(
        items,
        grid.dim,
        declarations,
        laws,
        stress_decl.map(|d| d.name.as_str()),
    );
    let thermal_alpha = params
        .and_then(|p| p.3)
        .filter(|a| a.is_finite() && temp_name.is_some());
    let thermo = eligible_iso && thermal_alpha.is_some();
    let (alpha, t_ref) = if thermo {
        (
            thermal_alpha.expect("thermoelastic alpha"),
            params.expect("eligible parameters").4,
        )
    } else {
        (0.0, 0.0)
    };
    let mut expansion = alpha;
    let mut disp_init = [0.0_f64; 2];
    if eligible {
        let d = disp_decl.expect("eligible displacement");
        let init = constant_vector(d.init.as_ref(), 2).ok_or_else(|| {
            Error::new(
                d.span,
                format!("field '{}': unsupported initial form for isotropic elasticity dispatch: only a constant vector initial value is supported (with zero velocity); use the physis_equations::tensor::Elasticity2d library API for coordinate-dependent initial displacement", d.name),
            )
        })?;
        disp_init = [init[0], init[1]];
        let rho = if eligible_aniso {
            aniso_params.expect("eligible anisotropic parameters").1
        } else {
            params.expect("eligible parameters").2
        };
        let velocity = declarations
            .iter()
            .find(|f| f.ty.name == "Vector" && f.name != d.name);
        let declared = check_elastic_equations(
            items,
            laws,
            grid.dim,
            &d.name,
            velocity.map(|f| f.name.as_str()),
            &stress_decl.expect("eligible stress").name,
            rho,
            thermo
                .then(|| {
                    let (lambda, mu, ..) = params.expect("eligible parameters");
                    ThermalStress {
                        temperature: temp_name.clone().expect("thermoelastic temperature"),
                        coefficients: [
                            -2.0 * (lambda + mu) * alpha,
                            -(3.0 * lambda + 2.0 * mu) * alpha,
                        ],
                        reference: t_ref,
                    }
                })
                .as_ref(),
        )?;
        // The solver takes the free expansion within the plane.
        if let (Some(coefficient), Some((lambda, mu, ..))) = (declared, params) {
            expansion = coefficient / (-2.0 * (lambda + mu));
        }
        for vd in declarations
            .iter()
            .filter(|f| f.ty.name == "Vector" && f.name != d.name)
        {
            if constant_vector(vd.init.as_ref(), 2) != Some(vec![0.0, 0.0]) {
                return Err(Error::new(
                    vd.span,
                    format!(
                        "field '{}': unsupported initial form for isotropic elasticity dispatch: only zero velocity initial values are supported; use the physis_equations::tensor::Elasticity2d library API for nonzero initial velocity",
                        vd.name
                    ),
                ));
            }
        }
    }
    let scalar_names: Vec<String> = declarations
        .iter()
        .filter(|f| f.ty.name == "Scalar")
        .map(|f| f.name.clone())
        .collect();
    let global = Context::new(items, grid.dim, &scalar_names, None);
    let mut fields = Vec::with_capacity(declarations.len());
    for f in declarations {
        let unit =
            f.ty.unit
                .as_ref()
                .map_or_else(|| "1".to_owned(), |u| u.text.clone());
        let initial = if f.ty.name == "Scalar" {
            global.initial(f).unwrap_or(Scalar::Const(0.0))
        } else if eligible && disp_decl.is_some_and(|d| d.name == f.name) {
            Scalar::Const(disp_init[0])
        } else {
            Scalar::Const(0.0)
        };
        fields.push(Field {
            name: f.name.clone(),
            unit,
            initial,
        });
    }
    let classification = if eligible_aniso {
        TensorClassification::AnisotropicElasticity2d {
            c: aniso_params.expect("eligible anisotropic parameters").0,
        }
    } else if eligible {
        let (l, mu, ..) = params.expect("eligible parameters");
        if thermo {
            TensorClassification::ThermoElastic2d {
                lambda: l,
                mu,
                alpha: thermal_alpha.expect("thermoelastic alpha"),
            }
        } else {
            TensorClassification::IsotropicElasticity2d { lambda: l, mu }
        }
    } else if !info.fields.is_empty() {
        TensorClassification::TensorLaw {
            fields: info.fields,
        }
    } else {
        TensorClassification::TensorLaw { fields: info.lets }
    };
    let elasticity = if eligible {
        let (l, mu, rho, stiffness) = if eligible_aniso {
            let (packed, rho, _) = aniso_params.expect("eligible anisotropic parameters");
            (
                packed[2],
                packed[3],
                rho,
                Some(crate::tensor::voigt_stiffness_matrix(&packed)),
            )
        } else {
            let (l, mu, rho, ..) = params.expect("eligible parameters");
            (l, mu, rho, None)
        };
        let pos = |name: &str| {
            fields
                .iter()
                .position(|x| x.name == name)
                .expect("declared field stored")
        };
        let d_name = disp_decl.expect("eligible displacement").name.clone();
        let s_name = stress_decl.expect("eligible stress").name.clone();
        let velocity = declarations
            .iter()
            .find(|f| f.ty.name == "Vector" && f.name != d_name)
            .map(|f| pos(&f.name));
        let temperature = if thermo {
            temp_name.as_ref().map(|name| pos(name))
        } else {
            None
        };
        Some(ElasticitySpec {
            lambda: l,
            mu,
            rho,
            displacement: pos(&d_name),
            stress: pos(&s_name),
            velocity,
            init: disp_init,
            alpha: expansion,
            t_ref,
            temperature,
            stiffness,
        })
    } else {
        None
    };
    let mut program = Program {
        grid,
        mask: None,
        fields,
        equations: Vec::new(),
        algebraic_eliminated: Vec::new(),
        derived: Vec::new(),
        dae_pointwise: Vec::new(),
        dae_residuals: Vec::new(),
        dae_pointwise_indices: Vec::new(),
        dae_spatial: None,
        dae_spatial_spec: None,
        tensor_classification: classification,
        elasticity,
        advection_classification: AdvectionClassification::None,
        duration: positive(&solve.horizon, "s", None)?,
        courant: 0.5,
        max_dt: None,
        fixed_dt: false,
        diffusion_scheme: DiffusionScheme::default(),
        integrator: crate::Integrator::default(),
    };
    settings(solve, &mut program)?;
    if program.elasticity.is_some() {
        crate::runtime::elastic_step(&program)
            .map_err(|message| Error::new(solve.span, message))?;
    }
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
