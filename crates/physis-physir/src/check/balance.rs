//! Dimensional balance, frame and topological-form checks for declarations.

use physis_core::{Base, Dimension, parse_unit};
use physis_syntax::Span;
use physis_syntax::ast::{
    Argument, BinOp, Body, Domain, DomainSet, Expr, ExprKind, Field, Function, Law, Member, Stmt,
    TypeRef,
};

use crate::calculus::{
    Equation, FieldFormError, Form, Frame, Scope, Statics, Term, TermKind, check_equation,
    check_forms, check_frames, divergence_form, field_form, simplify,
};
use crate::check::conservation::check_conservation;
use crate::check::geometry::{
    BoxError, DimensionConflict, body_property, body_shape, box_attribute, coordinate_unit,
    domain_space, length_components, length_value, named_argument, parse_box, shape_space,
};
use crate::check::world::{
    World, domain_names, dotted_name, error, expressions_identifiers, removed_names,
    statics_from_type_ref, value_references, warning,
};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// Anchors a diagnostic at the expression that provoked it.
fn anchored(mut diagnostic: CheckDiagnostic, span: Span) -> CheckDiagnostic {
    diagnostic.fill_span(span);
    diagnostic
}

/// Checks a domain declaration.
pub(crate) fn check_domain(world: &World, domain: &Domain) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    if let Some(embedding) = &domain.embedded_in
        && !world.domains.contains(embedding)
    {
        diagnostics.push(error(
            &domain.name,
            DiagnosticKind::UndefinedReference {
                name: embedding.clone(),
            },
            format!("embedded in unknown domain `{embedding}`"),
        ));
    }
    let attribute_values: Vec<Expr> = domain
        .attributes
        .iter()
        // Boundary modes are enum values, not references to fields.
        .filter(|attribute| attribute.name != "boundary")
        .map(|attribute| attribute.value.clone())
        .collect();
    for name in value_references(&world.scope, attribute_values.iter()) {
        if !is_known_parameter(world, &name) && !is_builtin_name(&name) {
            diagnostics.push(error(
                &domain.name,
                DiagnosticKind::UndefinedReference { name: name.clone() },
                format!("domain attribute references unknown parameter `{name}`"),
            ));
        }
    }
    for (index, attr) in domain
        .attributes
        .iter()
        .filter(|a| a.name == "region")
        .enumerate()
    {
        let valid = matches!(&attr.value.kind, ExprKind::Ident(id)
            if world.fields.get(id).and_then(|f| f.domain.as_ref()) == Some(&domain.name)
                && world.scope.symbol(id).is_some_and(|s| s.statics.form == Form::Point));
        if index > 0 || !valid {
            let detail = if index > 0 {
                "can only be set once"
            } else {
                "must name a scalar field on this domain"
            };
            diagnostics.push(anchored(
                error(
                    &domain.name,
                    DiagnosticKind::DomainAttribute {
                        attribute: attr.name.clone(),
                        detail: detail.into(),
                    },
                    format!("`region` {detail}"),
                ),
                attr.value.span,
            ));
        }
    }
    diagnostics.extend(crate::check::bindings::check_domain_attributes(domain));
    check_domain_geometry(&domain.name, domain, &mut diagnostics);
    diagnostics
}

/// Checks a domain's type name and its `box:` attribute.
fn check_domain_geometry(
    declaration: &str,
    domain: &Domain,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let Some(space) = domain_space(&domain.ty.name) else {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::UnknownGeometryType {
                name: domain.ty.name.clone(),
            },
            format!(
                "domain `{declaration}` has unknown geometry type `{}`; expected a `Volume2D`, `Volume3D`, `SoftVolume2D`, `SoftVolume3D`, `TubeNetwork2D` or `TubeNetwork3D` domain",
                domain.ty.name
            ),
        ));
        return;
    };
    let Some(value) = box_attribute(domain) else {
        return;
    };
    let coordinate = coordinate_unit(domain);
    match parse_box(value, space, &coordinate) {
        Ok(found) => {
            if !coordinate.dimension().is_dimensionless() && found.dimension != *coordinate.dimension()
            {
                diagnostics.push(anchored(
                    error(
                        declaration,
                        DiagnosticKind::DimensionMismatch {
                            left: *coordinate.dimension(),
                            right: found.dimension,
                        },
                        format!(
                            "the box of `{declaration}` spans `{}` but a `{}` domain coordinates in `{}`",
                            found.dimension,
                            domain.ty.name,
                            coordinate.dimension()
                        ),
                    ),
                    value.span,
                ));
            }
            if found
                .lo
                .iter()
                .zip(&found.hi)
                .any(|(low, high)| high <= low)
            {
                diagnostics.push(error(
                    declaration,
                    DiagnosticKind::DomainAttribute {
                        attribute: "box".to_string(),
                        detail: "range endpoints must increase".to_string(),
                    },
                    format!(
                        "the box of `{declaration}` must have increasing ranges, e.g. `0..2`"
                    ),
                ));
            }
        }
        Err(BoxError::Arity { expected, found }) => diagnostics.push(anchored(
            error(
                declaration,
                DiagnosticKind::DomainBoxArity {
                    domain: declaration.to_string(),
                    expected,
                    found,
                },
                format!(
                    "domain `{declaration}` is {} (`{}`) but its box has {found} component(s); a {} box needs {expected}",
                    space.label(),
                    domain.ty.name,
                    space.label()
                ),
            ),
            value.span,
        )),
        Err(BoxError::DimensionMismatch(conflict)) => {
            let DimensionConflict { left, right } = *conflict;
            diagnostics.push(anchored(
                error(
                    declaration,
                    DiagnosticKind::DimensionMismatch { left, right },
                    format!("the box of `{declaration}` mixes `{left}` and `{right}` components"),
                ),
                value.span,
            ));
        }
        Err(BoxError::NotRange) => diagnostics.push(anchored(
            error(
                declaration,
                DiagnosticKind::TopologicalForm {
                    detail: format!(
                        "the box of `{declaration}` must be a tuple of `lo..hi` ranges"
                    ),
                },
                format!(
                    "the box of `{declaration}` must be a tuple of `lo..hi` ranges"
                ),
            ),
            value.span,
        )),
        Err(BoxError::UnknownUnit(unit)) => diagnostics.push(anchored(
            error(
                declaration,
                DiagnosticKind::UnitNotParseable { unit: unit.clone() },
                format!("the box of `{declaration}` has an unparseable unit `{unit}`"),
            ),
            value.span,
        )),
    }
}

/// Checks that a body's shape is a known one and that its region stays inside
/// the box of every domain that bounds the same space.
pub(crate) fn check_body_geometry(world: &World, body: &Body) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    let Some((shape, args)) = body_shape(body) else {
        return diagnostics;
    };
    let Some(space) = shape_space(shape) else {
        diagnostics.push(error(
            &body.name,
            DiagnosticKind::UnknownGeometryType {
                name: shape.to_string(),
            },
            format!("body `{}` has unknown shape type `{shape}`", body.name),
        ));
        return diagnostics;
    };
    let is_box = matches!(shape, "Box2D" | "Box3D");
    // The region size: a radius for circles/spheres, or one extent per axis
    // for boxes (a scalar `size` on a box means the same extent on every axis).
    let region = if is_box {
        let Some(size_expr) = named_argument(args, "size") else {
            diagnostics.push(error(
                &body.name,
                DiagnosticKind::MissingShapeArgument {
                    body: body.name.clone(),
                    shape: shape.to_string(),
                    argument: "size".to_string(),
                },
                format!("`{shape}` in body `{}` needs a `size` argument", body.name),
            ));
            return diagnostics;
        };
        let extents = length_components(size_expr)
            .or_else(|| length_value(size_expr).map(|value| vec![value; space.components()]));
        let Some(extents) = extents else {
            diagnostics.push(anchored(
                error(
                    &body.name,
                    DiagnosticKind::DimensionMismatch {
                        left: Dimension::base(Base::Length),
                        right: Dimension::dimensionless(),
                    },
                    format!(
                        "`{shape}(size: …)` in body `{}` must be a length or length vector",
                        body.name
                    ),
                ),
                size_expr.span,
            ));
            return diagnostics;
        };
        if extents.len() != space.components() {
            diagnostics.push(anchored(
                error(
                    &body.name,
                    DiagnosticKind::ShapeArity {
                        body: body.name.clone(),
                        shape: shape.to_string(),
                        expected: space.components(),
                        found: extents.len(),
                    },
                    format!(
                        "`size` of body `{}` has {} component(s) but `{shape}` needs {}",
                        body.name,
                        extents.len(),
                        space.components()
                    ),
                ),
                size_expr.span,
            ));
            return diagnostics;
        }
        if extents.iter().any(|extent| *extent <= 0.0) {
            diagnostics.push(anchored(
                error(
                    &body.name,
                    DiagnosticKind::Dimensional {
                        detail: format!(
                            "`size` of body `{}` must be positive on every axis",
                            body.name
                        ),
                    },
                    format!(
                        "`size` of body `{}` must be positive on every axis",
                        body.name
                    ),
                ),
                size_expr.span,
            ));
            return diagnostics;
        }
        Region::Box {
            half_extents: extents.into_iter().map(|extent| 0.5 * extent).collect(),
        }
    } else {
        let Some(radius_expr) = named_argument(args, "radius") else {
            diagnostics.push(error(
                &body.name,
                DiagnosticKind::MissingShapeArgument {
                    body: body.name.clone(),
                    shape: shape.to_string(),
                    argument: "radius".to_string(),
                },
                format!(
                    "`{shape}` in body `{}` needs a `radius` argument",
                    body.name
                ),
            ));
            return diagnostics;
        };
        let Some(radius) = length_value(radius_expr) else {
            diagnostics.push(anchored(
                error(
                    &body.name,
                    DiagnosticKind::DimensionMismatch {
                        left: Dimension::base(Base::Length),
                        right: Dimension::dimensionless(),
                    },
                    format!(
                        "`{shape}(radius: …)` in body `{}` must be a length",
                        body.name
                    ),
                ),
                radius_expr.span,
            ));
            return diagnostics;
        };
        if radius <= 0.0 {
            diagnostics.push(anchored(
                error(
                    &body.name,
                    DiagnosticKind::Dimensional {
                        detail: format!("`radius` of body `{}` must be positive", body.name),
                    },
                    format!("`radius` of body `{}` must be positive", body.name),
                ),
                radius_expr.span,
            ));
            return diagnostics;
        }
        Region::Sphere { radius }
    };
    let Some(pos) = body_property(body, "pos") else {
        return diagnostics;
    };
    let Some(center) = length_components(pos) else {
        diagnostics.push(anchored(
            error(
                &body.name,
                DiagnosticKind::Dimensional {
                    detail: format!("`pos` of body `{}` is not a length vector", body.name),
                },
                format!("`pos` of body `{}` is not a length vector", body.name),
            ),
            pos.span,
        ));
        return diagnostics;
    };
    if center.len() != space.components() {
        diagnostics.push(anchored(
            error(
                &body.name,
                DiagnosticKind::ShapeArity {
                    body: body.name.clone(),
                    shape: shape.to_string(),
                    expected: space.components(),
                    found: center.len(),
                },
                format!(
                    "`pos` of body `{}` has {} component(s) but `{shape}` needs {}",
                    body.name,
                    center.len(),
                    space.components()
                ),
            ),
            pos.span,
        ));
        return diagnostics;
    }
    for (domain, bounds) in world.boxes() {
        if bounds.space != space {
            continue;
        }
        let inside = match &region {
            Region::Sphere { radius } => bounds.contains_sphere(&center, *radius),
            Region::Box { half_extents } => bounds.contains_box(&center, half_extents),
        };
        if inside {
            continue;
        }
        let spans = bounds
            .lo
            .iter()
            .zip(&bounds.hi)
            .map(|(lo, hi)| format!("{lo}..{hi}"))
            .collect::<Vec<_>>()
            .join(", ");
        let center = center
            .iter()
            .map(|value| format!("{value}"))
            .collect::<Vec<_>>()
            .join(", ");
        let extent = match &region {
            Region::Sphere { radius } => format!("radius {radius} m"),
            Region::Box { half_extents } => format!(
                "half-extents ({}) m",
                half_extents
                    .iter()
                    .map(|value| format!("{value}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        diagnostics.push(anchored(
            error(
                &body.name,
                DiagnosticKind::BodyOutsideDomain {
                    body: body.name.clone(),
                    domain: domain.clone(),
                },
                format!(
                    "body `{}` does not fit inside the box of domain `{domain}`: `{shape}` ({extent}) at ({center}) m escapes the {} box ({spans})",
                    body.name,
                    bounds.space.label()
                ),
            ),
            pos.span,
        ));
    }
    diagnostics
}

enum Region {
    Sphere { radius: f64 },
    Box { half_extents: Vec<f64> },
}

/// Checks a body declaration's type, material argument and mandatory shape.
///
/// The geometry checks catch a malformed shape; this catches a `SoftBody` that
/// omits the `shape` property or the `<Material>` argument entirely, or names
/// a material that is not declared.
pub(crate) fn check_body_declaration(world: &World, body: &Body) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    if body.ty.name != "SoftBody" {
        return diagnostics;
    }
    match body.ty.arg.as_deref() {
        None => diagnostics.push(error(
            &body.name,
            DiagnosticKind::MissingBodyMaterial {
                body: body.name.clone(),
            },
            format!(
                "`SoftBody` body `{}` needs a material argument, as in `SoftBody<Steel>`",
                body.name
            ),
        )),
        Some(material) if !world.materials.contains(material) => diagnostics.push(error(
            &body.name,
            DiagnosticKind::UndefinedReference {
                name: material.to_string(),
            },
            format!(
                "`SoftBody` body `{}` names unknown material `{material}`",
                body.name
            ),
        )),
        Some(_) => {}
    }
    if body_property(body, "shape").is_none() {
        diagnostics.push(error(
            &body.name,
            DiagnosticKind::MissingBodyShape {
                body: body.name.clone(),
            },
            format!(
                "`SoftBody` body `{}` needs a `shape` property, as in `shape: Box2D(size: …)`",
                body.name
            ),
        ));
    }
    diagnostics
}

/// Checks the declared type of one field.
///
/// `inferred` is the frame the declaration site implies: Eulerian for a
/// top-level field, Lagrangian for a body or population member. An explicit
/// `[frame: …]` attribute that contradicts it is reported; the scope still
/// uses the explicit frame for derivative checks.
pub(crate) fn check_field(
    world: &World,
    declaration: &str,
    field: &Field,
    inferred: Frame,
) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    if let Some(declared) = field.frame {
        let declared = Frame::from(declared);
        if declared != inferred {
            diagnostics.push(error(
                declaration,
                DiagnosticKind::FrameViolation {
                    detail: format!(
                        "field `{}` is declared `{}` but its declaration site infers `{}`",
                        field.name, declared, inferred
                    ),
                },
                format!(
                    "field `{}` declares the {} frame, but a field here is {}",
                    field.name, declared, inferred
                ),
            ));
        }
    }
    if let Some(reaction) = &field.ty.reaction {
        for species in [&reaction.source, &reaction.target] {
            if world.species(species).is_none() {
                diagnostics.push(warning(
                    declaration,
                    DiagnosticKind::UnknownSpecies {
                        name: species.clone(),
                    },
                    format!(
                        "unknown species `{species}` in reaction type `Reaction<{} -> {}>`",
                        reaction.source, reaction.target
                    ),
                ));
            }
        }
    } else {
        if let Some(unit) = &field.ty.unit
            && parse_unit(&unit.text).is_err()
        {
            diagnostics.push(error(
                declaration,
                DiagnosticKind::UnitNotParseable {
                    unit: unit.text.clone(),
                },
                format!(
                    "field `{}` has an unparseable unit `{}`",
                    field.name, unit.text
                ),
            ));
        }
        match field_form(&field.ty) {
            Ok(_) => {}
            Err(FieldFormError::Contradiction {
                name,
                type_form,
                marker,
                marker_form,
            }) => {
                let detail = format!(
                    "field `{}` has a contradictory type `{name}` and marker `@{marker}`: `{name}` is a {} but `@{marker}` is a {}",
                    field.name,
                    form_description(type_form),
                    form_description(marker_form),
                );
                diagnostics.push(error(
                    declaration,
                    DiagnosticKind::TopologicalForm {
                        detail: detail.clone(),
                    },
                    detail,
                ));
            }
            Err(FieldFormError::Unknown { name, .. }) => {
                let detail = format!(
                    "field `{}` has unknown topological type `{name}`",
                    field.name
                );
                diagnostics.push(error(
                    declaration,
                    DiagnosticKind::TopologicalForm {
                        detail: detail.clone(),
                    },
                    detail,
                ));
            }
        }
    }
    if let Some(over) = &field.over
        && !world.is_spatial_entity(over)
        && over != "self"
    {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::UndefinedReference { name: over.clone() },
            format!(
                "field `{}` is declared over unknown domain `{over}`",
                field.name
            ),
        ));
    }
    // Use the owner-qualified name for body fields, which may shadow a
    // free field or a member of a different body. The Taylor-Green profile
    // has a dedicated velocity constructor and unit check in lowering.
    if matches!(field.ty.name.as_str(), "Scalar" | "Vector")
        && let Some(init) = &field.init
        && !matches!(&init.kind, ExprKind::Call { callee, .. }
            if field.ty.name == "Vector" && matches!(&callee.kind, ExprKind::Ident(name) if name == "taylor_green"))
    {
        let name = if inferred == Frame::Lagrangian {
            format!("{declaration}.{}", field.name)
        } else {
            field.name.clone()
        };
        if let Some(symbol) = world.scope.symbol(&name) {
            check_initializer(world, field, init, symbol.statics, &mut diagnostics);
        }
    }
    diagnostics
}

/// Each component of a spatially varying vector is a scalar expression.
/// Bare signed numbers in an initializer inherit the declared field unit.
fn check_initializer(
    world: &World,
    field: &Field,
    init: &Expr,
    mut declared: Statics,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let components = match &init.kind {
        ExprKind::Tuple(values) if declared.form == Form::Edge => {
            declared.form = Form::Point;
            values.as_slice()
        }
        _ => std::slice::from_ref(init),
    };
    for value in components {
        if declared.form == Form::Point && crate::check::bindings::numeric_value(value).is_some() {
            continue;
        }
        let before = diagnostics.len();
        match world.scope.translate(value) {
            Ok(term) => check_value_type(
                &field.name,
                &format!("initial value of field `{}`", field.name),
                declared,
                &term,
                diagnostics,
            ),
            // Already diagnosed by the unit pass.
            Err(error) if error.message.contains("unknown unit") => {}
            Err(error) => diagnostics.push(classify_translation(&field.name, error)),
        }
        for diagnostic in &mut diagnostics[before..] {
            diagnostic.fill_span(value.span);
        }
    }
}

/// A human-readable grade for a topological form.
fn form_description(form: Form) -> String {
    match form.degree() {
        Some(degree) => format!("{degree}-form ({form})"),
        None => format!("rank-2 symmetric tensor ({form})"),
    }
}

/// Checks the member fields of a body or population.
pub(crate) fn check_body(
    world: &World,
    declaration: &str,
    members: &[Member],
) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    for member in members {
        if let Member::Field(field) = member {
            let before = diagnostics.len();
            diagnostics.extend(check_field(world, declaration, field, Frame::Lagrangian));
            for diagnostic in &mut diagnostics[before..] {
                diagnostic.fill_span(field.span);
            }
        }
    }
    diagnostics
}

/// Checks a law: parameter material names, the domain set, dimensional
/// balance, frames, operator forms and `conserves` claims.
pub(crate) fn check_law(world: &World, law: &Law) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    for param in &law.params {
        if !world.materials.contains(&param.ty.name) {
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::UndefinedReference {
                    name: param.ty.name.clone(),
                },
                format!(
                    "parameter `{}` names unknown material `{}`",
                    param.name, param.ty.name
                ),
            ));
        }
    }
    if let Some(over) = &law.over {
        check_domain_set(world, &law.name, over, &mut diagnostics);
        check_removed_fields(world, law, over, &mut diagnostics);
    }

    let mut scope = world.scope.for_law(law);
    let mut equations = Vec::new();
    for stmt in &law.body {
        let before = diagnostics.len();
        match stmt {
            Stmt::Let {
                name, ty, value, ..
            } => match scope.translate(value) {
                Ok(term) => {
                    if let Some(ty) = ty {
                        check_annotation(&law.name, name, ty, &term, &mut diagnostics);
                    }
                    for found in check_frames(&term) {
                        diagnostics.push(error(
                            &law.name,
                            DiagnosticKind::FrameViolation {
                                detail: found.message,
                            },
                            "frame error in a `let` binding",
                        ));
                    }
                    for found in check_forms(&term) {
                        diagnostics.push(error(
                            &law.name,
                            DiagnosticKind::TopologicalForm {
                                detail: found.message,
                            },
                            "inconsistent operator form in a `let` binding",
                        ));
                    }
                    scope.define_local(name.clone(), term.statics());
                }
                Err(found) => diagnostics.push(classify_translation(&law.name, found)),
            },
            Stmt::Equation { lhs, rhs, .. } => match (scope.translate(lhs), scope.translate(rhs)) {
                (Ok(lhs), Ok(rhs)) => {
                    if lhs.dimension() != rhs.dimension() && !identity_zero_matches(&lhs, &rhs) {
                        diagnostics.push(error(
                            &law.name,
                            DiagnosticKind::DimensionMismatch {
                                left: lhs.dimension(),
                                right: rhs.dimension(),
                            },
                            format!("equation `{lhs} == {rhs}` is dimensionally unbalanced"),
                        ));
                    }
                    let rank = |form| match form {
                        Form::Point | Form::Cell => 0,
                        Form::Edge | Form::Face => 1,
                        Form::Symmetric2 => 2,
                    };
                    if lhs.dimension() == rhs.dimension()
                        && rank(lhs.form()) != rank(rhs.form())
                        && !lhs.is_zero()
                        && !rhs.is_zero()
                    {
                        let detail = format!(
                            "equation sides have different ranks ({} and {})",
                            lhs.form(),
                            rhs.form()
                        );
                        diagnostics.push(error(
                            &law.name,
                            DiagnosticKind::TopologicalForm {
                                detail: detail.clone(),
                            },
                            detail,
                        ));
                    }
                    push_frame_errors(&law.name, &lhs, &rhs, &mut diagnostics);
                    push_form_errors(&law.name, &lhs, "equation left side", &mut diagnostics);
                    push_form_errors(&law.name, &rhs, "equation right side", &mut diagnostics);
                    equations.push(Equation { lhs, rhs });
                }
                (Ok(_), Err(found)) | (Err(found), _) => {
                    diagnostics.push(classify_translation(&law.name, found));
                }
            },
            Stmt::Assign { target, value, .. } => {
                diagnostics.extend(check_assignment(&law.name, &scope, target, value, false));
            }
        }
        for diagnostic in &mut diagnostics[before..] {
            diagnostic.fill_span(stmt.span());
        }
    }
    check_conservation(world, law, &equations, &mut diagnostics);
    diagnostics
}

/// Checks a user-defined function: its parameter annotations, and its body
/// when every parameter has a known type.
///
/// An unannotated parameter is inferred from an additive comparison in the
/// body when possible; otherwise its dimension is supplied by the argument at
/// each call site, so the body is checked there.
pub(crate) fn check_function(world: &World, function: &Function) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    let mut scope = world.scope.clone();
    let mut seen = std::collections::BTreeSet::new();
    let mut unresolved = 0usize;
    for param in &function.params {
        if !seen.insert(param.name.clone()) {
            diagnostics.push(error(
                &function.name,
                DiagnosticKind::Dimensional {
                    detail: format!("duplicate parameter `{}`", param.name),
                },
                format!(
                    "function `{}` repeats parameter `{}`",
                    function.name, param.name
                ),
            ));
            return diagnostics;
        }
        if let Some(ty) = &param.ty {
            match statics_from_type_ref(ty) {
                Ok(statics) => scope.define_local(param.name.clone(), statics),
                Err(failure) => {
                    diagnostics.push(error(
                        &function.name,
                        failure.into_kind(),
                        format!(
                            "parameter `{}` of `{}` has an unusable annotation",
                            param.name, function.name
                        ),
                    ));
                    return diagnostics;
                }
            }
        } else if let Some(statics) = infer_parameter(&scope, &function.body, &param.name) {
            scope.define_local(param.name.clone(), statics);
        } else {
            unresolved += 1;
        }
    }
    if unresolved > 0 {
        return diagnostics;
    }
    match scope.translate(&function.body) {
        Ok(term) => {
            for found in check_frames(&term) {
                diagnostics.push(error(
                    &function.name,
                    DiagnosticKind::FrameViolation {
                        detail: found.message,
                    },
                    "frame error in a function body",
                ));
            }
            for found in check_forms(&term) {
                diagnostics.push(error(
                    &function.name,
                    DiagnosticKind::TopologicalForm {
                        detail: found.message,
                    },
                    "inconsistent operator form in a function body",
                ));
            }
        }
        Err(found) => diagnostics.push(classify_translation(&function.name, found)),
    }
    diagnostics
}

/// Infers an unannotated parameter's statics from an additive or comparison
/// context such as `x + 1<m>` or `x == 0<s>`.
fn infer_parameter(scope: &crate::calculus::Scope, expr: &Expr, param: &str) -> Option<Statics> {
    match &expr.kind {
        ExprKind::Binary { op, lhs, rhs } => {
            if matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
            ) {
                if matches!(&lhs.kind, ExprKind::Ident(name) if name == param)
                    && let Ok(term) = scope.translate(rhs)
                {
                    return Some(Statics::new(term.dimension(), term.form(), None));
                }
                if matches!(&rhs.kind, ExprKind::Ident(name) if name == param)
                    && let Ok(term) = scope.translate(lhs)
                {
                    return Some(Statics::new(term.dimension(), term.form(), None));
                }
            }
            infer_parameter(scope, lhs, param).or_else(|| infer_parameter(scope, rhs, param))
        }
        ExprKind::Unary { expr, .. }
        | ExprKind::Grad(expr)
        | ExprKind::Divergence(expr)
        | ExprKind::Curl(expr)
        | ExprKind::MaterialDerivative(expr)
        | ExprKind::Abs(expr)
        | ExprKind::Where(expr)
        | ExprKind::Restrict { base: expr, .. }
        | ExprKind::Partial { expr, .. } => infer_parameter(scope, expr, param),
        ExprKind::Tuple(items) => items
            .iter()
            .find_map(|item| infer_parameter(scope, item, param)),
        ExprKind::Call { args, .. } => args.iter().find_map(|arg| match arg {
            Argument::Positional(expr) => infer_parameter(scope, expr, param),
            Argument::Named { value, .. } => infer_parameter(scope, value, param),
        }),
        ExprKind::Quantity { value, .. } => infer_parameter(scope, value, param),
        ExprKind::Member { base, .. } => infer_parameter(scope, base, param),
        ExprKind::FrameConversion { expr, .. } => infer_parameter(scope, expr, param),
        ExprKind::Index { base, index } => {
            infer_parameter(scope, base, param).or_else(|| infer_parameter(scope, index, param))
        }
        ExprKind::Integral { integrand, .. } => infer_parameter(scope, integrand, param),
        ExprKind::Ident(_)
        | ExprKind::Number(_)
        | ExprKind::Bool(_)
        | ExprKind::String(_)
        | ExprKind::InterpolatedString(_)
        | ExprKind::GradOp => None,
    }
}

/// Whether a dimension mismatch is compatible because one side is an identity
/// zero equated to an untyped `0`.
///
/// Simplification recognises `∇ · (∇ × F)` and `∇ × (∇ f)` as typed zeros that
/// carry the dimension of the derivative. The untyped literal `0` is the
/// dimensionless zero and is valid for any dimension, so equating an identity
/// zero to it is balanced. Two explicitly dimensioned sides still have to
/// agree, so a wrong inner dimension remains a diagnostic.
fn identity_zero_matches(lhs: &Term, rhs: &Term) -> bool {
    let untyped_zero = |term: &Term| term.is_zero() && term.dimension().is_dimensionless();
    (untyped_zero(lhs) || untyped_zero(rhs)) && simplify(lhs).is_zero() && simplify(rhs).is_zero()
}

/// Checks a law's `over` and a couple's `on` domain sets.
pub(crate) fn check_domain_set(
    world: &World,
    declaration: &str,
    set: &DomainSet,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    for name in domain_names(set) {
        if !world.is_spatial_entity(&name) {
            diagnostics.push(error(
                declaration,
                DiagnosticKind::UndefinedReference { name: name.clone() },
                format!("unknown domain or body `{name}` in a domain set"),
            ));
        }
    }
}

fn check_removed_fields(
    world: &World,
    law: &Law,
    over: &DomainSet,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let removed = removed_names(over);
    if removed.is_empty() {
        return;
    }
    let mut flagged = std::collections::BTreeSet::new();
    let mut references = Vec::new();
    for stmt in &law.body {
        match stmt {
            Stmt::Let { value, .. } => references.push(value),
            Stmt::Equation { lhs, rhs, .. } => {
                references.push(lhs);
                references.push(rhs);
            }
            Stmt::Assign { target, value, .. } => {
                references.push(target);
                references.push(value);
            }
        }
    }
    for name in expressions_identifiers(references) {
        let Some(site) = world.field_site(&name) else {
            continue;
        };
        let Some(domain) = &site.domain else {
            continue;
        };
        if removed.contains(domain) && flagged.insert((name.clone(), domain.clone())) {
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::RemovedSetReference {
                    field: name.clone(),
                    domain: domain.clone(),
                },
                format!(
                    "law `{}` mentions field `{name}`, which is restricted to the removed set `{domain}`",
                    law.name
                ),
            ));
        }
    }
}

fn check_annotation(
    declaration: &str,
    name: &str,
    ty: &TypeRef,
    term: &Term,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let declared = match statics_from_type_ref(ty) {
        Ok(statics) => statics,
        Err(failure) => {
            diagnostics.push(error(
                declaration,
                failure.into_kind(),
                format!("`let {name}` has an unusable annotation"),
            ));
            return;
        }
    };
    check_value_type(
        declaration,
        &format!("`let {name}`"),
        declared,
        term,
        diagnostics,
    );
}

fn check_value_type(
    declaration: &str,
    label: &str,
    declared: Statics,
    term: &Term,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if declared.dimension != term.dimension() {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::DimensionMismatch {
                left: declared.dimension,
                right: term.dimension(),
            },
            format!(
                "{label} is declared with dimension `{}` but its value has `{}`",
                declared.dimension,
                term.dimension()
            ),
        ));
    }
    if declared.form != term.form() {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::TopologicalForm {
                detail: format!(
                    "{label} is declared as a {} but its value is a {}",
                    declared.form,
                    term.form()
                ),
            },
            format!(
                "{label} is declared as a {} but its value is a {}",
                declared.form,
                term.form()
            ),
        ));
    }
}

/// Checks an assignment statement: the target must be an assignable lvalue
/// resolving to a declared field, member or indexed element, and both sides
/// must share one dimension, compatible topological form, and valid frame.
pub(crate) fn check_assignment(
    declaration: &str,
    scope: &Scope,
    target: &Expr,
    value: &Expr,
    allow_frame_mix: bool,
) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    if !matches!(
        &target.kind,
        ExprKind::Ident(_) | ExprKind::Member { .. } | ExprKind::Index { .. }
    ) {
        diagnostics.push(anchored(
            error(
                declaration,
                DiagnosticKind::Dimensional {
                    detail: "assignment target must be a field, member or indexed element"
                        .to_string(),
                },
                "assignment target must be a field, member or indexed element",
            ),
            target.span,
        ));
        return diagnostics;
    }
    let target_term = match scope.translate(target) {
        Ok(term) => term,
        Err(found) => {
            diagnostics.push(classify_translation(declaration, found));
            return diagnostics;
        }
    };
    let value_term = match scope.translate(value) {
        Ok(term) => term,
        Err(found) => {
            diagnostics.push(classify_translation(declaration, found));
            return diagnostics;
        }
    };
    let target_name = dotted_name(target).unwrap_or_else(|| target_term.to_string());
    if target_term.dimension() != value_term.dimension() {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::DimensionMismatch {
                left: target_term.dimension(),
                right: value_term.dimension(),
            },
            format!(
                "assignment to `{target_name}` has dimension `{}` but the value has `{}`",
                target_term.dimension(),
                value_term.dimension()
            ),
        ));
    }
    // `integral_shape` always collapses surface integrals to `Form::Point`, so
    // skip the form check for integral RHS values such as `ext_force += ∫_S traction dA`.
    if target_term.form() != value_term.form()
        && !matches!(value_term.kind(), TermKind::Integral { .. })
        && !value_term.is_zero()
    {
        let detail = format!(
            "assignment to `{target_name}` expects a {} but the value is a {}",
            target_term.form(),
            value_term.form()
        );
        diagnostics.push(error(
            declaration,
            DiagnosticKind::TopologicalForm {
                detail: detail.clone(),
            },
            detail,
        ));
    }
    if allow_frame_mix {
        for found in check_frames(&value_term) {
            if !found.message.contains("mixes Eulerian and Lagrangian") {
                diagnostics.push(error(
                    declaration,
                    DiagnosticKind::FrameViolation {
                        detail: found.message,
                    },
                    "frame error in an assignment",
                ));
            }
        }
    } else {
        for found in check_equation(&target_term, &value_term) {
            diagnostics.push(error(
                declaration,
                DiagnosticKind::FrameViolation {
                    detail: found.message,
                },
                "frame error in an assignment",
            ));
        }
    }
    push_form_errors(
        declaration,
        &value_term,
        "assignment value",
        &mut diagnostics,
    );
    diagnostics
}

fn push_frame_errors(
    declaration: &str,
    lhs: &Term,
    rhs: &Term,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    for found in check_equation(lhs, rhs) {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::FrameViolation {
                detail: found.message,
            },
            "frame error in an equation",
        ));
    }
}

fn push_form_errors(
    declaration: &str,
    term: &Term,
    context: &str,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    for found in check_forms(term) {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::TopologicalForm {
                detail: found.message,
            },
            format!("inconsistent operator form on the {context}"),
        ));
    }
}

/// Classifies a diagnostic produced by expression translation.
pub(crate) fn classify_translation(declaration: &str, found: crate::Diagnostic) -> CheckDiagnostic {
    let span = found.span;
    let message = found.message.clone();
    let mut diagnostic = if message.contains("unknown identifier")
        || message.contains("is not a declared material or body")
        || message.contains("has no member")
        || message.contains("cannot be resolved")
    {
        let name = backticked(&message).unwrap_or_else(|| message.clone());
        error(
            declaration,
            DiagnosticKind::UndefinedReference { name },
            message,
        )
    } else if message.contains("frame conversion") || message.contains("frame-agnostic") {
        error(
            declaration,
            DiagnosticKind::FrameViolation {
                detail: message.clone(),
            },
            message,
        )
    } else if message.contains("unknown unit") {
        let unit = backticked(&message).unwrap_or_else(|| message.clone());
        error(
            declaration,
            DiagnosticKind::UnitNotParseable { unit },
            message,
        )
    } else if message.contains("not legal")
        || message.contains("topological form")
        || message.contains("cannot multiply a")
        || message.contains("is not defined")
        || message.contains("not part of the exterior-derivative chain")
    {
        error(
            declaration,
            DiagnosticKind::TopologicalForm {
                detail: message.clone(),
            },
            message,
        )
    } else {
        error(
            declaration,
            DiagnosticKind::Dimensional {
                detail: message.clone(),
            },
            message,
        )
    };
    diagnostic.fill_span(span);
    diagnostic
}

fn backticked(message: &str) -> Option<String> {
    let start = message.find('`')? + 1;
    let rest = message.get(start..)?;
    let end = rest.find('`')?;
    rest.get(..end).map(str::to_string)
}

fn is_known_parameter(world: &World, name: &str) -> bool {
    world.scope.symbol(name).is_some()
}

fn is_builtin_name(name: &str) -> bool {
    matches!(
        name,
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
            | "min"
            | "max"
            | "exp"
            | "log"
            | "ln"
            | "sin"
            | "cos"
            | "tanh"
            | "atan"
            | "erf"
            | "dA"
            | "dV"
            | "dS"
            | "dl"
            | "dt"
    )
}

/// Re-exported for the conservation check: every divergence subterm of a law.
pub(crate) fn divergences(equations: &[Equation]) -> Vec<crate::calculus::DivergenceForm> {
    equations
        .iter()
        .flat_map(|equation| {
            let mut found = divergence_form(&equation.lhs);
            found.extend(divergence_form(&equation.rhs));
            found
        })
        .collect()
}
