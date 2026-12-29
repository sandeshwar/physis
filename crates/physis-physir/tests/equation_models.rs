//! Type checking for field equations and Cartesian time integration.
use physis_physir::check::{check, domain_bounds_si};
use physis_syntax::{Item, parse};

fn items(source: &str) -> Vec<Item> {
    parse(source).unwrap_or_else(|errors| panic!("failed to parse {source}: {errors:?}"))
}

fn clean(source: &str) {
    assert_eq!(check(&items(source)), Vec::new(), "{source}");
}

fn rejected(source: &str, detail: &str) {
    let errors = check(&items(source));
    assert!(
        errors
            .iter()
            .any(|error| { error.span.start < error.span.end && error.message.contains(detail) }),
        "expected {detail} for {source}, found {errors:?}"
    );
}

#[test]
fn free_field_equations_can_mix_spatial_fluxes_and_sources() {
    clean(
        r#"
domain Plate : Volume2D<cm> [box: (-10..10, -10..10), boundary: periodic]
function relax(w: Scalar<K>, tau: Scalar<s>) = (300<K> - w) / tau
field u : Scalar<K> @Cell over Plate = 300<K> + 3<K> * sin(x[0] / 1<m>)
field r : Scalar<K> @Cell over Plate = 299
field speed : Vector<m/s> @Edge over Plate = (x[1] / 1<s>, 0<m/s>)
law Transport() over Plate {
    let D : Scalar<m²/s> = 0.01<m²/s> * (1 + cos(x[1] / 1<m>))
    d/dt(u) + div(speed * u) == div(D * grad(u)) + relax(r, 1<s>)
    ∂r/∂t + speed · ∇r == (u - r) / 1<s> + sin(t / 1<s>) * 2<K/s>
}
solve Cool for 5<s> {
    timestep: local_cfl(max_courant: 0.7)
    max_dt: 1<ms>
}
"#,
    );
}

#[test]
fn three_dimensional_coordinate_and_fixed_step_have_dimensions() {
    let source = r#"
domain Block : Volume3D<m> [box: (0..1,0..2,0..3), boundary: no_flux]
field u : Scalar<m> @Cell over Block = x[2]
law Move over Block { ∂u/∂t == x[0] / (1<s> + t) }
solve Go for 2<s> { timestep: fixed(dt: 0.5<ms>) }
"#;
    clean(source);
    rejected(&source.replace("1<s> + t", "1<m> + t"), "dimension");
}

#[test]
fn time_limits_require_a_single_positive_scalar_time() {
    let solve = |s: &str| format!("solve Go for 1<s> {{ {s} }}");
    for invalid in [
        "fixed()",
        "fixed(1<s>)",
        "fixed(step: 1<s>)",
        "fixed(dt: 1<s>, dt: 2<s>)",
    ] {
        rejected(&solve(&format!("timestep: {invalid}")), "single named");
    }
    for (value, detail) in [
        ("1<m>", "time"),
        ("1", "time"),
        ("(1, 2)<s>", "scalar"),
        ("0<s>", "positive"),
        ("-1<s>", "positive"),
    ] {
        rejected(&solve(&format!("timestep: fixed(dt: {value})")), detail);
        rejected(&solve(&format!("max_dt: {value}")), detail);
    }
}

#[test]
fn boundary_modes_are_local_to_the_domain_attribute() {
    for value in ["typo", "zero", "periodic, boundary: no_flux"] {
        rejected(
            &format!("domain Box : Volume2D<m> [boundary: {value}]"),
            "boundary",
        );
    }
    rejected(
        "domain Box : Volume2D<m> [inflow: periodic]",
        "unknown parameter",
    );
}

#[test]
fn bounds_convert_default_and_explicit_length_units_and_reject_invalid_boxes() {
    let bounds = |source: &str| match &items(source)[0] {
        Item::Domain(domain) => domain_bounds_si(domain),
        _ => panic!("expected a domain"),
    };
    assert_eq!(
        bounds("domain B : Volume2D<cm> [box: (-50..50, 0<m>..1<m>)]"),
        Some(vec![(-0.5, 0.5), (0.0, 1.0)])
    );
    for bad in [
        "Volume2D<m>",
        "Volume2D<m> [box: (1..0, 0..2)]",
        "Volume2D<m> [box: (0..1, 0..1), box: (0..1, 0..1)]",
        "Volume3D<m> [box: (0..1, 0..1)]",
        "Volume2D<s> [box: (0..1, 0..1)]",
        "Volume2D<m> [box: (-1e308..1e308, 0..1)]",
    ] {
        assert_eq!(bounds(&format!("domain B : {bad}")), None);
    }
}

#[test]
fn initializer_expressions_must_have_the_declared_units_and_shape() {
    let source = r#"
domain Box : Volume2D<m> [box: (0..1,0..1)]
field u : Scalar<K> @Cell over Box = 200<K> * (x[1] / 1<m>)
field v : Vector<m/s> @Edge over Box = (x[0] / 1<s>, 0)
law Move over Box { d/dt(u) == -div(v * u) }
"#;
    clean(source);
    clean(&source.replace("200<K> * (x[1] / 1<m>)", "-7"));
    rejected(&source.replace("200<K>", "200<m>"), "dimension");
    rejected(&source.replace("x[0] / 1<s>", "x[0]"), "dimension");
    rejected(&source.replace("x[1]", "x"), "value is a");
    rejected(&source.replace("x[1]", "absent"), "unknown identifier");
}

#[test]
fn signed_powers_and_square_roots_keep_exact_physical_dimensions() {
    let source = r#"
domain Box : Volume2D<m> [box: (0..1,0..1)]
field u : Scalar<m> @Cell over Box = 2<m>
law Move over Box { d/dt(u) == (u^2)^0.5 * (1<s>)^(-1) }
"#;
    clean(source);
    clean(&source.replace("^0.5", "^(1/2)"));
    rejected(&source.replace("^0.5", "^2.0"), "dimension");
    rejected(&source.replace("^0.5", "^(1/0)"), "exponent");
}

#[test]
fn nested_functions_use_their_own_lexical_scope() {
    // The call to clock must resolve the physical time, not outer's formal t.
    let source = r#"
domain Slab : Volume2D<m> [box: (0..1,0..1)]
field u : Scalar<K> @Cell over Slab = 1
function clock() = t
function outer(t: Scalar<K/s>) = clock()
law Advance over Slab { d/dt(u) == outer(1<K/s>) }
"#;
    rejected(source, "dimensionally unbalanced");
    clean(&source.replace("clock() = t", "clock() = 2<K/s²> * t"));
    clean(&source.replace("= clock()", "= t"));
}

#[test]
fn material_expressions_cannot_capture_caller_variables() {
    let source = r#"
domain Slab : Volume2D<m> [box: (0..1,0..1)]
field u : Scalar<K> @Cell over Slab = 1
material Stuff { coefficient: t / 1<s> }
function value(t: Scalar<K>) = Stuff.coefficient
law Advance over Slab { d/dt(u) == value(1<K>) }
"#;
    rejected(source, "dimensionally unbalanced");
}

#[test]
fn a_correct_balance_cannot_mask_a_second_invalid_conservation_equation() {
    let source = r#"
domain Slab : Volume2D<m> [box: (0..1,0..1)]
field first : Scalar<J/m³> @Cell over Slab = 1
field second : Scalar<J/m³> @Cell over Slab = 2
law Mix over Slab conserves energy {
    d/dt(first) == div(1<m²/s> * grad(first))
    d/dt(second) == div(1<m²/s> * grad(second))
}
"#;
    clean(source);
    for (bad, detail) in [
        ("1<W/m³>", "source"),
        ("div(1<m/s> * grad(second))", "dimension"),
    ] {
        rejected(&source.replace("div(1<m²/s> * grad(second))", bad), detail);
    }
    clean(&source.replace(
        "div(1<m²/s> * grad(second))",
        "-div(1<m²/s> * grad(second))",
    ));
}

#[test]
fn equation_sides_must_have_the_same_rank_even_when_units_match() {
    rejected(
        r#"
domain Slab : Volume2D<m> [box: (0..1,0..1)]
field speed : Vector<m/s> @Edge over Slab = (1,0)
field length : Scalar<m> @Cell over Slab = 1
law Move over Slab { d/dt(length) == speed }
"#,
        "equation",
    );
}

#[test]
fn named_fields_shadow_coordinates_and_time_in_legacy_laws() {
    for name in ["t", "x"] {
        let source = format!(
            r#"
domain Tank : Volume3D<m>
field temp : Scalar<J/m³> @Cell over Tank = 1
field {name} : Flux<W/m²> @Face over Tank = 1<W/m²>
field q : Flux<W/m²> @Face over Tank = 1<W/m²>
law Cool over Tank conserves energy {{
    d/dt(temp) == div({name})
    ∫_S q dA == 0<W>
}}
"#
        );
        rejected(&source, "boundary flux");
    }
}

#[test]
fn locally_named_coefficients_and_rearranged_rates_keep_their_units() {
    let source = r#"
domain Slab : Volume2D<m> [box: (0..1,0..1)]
field dye : Scalar<K> @Cell over Slab = 1
law Move over Slab {
    let coefficient : Scalar<m²/s> = 1<m²/s>
    2 * div(coefficient * grad(dye)) - d/dt(dye) == 1<K/s>
}
"#;
    clean(source);
    rejected(&source.replace("Scalar<m²/s>", "Scalar<m/s>"), "dimension");
    rejected(&source.replace("1<K/s>", "1<m/s>"), "dimension");
    rejected(
        &source.replace("dye : Scalar<K>", "dye : Scalar<noSuchUnit>"),
        "unit",
    );
}

#[test]
fn material_vectors_cannot_hide_dimensioned_component_values() {
    let source = r#"
domain Slab : Volume2D<m> [box: (0..1,0..1)]
material Flow { direction: (1,0) }
field dye : Scalar<K> @Cell over Slab = 1
law Move over Slab {
    d/dt(dye) == -div(1<m/s> * Flow.direction * dye)
}
"#;
    clean(source);
    rejected(&source.replace("(1,0)", "(1<K>,0)"), "numeric components");
}
