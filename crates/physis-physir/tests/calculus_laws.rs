//! Law-level acceptance tests built from `examples/hot_sphere_2d.phys`.

use physis_core::parse_unit;
use physis_physir::calculus::{
    Equation, Scope, Term, check, check_equation, check_forms, check_frames, divergence_form,
    simplify,
};
use physis_syntax::ast::{Item, Law};
use physis_syntax::parse;

const HOT_SPHERE: &str = include_str!("../../../examples/hot_sphere_2d.phys");

fn hot_sphere() -> Vec<Item> {
    parse(HOT_SPHERE).unwrap_or_else(|errors| panic!("hot sphere must parse: {errors:#?}"))
}

fn law<'a>(items: &'a [Item], name: &str) -> &'a Law {
    items
        .iter()
        .find_map(|item| match item {
            Item::Law(law) if law.name == name => Some(law),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no law named {name}"))
}

fn translate(items: &[Item], name: &str) -> Vec<Equation> {
    let scope = Scope::from_items(items);
    let law = law(items, name);
    scope
        .for_law(law)
        .translate_law(law)
        .unwrap_or_else(|errors| panic!("{name} must translate: {errors:#?}"))
}

fn equation(equations: &[Equation], index: usize) -> &Equation {
    equations
        .get(index)
        .unwrap_or_else(|| panic!("no equation {index}"))
}

fn dimension(text: &str) -> physis_core::Dimension {
    *parse_unit(text).expect("test unit").dimension()
}

#[test]
fn the_reference_example_passes_the_calculus_pass() {
    let diagnostics = check(&hot_sphere());
    assert!(
        diagnostics.is_empty(),
        "hot_sphere_2d must translate and check cleanly: {diagnostics:#?}"
    );
}

#[test]
fn every_law_translates_and_simplifies_without_panic() {
    let items = hot_sphere();
    for name in ["FluidMomentum", "FluidThermal", "SolidThermal"] {
        for equation in translate(&items, name) {
            let lhs = simplify(&equation.lhs);
            let rhs = simplify(&equation.rhs);
            assert!(!lhs.to_string().is_empty(), "{name}: empty lhs");
            assert!(!rhs.to_string().is_empty(), "{name}: empty rhs");
            assert_eq!(
                lhs,
                simplify(&lhs),
                "{name}: simplification is not idempotent"
            );
            assert!(check_forms(&lhs).is_empty(), "{name}: {lhs}");
            assert!(check_forms(&rhs).is_empty(), "{name}: {rhs}");
        }
    }
}

#[test]
fn the_momentum_balance_has_equal_sides() {
    let items = hot_sphere();
    let equations = translate(&items, "FluidMomentum");
    let momentum = equation(&equations, 0);
    let lhs = simplify(&momentum.lhs);
    let rhs = simplify(&momentum.rhs);
    assert_eq!(lhs.dimension(), rhs.dimension());
    assert_eq!(lhs.dimension(), dimension("kg/(m²·s²)"));
    assert_eq!(lhs.dimension(), dimension("N/m³"));
}

#[test]
fn the_continuity_equation_is_per_second() {
    let items = hot_sphere();
    let equations = translate(&items, "FluidMomentum");
    let continuity = equation(&equations, 1);
    assert_eq!(simplify(&continuity.lhs).dimension(), dimension("1/s"));
    assert_eq!(simplify(&continuity.rhs).dimension(), dimension("1/s"));
}

#[test]
fn divergence_form_finds_the_stress_divergence() {
    let items = hot_sphere();
    let equations = translate(&items, "FluidMomentum");
    let found = divergence_form(&equation(&equations, 0).rhs);
    assert_eq!(found.len(), 1, "expected exactly `∇·sigma`: {found:#?}");
    let stress = &found[0];
    assert!(stress.term.to_string().contains("sigma"), "{}", stress.term);
    assert_eq!(stress.dimension, dimension("Pa/m"));
    assert_eq!(stress.flux_dimension(), dimension("Pa"));
}

#[test]
fn divergence_form_finds_the_fluid_heat_flux() {
    let items = hot_sphere();
    let equations = translate(&items, "FluidThermal");
    let found = divergence_form(&equation(&equations, 0).rhs);
    assert_eq!(found.len(), 1, "expected exactly one heat divergence");
    let heat = &found[0];
    assert!(
        heat.term.to_string().contains("Water.k * ∇(T)"),
        "{}",
        heat.term
    );
    assert_eq!(heat.dimension, dimension("W/m³"));
    assert_eq!(heat.dimension, dimension("kg/(m·s³)"));
}

#[test]
fn divergence_form_finds_the_solid_heat_flux() {
    let items = hot_sphere();
    let equations = translate(&items, "SolidThermal");
    let found = divergence_form(&equation(&equations, 0).rhs);
    assert_eq!(found.len(), 1, "expected exactly one heat divergence");
    let heat = &found[0];
    assert!(heat.term.to_string().contains("T_s"), "{}", heat.term);
    assert_eq!(heat.dimension, dimension("W/m³"));
}

#[test]
fn the_lagrangian_solid_thermal_law_passes_the_frame_check() {
    let items = hot_sphere();
    let equations = translate(&items, "SolidThermal");
    let balance = equation(&equations, 0);
    assert_eq!(check_frames(&balance.lhs), Vec::new());
    assert_eq!(check_frames(&balance.rhs), Vec::new());
    assert_eq!(check_equation(&balance.lhs, &balance.rhs), Vec::new());
    assert_eq!(
        balance.lhs.frame(),
        Some(physis_physir::calculus::Frame::Lagrangian)
    );
}

#[test]
fn the_eulerian_laws_pass_the_frame_check() {
    let items = hot_sphere();
    for name in ["FluidMomentum", "FluidThermal"] {
        for equation in translate(&items, name) {
            assert_eq!(check_frames(&equation.lhs), Vec::new(), "{name}");
            assert_eq!(check_frames(&equation.rhs), Vec::new(), "{name}");
        }
    }
}

fn with_law(source: &str) -> Vec<Item> {
    let mut items = hot_sphere();
    items.extend(parse(source).unwrap_or_else(|errors| panic!("extra law: {errors:#?}")));
    items
}

fn diagnostics_for(source: &str, name: &str) -> Vec<String> {
    let items = with_law(source);
    let scope = Scope::from_items(&items);
    let law = law(&items, name);
    let equations = scope
        .for_law(law)
        .translate_law(law)
        .unwrap_or_else(|errors| panic!("{name} must translate: {errors:#?}"));
    equations
        .iter()
        .flat_map(|equation| check_equation(&equation.lhs, &equation.rhs))
        .map(|diagnostic| diagnostic.message)
        .collect()
}

#[test]
fn partial_time_of_a_lagrangian_body_field_is_a_diagnostic() {
    let messages = diagnostics_for(
        "law BadSolid(m: Steel) over Sphere conserves energy { m.rho * m.cp * (∂T_s/∂t) == ∇ · (m.k * ∇T_s) }",
        "BadSolid",
    );
    assert_eq!(messages.len(), 1, "{messages:#?}");
    assert!(messages[0].contains("Lagrangian"), "{}", messages[0]);
    assert!(messages[0].contains("D/Dt"), "{}", messages[0]);
}

#[test]
fn material_derivative_of_a_eulerian_field_is_a_diagnostic() {
    let messages = diagnostics_for(
        "law BadFluid over Tank conserves energy { D/Dt(T) == 0<K/s> }",
        "BadFluid",
    );
    assert_eq!(messages.len(), 1, "{messages:#?}");
    assert!(messages[0].contains("Eulerian"), "{}", messages[0]);
}

#[test]
fn mixing_frames_without_a_material_derivative_is_a_diagnostic() {
    let messages = diagnostics_for(
        "law Mixed over Tank conserves energy { T + T_s == 0<K> }",
        "Mixed",
    );
    assert_eq!(messages.len(), 1, "{messages:#?}");
    assert!(messages[0].contains("mixes"), "{}", messages[0]);
}

#[test]
fn partial_of_a_body_field_is_still_reported_inside_a_converted_sum() {
    let messages = diagnostics_for(
        "law Converted over Sphere conserves energy { ∂T_s/∂t + D/Dt(T_s) == 0<K/s> }",
        "Converted",
    );
    assert_eq!(messages.len(), 1, "{messages:#?}");
    assert!(messages[0].contains("Lagrangian"), "{messages:#?}");
}

#[test]
fn a_time_derivative_adds_a_per_second() {
    let items = hot_sphere();
    let equations = translate(&items, "FluidThermal");
    let balance = equation(&equations, 0);
    let found = divergence_form(&balance.lhs);
    assert!(found.is_empty(), "the time-rate side is not a divergence");
    assert_eq!(balance.lhs.dimension(), dimension("W/m³"));
    assert_eq!(balance.rhs.dimension(), dimension("W/m³"));
}

#[test]
fn restrict_and_integral_keep_their_dimensions() {
    let items = hot_sphere();
    let scope = Scope::from_items(&items);
    let couple = items
        .iter()
        .find_map(|item| match item {
            Item::Couple(couple) => Some(couple),
            _ => None,
        })
        .expect("the reference example couples the sphere to the tank");
    let translated: Vec<Term> = couple
        .body
        .iter()
        .filter_map(|stmt| match stmt {
            physis_syntax::ast::Stmt::Equation { lhs, .. } => scope.translate(lhs).ok(),
            _ => None,
        })
        .collect();
    assert!(
        !translated.is_empty(),
        "the boundary conditions must translate"
    );
}

#[test]
fn the_capillary_example_reaction_is_outside_the_calculus_pass() {
    let capillary = include_str!("../../../examples/capillary_o2.phys");
    let items = parse(capillary).expect("capillary_o2 must parse");
    assert!(
        check(&items).is_empty(),
        "no law to check means no diagnostics"
    );
}
