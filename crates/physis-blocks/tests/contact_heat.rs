//! Heat between objects that lie on each other.

use physis_blocks::{
    Air, Floor, Library, PairProperty, Piece, Scene, Shape, State, Surroundings, Treatment,
    language::Module,
};

const STEEL: &str = "structural_steel";
const PLASTIC: &str = "pmma";
const SIZE: [f64; 3] = [0.1, 0.1, 0.04];

/// A steel plate on the floor at 293.15 K and a second plate on top of it.
fn stack(material: &str, kelvin: f64, conductance: Option<f64>, air: Option<Air>) -> Scene {
    let library = Library::builtin().unwrap();
    let plate = |material| Piece::new(Shape::Box { size: SIZE }, material, &library).unwrap();
    let around = Surroundings {
        floor: Some(Floor::level(STEEL, 0.0)),
        air,
        ..Surroundings::earth()
    };
    let start = |z, kelvin| State::at([0.0, 0.0, z], kelvin);
    let mut scene = Scene::new(plate(STEEL), start(0.02, 293.15), around, library.clone()).unwrap();
    let top = physis_blocks::Object::new("top", "plate", plate(material));
    scene.add(top, start(0.06, kelvin)).unwrap();
    for property in [PairProperty::StaticFriction, PairProperty::KineticFriction] {
        scene
            .assume_between(STEEL, material, property, 0.4)
            .unwrap();
    }
    if let Some(value) = conductance {
        let property = PairProperty::ContactConductance;
        scene
            .assume_between(STEEL, material, property, value)
            .unwrap();
    }
    scene
}

fn sharing(scene: &Scene) -> Treatment {
    let effects = scene.report().effects.into_iter();
    let mut named = effects.filter(|effect| effect.name == "heat into whatever it touches");
    named.next().unwrap().treatment
}

fn kelvin(scene: &Scene, index: usize) -> f64 {
    scene.state_of(index).temperature_k
}

#[test]
fn two_plates_end_at_one_temperature() {
    let mut scene = stack(STEEL, 353.15, Some(3000.0), None);
    scene.advance(1800.0).unwrap();
    for index in 0..2 {
        assert!((kelvin(&scene, index) - 323.15).abs() < 1e-3);
    }
    assert!(matches!(sharing(&scene), Treatment::Computed(_)));
    // Nothing got lost on the way.
    let heat = scene.object(0).mass() * 490.0 * 30.0;
    assert!(scene.energy().unexplained_heat().abs() < 1e-6 * heat);
    let values = scene.report().values;
    let value = values
        .iter()
        .find(|value| value.name == "contact_conductance");
    assert_eq!(value.unwrap().unit, "W/(m^2*K)");
}

#[test]
fn without_a_value_no_heat_passes_and_the_report_says_so() {
    let mut scene = stack(STEEL, 353.15, None, None);
    scene.advance(1800.0).unwrap();
    assert_eq!(kelvin(&scene, 0).to_bits(), 293.15_f64.to_bits());
    assert_eq!(kelvin(&scene, 1).to_bits(), 353.15_f64.to_bits());
    match sharing(&scene) {
        Treatment::NotAvailable(why) => assert!(why.contains("contact_conductance"), "{why}"),
        other => panic!("{other:?}"),
    }
}

/// Integral of the bell curve, from its power series.
fn erf(x: f64) -> f64 {
    let mut term = x;
    let mut sum = x;
    for n in 1..60 {
        term *= -x * x / f64::from(n);
        sum += term / f64::from(2 * n + 1);
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

/// Where two thick bodies touch without any gap, the surface takes the
/// temperature `(e1 T1 + e2 T2) / (e1 + e2)` at once and keeps it. `e` is the root
/// of conductivity times heat per volume. Inside, the temperature follows
/// `erf(x / sqrt(4 a t))` (Incropera and others, Fundamentals of Heat and Mass
/// Transfer, section 5.7).
#[test]
fn steel_and_plastic_follow_the_textbook() {
    let library = Library::builtin().unwrap();
    let mut scene = stack(PLASTIC, 333.15, Some(1e7), None);
    scene.advance(10.0).unwrap();
    let values = |material: &str| {
        let material = library.materials.get(material).unwrap();
        let value = |name| material.require_at(name, 313.15).unwrap();
        let conductivity = value("thermal_conductivity");
        let heat = value("density") * value("specific_heat");
        ((conductivity * heat).sqrt(), conductivity / heat)
    };
    let ((steel, _), (plastic, spread)) = (values(STEEL), values(PLASTIC));
    let surface = (steel * 293.15 + plastic * 333.15) / (steel + plastic);
    let below = scene.temperature_in(0, [0.0, 0.0, 0.0199]).unwrap();
    assert!((below - surface).abs() < 0.2, "{below} {surface}");
    for depth in [0.001, 0.002, 0.004] {
        let got = scene.temperature_in(1, [0.0, 0.0, depth - 0.02]).unwrap();
        let expected = surface + (333.15 - surface) * erf(depth / (4.0 * spread * 10.0).sqrt());
        assert!((got - expected).abs() < 1.0, "{depth}: {got} {expected}");
    }
}

/// In air both plates end at the temperature of the air, and the heat adds up.
#[test]
fn plates_in_air_pass_heat_to_each_other_and_to_the_air() {
    let air = Air {
        temperature_k: 293.15,
        heat_transfer: 20.0,
    };
    let mut scene = stack(STEEL, 353.15, Some(3000.0), Some(air));
    scene.advance(300.0).unwrap();
    let (below, above) = (kelvin(&scene, 0), kelvin(&scene, 1));
    assert!(below > 300.0 && above < 340.0 && above > below);
    let energy = scene.energy();
    assert!(energy.heat_to_air > 0.0);
    assert!(energy.unexplained_heat().abs() < 1e-6 * energy.heat_to_air);
}

/// Heat starts to pass when a falling plate has landed, and not before.
#[test]
fn heat_waits_for_the_landing() {
    let library = Library::builtin().unwrap();
    let plate = || Piece::new(Shape::Box { size: SIZE }, STEEL, &library).unwrap();
    let around = Surroundings {
        floor: Some(Floor::level(STEEL, 0.0)),
        ..Surroundings::earth()
    };
    let start = State::at([0.0, 0.0, 0.02], 293.15);
    let mut scene = Scene::new(plate(), start, around, library.clone()).unwrap();
    let top = physis_blocks::Object::new("top", "plate", plate());
    scene.add(top, State::at([0.0, 0.0, 0.09], 353.15)).unwrap();
    for (property, value) in [
        (PairProperty::Restitution, 0.3),
        (PairProperty::ContactConductance, 3000.0),
    ] {
        scene.assume_between(STEEL, STEEL, property, value).unwrap();
    }
    scene.advance(0.07).unwrap();
    assert_eq!(kelvin(&scene, 0).to_bits(), 293.15_f64.to_bits());
    scene.advance(20.0).unwrap();
    let warmed = kelvin(&scene, 0) - 293.15;
    assert!(warmed > 5.0, "{warmed}");
    assert!((kelvin(&scene, 1) + warmed - 353.15).abs() < 1e-6);
}

/// A file and Rust code give the same result.
#[test]
fn a_file_can_give_the_value() {
    let text = r"
object Plate() { piece plate { shape: box(10<cm>, 10<cm>, 4<cm>), material: structural_steel } }
scene Warm for 60<s> {
    floor: structural_steel
    temperature: 293.15<K>
    place low = Plate() { stands_at: (0, 0, 0)<m> }
    place high = Plate() { stands_at: (0, 0, 4)<cm>, temperature: 353.15<K> }
    assume contact_conductance of structural_steel and structural_steel: 3000<W/(m^2*K)>
}
";
    let library = Library::builtin().unwrap();
    let module = Module::new("warm.phys".as_ref(), text, library).unwrap();
    let mut run = module.scene("Warm").unwrap();
    run.scene.advance(60.0).unwrap();
    let mut scene = stack(STEEL, 353.15, Some(3000.0), None);
    scene.advance(60.0).unwrap();
    assert!(kelvin(&scene, 0) > 300.0);
    for index in 0..2 {
        let difference = kelvin(&run.scene, index) - kelvin(&scene, index);
        assert!(difference.abs() < 1e-9, "{difference}");
    }

    let wrong = text.replace("3000<W/(m^2*K)>", "3000<W>");
    let module = Module::new("warm.phys".as_ref(), &wrong, Library::builtin().unwrap()).unwrap();
    assert!(module.scene("Warm").is_err());
}
