//! Parsing and formatting of `import`, `object` and `scene`.

use physis_syntax::ast::blocks::{Block, ObjectEntry, SceneEntry};
use physis_syntax::{Item, format, parse};

const SOURCE: &str = r#"
import "parts/hammer.phys"

object Pair(gap: 2 * 10<cm>, wood: oak_along_grain) {
    let half = gap / 2
    piece bar { shape: box(gap, 1<cm>, 1<cm>), material: wood }
    part left = Hammer(20<cm>, head: 8<cm>)
    connect left.handle.bottom to bar.top {
        glue: pmma, thickness: 0.2<mm>, shift: (-half, 0<m>), turn: 45<deg>
    }
    piece flap { shape: box(5<cm>, 1<cm>, 1<cm>), material: wood }
    hinge flap.left to bar.right { gap: 1<mm>, axis: (0, 1, 0), length: 1<cm> }
}

scene Drop for 2<s> {
    let height = 50<cm>
    floor: structural_steel
    gravity: 9.81<m/s^2>
    place first = Pair() { at: (0<m>, 0<m>, height), left.head.temperature: 333<K> }
    place second = Pair { stands_at: (1, 0, 0)<m> }
    hinge first.left.handle.bottom to second { axis: (0, 1, 0), length: 2<cm> }
    hinge second to floor { at: (1, 0, 0)<m>, axis: (0, 1, 0), length: 2<cm> }
    assume restitution of structural_steel and oak_along_grain: 0.5
    assume fracture_energy of oak_along_grain: 18000<J/m^2>
}
"#;

#[test]
fn blocks_keep_their_parts() {
    let items = parse(SOURCE).unwrap();
    let [
        Item::Block(Block::Import(import)),
        Item::Block(Block::Object(pair)),
        Item::Block(Block::Scene(scene)),
    ] = items.as_slice()
    else {
        panic!("{items:?}");
    };
    assert_eq!(import.path, "parts/hammer.phys");
    assert_eq!(pair.params.len(), 2);
    let ObjectEntry::Connect(connect) = &pair.entries[3] else {
        panic!("{:?}", pair.entries);
    };
    assert_eq!(connect.part, ["left", "handle", "bottom"]);
    assert_eq!(connect.base, ["bar", "top"]);
    let ObjectEntry::Hinge(hinge) = &pair.entries[5] else {
        panic!("{:?}", pair.entries);
    };
    assert_eq!(hinge.part, ["flap", "left"]);
    assert_eq!(hinge.base, ["bar", "right"]);
    let kinds: Vec<&str> = (scene.entries.iter())
        .map(|entry| match entry {
            SceneEntry::Let(_) => "let",
            SceneEntry::Setting(_) => "setting",
            SceneEntry::Place(_) => "place",
            SceneEntry::Hinge(_) => "hinge",
            SceneEntry::Assume(_) => "assume",
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "let", "setting", "setting", "place", "place", "hinge", "hinge", "assume", "assume"
        ]
    );
    let text = |span: physis_syntax::Span| &SOURCE[span.start..span.end];
    assert_eq!(text(import.span), "import \"parts/hammer.phys\"");
    assert!(text(connect.span).starts_with("connect") && text(connect.span).ends_with('}'));
}

#[test]
fn formatting_keeps_the_meaning() {
    let items = parse(SOURCE).unwrap();
    let once = format(&items);
    let again = parse(&once).unwrap_or_else(|errors| panic!("{errors:?}\n{once}"));
    assert_eq!(items, again, "{once}");
    assert_eq!(format(&again), once);
}

/// The new words are special only where a declaration can start.
#[test]
fn the_words_can_still_be_names() {
    let source = "object part(piece: 1<m>) {
        piece connect { shape: sphere(piece), material: pmma }
    }
    scene place for 1<s> {
        hinge: 1
        place hinge = part() { at: (0, 0, 1)<m> }
        hinge hinge to floor { at: (0, 0, 1)<m> }
    }
    material scene { object: 1<m> }";
    assert_eq!(parse(source).map(|items| items.len()), Ok(3));
}

#[test]
fn mistakes_are_named_where_they_are() {
    for (source, at, message) in [
        ("import hammer", "hammer", "path of a file in quotes"),
        ("object A(x) {}", ") {}", "default value"),
        ("object A { shape: 1 }", "shape", "expected `piece`, `part`"),
        ("object A { connect a.top b {} }", "b {}", "`to`"),
        ("scene S { }", "{ }", "`for`"),
        (
            "scene S for 1<s> { assume restitution steel: 1 }",
            "steel",
            "`of`",
        ),
        ("scene S for 1<s> { hinge a.top b { } }", "b { }", "`to`"),
        (
            "scene S for 1<s> { place Hammer() { } }",
            "() {",
            "expected `=`",
        ),
    ] {
        let errors = parse(source).unwrap_err();
        let error = &errors[0];
        assert!(error.message.contains(message), "{source}: {error:?}");
        assert_eq!(error.span.start, source.find(at).unwrap(), "{source}");
    }
}
