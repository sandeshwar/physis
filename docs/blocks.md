# Building blocks

You say what a thing is made of and its shape. How it falls, bounces, slides,
tumbles and cools follows from that. The plan is in
[ADR 0017](adr/0017-building-blocks.md). This page covers what works today:
pieces glued into objects, and several objects that hit each other and one floor,
in still surroundings. Nothing breaks yet. It is a Rust library, `physis-blocks`;
`.phys` files cannot use it.

## Drop a ball

```rust
use physis_blocks::{Floor, Library, PairProperty, Piece, Scene, Shape, State, Surroundings};

let library = Library::builtin()?;
let ball = Piece::new(Shape::Sphere { radius: 0.05 }, "structural_steel", &library)?;
let surroundings = Surroundings {
    floor: Some(Floor::level("structural_steel", 0.0)),
    ..Surroundings::earth()
};
let start = State::at([0.0, 0.0, 1.05], 293.15);
let mut scene = Scene::new(ball, start, surroundings, library)?;
scene.assume(PairProperty::Restitution, 0.7)?;
scene.advance(3.0)?;
println!("{}", scene.report());
```

Without the `assume` line the run stops after three bounces. The fourth is
slower than any bounce that was measured for steel on steel, and the error says
so. After `assume`, the same scene can go on from where it stopped. An assumed
value fills gaps only, and the report prints `ASSUMED` next to it.

A hot ball and a tumbling block, with full reports:

```sh
cargo run --release -p physis-blocks --example one_piece
```

## Build a hammer

```rust
use physis_blocks::{Glue, Joint, Object, Side, Spot};

let handle = Piece::new(Shape::Cylinder { radius: 0.015, height: 0.3 }, "oak_along_grain", &library)?;
let head = Piece::new(Shape::Box { size: [0.1, 0.03, 0.03] }, "structural_steel", &library)?;
let glue = Glue { material: "pmma".to_string(), thickness: 2e-4 };

let mut hammer = Object::new("hammer", "handle", handle);
let joint = Joint::new(Spot::on(Side::Top), Spot::on(Side::Bottom), glue);
hammer.glue("head", head, &joint, &library)?;
```

Its mass, balance point and inertia are the sums over the handle, the head and
the glue. An object can be glued into a larger one, and its pieces are then called
`hammer/head` and `hammer/handle`. `Spot::shifted` and `Joint::turned` move and
turn a part.

The library has no epoxy. The example uses the record for acrylic (PMMA), which
is what acrylic glue sets to.

A hammer with a warm head that falls onto a steel block, with a full report:

```sh
cargo run --release -p physis-blocks --example hammer
```

## The parts

| Type | Holds |
| --- | --- |
| `Shape` | `Sphere`, `Box` or `Cylinder`, centred on its balance point; volume, surface and inertia |
| `Piece` | A shape filled with one solid material from the `Library`; its mass and inertia |
| `Glue`, `Spot`, `Joint` | A layer with a material and thickness, a place on a flat side, and how two of them meet |
| `Object` | One or more pieces that move as one; its mass, balance point and inertia |
| `State` | Position, velocity, spin, orientation and temperature |
| `Surroundings` | Gravity, one flat `Floor` with a material and any slope, and `Air` |
| `Scene` | Objects in their surroundings; `add`, `advance`, `state_of`, `temperature_in`, `energy`, `report` |
| `Tolerances` | How large an effect may be and still be left out: 1 mm of bounce, 0.1 K, 1 % |

All quantities are in SI units.

## How motion works

The [contact solver](contact-solver.md) moves all objects as rigid bodies, in
steps of at most 1 ms. For each contact it finds, it asks for friction and bounce.
They depend on the two materials that touch there, so the head of a hammer
bounces differently from its handle:

- **Bounce:** the published restitution, if it was measured at that speed. Hits
  too slow to rebound by 1 mm do not bounce.
- **Friction:** static while the contact grips, and kinetic once the sideways
  force passes the static limit or the surfaces already slide. A flat landing
  that needs no friction does not ask for it.
- **Rest:** an object that only the floor touches stops for good when its energy
  could not lift it by an eighth of the bounce tolerance, corners all round its
  weight are that close to the floor, and static friction can hold it. Objects
  that lie on each other rest once none of them has moved by the bounce tolerance
  for half a second. A new hit wakes them.

The solver holds corners by letting them sink in by a few micrometres and lifting
them out again. That adds a little energy, which the support takes in reality. So
each object gives it back from its motion, at most 1 % per step. Whatever cannot
be given back stays in the report as `unexplained`.

## How cooling works

`Air` has a temperature and a heat transfer coefficient that you give. It
belongs to the surroundings, and has to include radiation.

The Biot number `h (V/A) / k` decides the treatment. Up to 0.1 the piece has one
temperature, which follows `exp(-h A t / (m c))`. Above it, the temperature inside
is resolved: a radial profile for a ball, the product of three slabs for a box, and
a slab times a round profile for a cylinder. These products are exact for a uniform
start and constant air.

An object of several pieces has a grid of cells in each piece. Heat flows between
the cells, to the air, and through the glue, which is a resistance between the two
sides. The pieces can start at different temperatures (`Scene::set_temperature`),
and then exchange heat without any air too.

Conductivity and specific heat are taken halfway between the lowest and highest
temperature at the start, air included.

## The report

- **Energy:** motion and height, what each hit took, what sliding took, and heat
  given to the air. Anything that does not add up is printed as `unexplained`.
- **Values:** each one used, with spread and source, or `ASSUMED`.
- **Effects:** computed, left out with an estimate that errs on the large side, or
  `NOT AVAILABLE`.

The solver reports the impulse and loss of each hit and of all sliding. When an
object that touches others is hit, what happens at the other contacts at that
moment is counted with the hit. A numerical loss counts as settling, so
`unexplained` shows energy that appears from nowhere, but not a loss that is too
large. The tests below cover that by comparing with formulas.

## What was checked

`cargo test -p physis-blocks` compares with formulas that the code does not use:

| Check | Agreement |
| --- | --- |
| Free fall of a ball, box and cylinder | 1 nm after 1.5 s |
| Speed and loss of every bounce of a ball | 1 µm/s and 1 µJ |
| Stopping distance of a sliding block | 1 % |
| A block on a 40° slope; on a 30° slope it stays | 2 % |
| A ball rolling down a slope at 5/7 g sin θ | 0.1 % |
| Temperature inside a ball, box and long cylinder, against series solutions | 0.05 K of 100 K |
| Heat through the surface against heat lost inside | 0.1 % |
| 40 random throws of boxes and cylinders | unexplained energy below 0.1 % |
| A bar cut in two and glued: mass, balance point and inertia against the whole bar | rounding |
| The same: motion up to the first impact | 1e-11 |
| The same: heat given to the air, with glue of the bar's material | 1 % |
| Heat through a layer between two halves of a bar, against the series solution | 0.3 K of 100 K |
| Two blocks joined by badly conducting glue: exponential exchange, also off the middle and turned | 0.2 K of 100 K |
| Two balls that collide in flight | momentum to rounding, loss as given by the restitution |
| A box that hangs over the edge of another | falls beyond half its length, not before |
| A tall box falling over its edge | energy kept to 0.1 % |

These are checks against theory, not against experiments.

Beyond the tests, 180 random scenes with two to four boxes, balls and hammers ran
for 3 s each. All finished. The unexplained energy was below 0.01 % in 176 of them
and 1.1 % in the worst.

## Limits

- **Glue does not break.** The report says so for every glued object.
- Glue joins flat sides only, and one side must cover the other completely. Balls
  cannot be glued, and a chain of pieces cannot close into a ring.
- One endless flat floor.
- Crowded scenes can be slow. Most of the 180 random scenes took a few seconds,
  and the slowest 53 s, for 3 s of motion.
- No drag or lift from the air. The report says when they pass 1 % of the weight.
- Heat flows through glue, but not between objects that touch, nor into the floor
  or from the narrow edge of the glue to the air. Hits do not warm anything; the
  report estimates by how much they would.
- No denting or breaking. The solver gives the impulse of a hit, not its force.
- A cylinder touches the floor with 64 flat faces. It therefore slows down too
  soon when it rolls: at 1 m/s, a 3 cm radius loses more than half its energy of
  motion in 2 s. Balls roll exactly, and never stop on a level floor, because there is no
  rolling resistance.
- Bounce values come from small balls hitting squarely. Using them for corners and
  edges is an approximation, and usually the largest error for a tumbling box.
- Wood conducts heat differently along and across the grain. The library has one
  value.
