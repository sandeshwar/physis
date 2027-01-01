# Building blocks

You say what a thing is made of and its shape. How it falls, bounces, slides,
tumbles, cools, bends and breaks follows from that. The plan is in
[ADR 0017](adr/0017-building-blocks.md). This page covers what works today:
pieces glued into objects, and several objects that hit each other and one floor,
in still surroundings. Objects and parts of them can turn on hinges, air slows what
flies, metal bars bend for good, and glue and long pieces can break. You can write them in
[`.phys` files](#in-a-phys-file) or use the Rust library, `physis-blocks`. Both
give the same result.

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

The example uses the record for acrylic (PMMA), which is what acrylic glue sets to.
The library also has an epoxy, `epoxy_adhesive`.

A hammer with a warm head that falls onto a steel block, with a full report, and
then a cold one from greater heights until its glue gives way:

```sh
cargo run --release -p physis-blocks --example hammer
```

## In a `.phys` file

```phys
object Hammer(length: 30<cm>) {
    piece handle { shape: cylinder(radius: 1.5<cm>, height: length), material: oak_along_grain }
    piece head { shape: box(10<cm>, 3<cm>, 3<cm>), material: structural_steel }
    connect head.bottom to handle.top { glue: pmma, thickness: 0.2<mm> }
}

scene Drop for 1<s> {
    floor: structural_steel
    temperature: 293.15<K>
    place hammer = Hammer(length: 40<cm>) { stands_at: (0, 0, 50)<cm> }
    assume restitution of structural_steel and oak_along_grain: 0.5
}
```

`physis check` builds every object and scene and says what is wrong and where.
`physis compile` lists masses and balance points. `physis run` runs a scene and
prints the [report](#the-report); `--scene NAME` chooses one of several, and
`--json` prints [JSON](reference/json.md#building-blocks). If a value is missing,
the run stops and shows the `assume` line that would supply it. All settings are in the
[language reference](language-reference.md#building-blocks).

The starter set is in [`examples/blocks`](../examples/blocks):

| File | Holds |
| --- | --- |
| `hammer.phys` | `Hammer`, `Block`; a warm hammer falls onto a block, the same as in the Rust example below |
| `table.phys` | `Table` with four legs; it stands |
| `cup.phys` | `Cup` with a handle; it falls 1 m and breaks |
| `chest.phys` | `Chest` with a lid on a hinge; the lid falls shut |
| `bend.phys` | A steel ball bends a steel bar that lies on two blocks |
| `warm.phys` | A warm steel block cools on a wooden coaster, in air |
| `pendulum.phys` | `Bar`; the hammer swings on a hinge and breaks a standing concrete bar |
| `kitchen.phys` | Imports the cup and the table; `Rest` puts one on the other, and in `Slide` the cup slides off and breaks |

```sh
cargo run --release -p physis-cli -- run examples/blocks/kitchen.phys --scene Slide
```

The cup is a round base with a tube on it. Glue needs flat sides, and those of a
tube are its two ends, so the handle hangs from the rim. In a fall the handle
snaps off, and where the wall is hit hard enough, it cracks into shards. The
ceramic is alumina, because the library has no porcelain, and its friction and
bounce are assumed.

## The parts

| Type | Holds |
| --- | --- |
| `Shape` | `Sphere`, `Box`, `Cylinder` or `Tube`, centred on its balance point; volume, surface and inertia. The balance point of a tube lies in its hole. `Shard` is a part of a tube between two angles, which cracks leave behind |
| `Piece` | A shape filled with one solid material from the `Library`; its mass and inertia |
| `Glue`, `Spot`, `Joint` | A layer with a material and thickness, a place on a flat side, and how two of them meet |
| `Object` | One or more pieces that move as one; its mass, balance point and inertia |
| `Swivel` | How a part hangs on a hinge inside an object: two spots, the gap between them, a pin and how far it is open |
| `State` | Position, velocity, spin, orientation and temperature |
| `Surroundings` | Gravity, one flat `Floor` with a material and any slope, and `Air` |
| `Hinge` | Place, direction and length of a pin that an object turns on |
| `Scene` | Objects in their surroundings; `add`, `hinge`, `advance`, `state_of`, `temperature_in`, `energy`, `breaks`, `bends`, `loads`, `report` |
| `Tolerances` | How large an effect may be and still be left out: 1 mm of bounce, 0.1 K, 1 % |

All quantities are in SI units.

## How motion works

The [contact solver](contact-solver.md) moves all objects as rigid bodies, in
steps of at most 1 ms. For each contact it finds, it asks for friction and bounce.
They depend on the two materials that touch there, so the head of a hammer
bounces differently from its handle:

- **Bounce:** the published restitution, if it was measured at that speed. Hits
  too slow to rebound by 1 mm do not bounce. Where several contacts act at the same
  moment, the whole bounce of each could together create energy. The objects then bounce
  by the largest part that creates none, and the report lists that smaller value.
- **Friction:** static while the contact grips, and kinetic once the sideways
  force passes the static limit or the surfaces already slide. A flat landing
  that needs no friction does not ask for it.
- **Holes:** the hole of a tube is a real one. Things fall through it, lie in a cup
  and hit the wall from the inside.
- **Rest:** an object that only the floor touches stops for good when its energy
  could not lift it by an eighth of the bounce tolerance, corners all round its
  weight are that close to the floor, and static friction can hold it. Objects
  that lie on each other rest once none of them has moved by the bounce tolerance
  for half a second. A new hit wakes them.

The solver holds corners by letting them sink in by a few micrometres and lifting
them out again. That adds a little energy, which the support takes in reality. So
each object gives it back from its motion, at most 1 % per step. Whatever cannot
be given back stays in the report as `unexplained`.

## How hinges work

`Scene::hinge` lets an object turn on a pin that another object holds, or the ground:

```rust
use physis_blocks::Hinge;

// The door turns on the post, around an upright pin of 10 cm.
let pin = Hinge { at: [0.0, 0.0, 1.0], axis: [0.0, 0.0, 1.0], length: 0.1 };
scene.hinge(door, Some(post), pin)?;
```

The [contact solver](contact-solver.md#pins-and-hinges) keeps both ends of the pin
together, so only turning is left. The two objects still touch each other elsewhere,
which is how a door finds its stop. What hangs on a hinge bends under its own motion
and can break. The hinge then stays with the part nearest to it.

A bar that hits the floor just before its lowest point can wedge itself: to bounce,
its end would have to slide back against the friction. The bar then stops dead, and
the report lists the hit with a restitution of 0. The same is done where shards wedge
each other so that no motion has the measured bounce, even in the shortest step.

A hinge can also belong to an object. `Object::hang`, or `hinge` inside an `object` in a
`.phys` file, hangs a part on it, such as the lid of a chest. Mass, balance point and
inertia are those of the whole, as it is built. In a scene each hinged part moves as an
object of its own, called `chest/lid`. It gives exactly the same motion as two objects
that you hinge by hand.

## How drag works

If the scene has air, it slows every solid ball, box and cylinder that flies freely. The
drag follows from speed, size and shape, by a formula that was fitted to measurements on
balls, disks and regular solids (Haider and Levenspiel 1989, as given by
[El Hasadi and Padding](https://arxiv.org/abs/2308.05272)). It is an average over the ways in
which the object can face, so a plate that falls edge first is slowed too much, and a flat
one too little. Density and viscosity are those of `dry_air` in the library. The energy is
listed as `lost to the air`.

Tubes, shards, objects of several pieces and everything on a hinge are not slowed. The
report then says whether drag could have passed 1 % of the weight. Above a Reynolds number
of 200,000, such as a 10 cm ball at 30 m/s, the drag of a smooth ball can suddenly drop,
which the formula does not know. The report points that out.

## How bending works

A metal bar bends for good where the load on a whole section passes what it carries when
all of it yields: 1.5 times the load at which a flat bar starts to yield, and 1.7 times for
a round one. It goes on bending there until the load falls below that again. The bend is a
sharp kink in an otherwise straight bar, and `lost_in_bends` is the energy that it took.
Everything after that uses the bent shape: contacts, mass, heat and later loads.

A dent limits the force of a hit, and the report gives its depth, which is what stays after the
elastic part has sprung back. The shape itself keeps no dent.

## How breaking works

**Force of a hit.** The solver gives an impulse, not a force. Both shapes are
pushed into each other in thought, and the area that they share gives the force:
elastic at first, then limited by the pressure that the softer material carries
(three times its strength, or once for wood). The push ends when it has used up
the energy of motion. Its duration follows from impulse and force, for a force
that rises and falls like half a sine wave.

**Load inside.** A hit is often shorter than the time in which a bar bends, so its
load cannot be read from the force alone. Each long piece is divided into about 50
segments joined by springs, and the vibration is followed during and after the
hit. Contacts that last are averaged over 0.05 s and treated as a steady load.

**What fails.**

| Part | Looked at | Fails when |
| --- | --- | --- |
| Glue | Pull, bending, shear and twist of the layer | The combined stress (von Mises) reaches its tensile strength |
| Concrete, wood, plastic, glass | Bars: pieces at least twice as long as thick, tubes too | Pull and bending together, or twist, reach the strength |
| The same materials | Walls of tubes and shards, where something hits them | Stretching and bending of the wall together reach the strength |
| Metal | Bars and walls | It never breaks. Bars [bend](#how-bending-works), and for walls the report gives the load as a part of the yield strength |

**Energy of a crack.** Reaching the strength only starts a crack. To go through, it
needs energy: the area times the material's `fracture_energy`, or `K²(1 − ν²)/E`
from its toughness. The crack takes this out of the vibration, and carries less and
less load while it opens. All cracks of a hit together cannot use more energy than
the hit can lose. A 0.6 m concrete bar of 2 × 2 cm needs 0.04 J, so it survives a
fall of 1 cm at 25 times its strength, and breaks from 1.5 cm. A crack that stops
halfway is forgotten at the next hit. For a steady load, only the strength counts.

If no crack energy is known, as for oak, the strength alone decides, and the report
says so. `assume_of` can supply one.

**Walls.** The wall of a tube is a thin round shell that rings when it is hit. Its
vibrations come from the energy of a bent shell (Love and Sanders), with free edges
or one end held by glue. The wall and the contact are followed together, so a wall
that gives way softens the hit. A flat contact pushes on all of the wall that
touches, not only on the corner points that the solver reports. Once the strength is
reached and the bent wall holds enough energy, a crack runs along the wall or
around it, from one edge to the other, whichever the larger stress asks for. The
first crack along a tube leaves a slit tube, still in one piece. The next one makes
two shards, which can crack again.

The first part to give way breaks. Until that moment the object takes the
hit as a whole, and from then on its two parts move, hit and break on their own.
Both keep the velocity and spin they had, so breaking changes neither momentum nor
heat. The energy that the first part of the hit and the cracks took is listed as
`lost while breaking`. The first part keeps the object's name and number. The other
one is a new object, such as `hammer/head`.

**How sure it is.** Two equal bars break at different loads. The run uses the middle
of the published strength, and the report gives the load for the weakest and the
strongest one too: `0.63 of its strength (0.59 to 0.68)`. A range that includes 1
means that it could go either way. `Scene::assume_of` supplies a strength that the
library does not have. Without it the report says `NOT AVAILABLE`, and the piece
stays whole.

## How cooling works

`Air` has a temperature and a heat transfer coefficient that you give. It
belongs to the surroundings, and has to include radiation.

The Biot number `h (V/A) / k` decides the treatment. Up to 0.1 the piece has one
temperature, which follows `exp(-h A t / (m c))`. Above it, the temperature inside
is resolved: a radial profile for a ball, the product of three slabs for a box, and
a slab times a round profile for a cylinder or tube. These products are exact for a
uniform start and constant air. The same air reaches the inside of a tube.

An object of several pieces has a grid of cells in each piece. Heat flows between
the cells, to the air, and through the glue, which is a resistance between the two
sides. The pieces can start at different temperatures (`Scene::set_temperature`),
and then exchange heat without any air too.

Heat also passes between objects whose flat sides lie on each other, if you give a
`contact_conductance` for the two materials, in W/(m² K). It depends on how rough the
sides are and how hard they are pressed together, so the library has no values. Where the
sides overlap, heat flows through half of each of the two cells that face each other and
through the gap, and no air reaches them. All objects that touch are solved together, so
what one loses the others gain. While anything moves, the touching area is found anew
every 0.02 s. The floor has no temperature and takes no heat.

Conductivity and specific heat are taken halfway between the lowest and highest
temperature at the start, air included.

## The report

- **Energy:** motion and height, what each hit took, what sliding, breaking, bending and
  the air took, and heat given to the air. Anything that does not add up is printed as `unexplained`.
- **Hits:** speed, impulse, estimated peak force and duration, and the depth of a dent.
- **Bends:** which bar, when, where, by what angle, and the energy.
- **Breaks and loads:** what broke, when and where, and the highest load of
  everything that did not.
- **Hinges:** the highest force on each, averaged over 0.05 s and without hits.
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
| The last, slowest wave in a cooling tube, against its equation solved separately | 0.1 % |
| A tube's mass, inertia, bending and twisting, against a cylinder less a smaller one | rounding |
| A ball falling through a standing tube, against the same fall without it | 1 nm |
| Force under a tube that lands on its end, against the area of the ring | 0.1 % |
| How far a pinched tube gives way, against the published value for thin shells | 3 % |
| Bending in a pinched ring, against the textbook | 1.5 % |
| Slowest vibrations of a ring, a slit tube and a shard, against formulas and a separate program | 0.5 % |
| How far a shard gives way and how it is bent, against that program | 10 % and 15 % |
| Energy of a ball that hits a wall: ball, contact and wall together | 0.5 % |
| Shards of a tube: mass, balance point and inertia together, against the tube | rounding |
| A ring that falls into shards | mass kept to rounding, energy to 0.1 % |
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
| Force between a ball and a flat face (Hertz), under a flat end and under a cone | 1 % |
| Stress in a bar on two supports, a free bar pushed at one end, a spinning bar and a T-shaped sign | 0.2 % or better |
| Slowest vibration of a free bar | 0.5 % |
| Bending during a short hit, against a separate finite-element program, for hits of 0.03 to 3 periods | 6 % |
| Stress in a handle whose head stops suddenly, against the same program | 8 % |
| A concrete bar on two legs under a weight | breaks at 1.02 times the textbook load, holds at 0.98 |
| Two oak bars glued end to end | acrylic glue gives way first, and the wood does if the joint is welded |
| A concrete bar whose fall brings 0.9 times the energy of a crack, and 4 times | holds at more than twice its strength, then breaks |
| Energy while a crack opens | none appears or is lost |
| A bar that breaks in flight | momentum to 1e-9, energy to 1e-6 |
| A warm bar that breaks | keeps its heat |
| A bar on a hinge: speed at the lowest point, and the force of 5/2 of its weight there | 1e-5; the average over 0.05 s is at most 4 % lower |
| A toppling chimney: how hard it bends, and that it breaks at a third of its height | 2 % and 1 % of the height |
| A bar that hits the floor beside its lowest point | wedges if the friction is above the tangent of its angle, and bounces otherwise |
| A door on a heavy frame that hits a stop | comes back with the measured part of its speed, to 1 % |
| The hammer, the breaking cup and the swinging hammer from `.phys` files, against the same objects in Rust | identical |
| A bar on two legs under a weight, near the load at which a whole section yields | bends above it, not below |
| A bar that bends in flight | momentum and spin kept to rounding |
| A lid hinged inside an object, against two objects hinged by hand | identical |
| Terminal speed of a plastic ball, against the standard drag curve | 10 % in drag |
| A cube that falls through air, against `V tanh(g t / V)` | 1 % |
| Steel against plastic without a gap: temperature in both, against the series for thick bodies | 1 K of 40 K |
| Two well-conducting blocks with a gap: exponential exchange | 0.5 K of 100 K |

### Compared with experiments

These use published measurements that were not used to build the model:

| Experiment | Measured | Here |
| --- | --- | --- |
| How fast a row of dominoes falls, as a multiple of √(gH), at a gap of 0.54 of the height | 1.1 (McLachlan and others 1983) and 1.5 ([Larham 2008](https://arxiv.org/abs/0803.2898)) | 1.2 |
| Load at which a plain concrete beam breaks | [Yilmaz and others 2014](https://ijce.iust.ac.ir/article-1-917-en.pdf) | about three quarters of it |
| Glass balls that graze each other and slide | [Foerster and others 1994](https://grainflowresearch.mae.cornell.edu/impact/data/Impact%20Results.html) | agrees |
| Glass balls that hit each other steeply | they come back sideways with 0.44 of their sliding speed | they only stop sliding |

The friction of the dominoes is the one that
[van Leeuwen](https://arxiv.org/abs/physics/0401018) gives. The two measured speeds differ more
from each other than from this model. The
beam breaks too early because the library's strength is for concrete pulled apart, and a
bent beam holds more. Rigid balls cannot bounce sideways. No break after a hit has been
compared with an experiment yet.

### Random scenes

286 random scenes ran with the current version: 62 with up to four boxes, balls and bars, 112
with tubes, rings and cups, and 112 with chains of hinged bars and a flying ball. Objects
break in many of them. Each one was checked all through for objects that overlap:

| Scenes | Deepest overlap | Unexplained energy, at most | Stopped as too slow |
| --- | --- | --- | --- |
| Boxes, balls and bars | 0.04 mm | 0.01 % | none of 62 |
| Tubes, rings and cups | 0.15 mm, between shards | 0.003 % | 19 of 112 |
| Hinged bars | none found | 0.013 % | 4 of 112 |

Each was to cover 1.5 or 2 s and was stopped after 30 to 50 s of computing. None failed, and mass was
kept to rounding. Earlier versions of the solver also passed 2,400 scenes in which a steel ball falls
on a small board that leans on the floor; the tests repeat the hardest of them.

Half the time step and half the segment length change the force that breaks a
concrete or brick bar by at most 4 %.

## Limits

- **Things break somewhat too easily.** The force of a hit assumes that only the
  touching surfaces give way, nothing damps the vibration, and the higher strength
  of materials under very fast loads is left out. This is the largest uncertainty.
- **The number of parts is rough.** Parts can only break one after the other, cracks
  are straight cuts, and a crack that stopped halfway does not weaken the piece. The
  crack energies are uncertain by 20 to 90 %, and the report does not show what that
  changes. A concrete bar of 60 × 2 × 2 cm dropped from half a metre breaks 7 to 12
  times, depending on how far it leans.
- **Oak has no crack energy** in the library, so it still breaks too easily and into
  too many parts, unless you assume a value. Published values are for cracks along the
  grain, and a bar breaks across it. Across the grain,
  [18 kJ/m² was measured for teak and 32 for spruce](https://repository.naturalis.nl/document/551094).
- **Bending is simple.** Metal does not get harder as it bends, nor stronger in fast hits. It
  does not tear, stretch or stay twisted, and walls of tubes keep their shape. An object on
  several hinges does not bend. A steady load that is too high lets a bar sink in steps, more
  slowly than in reality, though it ends in the right place. The angle
  depends on the order of the contacts by about 5 %.
- A dent does not change the shape. Pieces less than twice as long as thick, and balls, never
  break.
- **Cracks in walls are simple.** They run straight along or around the wall and
  through all of it. Real ones branch and turn, so the shape and number of the shards
  is rough. Whether a wall cracks at all is more certain. Parts less than four
  times as wide as thick do not come off.
- **Not every wall is judged.** It has to be thinner than a quarter of its radius,
  shorter than four times its diameter, and held by glue at one end at most, not by
  another tube. For the others the report says `NOT AVAILABLE` and why. Only hits
  crack walls, not steady loads, and walls do not buckle. What else is glued to a
  wall, such as a handle, does not make it stiffer or heavier.
- Glue sticks perfectly to its pieces, so only the glue itself can fail. In reality
  many joints peel off.
- Hits slower than about 0.14 m/s, which do not bounce, are only checked as steady
  loads.
- Strengths are known near room temperature only. The glue of a hammer with a head
  at 60 °C is `NOT AVAILABLE`.
- Glue joins flat sides only, and one side must cover the other completely. A tube
  has only its two ring-shaped ends, so nothing can be glued to its round side. Balls
  cannot be glued, and a chain of pieces cannot close into a ring.
- **Hinges are ideal.** They turn without friction, weigh nothing, never break and
  have no end stop of their own. The report gives the force, so you can compare it with
  what a real one carries. They cannot hold balls. A swing that moves an object by less than 1 mm in half
  a second counts as stopped.
- One endless flat floor.
- **How a table's weight divides over its legs is not known.** Rigid pieces cannot
  tell. The run picks one possible division: the example table carries
  more on two of its legs, although it is symmetric.
- Crowded scenes can be slow. Most of the 180 random scenes took under a second,
  and the slowest 6 s, for 3 s of motion. An object that shatters into 10 to 40
  parts mostly takes 5 to 40 s for 1.5 s. Shards of a tube that fall into 80 or more
  parts take many minutes, because there are many contacts, and the smallest shard,
  which spins fastest, sets the time step for all. How long it takes is a matter of luck: the
  cup that slides off the table mostly takes 4 to 15 s, but the example 42 s, and one start
  in twenty more than 200 s. The cup that falls 1 m takes 1 s.
- **Pushing objects apart can add a little energy.** In a heap the solver can find an
  overlap of up to 0.15 mm late, and undoing it lifts something. The run
  lists what it has not taken back yet as `unexplained`. That was at most 0.013 % in the
  scenes above.
- A heavy object on a very light one, or a heap of fragments, is hard to solve. It can
  be slow, and would stop the run if the solver could not settle it. That did not happen
  in the scenes above.
- **Drag is an average** over all directions, for single solid pieces only. It does not turn
  them, and there is no lift, no buoyancy and no wind. The report says when those that are
  left out may pass 1 % of the weight.
- Heat between objects needs flat sides and a value from you. None flows into the floor, through
  the line on which a cylinder lies, or from the narrow edge of glue to the air. Hits do not
  warm anything; the report estimates by how much they would.
- A cylinder or tube touches the floor with 64 flat faces. It therefore slows down too
  soon when it rolls: at 1 m/s, a cylinder of 3 cm radius loses more than half its energy of
  motion in 2 s. Balls roll exactly, and never stop on a level floor, because there is no
  rolling resistance.
- Bounce values come from small balls hitting squarely. Using them for corners and
  edges is an approximation, and usually the largest error for a tumbling box.
- Wood conducts heat differently along and across the grain. The library has one
  value.
