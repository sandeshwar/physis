# 0017: Physical building blocks

**Status:** Accepted on 2026-12-31 with the [decisions](#decisions) below.
Stage 1, [material data](../materials.md#strength-and-toughness), stage 2, one
piece, and stage 3, [connections and objects](../blocks.md), are done. The rest is
not implemented.

## Goal

You say what an object is made of, its shape and how its parts are attached.
Falling, bouncing, heating and breaking follow from that, without scripting any
of them. Anything built from blocks is itself a block, so a leg becomes part of
a table and a table becomes part of a room.

## The five blocks

| Block | Holds | Derived from it |
|---|---|---|
| **Material** | Properties with unit, spread, valid range and source | |
| **Piece** | One shape filled with one material | Volume, mass, balance point, inertia, surface |
| **State** | Position, velocity, spin, temperature, damage of a piece | Energy, momentum |
| **Connection** | Where two pieces meet, and how: touching, glued, bolted, hinged | Force and heat passed across; when it fails |
| **Surroundings** | Gravity, air, water, fixed supports, heat sources | Loads and heat on each exposed surface |

An **object** is a named set of pieces, connections and smaller objects, with
parameters such as `height`. It adds no physics of its own.

The lowest block is a piece, not a particle or an atom. A piece can be divided
more finely when a question needs it, for example into material points for
large deformation. The material properties stand in for everything smaller.

## The rules

1. **Behaviour is never attached to an object.** There is no `breakable` or
   `bouncy` setting. If a behaviour is missing, a material property, a
   connection or a law is missing.
2. **An object answers the same questions as a piece:** mass, balance point,
   inertia, energy, temperature at a point, and where it can be attached.
   Nothing that uses an object needs to know what is inside it.
3. **Totals add up.** Mass, momentum and energy of an object are the sums over
   its pieces. Energy lost to friction, bouncing or cracking is recorded, not
   dropped.
4. **One owner for each state.** A piece owns its temperature and motion.
   Solvers read and update them; they do not keep a second version.
5. **Aware of everything, computing what matters.** Physis estimates each effect
   first and leaves out those below a stated tolerance. Every run lists what was
   computed, what was left out and why.
6. **No invented numbers.** If a run needs a property that the material does not
   have, it stops and names the property. You can supply a value, and the report
   then marks it as assumed.

## Choosing the level of detail

| Effect | Simple treatment | Detailed treatment | Switch on when |
|---|---|---|---|
| Shape change | Rigid | Material points | Estimated stress is a set fraction of strength |
| Temperature | One value per piece | Field inside the piece | Biot number is above 0.1 |
| Heat flow | None | Conduction across connections and to surroundings | Temperatures differ by more than the tolerance |
| Breaking | Compare estimated stress with strength | Crack growth | The estimate reaches strength |

## What exists and what is missing

| Need | Exists | Missing |
|---|---|---|
| Materials | 20 records with density, heat and mostly stiffness values; strength for 14 solids, toughness for 6; friction or bounce for 11 *pairs* of materials; units, spread and source | The [listed gaps](../materials.md#missing-values); glue |
| Shapes | Sphere, box and cylinder as [pieces](../blocks.md); combinations of them and imported surfaces in other crates | A link from combinations and imported surfaces to collision bodies; a round cylinder in the contact solver |
| Motion | [Contact solver](../contact-solver.md) for many rigid bodies; friction and bounce chosen, and impulse and loss reported, for each contact | Peak force of a hit: the solver computes impulse only |
| Connections | Centre-to-centre rods and sliders; a [static frame solver](../truss.md); unbreakable [glue](../blocks.md) that conducts heat | Glue that fails, bolts, hinges, and heat between objects that touch |
| Deformation | [Material points](0013-material-point-method.md) with yielding and damage | More than one body in `physis run` |
| Several solvers together | An exchange interface with rollback in `physis-runtime` | Pieces that take part in it |
| Reuse | Pure functions in `.phys` | Reusable objects and imports |

## How it would read

Proposed syntax, not accepted by the current parser:

```text
object Hammer(length: 30<cm>) {
    piece handle { shape: cylinder(radius: 1.5<cm>, height: length), material: oak_along_grain }
    piece head   { shape: box(10<cm>, 3<cm>, 3<cm>), material: structural_steel }
    connect head to handle.top { glue: epoxy, thickness: 0.2<mm> }
}
```

`epoxy` is not in the material library yet. By rule 6, this would stop and say
so.

## Order of work

Each stage ends with a check that can fail.

1. **Material data (done).** Add strength and toughness for solids, plus friction and bounce for
   pairs, each with a source and spread. *Check:* every value has both, and a
   missing one is reported by name. *Result:* both hold. Values without a
   published range were left out, among them toughness for steel and strength
   for glass. For the hammer, friction between oak and steel is known only as
   0.4 ± 0.2, and its bounce is missing.
2. **One piece (done).** It falls, collides and changes temperature from its shape and
   material alone. *Check:* fall and cooling match their formulas, and the
   energy record closes, with impact losses listed. *Result:* both hold; the
   [checks and limits](../blocks.md#what-was-checked) are listed. A steel ball
   already needs an assumed value for its slow bounces.
3. **Connections and objects (done).** Glue first, treated as unbreakable.
   *Check:* a bar cut in two and glued back together must match the whole bar:
   the same mass, balance point and inertia to rounding, the same motion up to
   the first impact, and the same heat flow within 1 % when the glue layer has
   the bar's own material. After several bounces small differences grow
   naturally, so only totals are compared there. The hammer is the first object.
   *Result:* all of it holds; the [checks and limits](../blocks.md#what-was-checked)
   are listed. The library still has no epoxy, so the hammer is glued with acrylic.
4. **Breaking.** Connections fail first, then pieces. *Check:* a bar in bending
   fails at the load given by the textbook formula, and the weaker of glue and
   wood gives way.
5. **Language and library.** The syntax above, imports, and a starter set: cup,
   table, hammer. *Check:* a `.phys` file and the Rust version give the same
   result.

Stages 1 to 4 are a Rust library, in a new crate above the solvers. Existing
modules and results do not change.

## Known difficulties

- **Several pieces need more from the contact solver (solved in stage 3).** The
  solver now asks for the values of each contact and reports what it did. Results
  of existing programs do not change. Objects wedged between others remain the
  hardest case: they are slow, and up to about 1 % of the energy can stay
  unexplained.
- **Force of a hit.** Stress needs a force and a duration, and the contact solver
  has neither. Stage 4 needs a contact stiffness, estimated from the two
  materials and shapes. This is the largest uncertainty in the plan.
- **Several supports.** How a table's weight divides over four legs depends on
  how much each part bends. Rigid pieces cannot answer that, so such objects
  need stiffness, for example from the frame solver. This is why the hammer
  comes before the table.
- **Brittle materials vary.** Two identical glasses break at different loads. The
  result should be a likelihood or a range, not one exact threshold.
- **Cost.** A room of detailed objects is too slow if every piece is resolved.
  Rule 5 has to work well, and its estimates must err towards computing more.

## Not in the first version

Fluids inside objects, ropes and cloth, electricity, chemistry, living things
and anything below the size of a piece. The blocks should not prevent them.

## Decisions

Agreed on 2026-12-31.

| # | Question | Decision | Alternative not taken |
|---|---|---|---|
| 1 | What is the lowest block? | A piece of one material | Particles: more general, far slower, and small objects only |
| 2 | What if a property is missing? | Stop and name it | Use a typical value and warn: easier to start, easier to be wrong |
| 3 | Rust library or language first? | Library first, so the syntax follows what worked | Language first: visible sooner, harder to change |
| 4 | What is the first object? | A hammer: two materials, one connection | A cup, which needs breaking to be interesting |
