# Physis language reference

This reference describes the language as implemented by `physis-syntax`,
`physis-physir`, `physis-discir`, `physis-mpm`, `physis-sim`, `physis-reaction` and
`physis-gpu` in this repository. Where the blueprint in
[`Physis_ Blueprint for a Physics-Native Programming Language & Reality Simulation Architecture.md`](../Physis_%20Blueprint%20for%20a%20Physics-Native%20Programming%20Language%20%26%20Reality%20Simulation%20Architecture.md)
asks for more than the code does, this document says so and marks the blueprint
text as intent rather than behaviour. Every ` ```phys ` block in this file is
parsed by `crates/physis-cli/tests/docs_snippets.rs`, so the examples are
syntax-checked by the same parser the CLI uses.

The short version of the current state:

- `physis check` parses a module and runs the semantic checker. It resolves
  names and units, checks dimensions, topological forms and reference frames,
  validates `conserves` claims, balances reaction stoichiometry, and checks
  `couple`/`solve` interfaces.
- `physis compile` checks solver compatibility and prints the execution plan.
  The [equation compiler](equations.md) accepts coupled scalar and vector evolution laws
  on a Cartesian box. Coordinates `x[i]` have length units and `t` has time
  units. The CPU solver supports prescribed or evolving velocities, explicit
  or line-implicit diffusion, upwind transport and nonlinear sources.
  The compiler can isolate mixed rates with constant coefficients.
  Explicit scalar and vector diffusion with constant coefficients and
  linear sources also supports GPU execution.
- For specialized models, `physis run` lowers the supported subset onto the numerical solvers in
  `physis-discir`, `physis-mpm`, `physis-sim`, `physis-reaction` and `physis-surrogate` and
  prints a run report: a coupled incompressible-flow and thermal path when a
  module declares a momentum law (2D, or 3D; the default 3D grid is capped at
  the coupled solver's 64,000-cell budget and an explicit `--grid` overrides
  it), a conduction-only thermal path otherwise (including 3D above that
  budget), a reaction–diffusion path when it declares a `reaction` (2D on the
  finite-volume bridge; 3D on the spatial compartment SSA), or a
  material-point (MPM) path when it declares a `SoftBody<Material>`. The
  hot-sphere, conduction, tissue, 3D, spatial-tissue and soft-block examples
  run end to end; `capillary_o2.phys` checks but is not lowered because its
  `SoftVolume3D` domain is outside the subset.
- `--tiles BX BY` (`--tiles BX BY BZ` in 3D) runs a conduction path on a brick
  decomposition, and `--amr` (with `--amr-max-level N`) runs it with adaptive
  brick refinement. With `--backend gpu`, a 2D or 3D `--tiles` run steps the
  brick layout on the device through `DsTiledTransportSolver` /
  `DsTiledTransportSolver3D` (device-side halo gather, two-level cell buckets,
  every brick advancing together), and a 2D or 3D `--amr` run steps its refined
  bricks on the device through `DsAmrTransport2D` / `DsAmrTransport3D` while
  the split and merge decisions stay on the host. Coupled and reaction runs
  reject either flag with exit code `2` and an error naming the lowering;
  `--tiles` also requires two brick counts in 2D (three in 3D) that divide the
  grid evenly.
- `--upscale K` (with an optional `--zoom-threshold`) runs a steady 2D or 3D
  conduction comparison through `physis-scale`: it checks the upscaled effective
  tensors against their arithmetic/harmonic bounds, compares the coarse solve
  with the dense fine reference, and zooms coarse cells above the gradient
  threshold. Adding `--zoom-runtime` runs the unsteady zoom runtime on those
  paths instead and reports the coupling rounds, steps, retired patches and L2
  errors. Other lowerings reject the flag with exit code `2`.
- `--spatial` selects the 3D spatial reaction solver explicitly and rejects a
  non-3D-reaction lowering with exit code `2`; it is automatic for a
  `Volume3D` reaction module. `--spatial-exact` names the default exact hybrid
  limit explicitly, and `--spatial-tau` runs the same 3D spatial solver with
  every cell stochastic and tau-leaped. `--mpm` is an explicit opt-in for the
  MPM path (automatic for a `SoftBody`), and rejects a module without one.
- The Metal step in `physis-gpu` runs the thermal step with
  `--backend gpu`: the 2D coupled and conduction-only paths, the 3D conduction
  path and, at 32,768 cells or more, the 3D coupled path. A coupled 2D run also
  puts the momentum prediction, Brinkman penalization and pressure projection
  on the device at 65,536 cells or more and keeps them on the host below,
  stating the projection choice in a note. A 2D reaction run puts its
  diffusion step, capillary wall exchange, Michaelis–Menten uptake and
  conservation accumulators on the device at 65,536 cells or more and keeps
  them on the host below with a note; the device field is read back only at
  census. In 3D, the coupled path puts its momentum prediction, Brinkman
  penalization, pressure projection and thermal advection–diffusion on the
  device at 32,768 cells or more and keeps them on the host below with a note;
  the 3D spatial reaction solver's continuum diffusion step runs on the device
  at 65,536 cells or more, while its reactions, wall exchange and stochastic
  SSA stay on the host. The reaction kinetics,
  spatial SSA and bridge in `physis-reaction` are implemented and tested;
  `physis run` uses the Michaelis–Menten network and integrates the declared
  finite-permeability wall (an undeclared permeability is the
  fixed-concentration `p → ∞` limit).
- The remaining gaps are listed under [Not yet implemented](#not-yet-implemented).

## Module structure

A module is an ordered sequence of declarations. Whitespace is insignificant
except where noted (a call must touch its `(`, and a quantity suffix must touch
its number). Comments are `// line comments` and `/* block comments */`; block
comments do not nest.

Identifiers start with a Unicode alphabetic character or `_` and continue with
letters, digits, or `_`. Keywords are contextual: `domain`, `material`, `Water`,
and `T` are all just identifiers to the lexer, and the parser decides what a
word means from its position. This is why a material can be named `Water` and a
field can be named `T`.

```phys
domain Tank : Volume2D<m> [box: (0..2, 0..2), adaptive: 2mm..5cm]

material Water {
    rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>
}

field T : Scalar<K> @Cell over Tank = 293.15<K>
```

The full EBNF, including every parser quirk described below, is in
[`grammar.md`](grammar.md).

### Standalone experiments

A module can consist of one `experiment` with named parameters. The available
models are `mesh`, `collide`, `splash`, `blast`, `weather`, `plates`, `wave`,
`optics`, `acoustics`, `electrothermal` and `exchange`. A module cannot mix an experiment with other declarations.

```phys
experiment weather {
    volume: true,
    grid: 16,
    duration: 2 * 60<s>,
    wind: 1.5<m/s>,
    rain_evaporation: 60<s>
}
```

The checker evaluates numeric constants with physical dimensions, validates
literal paths, tuples and booleans, and checks parameter combinations.
`compile` displays the SI parameters. `run` shares the built-in models with
`simulate`. The [simulation guide](simulations.md) explains each model's
inputs, output options and physical limitations.

### Building blocks

A module can instead describe [building blocks](blocks.md): objects made of
pieces, and scenes in which they fall, hit, cool and break. Such a module holds
only `import`, `object` and `scene`.

```phys
import "hammer.phys"

object Pair(gap: 20<cm>, wood: oak_along_grain) {
    let thick = 1<cm>
    piece bar { shape: box(gap, 4<cm>, thick), material: wood }
    part left = Hammer(length: 25<cm>)
    connect left.handle.bottom to bar.top {
        glue: pmma, thickness: 0.2<mm>, shift: (-gap / 4, 0<m>), turn: 90<deg>
    }
}

scene Drop for 2<s> {
    floor: structural_steel
    temperature: 293.15<K>
    place pair = Pair() { at: (0, 0, 1)<m>, turn: 30<deg>, around: (1, 0, 0) }
    hinge pair.bar.right to floor { axis: (0, 1, 0), length: 4<cm> }
    assume restitution of structural_steel and oak_along_grain: 0.5
    assume fracture_energy of oak_along_grain: 18000<J/m^2>
}
```

**`import`** names a file, relative to the one it stands in. Its objects can then
be used; its scenes, and the objects that it imports itself, cannot. Two objects
with one name are an error.

**`object`** has parameters, all with a default. Values are given in order or by
name, and must be of the same kind as the default. Statements are read from top to
bottom:

- `let` names a value.
- `piece` needs a `shape`, which is `sphere(radius)`, `cylinder(radius, height)`,
  `tube(radius, height, wall)` or `box(x, y, z)`, and a `material` from the
  [library](materials.md). The radius of a tube is the outer one. Only its `top` and
  `bottom` are flat, as for a cylinder.
- `part` is another object.
- `connect A to B` glues the new part `A` to `B`, which is already in place. The
  first piece or part of an object is where it starts. `B` ends in a side: `top`,
  `bottom`, `right`, `left`, `back` or `front`. `A` can name its side too, and
  otherwise uses the opposite one. A piece inside a part is written `left.handle`.
  `glue` and `thickness` are needed. `shift` moves the part over the side of `B`,
  along the two axes of that side in the order x, y, z, and `turn` turns it.

- `hinge A to B` hangs the new part `A` on `B`, so that it can turn. Sides, `shift` and
  `turn` are as for `connect`. `gap` is the distance between the two sides, in which the pin
  lies, `axis` its direction in the coordinates of the object, and `length` its length.
  `part_shift` moves the part along its own side, and `open` says how far it is turned around
  the pin at the start, by the right-hand rule. In a scene the part is called `object/A`.

Everything must end up connected.

**`scene`** says for how long. Its settings are:

| Setting | Meaning | If left out |
| --- | --- | --- |
| `floor` | Material of the floor | no floor |
| `floor_height`, `floor_normal` | Distance from the origin, and direction out of the floor | 0, straight up |
| `gravity` | A number that pulls down, or three | 9.80665 m/s² |
| `air_temperature`, `heat_transfer` | Air that cools or warms, and slows what flies | no air |
| `temperature` | Of all objects at the start | must be given for each |
| `rebound_tolerance`, `temperature_tolerance`, `relative_tolerance` | How large an effect may be and be left out | 1 mm, 0.1 K, 0.01 |

`place` puts an object into the scene. It needs `at`, the place of its balance
point, or `stands_at`, the place below that point at the height of the lowest
point. `turn` with `around`, `velocity`, `spin` and `temperature` are optional, and
`head.temperature` sets one piece.

`hinge A to B` lets the object `A` turn on a pin that the object `B` holds, or the ground
if `B` is `floor`. It needs the direction of the pin as `axis`, and its `length`. Either
`A` ends in a flat side of a piece, and the pin goes through the middle of that side,
moved by `shift` if given. Or `A` is only the name of the object, and `at` says where the
middle of the pin is. All of this describes the start, in the directions of the scene.

`assume` supplies a value that the library
does not have. Friction, bounce and `contact_conductance` need two materials. The last one lets
heat pass between objects that lie on each other, for example
`assume contact_conductance of structural_steel and oak_along_grain: 500<W/(m^2*K)>`.
The report marks each of them.

Numbers can use `+ - * / ^`, `|x|`, `pi`, `sin`, `cos`, `tan`, `sqrt`, `min` and
`max`, and their units are checked. An angle can be written with or without a unit.

## What `physis check` does

`physis check` reads one file, parses it with `physis_syntax::parse`, and runs
`physis_physir::check::check` over every declaration. A clean module prints a
summary:

```text
$ ./target/debug/physis check examples/hot_sphere_2d.phys
ok: 12 items
$ ./target/debug/physis check examples/capillary_o2.phys
ok: 9 items
```

Syntax errors are `path:line:column: error: message`, with 1-based line and
column; the column counts Unicode scalar values, not bytes. The parser records
an error and resynchronises at the next top-level declaration keyword, so one
run reports as many independent syntax mistakes as it can find.

Semantic diagnostics use the same `path:line:column: error: Declaration: message`
or `path:line:column: warning: Declaration: message` form. The span points at the
offending expression when the checker narrows one down (for example the term
whose operands disagree), then at the enclosing statement or binding, and
otherwise at the declaration header. They report:

- unknown domains, materials, bodies, fields and boundary variables;
- cyclic property references, repeated bindings and duplicate declarations
  of the same kind. A species and its concentration field can share a name;
- unparseable units and dimensionally unbalanced equations, assignments,
  `let` annotations and field declarations;
- illegal differential-operator operands and inconsistent topological forms;
- Eulerian/Lagrangian frame mistakes;
- `conserves` claims with no matching divergence or conserved-density time
  derivative, a flux divergence with the same sign as the time derivative, a
  density rate balanced only by a source, a non-zero boundary term, or
  inconsistent named flux symbols;
- reaction atom, molar-mass and charge imbalances;
- `couple` boundary dimensions, flux-continuity agreement with conserving laws,
  and unknown `refine`/`surrogate` targets.

Warnings are advisory and do not fail the command; errors do. Exit status is
`0` for a clean check, `1` for syntax or semantic errors, and `2` for an I/O
failure or an error from `physis run` after checking. Every typed checker
diagnostic variant, its severity and these exit codes are catalogued in the
[diagnostics reference](reference/diagnostics.md).

For example, an unknown unit is rejected before any lowering:

```text
domain Tank : Volume2D<m>
field T : Scalar<furlong> @Cell over Tank = 1<furlong>
```

```text
$ ./target/debug/physis check unit-space.phys
unit-space.phys:2:1: error: T: field `T` has an unparseable unit `furlong`
```

Unit text is stored verbatim in `Dimension` / `TypeRef` / `FieldType`, but the
checker calls `physis_core::parse_unit` on every field unit, law quantity and
`let` annotation it type-checks. A unit that is never part of a checked
expression can still escape, for example a coordinate unit in a domain type
argument; `physis run` validates the domain's coordinate unit while lowering.

## What `physis fmt` does

`physis fmt` reads one file, parses it with `physis_syntax::parse`, and prints
the canonical form from `physis_syntax::format` to stdout without changing the
file. The canonical printer drops comments and normalises whitespace and item
layout, so a round trip is not guaranteed to preserve the original bytes.

Pass `--check` to use it as a gate: `physis fmt --check <file>` prints nothing
and exits `0` when the file is byte-identical to its formatted form, exits `1`
and names the file on stderr when formatting would change it, and reports
syntax errors the same way `physis check` does. I/O failures exit `2`.

## Dimensional type system

`physis-core` implements the dimensional model exactly. A `Dimension` is seven
rational exponents over the SI base dimensions, stored in this order:

| Base | Symbol | Dimension |
| --- | --- | --- |
| Length | `m` | length |
| Mass | `kg` | mass |
| Time | `s` | time |
| Current | `A` | electric current |
| Temperature | `K` | thermodynamic temperature |
| Amount | `mol` | amount of substance |
| Luminous intensity | `cd` | luminous intensity |

`Rational` stores an `i64` numerator and denominator, always reduced, with a
positive denominator. Every arithmetic operation is checked and returns `None`
on overflow or division by zero rather than panicking. Two dimensions are equal
exactly when their seven exponents and their ratio kind are equal, so `Pa`,
`N/m²`, and `kg/(m*s²)` are the same `Dimension` while an angle is not the same
`Dimension` as a plain number.

A dimensionless `Dimension` also carries a `RatioKind`: `Plain` (the default),
`Angle`, `Strain`, or `Stoichiometry`. The ratio kinds do not unify with plain
numbers or with each other. A kind survives multiplication or division by a
plain scalar; multiplying or dividing two ratios of the same kind, or two
different kinds, yields a plain dimensionless result, and combining a ratio
with a dimensioned quantity drops the kind (`rad/s` has the dimension `s^-1`).
The parser gives `rad` and `sr` the `Angle` kind. An angle is still
dimensionless in the SI-exponent sense, but it is not assignable to a plain
`Scalar` and cannot be converted to `1` without an explicit conversion.

A `Unit` adds an `f64` scale relative to SI base units. A `Quantity` is an
`f64` magnitude plus a `Unit`. Addition and subtraction require equal
dimensions and convert the right operand into the left operand's unit;
multiplication, division, and rational powers combine dimensions exactly.
Converting a `Quantity` to an incompatible unit returns
`QuantityError::IncompatibleUnit`.

### Accepted unit syntax

`physis_core::parse_unit` parses the text inside a dimension literal. The
accepted grammar is:

```text
unit        = expression ;
expression  = term { ( "*" | "·" | "×" | "/" ) term } ;
term        = factor [ exponent ] ;
exponent    = "^" ( "(" [ "+" | "-" ] integer [ "/" integer ] ")"
                  | [ "+" | "-" ] integer [ "/" integer ] )
            | superscript-integer ;
factor      = unit-number | unit-symbol | "(" expression ")" ;
unit-number = ( digits [ "." [ digits ] ] | "." digits )
              [ ( "e" | "E" ) [ "+" | "-" ] digits ] ;
unit-symbol = letter { letter } ;
superscript-integer = [ "⁻" | "⁺" ] { superscript-digit } ;
```

Whitespace is allowed between tokens. Parentheses are capped at a fixed nesting
depth; deeper input is rejected with `UnitError::NestingTooDeep`.

The concrete rules that matter in practice:

- Multiplication and division have the same precedence and associate left to
  right. `m/s*s` is `(m/s)*s`, which is `m`; `m/s/s` is `m/s²`.
- An exponent applies to one factor, not to the whole product. `kg*m²` means
  `kg*(m²)`. Write `(kg*m)²` if that is what you mean.
- Caret exponents may be signed and rational: `m^2`, `m^-1`, `m^(1/2)`,
  `m^1/2`. Superscript exponents are integers only: `m²`, `s⁻¹`.
- Numeric factors are dimensionless and may be used as a unit numerator:
  `1/s`, `1/K`, `1000*m`, `1e-3*m`.
- `*`, `·`, and `×` are all multiplication. `·` is the usual spelling in
  quantity examples; `×` is accepted by the unit parser too.
- Only ASCII letters form a unit symbol. `µ` and `μ` are handled as prefix
  characters, not as part of a base symbol.

Exactly these symbols resolve without a prefix:

```text
m  kg  g  s  A  K  mol  cd  rad  deg  sr
N  Pa  J  W  Hz  C  V  F  L  l
```

`deg` is `π/180 rad`.
`rad`, `deg` and `sr` have no SI exponents and carry the `Angle` ratio kind; they are
not interchangeable with the plain dimensionless unit `1`. `g` is `1e-3 kg`;
`L` and `l` are `1e-3 m³`.
The derived symbols expand to base dimensions, for example `Pa` is
`kg/(m*s²)`, `J` is `kg*m²/s²`, and `W` is `kg*m²/s³`.

These prefixes are accepted, with the scale shown:

| Prefix | Scale | Prefix | Scale | Prefix | Scale |
| --- | --- | --- | --- | --- | --- |
| `da` | `1e1` | `n` | `1e-9` | `µ`, `μ`, `u` | `1e-6` |
| `m` | `1e-3` | `c` | `1e-2` | `d` | `1e-1` |
| `h` | `1e2` | `k` | `1e3` | `M` | `1e6` |
| `G` | `1e9` | `T` | `1e12` | `P` | `1e15` |
| `f` | `1e-15` | `p` | `1e-12` | | |

A prefix is accepted only on a symbol that can take one: `m`, `g`, `s`, `A`,
`K`, `mol`, `cd`, `N`, `Pa`, `J`, `W`, `Hz`, `C`, `V`, `F`, `L`, or `l`.
Consequently `mm`, `cm`, `km`, `µm`, `um`, `ms`, `kPa`, `MHz`, and `mL` all
work, and `kg` works as a direct symbol. There is no `kkg`, no `°C`, no `min`,
no hour symbol, and no imperial unit.

Units are written in source as an angle-bracketed literal immediately after a
number or a type name:

```phys
field T : Scalar<K> @Cell over Tank = 293.15<K>
field q : Flux<W/(m*K)> @Face over Tank = 1<W/(m*K)>
field speed : Scalar<mm/s> @Cell over Tank = 2.5<mm/s>
```

The checker validates every unit literal it sees — in expressions, field types,
domain type arguments, attributes, bindings and solve settings — and reports an
`UnitNotParseable` diagnostic naming the declaration and the place where the
unit appeared. It calls `physis_core::parse_unit`; the core function returns
`Result<Unit, UnitError>`. `UnitError` distinguishes `Empty`,
`UnexpectedCharacter`, `UnexpectedEnd`, `UnknownUnit`, `UnbalancedParenthesis`,
`ZeroDivisor`, `NonFiniteScale`, `NestingTooDeep`, and `Overflow`, and carries
the original text and a byte offset.

The blueprint's `Angle`, `Strain`, and `Stoichiometry` dimensionless ratios are
distinct `RatioKind`s rather than plain dimensionless numbers. `rad`, `deg` and `sr`
parse to the `Angle` kind; the checker rejects mixing an angle with a plain
number.

## Topological forms and operator legality

A field type is syntactically a required type name plus two optional pieces: a
unit and an `@` marker:

```text
field-type = ident [ "<" unit-text ">" ] [ "@" marker ] ;
```

The parser does not reserve type names. The checker maps type names and markers
onto five forms:

| Marker (primary) | Compatible type names | Form | Blueprint's meaning |
| --- | --- | --- | --- |
| `@Point`, `@Vertex`, `@Node` | `Scalar`, `Point`, `Vertex` | 0-form (`Point`) | temperature, pressure, concentration |
| `@Edge` | `Vector`, `Edge`, `Line` | 1-form (`Edge`) | velocity, electric field |
| `@Face` | `Flux`, `Face` | 2-form (`Face`) | heat flux, mass flux, membrane current |
| `@Cell` | `Cell`, `Volume`, and cell-centred `Scalar`/`Point` | 3-form (`Cell`), except 0-form for `Scalar`/`Point` | density, volumetric charge |
| none | `SymTensor`, `Symmetric2` | rank-2 symmetric (`Symmetric2`) | Cauchy stress, strain |

The marker is the primary topological form: `@Cell` is a 3-form, `@Face` a
2-form, `@Edge` a 1-form and `@Point`/`@Vertex`/`@Node` a 0-form. When the type
name is known, the checker cross-checks it against the marker and reports a
topological-form error for a contradiction such as `Scalar @Edge`. The
conventional cell-centred scalar `Scalar @Cell` is accepted: a scalar sampled at
cells stays a `Point` (0-form) term, so `∇T` and `∇ · (k∇T)` remain legal. A
known type with an arbitrary marker (`Scalar @Hinge`) is accepted and the
unknown marker is ignored. An unknown type name falls back to the marker's form.
A declaration with neither a known type name nor a known marker is rejected with
a topological-form error.

A `Reaction<A -> B>` field type is parsed into a dedicated AST node that stores
the source and target species, rather than into opaque dimension text. The
checker accepts it as a field type and diagnoses an unknown species. Reactions
themselves are declared with the separate `reaction` declaration described
below.

### Which operator/operand pairs are legal

`physis check` translates law and `couple` expressions through
`physis_physir::calculus::Scope`, which carries a dimension and a form on every
term. The checker rejects an operand whose form does not fit the operator:

| Operation | Accepted operand forms | Resulting form |
| --- | --- | --- |
| `∇` (gradient) | `Point` (0-form), `Edge` (1-form) | `Edge`, or `SymTensor` from an `Edge` |
| `∇ ·` (divergence) | `Edge`, `Face` (2-form), `SymTensor` | `Point`, `Cell`, or `Edge` respectively |
| `∇ ×` (curl) | `Edge` | `Face` |
| `a · b` (dot) | same or mixed forms in the rule table | `Point` for Point/Point, Edge/Edge and Face/Face; `Edge` for SymTensor/Edge and Face/Edge; `SymTensor` for SymTensor/SymTensor |
| `a × b` (cross) | `Edge` with `Edge`, or a `Point` and an `Edge` | `Edge` |
| `a + b`, `a - b` | the same dimension and form | that form |
| `a == b` | the same dimension on both sides; each side is form-checked | a balance equation |
| `v\|_S` | any form; the surface name is not resolved as a domain | the same form |
| `∫_S f dA`, `integral_S f dA` | any integrand; `dA`, `dV`, `dS`, `dl` add a measure dimension | `Point` |

Multiplication is form-sensitive too: a `Point` scales any other form, two
`Edge` terms multiply to `Edge`, `SymTensor` contracts with `Edge` to `Edge`,
`Face × Face` stays `Face`, and the remaining pairs are rejected as needing a
contraction operator. A product of two arbitrary forms is not silently allowed.

The checker simplifies each side of a law as it type-checks it, so the static
exterior identities `∇ · (∇ × F) ≡ 0` and `∇ × (∇ f) ≡ 0` are recognised as
typed zeros. An identity-zero side therefore matches an untyped `0`, while a
genuine dimension mismatch — including a wrong inner operand dimension — is
still reported.

## Frames

The blueprint separates Eulerian (space-fixed) fields from Lagrangian
(matter-following) bodies so `∂/∂t` and `D/Dt` can never be confused. The
checker infers the frame from where a field is declared and rejects a derivative
or mix that cannot belong to it. A field may also state its frame explicitly
with an attribute after its type:

```phys
domain Tank : Volume2D<m>
field T : Scalar<K> @Cell [frame: eulerian] over Tank = 293.15<K>
material Steel { rho: 7850.0<kg/m³> }
body Sphere : RigidBody<Steel> {
    field T_s : Scalar<K> @Cell [frame: lagrangian] over self = 600.0<K>
}
```

The attribute value must be `eulerian` or `lagrangian`. It is the field's
effective frame, so the derivative rules follow it; when it contradicts the
declaration site it is diagnosed as a frame error.

A material or phase binding may also declare an explicit frame after its value,
as in `k: 45.0<W/(m*K)> [frame: lagrangian]`. That records which frame the
constitutive quantity is evaluated in, so a law's time derivative of the
binding is checked against it. An unannotated material binding stays frame
agnostic.

| Declaration | Inferred frame |
| --- | --- |
| a top-level `field` | Eulerian |
| a `field` member of a `body` or `population` | Lagrangian |
| a material binding without `[frame: …]` or a numeric literal | no frame (frame agnostic) |
| a material or phase binding with `[frame: …]` | the declared frame |
| `g`, `x`, builtin vectors | Eulerian |

The spelling of a derivative and the effective frame are then checked:

| Source | AST | Rule |
| --- | --- | --- |
| `∂T/∂t`, `∂/∂t T`, `d/dt(T)` | `Expr::Partial { var, .. }` | legal for Eulerian quantities; rejected on a Lagrangian quantity |
| `∂T/∂x`, `∂T/∂y`, `∂T/∂z` | `Expr::Partial { var, .. }` | divide the dimension by length and preserve the frame |
| `DT/Dt`, `D/Dt(T)` | `Expr::MaterialDerivative` | legal for Lagrangian quantities; rejected on a Eulerian quantity |

`d/dt` fixes the variable to `t`. The checker accepts `t`, `x`, `y` and `z`
after `∂`. Only `∂/∂t` and `D/Dt` count as time derivatives for a
conservation claim. A term that combines
Eulerian and Lagrangian quantities, or an equation whose two sides mix frames,
is rejected: use an explicit frame conversion or a material derivative to make
the relationship explicit.

A frame conversion re-expresses a quantity in the other reference frame:

| Conversion | Source frame | Result frame | Dimension |
| --- | --- | --- | --- |
| `eulerian(f)` | Lagrangian | Eulerian | unchanged |
| `lagrangian(f)` | Eulerian | Lagrangian | unchanged |

The conversion keeps the dimension and topological form, and its result carries
the target frame. Physically it is the change of description along the material
motion, whose differential relation is the material derivative
`D/Dt = ∂/∂t + (v·∇)`; because it is a conversion rather than a derivative, the
dimension is not divided by time. A conversion of a quantity that already has
the target frame is a no-op and is rejected, as is a conversion of a
frame-agnostic value such as a numeric literal or an unannotated material
binding. The converted value still obeys the ordinary derivative and mixing
rules, so `∂(lagrangian(T))/∂t` and `D/Dt(eulerian(T_s))` remain frame errors.

```phys
domain Tank : Volume2D<m> [box: (0..1, 0..1), adaptive: 1cm..1cm]
material Steel { rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)> }
body Sphere : RigidBody<Steel> {
    field T_s : Scalar<K> @Cell over self = 600.0<K>
}
law Frames(m: Steel) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
    m.rho * m.cp * (∂T_s/∂t) == ∇ · (m.k * ∇T_s)
}
```

The second equation is accepted by the parser but rejected by `physis check`
because `∂/∂t` is applied to `T_s`, a field of the Lagrangian body `Sphere`.
`physis check` reports:

```text
$ ./target/debug/physis check frames.phys
frames.phys:8:5: error: Frames: frame error in an equation
```

An explicit `[frame: lagrangian]` on a free field contradicts its Eulerian
declaration site and is rejected, so there is still no way to declare a
Lagrangian free field. The explicit conversions `eulerian(f)` and
`lagrangian(f)` are the frame conversion operators and `D/Dt` remains the
explicit material derivative.

A constitutive binding that states its frame participates in the same checks:

```phys
material Steel {
    k: 45.0<W/(m*K)> [frame: lagrangian],
    phase Liquid { rate: 2.0<1/s> [frame: eulerian] }
}
law Solid(m: Steel) over Tank { D/Dt(m.k) == 0<W/(m*K*s)> }
law Fluid(m: Steel) over Tank { ∂(m.Liquid.rate)/∂t == 0<1/s^2> }
```

`D/Dt(m.k)` accepts the Lagrangian `k`, while `∂(m.k)/∂t` is a frame error;
the reverse holds for the Eulerian `rate`. The frame also participates in
mixing checks, so a framed binding combined with a quantity of the other frame
is rejected unless a conversion or material derivative makes the relationship
explicit.

## Expressions

Expressions occur in attributes, binding values, initialisers, conditions, and
law and couple statements. The parser is a precedence-climbing Pratt parser. All
binary operators are left-associative except `^`, which is right-associative.

| Precedence | Operators | AST |
| --- | --- | --- |
| 1 (loosest) | `||` | `BinOp::Or` |
| 2 | `&&` | `BinOp::And` |
| 3 | `==`, `≡`, `!=`, `<`, `<=`, `>`, `>=` | comparison operators |
| 4 | `..` | `BinOp::Range` |
| 5 | `+`, `-` | `BinOp::Add`, `BinOp::Sub` |
| 6 | `*`, `/`, `%`, `·`, `×` | multiply, divide, modulo, dot, cross |
| 7 (prefix) | `-`, `+`, `!` | negation, unary plus, logical not |
| 8 (tightest) | `^` | power |

Postfix operations bind tighter than all of these: member access `a.b`,
function-call syntax `f(...)`, indexing `v[i]`, and restriction `v|_S`. A call
must be adjacent to its callee (`f (x)` is not a call). A restriction is
written `|_S` or `|_ S`. A quantity suffix must be adjacent: `5<cm>` is a
quantity, while `5 <cm>` is a comparison.

At the same precedence as `*`, a bare numeric literal followed by a
parenthesised expression is implicit multiplication: `2(x + 1)` and `2 (x + 1)`
both mean `2 * (x + 1)`. The left operand must be the number literal itself, so
`2m`, `2<m>`, and `2x` remain quantity suffixes, while `(a)(b)` and `2<m>(x)`
are not implicit products. The formatter writes the explicit `*`.

`v[i]` indexes a vector (`Vector`/`Edge`) by a dimensionless integer literal;
the result is a scalar (`Scalar`/`Point`) of the element's dimension. Indexing a
scalar, a dimensioned index such as `v[1<m>]`, and a non-integer index such as
`v[0.5]` are rejected. `%` is modulo, at the same precedence as `*` and `/`; it
requires two dimensionless scalars and produces a dimensionless scalar.

### String literals

Quoted strings are written in double quotes and support the escapes `\n`,
`\t`, `\r`, `\"`, `\\`, `\{`, and `\}`; any other backslash sequence is
preserved literally. A quoted string with `{expr}` slots is interpolated, so
`"T = {T}"` parses to `Expr::InterpolatedString` with literal and expression
parts; the slot expressions use the full expression grammar and may contain
nested strings. Literal braces are written `\{` and `\}`.

Raw strings are written `r"..."` or `r#"..."#`, with any matching number of `#`
delimiters. Their contents are verbatim: backslashes are not escapes and
`{...}` is literal text, never an interpolation slot. For example,
`r"C:\data\{T}"` has the value `C:\data\{T}`, and
`r#"a "quoted" value"#` contains the inner quotes. A raw string is an ordinary
`Expr::String` for the checker and is accepted wherever a quoted string is; the
formatter canonicalizes it to an escaped quoted string. Strings are accepted
where a name or label is expected, such as a `title` binding or a species
`formula`, while a string used where a quantity is expected is rejected by the
checker.

```phys
material Water {
    title: "Water at {T_ref}",
    rho0: 998.0<kg/m³>
}
```

### Calculus and vector operators

Unicode operators and their ASCII call spellings produce the same AST:

| Unicode | ASCII | AST |
| --- | --- | --- |
| `∇T` | `grad(T)` | `Expr::Grad` |
| `∇ · v` | `div(v)` | `Expr::Divergence` |
| `∇ × v` | `curl(v)` | `Expr::Curl` |
| `a · b` | `dot(a, b)` | `Expr::Binary { op: Dot }` |
| `a × b` | `cross(a, b)` | `Expr::Binary { op: Cross }` |
| `∂T/∂t`, `∂/∂t T` | `d/dt(T)` | `Expr::Partial` |
| `DT/Dt` | `D/Dt(T)` | `Expr::MaterialDerivative` |
| `∫_S f dA` | `integral_S f dA` | `Expr::Integral` |

A bare `∇` is an AST node of its own (`Expr::GradOp`). It is what makes the
advection term `(v · ∇)v` parse: a parenthesised group whose value is a dot
product with `GradOp`, followed by a primary expression, is treated as a
multiplication. Apart from that advection case, the only implicit product is a
bare numeric literal followed by a parenthesised expression, as described
above. `∫_S f dA` is `Expr::Integral`; the surface is optional and the
`dA` measure is an identifier starting with `d`. The ASCII `integral` prefix
takes the same parts: `integral f`, `integral f dA`, `integral_S f`, and
`integral _S f dA` all produce `Expr::Integral`. Because call syntax requires
an adjacent parenthesis, `integral(f)` remains an ordinary call. `|x|` is
absolute value, and a prefix `where` is a guard expression (`where |v| < 1<mm/s>`).

There is no `if`/`for`/`while` expression. Calls to top-level `function`
declarations are ordinary expression calls, and quoted string literals
interpolate `{expr}` while raw string literals do not.

```phys
law Continuity(m: Water) over Tank conserves mass {
    let div_v : Scalar<1/s> = ∇ · v
    let flux : Flux<m/s> = v
    ∂p/∂t + ∫_S (p * v) dA == 0<Pa/s>
    div_v == 0<1/s>
}
```

## Declarations

Each subsection gives the parser's grammar, one or more example declarations,
and the verbatim syntax diagnostic from `physis check` for one deliberate
mistake. The file name in each diagnostic belongs to a throwaway fixture, so
only the line, column, and message are meant to be reproduced.

### `domain`

```text
domain-decl = "domain" ident ":" type-ref [ "embedded_in" ident ] [ attributes ] ;
type-ref    = ident [ "<" unit-text ">" ] ;
attributes  = "[" [ attribute { "," attribute } ] "]" ;
attribute   = ident ":" expression ;
```

A domain names a manifold and gives its coordinate type. The type argument is
opaque text, so `Volume2D<m>`, `SoftVolume3D<mm>`, and `TubeNetwork3D<mm>` are
all accepted. `embedded_in` records one embedding domain by name. Attributes are
arbitrary name/value pairs. A trailing comma before `]` is allowed.

```phys
domain Tank : Volume2D<m> [box: (0..2, 0..2), adaptive: 2mm..5cm]
domain Vessel : TubeNetwork3D<mm> embedded_in Tank
```

Forgetting the colon produces:

```text
domain Tank Volume2D<m> [adaptive: 1mm..10m]
```

```text
diag/domain.phys:1:13: error: expected `:`
```

The parser does not validate the type name, the coordinate unit, the box, or the
adaptive range. `physis check` resolves an `embedded_in` name, validates the
coordinate unit and the units of attribute values, checks the box geometry, and
checks the known attributes: `box` needs one increasing length range per axis
in the domain's coordinate unit, `adaptive` needs a positive, increasing length
range, and `inflow` needs a positive velocity. The equation solver accepts
`boundary: periodic` or `boundary: no_flux` (the default) and requires a single
`Volume2D` or `Volume3D` box. The optional [region](equations.md#irregular-domains)
attribute names a prescribed scalar field. Positive values at cell centres
select active cells with zero flux across the resulting internal walls.
Its `adaptive` range is optional. Each specialized
solver validates the domain attributes it can implement.

### `material`

```text
material-decl    = "material" ident "{" material-entries "}" ;
material-entries = { ( binding | phase-decl | constitutive-decl ) [ "," | ";" ] } ;
phase-decl       = "phase" ident "{" phase-entries "}" ;
phase-entries    = { ( binding | constitutive-decl ) [ "," | ";" ] } ;
constitutive-decl = "constitutive" ident "=" expression ;
bindings         = { binding [ "," | ";" ] } ;
binding          = ident ":" expression [ frame-attr ] ;
frame-attr       = "[" "frame" ":" ( "eulerian" | "lagrangian" ) "]" ;
```

A material is a list of named values plus optional phase blocks. Each value is
an arbitrary expression, normally a quantity. Separators are optional; the next
`name:` starts the next binding. `physis check` type-checks the known material
properties against their dimensions: `rho` and `rho0` in `kg/m³`, `mu` and its
aliases `viscosity` and `dynamic_viscosity` in `Pa*s`, `cp` in `J/(kg*K)`, `k`
in `W/(m*K)`, `beta` in `1/K`, `T_ref` in `K`, `E` and `youngs` in `Pa`, `nu`
and `poisson` dimensionless, and `D` and `diffusivity` in `m²/s`. The text-like
properties `title`, `label`, `name`, `description`, `units` and `formula` need
a string or identifier. Other binding names are accepted as arbitrary
expressions.

A material or phase binding may carry an optional
`[frame: eulerian|lagrangian]` attribute after its value. It records the frame
in which the constitutive quantity is evaluated and is used by the derivative
and mixing checks: `∂(m.k)/∂t` is rejected for a Lagrangian binding, while
`D/Dt(m.k)` is accepted (the reverse holds for a Eulerian binding). A binding
without the attribute stays frame agnostic. The attribute is not accepted on
species or reaction bindings.

A `phase` block declares a named phase of the material with its own bindings.
The checker type-checks each phase's known bindings with the same dimensions as
the material's flat bindings, and rejects duplicate phase names within a
material. Phase bindings can be referenced from laws with a phase-qualified
path such as `m.Solid.rho`; a reference to an undeclared phase is rejected.

```phys
material Water {
    rho0: 998.0<kg/m³>,
    phase Liquid {
        rho: 998.0<kg/m³>, mu: 1.0e-3<Pa*s>, cp: 4184.0<J/(kg*K)>
    }
    phase Ice {
        rho: 917.0<kg/m³>, cp: 2090.0<J/(kg*K)>, k: 2.22<W/(m*K)>
    }
}
```

Forgetting the colon produces:

```text
material Water { rho0 998.0<kg/m³> }
```

```text
diag/material.phys:1:23: error: expected `:`
```

A `constitutive` declaration states a constitutive relation for one target
binding of the material or phase:

```phys
material Steel {
    rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)>,
    k0: 45.0<W/(m*K)>, T_ref: 293.15<K>,
    constitutive k = k0 * (1.0 - 0.001<1/K> * (T - T_ref))
}
```

The checker types the right-hand side with the dimensions of the known
material properties and the material's bindings (a phase also sees the
material's flat bindings), then compares it with the target binding's
dimension. The target must be a declared material or phase binding, and a
relation whose dimension disagrees with its target is rejected.
Identifiers the checker cannot type, such as the field `T`, leave the
dependent subexpression untyped, as elsewhere in the checker. A `constitutive`
declaration is a relation, not a replacement for the binding's value: the
binding remains the value that laws read (`m.k`).

`physis run` evaluates the flat `constitutive` relations of a material when it
lowers a thermal or coupled-flow solve. A relation built from scalar material
bindings evaluates to a constant. A relation that depends on the temperature
field the path carries is evaluated at the material's reference temperature,
and a linear relation also reports its slope per kelvin. The run notes state
the evaluated value and what the solver does with it: on the coupled flow path
a linear density relation is compared with the Boussinesq buoyancy the solver
integrates from `rho0`, `beta` and `T_ref`, while every other material
property remains its constant binding value. A relation that names another
field, or uses an expression the scalar evaluator does not support, is
reported as symbolic and left uninterpreted. Phase-level `constitutive`
relations are not evaluated yet.

### `species`

```text
species-decl = "species" ident [ ( "in" | "over" ) ident ] [ "{" bindings "}" ] ;
```

A species records a name, optionally the relation word used (`in` or `over`),
the related domain, and a list of bindings. The relation word is stored as
written but is not interpreted.

```phys
species O2 in Vessel {
    charge: 0, atoms: 2
}
```

Omitting the domain after `in` produces:

```text
species O2 in { charge: 0 }
```

```text
diag/species.phys:1:15: error: expected a domain name
```

The blueprint's atom and charge guarantees enter the checker through this
declaration: a `formula` binding (a string or identifier, such as
`formula: "C6H12O6"`) supplies atom counts, and a dimensionless integer-valued
`charge` expression (for example `charge: 1`, `charge: 1.0` or
`charge: 2 - 1`) supplies the elementary charge; non-integer or dimensioned
charges are rejected. The separate `atoms` binding is not supported (use
`formula`). A species without a formula is not in the checker's table: using
it in a reaction with a conservation claim is an error; without a claim it is
reported as a warning and no atom/mass balance is asserted. Builtin species are
`Glucose` (C6H12O6), `O2`, `CO2`, `H2O`, `ATP` (ATP4-), `ADP` (ADP3-), `Pi`
(HPO4^2-) and `H` (H+). A species declared in a domain may be referenced with a
declared domain/body suffix; undeclared suffixes are not stripped. The known
species bindings are also typed: `D` and `diffusivity` are diffusivities
(`m²/s`). The text-like properties `title`, `label`, `name`, `description`,
`units` and `formula` need a string or identifier, and an `in`/`over` domain
must be declared. Other binding names are accepted as arbitrary expressions.

### `field`

```text
field-decl      = "field" field-body ;
field-body      = ident ":" field-type [ frame-attr ] [ "over" ident ]
                  [ "=" expression ] ;
field-type      = ( "Reaction" "<" ident "->" ident ">" )
                | ident [ "<" unit-text ">" ] [ "@" marker ] ;
frame-attr      = "[" "frame" ":" ( "eulerian" | "lagrangian" ) "]" ;
```

A field has a name, a field type, an optional explicit frame, an optional
single domain, and an optional initialiser. The domain after `over` is one
identifier, not a domain-set expression. `@` takes exactly one marker.

```phys
field T : Scalar<K> @Cell over Tank = 293.15<K>
field v : Vector<m/s> @Edge over Tank = (0, 0)<m/s>
field sigma : SymTensor<Pa>
field Fermentation : Reaction<Glucose -> Ethanol> over Tissue
```

A `Reaction<A -> B>` field type names a source and target species instead of a
unit or marker. The parser stores the two species, and the checker accepts the
field when both are known (a builtin species or a `species` declaration with a
`formula`), warning on an unknown species. A reaction field is not a numeric
field and cannot be used in an expression.

Forgetting the colon produces:

```text
field T Scalar<K> @Cell over Tank
```

```text
diag/field.phys:1:9: error: expected `:`
```

Fields may carry an explicit `[frame: eulerian|lagrangian]` attribute; a
top-level field is Eulerian by construction, so an explicit `lagrangian` is
rejected. The checker validates the unit, resolves the `over` domain
and checks the initial value against the field's dimension and form.
The topological form comes from the `@` marker, cross-checked against a known
type name: `@Cell` is a 3-form and `@Edge` a 1-form, so the checker rejects a
contradiction such as `Scalar @Edge`. The conventional cell-centred
`Scalar @Cell` remains a 0-form sampled at cells, as described in
[Topological forms](#topological-forms-and-operator-legality).

### `body`

```text
body-decl = "body" ident ":" type-ref "{" members "}" ;
members   = { ( "field" field-body | ident ":" expression ) [ "," | ";" ] } ;
```

A body is Lagrangian matter with a type and a list of members. A member is
either a nested `field` or a named property. The type argument is opaque text,
so `RigidBody<Steel>` records `Steel` as text.

```phys
body Sphere : RigidBody<Steel> {
    shape: Circle2D(radius: 5<cm>), pos: (1.0, 1.0)<m>,
    vel: (0, -0.5)<m/s>, omega: 0<rad/s>,
    field T_s : Scalar<K> @Cell over self = 600.0<K>
}
```

Forgetting the colon produces:

```text
body Sphere RigidBody<Steel> { pos: (0, 0)<m> }
```

```text
diag/body.phys:1:13: error: expected `:`
```

`self` resolves to the containing body when the field's site is recorded for
the removed-set check, and a field nested in a body is Lagrangian for frame
checking; an explicit `[frame: eulerian]` on it is rejected. There is still no
run-time body-local domain. A body-local field can be used in a Eulerian
equation through the explicit `eulerian(...)` conversion.

#### `SoftBody`

A soft body uses the same `body` grammar with the type name `SoftBody` and a
material type argument:

```phys
body Block : SoftBody<Steel> {
    shape: Box2D(size: (0.2, 0.2)<m>),
    pos: (0.2, 0.25)<m>,
    gravity: (0, -9.81)<m/s^2>
}
```

The required declarations are:

- a `<Material>` argument naming a declared material, as in `SoftBody<Steel>`;
- a `shape` property, which must be `Box2D(size: (w, h))` or
  `Box3D(size: (x, y, z))`;
- a `pos` property giving the box centre.

The named material needs a density, `rho` or `rho0`, in kg/m³. Young's modulus
(`E`, `youngs` or `youngs_modulus`) and Poisson ratio (`nu`, `poisson` or
`poisson_ratio`) are optional and fall back to the MPM defaults. Thermal and
viscous properties of a shared material are ignored with a note; any other
material property is an error, as are two spellings of the same one. Optional body properties are `spacing` (material-point
spacing), `gravity` (released translation) and `vel` (initial particle
velocity). A `Box2D` body is extruded out of plane to a slab whose depth is the
smaller in-plane extent. The module also needs one `Volume2D` or `Volume3D`
domain and one `solve` block. The faces of the domain are open unless the
domain has the attribute `boundary: free_slip` or `boundary: no_slip`, and a body that leaves the domain ends the run with an error. `physis run`
rejects a module with other bodies, populations or reactions, which this path
would not run.

A `fluid` body property couples a `SoftBody` two-way to a 3D incompressible
flow, whether the body is elastic, J2 plastic or damaging:

```phys
material Water {
    rho: 1000.0<kg/m³>,
    mu: 0.5<Pa*s>
}

body Block : SoftBody<Rubber> {
    shape: Box3D(size: (1.612e-3, 1.612e-3, 1.612e-3)<m>),
    pos: (0.5, 0.5, 0.6)<m>,
    gravity: (0, -9.81, 0)<m/s^2>,
    fluid: Water
}
```

`fluid: <material>` names a declared material supplying density (`rho` or
`rho0`, in kg/m³) and dynamic viscosity (`mu`, `viscosity` or
`dynamic_viscosity`, in Pa·s). The body volume `V` sets the effective sphere
radius `a = (3V/4π)^(1/3)` used by the Stokes / Schiller–Naumann drag closure.
The solve needs a `Volume3D` domain: the body's particles exchange momentum
with the flow on the same 3D grid, and the report names the fluid, the
effective radius, the terminal velocity and the Reynolds number. Fluid coupling
combines with either inelastic model: the exchange drives the plastic or
damaging body's own solver, and the report carries both the coupling and
inelastic figures.

The inelastic model is also selected by body properties:

- `yield_stress` (alias `sigma_y`) in Pa selects J2 von Mises plasticity;
  optional `hardening` in Pa sets the linear isotropic hardening modulus
  (default `0`).
- `fracture_strength` (aliases `tensile_strength`, `f_t`) in Pa and
  `fracture_energy` (alias `G_c`) in J/m² select scalar tensile damage and must
  be declared together; optional `fracture_band` (aliases `crack_band`,
  `band_width`) in m sets the width of a crack (default five times `spacing`).
  A crack dissipates close to `G_c` per area when that width spans at least
  three spacings and the full opening `2 G_c / f_t` is below 1.6 spacings. The
  run warns otherwise (see [the damage model](adr/0013-material-point-method.md#fracture-energy-of-a-crack)).
- `grip_velocity` (alias `pull_velocity`) in m/s moves the two end layers
  apart at the declared speed and requires a plasticity or damage model;
  optional `load_axis` is `x`, `y` or `z` (default: the longest extent).

The text-like body properties `title`, `label`, `name`, `description`, `units`
and `formula` need a string or identifier. `physis run` rejects any other
property of a `SoftBody`.

Declaring both a `yield_stress` and a `fracture_strength`/`fracture_energy`
pair selects the combined plastic-damage model: the J2 return map runs on the
effective elastic stress, and scalar damage degrades the returned stress, and
so the apparent yield stress, by `(1 − d)`, with one shared dissipation ledger.

```phys
body Bar : SoftBody<Steel> {
    shape: Box3D(size: (0.06, 0.06, 0.2)<m>),
    pos: (0.03, 0.03, 0.1)<m>,
    spacing: 0.02<m>,
    yield_stress: 1000<Pa>,
    hardening: 50<Pa>,
    grip_velocity: 0.02<m/s>
}
```

Omitting the material argument fails `physis check` with exit code `1`:

```text
body Block : SoftBody {
    shape: Box2D(size: (0.2, 0.2)<m>), pos: (0.5, 0.5)<m>
}
```

```text
diag/block.phys:1:1: error: Block: `SoftBody` body `Block` needs a material argument, as in `SoftBody<Steel>`
```

Omitting the shape fails the same way:

```text
body Block : SoftBody<Steel> {
    pos: (0.5, 0.5)<m>
}
```

```text
diag/block.phys:1:1: error: Block: `SoftBody` body `Block` needs a `shape` property, as in `shape: Box2D(size: …)`
```

A material argument that names an undeclared material reports
`` `SoftBody` body `Block` names unknown material `Unobtainium` ``.

### `population`

```text
population-decl = "population" ident ":" type-ref [ "over" ident ] [ "{" members "}" ] ;
```

A population is a stochastic ensemble over an optional domain, with the same
member syntax as a body. The braces are optional. The known properties are
`species`, `count`, `birth`, `death`, `replicates`, `seed` and the text-like
`title`, `label`, `name`, `description`, `units` and `formula`; other
properties remain uninterpreted.

```phys
population Cells : Agents<Cell> over Tissue {
    count: 100,
    field ATP : Scalar<mol/m³> @Cell
}
```

Omitting the domain after `over` produces:

```text
population Cells : Agents<Cell> over { count: 100 }
```

```text
diag/population.phys:1:38: error: expected a domain name
```

### `law`

```text
law-decl       = "law" ident [ "(" [ params ] ")" ] [ "over" domain-set ]
                 [ "conserves" name-list ] "{" statements "}" ;
params         = param { "," param } [ "," ] ;
param          = ident ":" type-ref ;
name-list      = ident { "," ident } [ "," ] ;
statements     = { statement [ "," | ";" ] } ;
statement      = "let" ident [ ":" type-ref ] "=" expression
               | range-expression ( "==" | "≡" | "=" | "+=" | "-=" ) expression ;
```

A law declares parameters, an optional domain set, an optional list of names in
`conserves`, and a statement block. The checker resolves each parameter's
material, checks the domain set, translates every `let` and equation, checks
dimensions, forms and frames, and validates each `conserves` claim against a
sign-consistent divergence of the claimed flux or a conserved-density time
derivative in the equations. Non-zero boundary terms (surface integrals or
surface traces) and matching divergences that name different flux symbols are
reported as unproven. A `let` type is a `type-ref`: it can name a type
and a unit text, but it cannot carry a `@marker`. A marked field must be
declared with `field`. The left side of a
statement is parsed below comparison precedence, so a top-level comparison on
the left must be parenthesised. The right side is a full expression.

`=` is ordinary assignment, `+=` and `-=` are accumulating assignments, and
`==` or `≡` is an equation. An assignment target may be a field, a `let`
local, or a member of a declared material or body, such as `m.rho0` or
`Sphere.ext_force`. The checker requires the member to exist and both sides of
an assignment to carry the same dimension; an unknown member or a mismatched
dimension is reported at the statement. `domain-set` is defined under
[`couple`](#couple).

```phys
law FluidThermal(m: Water) over Tank conserves energy {
    let k : Scalar<W/(m*K)> = m.k
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}
```

An empty `conserves` list produces:

```text
law L over Tank conserves { ∇ · v == 0<1/s> }
```

```text
diag/law.phys:1:27: error: expected a conserved quantity
```

There are no loops, conditionals, or function definitions inside a law. Every
body is a flat list of `let`, equation, or assignment statements.

### `reaction`

```text
reaction-decl = "reaction" ident [ "over" domain-set ] [ "conserves" name-list ]
                "{" stoichiometry bindings "}" ;
stoichiometry = stoich-term { "+" stoich-term } "->" stoich-term { "+" stoich-term } ;
stoich-term   = [ number ] ident ;
```

A reaction has exactly one stoichiometric equation, followed by ordinary
bindings such as `rate`. Coefficients are parsed as numeric tokens and must be
positive integers for the checker (zero, negative and fractional coefficients
are rejected). `conserves` accepts `atoms`, `mass` and `charge`; other names
(for example `energy`) are rejected because the solver has no enthalpy model to
verify them. When a claim is present the checker balances atoms, molar mass and
charge for known species on both sides; unknown or unformulated species are
errors under a claim. Without a claim, an unknown species is only a warning and
no balance is asserted. Reactions whose stated conserved atoms include an
element missing from the checker's table are rejected as unverifiable.

```phys
reaction AerobicRespiration over Tissue conserves atoms {
    Glucose + 6 O2_tissue -> 6 CO2 + 6 H2O
    rate: michaelis_menten(Vmax: 1.2<mol/(m³*s)>, Km: 0.015<mol/m³>, substrate: O2_tissue)
}

reaction ATPHydrolysis over Tissue conserves atoms, charge {
    ATP + H2O -> ADP + Pi + H
}
```

Replacing the arrow with a minus produces:

```text
reaction R over Tissue { A - B }
```

```text
diag/reaction.phys:1:28: error: expected `->`
```

The checker balances atom counts element by element, compares molar mass from
the standard atomic weights in `physis-physir`, and compares net charge. The
reaction's `over` domain set resolves against declared domains and bodies.
Species come from the builtin table (`Glucose`, `O2`, `CO2`, `H2O`, `ATP`,
`ADP`, `Pi`, `H`) plus any `species` declaration with a `formula` binding. An
unknown species is a warning only when no conservation claim is present; with a
claim it is an error and no atom/mass/charge balance is asserted. A reaction's
`activation_energy` binding is typed in `J/mol` (for example
`activation_energy: 40.0<kJ/mol>`) but is not consumed by the currently
supported rate laws. The text-like bindings `title`, `label`, `name`,
`description`, `units` and `formula` need a string or identifier; other
binding names remain uninterpreted.

A `rate` binding is a typed rate law; `rate_law` is not accepted as an alias
and a reaction may declare only one `rate`. The accepted forms are:

- `mass_action(k: …)` — exactly one `k`, positive, with the rate-constant
  dimension for the reaction's order; duplicate, unknown or extra arguments
  are rejected.
- `michaelis_menten(Vmax: …, Km: …, substrate: …)` — positive `Vmax` (a
  volumetric rate in `mol/(m³*s)`), positive `Km` (a concentration in
  `mol/m³`), and `substrate` naming a declared or builtin species (or a
  species-valued field).
- A plain expression whose dimension is the reaction's rate constant.

The rate constant is `1/s` for a first-order reaction and `(m³/mol)^(n−1)/s`
for order `n`, where `n` is the sum of the reactant stoichiometric
coefficients (positive integers). A value with any other dimension is rejected,
an unknown `substrate` is an undefined reference, and an unknown rate-law name
is reported. `arrhenius(...)` is explicitly rejected by the checker because the
current lowering does not implement it; unknown arguments and untypeable
identifiers are rejected or remain uninterpreted as documented.

```phys
domain Tissue : Volume3D<m>
species A in Tissue { formula: C2H4 }
species B in Tissue { formula: C2H4 }
reaction Isomerise over Tissue conserves atoms {
    A -> B
    rate: mass_action(k: 1.0e10<1/s>)
}
```

A first-order reaction may also write the rate constant directly, as in
`rate: 0.5<1/s>`.

### `couple`

```text
couple-decl = "couple" ident "on" ident "=" domain-set "{" statements "}" ;
domain-set  = domain-union { "\\" domain-union } ;
domain-union = domain-atom { ( "∩" | "∪" ) domain-atom } ;
domain-atom = "∂" domain-atom | "(" domain-set ")" | ident ;
```

A couple names a surface, an `on` domain set, and a statement block. `\` is
set difference; `∩` and `∪` are intersection and union; `∂` is boundary. The
set grammar has no other operators and no precedence between `∩` and `∪`; they
are parsed left to right in one loop, so use parentheses when mixing them.

```phys
couple CapillaryWall on M = ∂(Vessel ∩ Tissue) {
    flux(O2)|_M == permeability * (O2_blood|_M - O2_tissue|_M)
}
```

Omitting `on` produces:

```text
couple C S = ∂(A ∩ B) { a == b }
```

```text
diag/couple.phys:1:10: error: expected `on`
```

The checker resolves the surface identifiers in the set, checks that the surface
really bounds the coupled set (the entities named in `on` must be referenced by
the couple body, every domain or body the body references must appear in `on`,
and an intersection must name two distinct entities rather than `∂(A ∩ A)`),
resolves every restricted boundary variable such as `T|_S`, and rejects an
equation whose two sides carry different dimensions. It also checks assignments
for an unknown member or a dimension mismatch. Every rigid body carries the
`ext_force` (`Vector<N>`) and `ext_torque` (`N*m`) accumulators, which a couple
can update with `+=`. It requires the `on` set to be a `∂` boundary, compares
the form and sign of both sides of a flux-continuity equation (a `flux(…)` call
or a `… · n_out` normal component), and type-checks a `traction` binding as a
force per area (`Vector<Pa>`). `physis run` applies a constant `traction`
binding (for example `let traction : Vector<Pa> = (100, 0)<Pa>` in 2D or
`(100, 0, 0)<Pa>` in 3D) as a uniform surface force on the body (integrated as
`traction × 2πR` N in 2D and `traction × 4πR²` N in 3D); a stress-derived
expression such as `sigma · n_out` is typed but not integrated, and the
Brinkman penalization traction stays the default. For a flux-continuity equation it also
cross-checks each flux side against the `conserves` laws over the coupled
entities: the flux dimension must match the conserved flux dimension of the law
on that side, and when the law's divergence names symbols (a material
constitutive constant, a declared field, or a named flux such as `J`), the
boundary flux's known symbols must be those of the divergence. A qualified body
field such as `Sphere.T_s` and the field name `T_s` a law uses are treated as
the same symbol. A `flux(…)` call has no checkable dimension or symbols, and a
couple-local `let` alias used as the flux hides the symbols it aliases; both
remain opaque and are not diagnosed. Because it reasons over declarations, it
does not prove that the named boundaries touch or overlap geometrically, type
`flux(…)` calls, prove that a boundary flux is the constitutive flux beyond
this dimension and symbol agreement, read the orientation of an additive flux
difference, or check a traction balance beyond that binding; the grammar has a
single `traction` binding and no per-side traction equation.

### `solve`

```text
solve-decl  = "solve" ident "for" expression "{" { solve-clause [ "," | ";" ] } "}" ;
solve-clause = "refine" ident "where" expression
             | "surrogate" ident "via" expression
             | ident ":" expression ;
```

A solve block has a horizon expression and a list of clauses. There is no fixed
clause order and no required clause. `refine` and `surrogate` are the only
keywords; everything else, including `timestep`, `sleep`, and `target`, is an
arbitrary setting name with an expression value. A `sleep` value such as
`where ...` is just a prefix-`where` expression.

```phys
solve TissueMetabolism for 60.0<s> {
    surrogate AerobicRespiration via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    target: gpu_auto(precision: f32)
}
```

Forgetting the colon after a setting name produces:

```text
solve S for 1<s> { timestep local_cfl(max_courant: 0.5) }
```

```text
diag/solve.phys:1:29: error: expected `:`
```

The checker requires the horizon to be a scalar time in seconds, resolves
`refine` targets as declared domains or bodies, `surrogate` targets as declared
laws or reactions, and checks that `refine` and `sleep` guards are dimensionless
comparisons whose identifiers resolve and whose compared operands agree in
dimension. It validates the `timestep` setting as `local_cfl(max_courant:
<expr>)`: `max_courant` must be a dimensionless scalar expression and, when
written as a literal, a positive number at most `1`. A `target` call is checked
for the known `gpu_auto` arguments: `precision` names a precision such as `f32`
or `mixed_f32_f64`, and `tolerance` is a dimensionless scalar. A `surrogate`
whose `via` call is `learned_operator` checks that `error_bound` is a positive
dimensionless scalar and `enforce_conservation` is a boolean. The equation
solver also accepts `timestep: fixed(dt: 1<ms>)` or a `max_dt: 1<ms>` cap
with adaptive stepping. These require positive durations. Equation
models can choose `diffusion_scheme: limited_fourth_order` for constant
self-diffusion or keep the default `second_order` scheme.
The [time integrator](equations.md#choosing-a-time-integrator) accepts
`integrator: explicit` (default), `integrator: imex`, `integrator: newton`,
`integrator: global_newton` or `integrator: auto`. Newton adds an implicit
solve of the coupled local source terms to the split diffusion scheme.
Global Newton solves all sources and diffusion terms together across the
grid. Advection stays explicit in both methods. Automatic selection chooses
between explicit stepping and IMEX.
Implicit self-diffusion requires the second-order spatial scheme. The checker
rejects unknown timestep methods. Specialized runs accept a horizon and
`timestep: local_cfl(max_courant: …)`, report `refine`, `sleep` and `target` as
advisory notes, and dispatch a `surrogate` clause to the learned path or the
FVM fallback. The accepted regimes, report fields and fallback conditions are
in the [surrogate reference](reference/surrogate.md).

### `function`

```text
function-decl = ( "function" | "fn" ) ident "(" [ fn-params ] ")" "=" expression ;
fn-params     = fn-param { "," fn-param } [ "," ] ;
fn-param      = ident [ ":" ( type-ref | dimension ) ] ;
```

A function defines a reusable expression over positional parameters. `fn` is
accepted as a synonym for `function`; the formatter always writes `function`.
A parameter can be annotated with a `type-ref` or a bare dimension such as
`x: <m/s>` (shorthand for `Scalar<m/s>`). An unannotated parameter takes its
dimension and form from an additive context in the body when one exists, and
otherwise from the argument at each call site.

```phys
domain Tank : Volume3D<m>
function speed(d: Scalar<m>, t: Scalar<s>) = d / t
fn offset(x) = x + 1<m>

law Flow over Tank {
    speed(2<m>, 4<s>) == 0.5<m/s>
    offset(1<m>) == 2<m>
}
```

The checker types the body in a scope with its parameters and checks each call
for the right argument count, dimension and topological form. A function is a
pure expression: it has no statement block, and recursive calls are rejected.

The CLI learned operator advances 2D conduction by whole steps of its trained
duration. If the requested horizon requires a partial step, Physis uses the
finite-volume solver and reports why. A `--steps` cap can end the run before
the partial step. When `error_bound` is present, Physis also advances the
training reference solver and checks the relative L2 error of the temperature
field after every step. This adds work to the run. If the trajectory exceeds
the bound, the finite-volume solver recomputes it before any frames are
exported.

## Not yet implemented

> **Canonical limits table:** [docs/architecture.md#what-is-not-wired-yet](architecture.md#what-is-not-wired-yet)
> — this section is a summary; update the canonical table first.

This list is the remaining gap between the blueprint and the code. The semantic
checker, `physis run`, the CPU finite-volume solver, the Metal stencil backend
and the reaction bridge all exist now; what follows is what they still do not
cover.

- **Full semantic checking of every declaration.** Domains check their known
  attributes (`box`, `adaptive`, `inflow`) for shape, dimension and range,
  known material, species and reaction bindings are typed (including a typed
  `rate` law), and body and population properties are checked: body `gravity`, `vel`, `omega`, lengths,
  `max_stretch`, plasticity and fracture parameters, `grip_velocity` and
  `fluid` material references; population species, count, birth/death rates,
  replicates and seed. Known text-like properties accept strings or names,
  material aliases (`youngs`, `poisson`, `viscosity`, `dynamic_viscosity`,
  `diffusivity`) are typed, species domains and reaction domain sets resolve,
  `michaelis_menten` substrates and constitutive targets resolve, and known
  `learned_operator` surrogate arguments are typed. Unknown domain attributes,
  binding and property names, and solve settings remain uninterpreted, and
  label and formula text is not evaluated.
- **Material and species semantics.** Materials carry flat bindings, optional
  `phase` blocks whose known bindings are type-checked, with duplicate phase
  names and undeclared phase references rejected, and `constitutive` equations
  that are dimension-checked against their target binding and evaluated at
  lowering (constants, and linear temperature relations compared with the
  coupled flow's Boussinesq buoyancy; phase-level relations stay uninterpreted).
  Species gain atom and charge data only from a
  `formula` and `charge` binding. Reactions may declare a typed
  `activation_energy` in `J/mol` and a typed `rate` law (`arrhenius`,
  `mass_action`, `michaelis_menten`, or a dimensioned rate expression); other
  reaction bindings remain uninterpreted.
- **Conservation proofs beyond the check heuristic.** `conserves X` checks the
  canonical density and flux dimensions of `X`: an equation must contain a
  divergence of a flux with those dimensions whose sign balances the
  conserved-density time derivative (`∂ρ/∂t - ∇·σ = source`, equivalently
  `∂ρ/∂t = ∇·σ + source`, so an outward flux `J` enters as `σ = -J`), or a
  zero-flux density rate (`∂ρ/∂t == 0`). A claim whose density rate is balanced only by a
  source or sink is rejected, as is a source written alongside a divergence:
  strict conservation admits no unaccounted source. Both standard balance
  forms (`∂ρ/∂t = ∇·σ` and `∂ρ/∂t + ∇·J = 0`) are accepted; contradictory signs
  within one equation are rejected.
  Non-zero boundary terms (surface integrals and surface traces) in a law that
  claims conservation, and named divergences that use different flux symbols,
  are diagnosed because the checker cannot prove their cancellation or
  constitutive equivalence. The `conserves` clause names a quantity, not a flux
  symbol, so the checker cannot prove that a divergence's flux is the
  constitutive flux the author intended or that the whole equation is a
  conservative discretisation; a `couple`'s flux-continuity equation is
  cross-checked against the conserving laws' flux dimensions and known symbols,
  but opaque expressions and couple-local aliases remain unproven. Multiple laws
  conserving the same quantity are checked independently.
- **Constitutive frames.** Fields accept an explicit
  `[frame: eulerian|lagrangian]` attribute that must agree with the declaration
  site (top-level Eulerian, body and population fields Lagrangian). Material
  and phase bindings accept the same attribute after their value, recording
  which frame the constitutive quantity is evaluated in, and `eulerian(f)` /
  `lagrangian(f)` convert a quantity to the other frame. The checker uses a
  binding's frame in the derivative and mixing checks: an Eulerian time
  derivative of a Lagrangian binding is rejected in favour of `D/Dt`, and the
  reverse holds for an Eulerian binding. A binding without the attribute stays
  frame agnostic.
- **Couple enforcement.** Couples require the named surface to be a `∂`
  boundary whose declared domains/bodies match the coupled set (a surface
  naming an unrelated entity, omitting an entity the couple body references, or
  intersecting one entity with itself as `∂(A ∩ A)` is rejected), require
  flux-continuity equations to match in sign and (when typeable) form and to
  agree in flux dimension and known constitutive symbols with the `conserves`
  laws over the coupled entities, and require a `traction` binding to be a
  `Vector<Pa>` force per area. An undeclared `permeability` in a wall flux is
  the documented fixed-concentration limit (`p → ∞`); every other undeclared
  name in a flux is rejected, so a typo cannot silently take that path.
  The checker cannot decide whether the declared
  domains/bodies actually touch or overlap geometrically, what a `flux(…)` call
  carries (it remains opaque), whether a couple-local alias denotes the law's
  flux, the orientation of an additive flux difference, or a traction balance
  beyond the binding's own type; the grammar has a single `traction` binding
  and no per-side traction equation. `physis run` integrates a constant
  `traction` binding as a uniform surface force on the body (`traction × 2πR` in
  2D and `traction × 4πR²` in 3D; the Brinkman penalty is the default when the
  binding is absent or stress-derived).
- **Advisory solve settings.** The checker validates the horizon as a scalar
  time, `refine` and `sleep` guards as dimensionless comparisons, `timestep` as
  `local_cfl(max_courant: …)`, and the known `gpu_auto` target arguments
  (`precision` and `tolerance`). Unknown setting names and target arguments are
  still accepted as advisory, so they are not a typed semantic model. `physis
  run` takes a horizon and `local_cfl(max_courant: …)`, accepts the advisory
  `refine`, `sleep` and `gpu_auto` `target` clauses (with notes), and accepts a
  `surrogate` clause; unknown settings are rejected during lowering.
- **Expression language.** Raw strings (`r"..."`, `r#"..."#`) and a narrow
  number-before-parentheses implicit multiplication are supported; there is no
  general implicit multiplication beyond that and the `(v · ∇)v` advection
  case. User-defined functions are pure expressions only: recursion and
  statement blocks are not supported.
- **Scalar equations.** Laws over a single box without bodies, reactions,
  populations or interfaces use the [equation compiler](equations.md).
  Each evolved `Scalar @Cell` requires an initializer and one isolatable
  first-order time derivative.
- **Thermal and flow models.** `physis run` lowers one two-dimensional `Volume2D` domain,
  one circular `RigidBody`, a fluid and solid thermal law, and a
  `∂(domain ∩ body)` temperature-continuity couple onto a uniform grid. Each law uses the
  density property it names (`rho` or `rho0`). Momentum and fluid energy must
  reference the same material and density property. When a
  momentum law with a velocity time derivative is present (whether or not it
  claims `conserves momentum` or `conserves mass`) it integrates
  incompressible flow with Boussinesq buoyancy reading the temperature field
  and Brinkman no-slip on the body, operator-split as momentum prediction,
  penalization, pressure projection, then energy transport. The coupled
  advection uses the TVD-limited second-order upwind reconstruction (minmod
  slope limiter): it is second order on smooth monotone fields and falls back
  to first-order upwind across the immersed-body temperature jump, so the
  advected temperature stays inside the known range. A body that
  declares `gravity: (…)`, `vel`, `omega` or a constant couple `traction` is
  released: the net weight, the declared initial velocity/angular velocity, the
  uniform interface traction (integrated as `traction × 2πR` N on the
  unit-depth disk), the momentum the Brinkman penalty removes from the fluid,
  and the pressure impulse and moment reconstructed from the projected potential
  move it; the body region is re-rasterised each
  step. The solver retries shorter steps when displacement or the projected
  Courant number exceeds its limit. Each phase retains its original volume
  as cells change ownership. The report includes position, velocity, force,
  torque, traction, distance and the thermal energy residual of the remap. A body that declares none of them is held at its
  initial position. Without a
  momentum law the body is at rest and heat moves by conduction. A nonzero
  velocity there is accepted only when the fluid and the body have the same
  `rho * cp` and `k`: it then advects the whole, thermally uniform, domain.
  Otherwise it would carry heat through the solid, and the module is rejected. A
  `Volume3D` domain instead takes the 3D path: one `Volume3D` box, one
  `Sphere3D` rigid body, the same fluid/solid thermal laws and couple, on a
  cell-centred `Grid3D`. A momentum law lowers to the 3D coupled flow path; the
  default grid above the coupled solver's 64,000-cell budget (including the 80³
  example) stays conduction-only. Use `--grid 32` for coupled flow. A
  larger grid can exceed the budget only with an explicit `--grid` and a
  released body. Its momentum operator defaults to the TVD-limited second-order upwind
  scheme. A body that declares `gravity`, `vel`, `omega` or a constant couple
  `traction` translates and rotates through the grid; a body that declares none
  of them is held. The 3D projection delivers the same reconstructed pressure
  impulse and moment to the body. The declared 3D traction is integrated as `traction × 4πR²`
  N on the sphere. The coupled path puts the momentum prediction, Brinkman penalization, projection
  and thermal diffusion on the device at 32,768 cells or more and keeps them on
  the host below with a note; the 2D coupled path puts the momentum prediction,
  Brinkman penalization and pressure projection on the device at 65,536 cells
  or more and keeps them on the host below. The 2D and 3D flow lowerings use
  no-slip bounds; a body-less 2D momentum module whose domain declares an
  `inflow` attribute takes the open-channel path (left-side inflow, right-side
  zero-gradient outflow, homogeneous Dirichlet pressure outlet in 2D; the 3D
  open-channel path uses the same outlet treatment), and an
  elastic `SoftBody` that declares `max_stretch` resamples its material points
  when the particle axis exceeds the threshold.
  A single `reaction` declaration
  selects the reaction–diffusion path instead: a 2D tissue `Volume2D` uses the
  finite-volume operator split, and a 3D tissue `Volume3D` uses the spatial 3D
  compartment SSA solver with the same `∂(Vessel ∩ Tissue)` permeable-wall
  couple and an exact integer molecule ledger (`--spatial` names it
  explicitly). `--spatial-exact` names the default exact hybrid limit
  explicitly, and `--spatial-tau` keeps every cell stochastic and advances it
  with tau-leaping; the integer ledger closes exactly either way.
  `--grid`, `--steps` and `--json` apply to all paths (for the
  reaction path `--grid N` overrides the analytic-depth grid with an `N × N`
  grid, so `--grid 256` reaches the device diffusion path), and
  `--tiles BX BY [BZ]` and `--amr` (with `--amr-max-level N`) apply to the 2D
  and 3D conduction paths: they step the same `Grid2D` or `Grid3D` as a brick
  decomposition, report bricks, level distribution, splits/merges and skipped
  brick-steps, and reject coupled and reaction lowerings with status `2`.
  With `--backend gpu`, a 2D or 3D `--tiles` run steps that brick decomposition
  on the device through `DsTiledTransportSolver` / `DsTiledTransportSolver3D`,
  and a 2D or 3D `--amr` run steps its refined bricks on the device through
  `DsAmrTransport2D` / `DsAmrTransport3D`.
  Tiling is measured about 1.5× slower at 4,000 cells; the win is adaptivity
  and skipped work. `--upscale K` (with `--zoom-threshold`) runs the steady 2D
  and 3D conduction comparison through `physis-scale` and `--zoom-runtime` runs
  the unsteady zoom runtime on those paths; other lowerings are rejected with
  status `2`. `refine`, `sleep` and the accelerator `target` are
  advisory notes, and
  mass is reported as constant because no path transports mass through the
  closed domain. A `surrogate` solve clause is accepted: the CLI runs the
  learned 2D step when the problem is inside the 32×32 pure-diffusion or
  periodic uniform-advection regime (unit lattice, uniform diffusivity and
  capacity, trained step), and the learned 3D step for a conduction solve on
  the 16×16×16 periodic unit cube with diffusivity `1e-3` m²/s, uniform
  capacity, a smooth field in `[0.5, 1.5]` and the trained step, and the same
  3D step for the held-body, zero-velocity, non-buoyant slice of the 3D coupled
  thermal–flow path (or the held-body coupled path driven by a prescribed
  `taylor_green(<amplitude>)` vortex up to `0.06` m/s); it falls back to the FVM
  reference with a note otherwise. The
  [surrogate reference](reference/surrogate.md) lists the exact conditions.
  Populations, multiple
  domains, multiple bodies, general interfaces and `SoftVolume3D` domains are
  rejected with status `2`. A `SoftBody<Material>` declaration selects the MPM
  path instead: one `Volume2D` or `Volume3D` domain, one `SoftBody` with a
  `Box2D` or `Box3D` shape, `pos` and a declared material density, and one
  `solve` block. The body is filled with material points and released under its
  declared `gravity` (or `vel`); optional `yield_stress`/`hardening` or
  `fracture_strength`/`fracture_energy` select J2 plasticity, scalar damage or
  the combined plastic-damage model,
  and `grip_velocity` pulls the end layers apart. Declaring `fluid: <material>`
  on any `SoftBody` couples it two-way to a 3D incompressible flow on the same
  grid, including bodies with J2 plasticity, scalar damage or both. The run
  reports the particle count, centre-of-mass height and velocity, mass drift,
  and the plasticity, damage, plastic-damage or fluid-coupling figures with
  `backend: cpu (mpm)`.
- **GPU integration.** `physis-gpu` has a working Metal five-point stencil,
  double-single transport and coupled-transport steps, a 2D device momentum
  predictor, a double-single
  V-cycle-preconditioned pressure projection, and a geometric V-cycle for the
  3D projection (32× fewer iterations at 64³) with device-resident 3D velocity.
  `physis run --backend gpu` dispatches a 2D module's thermal step to it, by
  itself or inside the coupled flow solve. A coupled run predicts momentum and
  projects pressure on the device when the grid has at least 65,536 cells
  (256×256) and keeps them on the host below, stating the projection choice in
  a `note:` line: at 80×80 the
  device momentum path is dispatch-bound and 1.8× slower, while measured end to
  end in release (`--steps 2`, best of three) the GPU run is 6.2× faster than
  the CPU at 256² and 59× faster at 512², and the device path is 7.9× (59×)
  faster than the mixed path there. A 2D reaction run puts its zero-velocity
  diffusion step, capillary wall exchange, implicit Michaelis–Menten uptake
  and conservation accumulators on the device at 65,536 cells or more and
  keeps them on the host below with a note; the device field is read back only
  at census, and a fixed-concentration (Dirichlet) wall also runs on the device
  with the same boundary ledger. The 3D conduction thermal step also runs on the device
  at 65,536 cells or more, agreeing with the CPU sphere mean to `3.8e-16`
  relative with a `3.9e-16` relative energy drift; the 3D coupled path
  uses the device momentum prediction, Brinkman penalization, projection and
  thermal diffusion at 32,768 cells or more and stays on the host below with a
  note. The spatial 3D reaction solver's exact hybrid continuum diffusion step
  runs on the device at 65,536 cells or more, while its reactions, wall exchange
  and stochastic SSA (and tau-leaping) stay on the host. See
  [`docs/adr/0006-gpu-compute-model.md`](adr/0006-gpu-compute-model.md).
- **Reaction integration.** `physis-reaction` implements rate laws,
  deterministic and stochastic solvers, a spatial SSA (2D and 3D) with
  finite-permeability walls, spatial 3D tau-leaping, and a 1D continuum bridge
  with a capillary wall. `physis run` consumes a `reaction` and a
  `∂(Vessel ∩ Tissue)` couple: the 2D path integrates the declared
  finite-permeability wall `J = p (c_blood - c_wall)` per boundary face on the
  host, and the 3D path runs the spatial 3D compartment SSA with permeable
  walls on any axis and an exact integer ledger. The default 3D path runs the
  exact hybrid at its one-molecule threshold (`--spatial`/`--spatial-exact`);
  `--spatial-tau` runs every cell stochastically with tau-leaping and reports
  `spatial engine: tau-leaping`. `capillary_o2.phys` still
  checks without running because its `SoftVolume3D` domain is outside the
  lowering subset.
