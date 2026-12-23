# Physis language reference

This reference describes the language as implemented by `physis-syntax`,
`physis-physir`, `physis-discir`, `physis-reaction` and `physis-gpu` in this
repository. Where the blueprint in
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
- `physis run` lowers two 2D subsets and prints a run report. The thermal path
  puts a `Volume2D` conjugate-heat problem on the `physis-discir` finite-volume
  solver, on the CPU or on Metal for the thermal step. The reaction path puts a
  `Volume2D` Michaelis–Menten reaction–diffusion problem on the CPU solver.
  `hot_sphere_2d.phys` and `tissue_oxygen_2d.phys` run end to end;
  `capillary_o2.phys` checks but is not lowered because it is 3D.
- `physis-gpu` is dispatched by `physis run --backend gpu` for the thermal step.
  `physis-reaction` supplies the reaction network used by the 2D tissue run.
- The remaining gaps, including the limits of both lowered paths, are listed
  under [Not yet implemented](#not-yet-implemented) and
  [Runtime limits](#runtime-limits).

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

## What `physis check` does

`physis check` reads one file, parses it with `physis_syntax::parse`, and runs
`physis_physir::check::check` over every declaration. A clean module prints a
summary:

```text
$ ./target/debug/physis check examples/hot_sphere_2d.phys
ok: 12 items
$ ./target/debug/physis check examples/tissue_oxygen_2d.phys
ok: 9 items
$ ./target/debug/physis check examples/capillary_o2.phys
ok: 8 items
```

Syntax errors are `path:line:column: error: message`, with 1-based line and
column; the column counts Unicode scalar values, not bytes. The parser records
an error and resynchronises at the next top-level declaration keyword, so one
run reports as many independent syntax mistakes as it can find.

Semantic diagnostics are `path: error: Declaration: message` or
`path: warning: Declaration: message`. They name the declaration rather than a
source span because the AST does not retain spans. They report:

- unknown domains, materials, bodies, fields and boundary variables;
- unparseable units and dimensionally unbalanced equations, `let` annotations
  and field declarations;
- illegal differential-operator operands and inconsistent topological forms;
- Eulerian/Lagrangian frame mistakes;
- `conserves` claims with no matching divergence or conserved-density time
  derivative;
- reaction atom, molar-mass and charge imbalances;
- `couple` boundary dimensions and unknown `refine`/`surrogate` targets.

Warnings are advisory and do not fail the command; errors do. Exit status is
`0` for a clean check, `1` for syntax or semantic errors, and `2` for an I/O
failure or an error from `physis run` after checking.

For example, an unknown unit is rejected before any lowering:

```text
domain Tank : Volume2D<m>
field T : Scalar<furlong> @Cell over Tank = 1<furlong>
```

```text
$ ./target/debug/physis check unit-space.phys
unit-space.phys: error: T: field `T` has an unparseable unit `furlong`
```

Unit text is stored verbatim in `Dimension` / `TypeRef` / `FieldType`, but the
checker calls `physis_core::parse_unit` on every field unit, law quantity and
`let` annotation it type-checks. A unit that is never part of a checked
expression can still escape, for example a coordinate unit in a domain type
argument; `physis run` validates the domain's coordinate unit while lowering.

## What `physis run` does

`physis run` parses and checks the module, then lowers one of two supported
shapes:

- **Thermal.** One 2D `Volume2D` domain, one circular `RigidBody`, a fluid and
  a solid thermal law, and a `∂(domain ∩ body)` temperature-continuity couple
  are put on a uniform advection–diffusion grid. The grid comes from the
  domain's `adaptive` range, and `solve … for` plus
  `timestep: local_cfl(max_courant: …)` set the horizon and CFL control.
- **Reaction.** One 2D `Volume2D` tissue domain, one reaction whose rate is
  `michaelis_menten(…)`, one substrate field, one vessel reservoir field, and a
  `∂(Vessel ∩ Tissue)` permeable-wall couple are put on a uniform
  reaction–diffusion grid. Diffusion and reaction are operator-split on the CPU;
  the wall is held at the reservoir concentration.

The CLI flags apply as follows:

- `--backend auto|cpu|gpu` selects the backend. `auto` is the default and uses
  the GPU when an adapter exists, otherwise the CPU with a printed note. `cpu`
  never touches the graphics stack. `gpu` requires an adapter and exits `3`
  when none exists. For a reaction module, the GPU covers the thermal step only,
  so the solve stays on the CPU; an explicit `gpu` request prints a note saying
  so rather than pretending the reaction ran on the device.
- `--grid N` overrides the thermal run's cells per axis. The reaction grid is
  chosen from the reaction–diffusion length and is not overridden.
- `--steps N` caps the simulated time steps. The report then shows the smaller
  `steps` count and a shorter simulated time; the reaction warm-up still runs
  first.
- `--json` prints the same report as one JSON object instead of text.

Advisory `note:` lines go to stderr and the report goes to stdout. The
advisories name what the run accepted but did not integrate: momentum and
rigid-body motion, interface traction, refinement, sleep/wake, the accelerator
target, and untracked reaction products. The `target` note is produced while
lowering, so it also appears on a GPU run. Notes never change the exit status.

Exit status is `1` for parse or semantic errors, `2` for a lowering or solver
error, and `3` for an explicit `--backend gpu` without an adapter. The precise
runtime limits are in [Runtime limits](#runtime-limits).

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
exactly when their seven exponents are equal, so `Pa`, `N/m²`, and
`kg/(m*s²)` are the same `Dimension`.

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
m  kg  g  s  A  K  mol  cd  rad  sr
N  Pa  J  W  Hz  C  V  F  L  l
```

`rad` and `sr` are dimensionless. `g` is `1e-3 kg`; `L` and `l` are `1e-3 m³`.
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

The checker resolves every unit it needs in order to type an expression. It
calls `physis_core::parse_unit` and reports an `UnitNotParseable` diagnostic if
the text is malformed; the core function returns
`Result<Unit, UnitError>`. `UnitError` distinguishes `Empty`,
`UnexpectedCharacter`, `UnexpectedEnd`, `UnknownUnit`, `UnbalancedParenthesis`,
`ZeroDivisor`, `NonFiniteScale`, `NestingTooDeep`, and `Overflow`, and carries
the original text and a byte offset.

The blueprint additionally asks for `Angle`, `Strain`, and `Stoichiometry` as
distinct dimensionless ratio types that convert to numbers explicitly. The
implementation has only one dimensionless dimension; `rad` and `sr` parse to
it. That separation is not implemented.

## Topological forms and operator legality

A field type is syntactically a required type name plus two optional pieces: a
unit and an `@` marker:

```text
field-type = ident [ "<" unit-text ">" ] [ "@" marker ] ;
```

The parser does not reserve type names. The checker maps type names and markers
onto five forms:

| Type names | Marker fallback | Form | Blueprint's meaning |
| --- | --- | --- | --- |
| `Scalar`, `Point`, `Vertex` | `@Point` | 0-form (`Point`) | temperature, pressure, concentration |
| `Vector`, `Edge`, `Line` | `@Edge` | 1-form (`Edge`) | velocity, electric field |
| `Flux`, `Face` | `@Face` | 2-form (`Face`) | heat flux, mass flux, membrane current |
| `Cell`, `Volume` | `@Cell` | 3-form (`Cell`) | density, volumetric charge |
| `SymTensor`, `Symmetric2` | none | rank-2 symmetric (`Symmetric2`) | Cauchy stress, strain |

The type name decides the form whenever it is one of those names. The marker is
only a fallback for a type name the table does not know, so
`Temperature<K> @Cell` becomes a `Cell` term while `Scalar<K> @Cell` remains a
`Point` term sampled at cells. That is deliberate: the examples integrate
`∇T` and add `p` as scalars, so `@Cell` cannot turn a scalar into a 3-form.
A known type with an arbitrary marker (`Scalar<K> @Hinge`) is accepted and the
marker is ignored. A declaration with neither a known type name nor a known
marker is rejected with a topological-form error.

The blueprint's `Reaction<A -> B>` type construct still has no dedicated AST
node. The parser would store `A -> B` as opaque dimension-literal text if it
appeared in a type position. Reactions are declared with the separate
`reaction` declaration described below.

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
| `∫_S f dA` | any integrand; `dA`, `dV`, `dS`, `dl` add a measure dimension | `Point` |

Multiplication is form-sensitive too: a `Point` scales any other form, two
`Edge` terms multiply to `Edge`, `SymTensor` contracts with `Edge` to `Edge`,
`Face × Face` stays `Face`, and the remaining pairs are rejected as needing a
contraction operator. A product of two arbitrary forms is not silently allowed.

The checker does not prove algebraic identities such as `∇ · (∇ × F) ≡ 0`.
`physis_physir::calculus::simplify` can rewrite them, but `physis check` uses
the operator rules above and does not run that simplifier over the file.

## Frames

The blueprint separates Eulerian (space-fixed) fields from Lagrangian
(matter-following) bodies so `∂/∂t` and `D/Dt` can never be confused. There is
still **no frame syntax**: no `frame` keyword and no annotation on a `field` or
`body`. The checker infers the frame from where a field is declared and rejects
a derivative or mix that cannot belong to it.

| Declaration | Inferred frame |
| --- | --- |
| a top-level `field` | Eulerian |
| a `field` member of a `body` or `population` | Lagrangian |
| a material binding or numeric literal | no frame (frame agnostic) |
| `g`, `x`, builtin vectors | Eulerian |

The spelling of a derivative and the inferred frame are then checked:

| Source | AST | Rule |
| --- | --- | --- |
| `∂T/∂t`, `∂/∂t T`, `d/dt(T)` | `Expr::Partial { var, .. }` | legal for Eulerian fields; rejected on a Lagrangian field |
| `DT/Dt`, `D/Dt(T)` | `Expr::MaterialDerivative` | legal for Lagrangian fields; rejected on a Eulerian field |

`d/dt` hard-codes `var` to `t`; `∂` accepts any identifier. A term that combines
Eulerian and Lagrangian quantities, or an equation whose two sides mix frames,
is rejected: use an explicit `D/Dt` to convert the body-local quantity.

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
frames.phys: error: Frames: frame error in an equation
```

There is no way to declare an explicitly Lagrangian free field, no frame
conversion operator other than the material derivative, and no frame check on a
material's constitutive bindings.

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
| 6 | `*`, `/`, `·`, `×` | multiply, divide, dot, cross |
| 7 (prefix) | `-`, `+`, `!` | negation, unary plus, logical not |
| 8 (tightest) | `^` | power |

Postfix operations bind tighter than all of these: member access `a.b`,
function-call syntax `f(...)`, and restriction `v|_S`. A call must be adjacent
to its callee (`f (x)` is not a call). A restriction is written `|_S` or `|_ S`.
A quantity suffix must be adjacent: `5<cm>` is a quantity, while `5 <cm>` is a
comparison.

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

A bare `∇` is an AST node of its own (`Expr::GradOp`). It is what makes the
advection term `(v · ∇)v` parse: a parenthesised group whose value is a dot
product with `GradOp`, followed by a primary expression, is treated as a
multiplication. `∫_S f dA` is `Expr::Integral`; the surface is optional and the
`dA` measure is an identifier starting with `d`. There is no ASCII `integral`
form: `integral(f)` parses as an ordinary call. `|x|` is absolute value, and a
prefix `where` is a guard expression (`where |v| < 1<mm/s>`).

There are no user-defined functions, no indexing with `[]`, no `if`/`for`/`while`
expressions, no string interpolation, and no modulo operator.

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
adaptive range. `physis check` resolves an `embedded_in` name and any parameter
mentioned by an attribute, but not the geometry. `physis run` is stricter about
the one domain it supports: it requires `Volume2D` with a parseable coordinate
unit, a two-axis `box`, and an `adaptive` range, and rejects every other
`domain` attribute or `embedded_in`.

### `material`

```text
material-decl = "material" ident "{" bindings "}" ;
bindings      = { binding [ "," | ";" ] } ;
binding       = ident ":" expression ;
```

A material is a flat list of named values. Each value is an arbitrary
expression, normally a quantity. Separators are optional; the next `name:`
starts the next binding.

```phys
material Water {
    rho0: 998.0<kg/m³>, mu: 1.0e-3<Pa*s>, cp: 4184.0<J/(kg*K)>,
    k: 0.60<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>
}
```

Forgetting the colon produces:

```text
material Water { rho0 998.0<kg/m³> }
```

```text
diag/material.phys:1:23: error: expected `:`
```

There are no phase blocks or constitutive-equation blocks in the AST; a
material is only a name and a list of bindings. The blueprint's phase curves are
not represented.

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
`formula: "C6H12O6"`) supplies atom counts, and a numeric `charge` binding
supplies the elementary charge. A species without a formula is not in the
checker's table, so a reaction that uses it gets an `unknown species` warning
and skips atom balance for that side. Ordinary bindings such as `atoms: 2` are
not interpreted.

### `field`

```text
field-decl      = "field" field-body ;
field-body      = ident ":" field-type [ "over" ident ] [ "=" expression ] ;
field-type      = ident [ "<" unit-text ">" ] [ "@" marker ] ;
```

A field has a name, a field type, an optional single domain, and an optional
initialiser. The domain after `over` is one identifier, not a domain-set
expression. `@` takes exactly one marker.

```phys
field T : Scalar<K> @Cell over Tank = 293.15<K>
field v : Vector<m/s> @Edge over Tank = (0, 0)<m/s>
field sigma : SymTensor<Pa>
```

Forgetting the colon produces:

```text
field T Scalar<K> @Cell over Tank
```

```text
diag/field.phys:1:9: error: expected `:`
```

Fields carry no frame annotation; a top-level field is Eulerian by
construction. The checker validates the unit and resolves the `over` domain.
The topological form comes from the type name, not the `@` marker when the type
name is known: `Scalar<K> @Cell` is a 0-form sampled at cells, as described in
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
checking. There is still no run-time body-local domain and no way to declare a
body field in a frame other than Lagrangian.

### `population`

```text
population-decl = "population" ident ":" type-ref [ "over" ident ] [ "{" members "}" ] ;
```

A population is a stochastic ensemble over an optional domain, with the same
member syntax as a body. The braces are optional.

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
divergence or a conserved-density time derivative in the equations. A `let`
type is a `type-ref`: it can name a type and a unit text, but it cannot carry a
`@marker`. A marked field must be declared with `field`. The left side of a
statement is parsed below comparison precedence, so a top-level comparison on
the left must be parenthesised. The right side is a full expression.

`=` is ordinary assignment, `+=` and `-=` are accumulating assignments, and
`==` or `≡` is an equation. Assignments are not dimension-checked; equations
are. `domain-set` is defined under [`couple`](#couple).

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
integers for the checker. `conserves` is again a list of names; the checker does
not use it to choose which balances to perform, because it checks atoms, molar
mass and charge for every reaction with known species.

```phys
reaction AerobicRespiration over Tissue conserves atoms, energy {
    Glucose + 6 O2_tissue -> 6 CO2 + 6 H2O + 32 ATP
    rate: michaelis_menten(Vmax: 1.2<mol/(m³*s)>, Km: 0.015<mol/m³>, substrate: O2_tissue)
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
the standard atomic weights in `physis-physir`, and compares net charge. Species
come from a small builtin table (`Glucose`, `O2`, `CO2`, `H2O`, and `ATP` as a
zero-atom energy carrier) plus any `species` declaration with a `formula`
binding. An unknown species produces a warning and skips atom balance for the
whole side. There is no activation energy syntax; such information would have to
be an ordinary binding.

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

The checker resolves the surface identifiers in the set, resolves every
restricted boundary variable such as `T|_S`, and rejects an equation whose two
sides carry different dimensions. It does not enforce flux continuity, Newton's
third law, or that the named surface is actually the boundary of the declared
set; those remain blueprint intent.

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

The checker resolves `refine` targets as declared domains or bodies, `surrogate`
targets as declared laws or reactions, and the parameters mentioned by a
`refine` guard or a `sleep` setting. Setting names and values are otherwise
unvalidated at check time. `physis run` accepts a horizon and
`timestep: local_cfl(max_courant: …)`; it reports `refine`, `sleep` and `target`
as advisory notes, and rejects any other `timestep` setting with status `2`.
Grid size and the step cap are CLI flags (`--grid`, `--steps`), not module
settings.

## Runtime limits

These are the limits of this worktree as built here. Each point names how it was
verified; the behavioural claims are also pinned by
`crates/physis-cli/tests/docs_snippets.rs`.

- **Momentum and body motion stay fixed.** The thermal run advances temperature
  only. Velocity is read once from the initial `v` field and installed as a
  uniform advection field; the body is masked from its initial circle and its
  pose, velocity and angular velocity are never updated. The run says so in the
  `body … held fixed` and `law … momentum is held fixed` notes. Verified by
  running `physis run examples/hot_sphere_2d.phys --backend cpu` and reading
  `lower.rs` and `simulate.rs`.
- **The GPU covers the thermal step only.** `--backend gpu` selects
  `gpu::execute_gpu`, which runs the advection–diffusion update on the device
  and reads the field back for conservation accounting. It does not integrate
  reactions. A reaction module always takes the CPU path; `physis run
  examples/tissue_oxygen_2d.phys --backend gpu` prints `note: the GPU backend
  covers the thermal step only; the reaction solve continues on the CPU
  backend`. The reaction report has no `backend:` line. Verified by that
  command and by reading `gpu.rs`.
- **Reaction runs are narrow.** One Michaelis–Menten reaction consuming one
  substrate on one 2D tissue domain, one vessel reservoir field, and one
  `∂(Vessel ∩ Tissue)` wall; diffusion and reaction are operator-split. The
  products `CO2`, `H2O` and `ATP` are not tracked. Verified by running the
  tissue example and reading `lower_reaction`.
- **3D and tiled execution are not reachable from the CLI.** `physis-discir`
  has 3D and tiled solvers, and `physis-mpm` is a 3D material point method, but
  CLI lowering accepts only `Volume2D` and calls the dense 2D `Scalar2D` path.
  `physis run examples/capillary_o2.phys` exits `2` with `error: Tissue: domain
  type SoftVolume3D is not supported yet (only Volume2D)`, and no CLI flag
  selects a 3D or tiled solver. Verified by that command and by reading
  `lower::domain_geometry` and the `physis-cli` imports.
- **Other declarations are rejected.** The thermal path rejects species and
  reaction declarations, multiple domains and multiple bodies. The reaction
  path rejects bodies, laws, populations and multiple reactions. Both reject a
  second `solve` or `couple` block. Each exits `2` with an `error:` line naming
  the declaration. Verified by reading `lower.rs` and by the capillary run
  above.

## Not yet implemented

This list is the remaining gap between the blueprint and the code. The semantic
checker, `physis run`, the CPU finite-volume solver, the Metal stencil backend
and the reaction bridge all exist now; what follows is what they still do not
cover.

- **Source spans in semantic diagnostics.** Syntax errors carry line and column;
  checker diagnostics name only the declaration. The AST drops spans, so a
  dimension error in a law cannot point at the offending term.
- **Full semantic checking of every declaration.** Domains are checked for
  known embedding and attribute parameters, not for geometry. Pop
  declarations and body properties are indexed, but only their fields are
  checked. Attributes, material binding values and solve settings are not a
  typed semantic model.
- **Unit coverage everywhere.** A unit is validated when an expression or field
  type is type-checked. Units in untyped positions, such as a domain type
  argument, escape `physis check`; `physis run` validates the coordinate unit of
  each domain it lowers.
- **Markers as the primary topological form.** The type name decides the form
  when it is known, so `Scalar @Cell` is a 0-form at cells and cannot be used as
  a 3-form. The marker is only a fallback for an unknown type name. There is no
  requirement that `@Cell` means a volume form, and no cross-check between a
  type name and a contradictory marker.
- **Distinct dimensionless ratios.** `Angle`, `Strain`, and `Stoichiometry` are
  not separate types; the implementation has one dimensionless dimension, and
  `rad`/`sr` are dimensionless units.
- **`Reaction<A -> B>` type construct.** Reactions are declarations, not a field
  type. The angle-bracket form would be stored as opaque text.
- **Material and species semantics.** Materials are flat bindings, with no
  phase blocks or constitutive equations. Species gain atom and charge data
  only from a `formula` and `charge` binding; there is no activation-energy
  field or rate-law declaration in the language.
- **Conservation proofs beyond the check heuristic.** `conserves` is accepted
  when a divergence of the claimed flux, or a time derivative of the claimed
  density, appears with the right dimension. The checker does not prove flux
  signs, boundary terms, or that the whole equation is a conservative
  discretisation.
- **Static exterior identities.** The operator forms are enforced, but
  `∇ · (∇ × F) ≡ 0` is not rewritten or proved by `physis check`.
  `calculus::simplify` implements the identity for direct users of `physis-physir`.
- **Explicit frames and conversions.** Frames are inferred (top-level fields
  Eulerian, body fields Lagrangian) and derivative misuse is rejected, but there
  is no `frame` syntax and no conversion other than an explicit material
  derivative.
- **Couple enforcement.** Couples check boundary variables and dimensions.
  They do not enforce flux continuity, traction balance, or that the named
  surface is the boundary of the set.
- **Solve validation.** Only `refine`, `surrogate`, and arbitrary settings are
  parsed. Target references and guard parameters are checked; setting names and
  values are not. From the module, `physis run` supports only a horizon and
  `local_cfl(max_courant: …)`; `--grid`, `--steps` and `--json` are CLI
  overrides.
- **ASCII spellings.** `grad`, `div`, `curl`, `dot`, `cross`, `d/dt`, and
  `D/Dt` exist. The blueprint's `integral` spelling is not implemented: there is
  no ASCII form for `∫`, and `integral(x)` is an ordinary call expression.
- **Expression language.** No indexing (`v[i]`), no user-defined functions, no
  string interpolation or raw strings, no modulo, no member assignment beyond
  `=`/`+=`/`-=` statements, and no implicit multiplication except the special
  `(v · ∇)v` advection case.
- **Runtime scope.** `physis run` lowers either a 2D conjugate-heat problem or a
  2D single-substrate reaction–diffusion problem; see
  [Runtime limits](#runtime-limits) for the exact boundaries. In the thermal
  path momentum and body motion are held fixed, `refine`, `sleep` and the
  accelerator `target` are advisory notes, and mass is reported as constant
  because the thermal solve transports no mass. Declarations outside the two
  lowered shapes are rejected with status `2`: species and reactions in the
  thermal path, bodies, laws and populations in the reaction path, and extra
  bodies, unsupported interfaces or settings in either.
- **GPU integration.** `physis run --backend gpu` dispatches the thermal
  advection–diffusion step to `physis-gpu`, which has a working Metal five-point
  stencil and a double-single transport path. Reactions stay on the CPU, and
  the CLI's `target` line is advisory; see
  [`docs/adr/0006-gpu-compute-model.md`](adr/0006-gpu-compute-model.md).
- **Reaction integration.** `physis-reaction` implements rate laws,
  deterministic and stochastic solvers, and a 1D continuum bridge with a
  capillary wall. `physis run` consumes one `reaction` (Michaelis–Menten) plus
  its wall `couple` for the 2D `tissue_oxygen_2d.phys` example. The 3D
  `capillary_o2.phys` therefore checks but does not run.
