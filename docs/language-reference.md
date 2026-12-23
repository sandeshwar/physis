# Physis language reference

This reference describes the language as implemented by `physis-syntax` and
`physis-core` in this repository. Where the blueprint in
[`Physis_ Blueprint for a Physics-Native Programming Language & Reality Simulation Architecture.md`](../Physis_%20Blueprint%20for%20a%20Physics-Native%20Programming%20Language%20%26%20Reality%20Simulation%20Architecture.md)
asks for more than the code does, this document says so and marks the blueprint
text as intent rather than behaviour. Every ` ```phys ` block in this file is
parsed by `crates/physis-cli/tests/docs_snippets.rs`, so the examples are
syntax-checked by the same parser the CLI uses.

The short version of the current state: `physis check` parses a module and
reports syntax errors. It does **not** resolve names, check dimensions, check
topological forms, check frames, or verify `conserves` clauses. Those checks are
specified in the blueprint and have stubs in `physis-physir`, but they are not
implemented yet. The exact dimensional machinery in `physis-core` exists and is
tested; it is simply not connected to `physis check` yet.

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

`physis check` reads one file, calls `physis_syntax::parse`, and prints either a
summary or one diagnostic per syntax error:

```text
$ cargo run -p physis-cli -- check examples/hot_sphere_2d.phys
ok: 12 items
```

Diagnostics are `path:line:column: error: message`. Line and column are 1-based;
the column counts Unicode scalar values, not bytes. The parser records an error
and resynchronises at the next top-level declaration keyword, so one run reports
as many independent syntax mistakes as it can find. Exit status is `0` for a
successful parse, `1` for syntax errors, and `2` for an I/O failure or for
`physis run`, which is not implemented.

The parser does not validate the contents of `<...>` unit literals. It stores
the text verbatim in `Dimension` / `TypeRef` / `FieldType`. This module is
therefore accepted even though `furlong` is not a unit:

```text
domain Tank : Volume2D<m>
field T : Scalar<furlong> @Cell over Tank = 1<furlong>
```

```text
$ physis check unit-space.phys
ok: 2 items
```

Unit strings are validated only when they are passed to
`physis_core::parse_unit`; see [Dimensional type system](#dimensional-type-system).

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
field q : Flux<W/(m*K)> @Face over Tank
field speed : Scalar<mm/s> @Cell over Tank = 2.5<mm/s>
```

Every dimension literal in this file is stored as text; if a unit is malformed,
`physis check` still succeeds. Call `physis_core::parse_unit` to get a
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

The parser does not define special type names. `Scalar`, `Flux`, `Vector`,
`SymTensor`, and any other identifier are treated alike, and the marker is any
identifier. The following spellings are the ones used by the examples and by
the blueprint:

| Source spelling | Marker | Blueprint's form | Blueprint's meaning |
| --- | --- | --- | --- |
| `Scalar<U> @Cell` | `@Cell` | 3-form (volume) | density, pressure, temperature, concentration |
| `Flux<U> @Face` | `@Face` | 2-form (surface) | mass flux, heat flux, membrane current |
| `Vector<U> @Edge` | `@Edge` | 1-form (line) | velocity, electric field, momentum |
| `SymTensor<U>` | none | rank-2 symmetric | Cauchy stress, strain, diffusion tensor |
| `Reaction<A -> B>` | none | stoichiometric map | a reaction type, not a field type |

Two cautions about that table. First, `@Cell`, `@Face`, and `@Edge` are not
keywords; `@Cell`, `@Hinge`, and `@Anything` all parse. Second, the blueprint's
`Reaction<A -> B>` type construct has no dedicated AST node. The parser would
store `A -> B` as opaque dimension-literal text if it appeared in a type
position. Reactions are declared with the separate `reaction` declaration
described below.

### Which operator/operand pairs are legal

At the parser level, every operator accepts every operand. `∇ ·` can be applied
to a number, `·` can join two field names, and `+` can join a scalar and a
tensor. The parser has no expression type checker, so none of these is rejected.
The legality that the blueprint intends, and that a future checker must add, is:

| Operation | Blueprint-intended operands | Blueprint-intended result |
| --- | --- | --- |
| `∇ ·` (divergence) | `Flux<U> @Face` | a cell quantity whose volume integral is the boundary flux |
| `∇ ×` (curl) | `Vector<U> @Edge` | a `Flux<U> @Face` |
| `∇ · (∇ × F)` | any vector field `F` | identically zero, checked statically |
| `∇` (gradient) | a `Scalar<U> @Cell` | a `Vector<U> @Edge` |
| `a · b` (dot) | two fields of the same rank | a scalar |
| `a × b` (cross) | two `Vector<U> @Edge` | a `Vector<U> @Edge` |
| `a + b`, `a - b` | the same topological form and dimension | that form |
| `a == b` | the same topological form and dimension | a balance equation |
| `∫_S f dA` | a surface integral over a `@Face` set | a cell quantity |

These are blueprint rules, not enforced rules. The examples use some spellings
that a strict DEC checker would have to reconcile, such as `∇T` where `T` is
declared `@Cell` and `∇ · sigma` where `sigma` is a `SymTensor`.

## Frames

The blueprint separates Eulerian (space-fixed) fields from Lagrangian
(matter-following) bodies so `∂/∂t` and `D/Dt` can never be confused. In this
implementation there is **no frame syntax**: no `frame` keyword, no frame
annotation on a `field` or `body`, and no frame field in the AST. A `body` can
contain fields, but nothing marks them Lagrangian.

The only frame-like information is the spelling of a derivative:

| Source | AST | Note |
| --- | --- | --- |
| `∂T/∂t`, `∂/∂t T`, `d/dt(T)` | `Expr::Partial { var, .. }` | `d/dt` hard-codes `var` to `t`; `∂` accepts any identifier |
| `DT/Dt`, `D/Dt(T)` | `Expr::MaterialDerivative` | no variable and no frame is recorded |

These forms parse independently and can appear in the same law. Nothing checks
which frame the surrounding field lives in:

```phys
law Frames(m: Steel) over Sphere conserves energy {
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
    m.rho * m.cp * (∂T_s/∂t) == ∇ · (m.k * ∇T_s)
}
```

The blueprint's static frame separation is not implemented.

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

Each subsection gives the parser's grammar, a minimal complete module, and the
verbatim output of `physis check` for one deliberate mistake. The diagnostics
were produced by this worktree; the file name in each diagnostic belongs to a
throwaway fixture, so only the line, column, and message are meant to be
reproduced.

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
adaptive range.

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

The blueprint's atom, charge, and stoichiometry guarantees are not checked here;
`charge` and `atoms` are ordinary bindings.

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

Fields carry no frame annotation. `@Cell` is only a marker; no form is checked.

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

`self` is an ordinary identifier in `over self`; the parser has no notion of a
body-local domain or a Lagrangian frame.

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
`conserves`, and a statement block. `conserves` names are recorded as strings;
nothing checks that the equations actually conserve them. A `let` type is
optional and is not checked, and it is a `type-ref`: it can name a type and a
unit text, but it cannot carry a `@marker`. A marked field must be declared with
`field`. The left side of a statement is parsed below comparison precedence, so
a top-level comparison on the left must be parenthesised. The right side is a
full expression.

`=` is ordinary assignment, `+=` and `-=` are accumulating assignments, and
`==` or `≡` is an equation. `domain-set` is defined under [`couple`](#couple).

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
bindings such as `rate`. Coefficients are optional numeric tokens; they are
stored as strings and not balanced against each other. `conserves` is again a
list of names.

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

The parser does not compute atom or charge balance, and there is no activation
energy field; such information would have to be an ordinary binding.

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

Flux continuity, Newton's third law, and surface matching are blueprint intent.
The parser only records the surface identifier and the set.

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

Setting names and values are not validated. `physis run` reports that it is not
implemented and exits with status `2`.

## Not yet implemented

This list is derived from the AST in `crates/physis-syntax/src/ast.rs` and the
parser in `crates/physis-syntax/src/parser.rs`, plus the stub checker and CLI.
These are things the blueprint asks for that the code cannot do yet.

- **Semantic checking.** `physis check` only parses. There is no name
  resolution, dimensional checking, topological checking, frame checking, or
  `conserves` verification. `physis-physir::check` is a `TODO(stage1)` stub.
- **Unit validation.** Dimension literals are opaque text in the syntax AST. A
  bad unit is accepted by `physis check`. `physis_core::parse_unit` can validate
  a unit, but nothing in the compiler pipeline calls it yet.
- **Dimension types as distinct type constructors.** `Scalar`, `Flux`,
  `Vector`, and `SymTensor` are ordinary identifiers. There is no type table,
  no arity checking, and no requirement that `@Cell` means a 3-form.
- **Topological operator rules.** Every operator accepts every operand at the
  syntax level. The static identity `∇ · (∇ × F) ≡ 0` and the operand table in
  [Topological forms](#topological-forms-and-operator-legality) are blueprint
  intent, not implemented checks.
- **Frames.** There is no frame syntax, no frame annotation, and no frame in
  the AST. `∂`/`d` and `D` derivatives are distinguished only by spelling, and
  nothing checks which frame a field belongs to.
- **Distinct dimensionless ratios.** `Angle`, `Strain`, and `Stoichiometry` are
  not separate types; the implementation has one dimensionless dimension, and
  `rad`/`sr` are dimensionless units.
- **`Reaction<A -> B>` type construct.** Reactions are declarations, not a
  field type. The angle-bracket form would be stored as opaque text.
- **Material and species semantics.** Materials are flat bindings, with no
  phase blocks or constitutive equations. Species are a name, an optional
  relation, a domain, and flat bindings; atoms and charge are not interpreted.
  There is no atom, mass, or charge balance checking.
- **Law typing and frame rules.** `let` types are optional and unchecked, and a
  `let` annotation is only a `type-ref`, so it cannot carry a `@marker`;
  equations are not type-checked; no statement form exists for function
  definitions, loops, conditionals, or any control flow.
- **Reaction restrictions.** Exactly one stoichiometric equation is parsed.
  Coefficients are strings and can be arbitrary numbers. There is no activation
  energy syntax; a `rate` is an ordinary binding.
- **Couple restrictions.** Couples have statements but no `conserves` clause, no
  automatic second-law or flux-continuity enforcement, and no validation that
  the named surface is the boundary of the declared set.
- **Solve validation.** Only `refine`, `surrogate`, and arbitrary settings are
  parsed. Setting names are not checked, refinement targets are single
  identifiers, and there is no explicit local-time-stepping or sleep syntax
  beyond ordinary settings.
- **ASCII spellings.** `grad`, `div`, `curl`, `dot`, `cross`, `d/dt`, and
  `D/Dt` were implemented. The blueprint's `integral` spelling is not: there is
  no ASCII form for `∫`, and `integral(x)` is an ordinary call expression.
- **Expression language.** No indexing (`v[i]`), no user-defined functions, no
  string interpolation or raw strings, no modulo, no member assignment beyond
  `=`/`+=`/`-=` statements, and no implicit multiplication except the special
  `(v · ∇)v` advection case.
- **Runtime.** `physis run` exits with status `2` and the message
  `physis: run <file>: not implemented yet`. There is no code generation,
  discretisation, GPU backend, or simulation execution in this worktree.
