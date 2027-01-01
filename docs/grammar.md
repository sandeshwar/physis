# Physis grammar

This is the concrete grammar accepted by `crates/physis-syntax/src/parser.rs`
and `src/lexer.rs`. It describes the implementation, not the blueprint's prose.
Where the parser is looser than the blueprint, the looseness is stated here.

The notation is ISO-style EBNF: `{ x }` is zero or more, `[ x ]` is optional,
`( x | y )` is a choice, and `,` concatenates. Terminals are quoted. `EOF` is
the end of input. Whitespace and comments may appear between tokens unless a
rule says a token must be immediately adjacent.

## Lexical grammar

Keywords are not reserved. `domain`, `material`, `law`, `in`, `over`, and the
rest are ordinary identifiers; the parser gives them meaning only in specific
positions. This is why `Water` and `T` are usable as names.

```text
module      = { item }, EOF ;

item        = domain-decl | material-decl | species-decl | field-decl
            | body-decl | population-decl | law-decl | reaction-decl
            | couple-decl | solve-decl | function-decl | experiment-decl
            | import-decl | object-decl | scene-decl ;

ident       = ident-start, { ident-part } ;
ident-start = letter | "_" ;
ident-part  = letter | digit | "_" ;

letter      = ? Unicode alphabetic character ? ;
digit       = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" ;

number      = digit, { digit },
              [ ".", digit, { digit } ],
              [ ( "e" | "E" ), [ "+" | "-" ], digit, { digit } ] ;

string        = quoted-string | raw-string ;
quoted-string = '"', { string-part }, '"' ;
raw-string    = "r", hashes, '"', raw-content, '"', hashes ;
hashes        = { "#" } ;
raw-content   = ? any character sequence that does not contain a quote
                  followed by the matching number of hash characters ? ;
string-part   = literal-char
              | "\", ( "n" | "t" | "r" | '"' | "\" | "{" | "}" )
              | "{", expression, "}" ;
literal-char  = ? any character except '"', "\", and "{" ? ;

comment     = "//", { ? any character except newline ? }
            | "/*", { ? any character ? }, "*/" ;
```

Notes on the lexer:

- There is no leading-dot number: `.5` is a `.` token followed by `5`. A
  trailing dot is not part of a number either: `1.` is `1`, then `.`.
- `..` is a single token (`DotDot`), and `1..2` scans as `1`, `..`, `2`.
- An unrecognised escape after `\` is preserved literally: the backslash and the
  following character both become part of the string value. `\{` and `\}` are
  literal braces; an unescaped `{` starts an interpolation expression that runs
  to its matching `}`.
- A raw string starts with `r` and a quote, with any number of `#` characters
  between them: `r"plain"`, `r#"a "quoted" value"#`, or
  `r##"contains "#"##`. The matching closing quote has the same number of `#`
  characters. Backslashes, quotes, braces, and newlines inside a raw string are
  kept verbatim, and a raw string never contains interpolation slots.
- `/* ... */` comments do not nest. An unterminated block comment, quoted
  string, or raw string is a lexical error.
- Single characters outside the token set are lexical errors. `%` is the modulo
  operator.

## Declarations

```text
experiment-decl = "experiment", ident, "{", bindings, "}" ;

domain-decl     = "domain", ident, ":", type-ref,
                  [ "embedded_in", ident ], [ attributes ] ;

material-decl   = "material", ident, "{", material-entries, "}" ;
material-entries = { ( binding | phase-decl | constitutive-decl ),
                     binding-separator } ;
phase-decl      = "phase", ident, "{", phase-entries, "}" ;
phase-entries   = { ( binding | constitutive-decl ), binding-separator } ;
constitutive-decl = "constitutive", ident, "=", expression ;

species-decl    = "species", ident,
                  [ ( "in" | "over" ), ident ],
                  [ "{", bindings, "}" ] ;

field-decl      = "field", field-body ;

body-decl       = "body", ident, ":", type-ref, "{", members, "}" ;

population-decl = "population", ident, ":", type-ref,
                  [ "over", ident ], [ "{", members, "}" ] ;

law-decl        = "law", ident,
                  [ "(", [ params ], ")" ],
                  [ "over", domain-set ],
                  [ "conserves", name-list ],
                  "{", statements, "}" ;

reaction-decl   = "reaction", ident,
                  [ "over", domain-set ],
                  [ "conserves", name-list ],
                  "{", stoichiometry, bindings, "}" ;

couple-decl     = "couple", ident, "on", ident, "=", domain-set,
                  "{", statements, "}" ;

solve-decl      = "solve", ident, "for", expression,
                  "{", { solve-clause, binding-separator }, "}" ;

function-decl   = ( "function" | "fn" ), ident, "(", [ fn-params ], ")",
                  "=", expression ;
fn-params       = fn-param, { ",", fn-param }, [ "," ] ;
fn-param        = ident, [ ":", ( type-ref | dimension ) ] ;

import-decl     = "import", ( quoted-string | raw-string ) ;

object-decl     = "object", ident,
                  [ "(", [ parameter, { ",", parameter }, [ "," ] ], ")" ],
                  "{", { object-entry, binding-separator }, "}" ;
parameter       = ident, ":", expression ;
object-entry    = let-entry
                | "piece", ident, "{", bindings, "}"
                | "part", instance
                | "connect", path, "to", path, "{", bindings, "}"
                | "hinge", path, "to", path, "{", bindings, "}" ;

scene-decl      = "scene", ident, "for", expression,
                  "{", { scene-entry, binding-separator }, "}" ;
scene-entry     = let-entry
                | binding
                | "place", instance, "{", { path, ":", expression,
                                            binding-separator }, "}"
                | "hinge", path, "to", ident, "{", bindings, "}"
                | "assume", ident, "of", ident, [ "and", ident ],
                  ":", expression ;

let-entry       = "let", ident, "=", expression ;
instance        = ident, "=", ident, [ "(", [ arguments ], ")" ] ;
path            = ident, { ".", ident } ;
```

`import`, `object` and `scene` cannot share a module with other declarations. See
[building blocks](language-reference.md#building-blocks).

Shared pieces:

```text
type-ref        = ident, [ dimension ] ;

field-body      = ident, ":", field-type, [ frame-attribute ],
                  [ "over", ident ], [ "=", expression ] ;
field-type      = ident, [ field-argument ], [ "@", ident ] ;
field-argument  = reaction-type | dimension ;
reaction-type   = "<", ident, "->", ident, ">" ;
frame-attribute = "[", "frame", ":", ( "eulerian" | "lagrangian" ), "]" ;

attributes      = "[", [ attribute, { ",", attribute }, [ "," ] ], "]" ;
attribute       = ident, ":", expression ;

params          = param, { ",", param }, [ "," ] ;
param           = ident, ":", type-ref ;

name-list       = ident, { ",", ident }, [ "," ] ;

bindings        = { binding, binding-separator } ;
binding         = ident, ":", expression, [ frame-attribute ] ;

members         = { member, binding-separator } ;
member          = field-decl | ( ident, ":", expression ) ;

binding-separator = [ "," ], [ ";" ] ;
```

A `frame-attribute` on a `binding` is accepted only inside a `material` or
`phase` block. An `experiment` is the only declaration allowed in its
module. See [experiment parameters](simulations.md) for the per-model
checks and examples.

`dimension` is a raw angle-bracketed literal:

```text
dimension       = "<", { dimension-token }, ">" ;
dimension-token = ? any token, except "{", "}", ",", ";", and except ">"
                    when the parenthesis depth is zero ? ;
```

The text between `<` and `>` is trimmed. It must be non-empty. Parentheses are
tracked only to decide which `>` closes the literal; the contents are stored as
a string and are not parsed by the syntax crate. A dimension literal can
therefore contain an invalid unit such as `furlong` and still parse.

A field type named exactly `Reaction` takes a `reaction-type` instead of a
dimension: the source and target species are stored separately. Any other type
name stores its angle-bracketed argument as a dimension literal.

### Statements

```text
statements      = { statement, binding-separator } ;
statement       = let-stmt | equation-or-assignment ;
let-stmt        = "let", ident, [ ":", type-ref ], "=", expression ;
equation-or-assignment
                = range-expression,
                  ( "==" | "≡" | "=" | "+=" | "-=" ),
                  expression ;
```

The left side of an equation or assignment is a `range-expression`, which is
the expression grammar below with top-level comparisons removed. A comparison
on the left therefore needs parentheses. An assignment (`=`, `+=` or `-=`) may
target an identifier or a member path such as `m.rho0` or `Sphere.T_s`; the
checker requires the member to exist on the base's declared material or body
and the right side to carry the same dimension. The right side is a full
`expression`.
A failed statement is discarded up to the next `}` or `;` during error
recovery, but that is a diagnostic behaviour, not part of the accepted grammar.

### Reactions and solve clauses

```text
stoichiometry   = stoich-term, { "+", stoich-term },
                  "->", stoich-term, { "+", stoich-term } ;
stoich-term     = [ number ], ident ;

solve-clause    = "refine", ident, "where", expression
                | "surrogate", ident, "via", expression
                | ident, ":", expression ;
```

A stoichiometric coefficient is a bare number token. A reaction body has one
required arrow and then ordinary `bindings`. An `activation_energy` binding is
typed in `J/mol`, and a `rate` binding is a typed rate law: a call such as
`arrhenius(A: …, Ea: …)`, `mass_action(k: …)` or `michaelis_menten(…)`, or a
plain expression whose dimension is the reaction's rate constant (`1/s` for a
first-order reaction). Known text-like bindings (`title`, `label`, `name`,
`description`, `units`, `formula`) accept strings or identifiers. Other
bindings are uninterpreted.

### Domain sets

```text
domain-set      = domain-union, { "\\", domain-union } ;
domain-union    = domain-atom, { ( "∩" | "∪" ), domain-atom } ;
domain-atom     = "∂", domain-atom
                | "(", domain-set, ")"
                | ident ;
```

`\` is set difference. `∩` and `∪` share one loop, so they associate left to
right with no precedence between them; use parentheses when mixing them. The
only other set atoms are names, boundaries, and parenthesised sets.

## Expressions

Expressions are parsed with precedence climbing. Every binary operator is
left-associative except `^`, which is right-associative.

```text
expression      = or-expression ;

or-expression   = and-expression, { "||", and-expression } ;
and-expression  = comparison, { "&&", comparison } ;
comparison      = range-expression, { comparison-op, range-expression } ;
range-expression= additive, { "..", additive } ;
additive        = multiplicative, { ( "+" | "-" ), multiplicative } ;
multiplicative  = unary, { ( "*" | "/" | "%" | "·" | "×" ), unary } ;

unary           = ( "-" | "+" | "!" ), unary
                | where-expression
                | nabla
                | partial
                | integral
                | abs
                | power ;

power           = postfix, [ "^", unary ] ;

comparison-op   = "==" | "≡" | "!=" | "<" | "<=" | ">" | ">=" ;
```

One additional multiplicative form is accepted: a bare numeric literal
followed by a parenthesised expression, with or without whitespace, is parsed
as multiplication at `*` precedence. Thus `2(x + 1)` and `2 (x + 1)` are both
`2 * (x + 1)`. The left operand must be the number literal itself, so `2x` and
`2<m>` remain quantity suffixes, and `(a)(b)` and `2<m>(x)` are not implicit
products.

`where` binds its whole operand, so it swallows the rest of the enclosing
expression:

```text
where-expression = "where", expression ;
```

### Calculus forms

```text
nabla           = "∇", [ "·", unary | "×", unary | unary ] ;

partial         = "∂", ( "/", "∂", ident, unary
                       | unary, "/", "∂", ident ) ;

integral        = ( "∫", [ surface ], expression, [ measure ] )
                | ( "integral", [ surface ], expression, [ measure ] ) ;
surface         = "_", ident ;
measure         = ident ;   (* must start with "d" and have length > 1 *)

abs             = "|", expression, "|" ;
```

The three `∇` forms are divergence, curl, and gradient. When nothing that can
start a primary follows `∇`, the parser produces a bare gradient-operator node
instead of a gradient; that is what makes `(v · ∇)v` parse. `surface` is the
identifier after `_`, so `∫_S f dA` and `∫ _S f dA` both work. The optional
`dA` measure is recognised only when it starts with `d` and has more than one
character. Because the integrand is a full expression, a measure that touches a
numeric integrand is read as a unit suffix: `∫ 2dA` is the integral of the
quantity `2dA`, not an integral with measure `dA`.

The ASCII form is the prefix `integral`, optionally followed by the surface
(`integral_S f dA`) or a space-separated `_S` (`integral _S f dA`). `integral(f)`
adjacent to a parenthesis stays an ordinary call; write `integral (f)` or
`integral_S (f)` for an integral whose integrand is a group.

### Primary and postfix expressions

```text
postfix         = primary, { postfix-op } ;
postfix-op      = ".", ident
                | call
                | index
                | restriction ;

primary         = number, [ quantity-suffix ]
                | string
                | raw-string
                | "true"
                | "false"
                | ascii-derivative
                | material-short
                | ident
                | group-or-tuple ;

call            = "(", [ call-args ], ")" ;
call-args       = argument, { ",", argument }, [ "," ] ;
argument        = [ ident, ":" ], expression ;

index           = "[", expression, "]" ;

restriction     = "|", ( underscore-ident | "_", ident ) ;
underscore-ident= ? an identifier whose first character is "_" and whose
                    length is greater than one ? ;
```

`call` is only a call when the `(` immediately follows the callee; `f (x)` is
not a call. The same adjacency rule applies to `quantity-suffix`. `restriction`
does not require adjacency, so `v|_S`, `v |_S`, and `v | _ S` all parse.
`index` is written `v[i]` and likewise does not require adjacency. In the typed
calculus the base must be a vector (`Edge`) and the index a dimensionless
integer literal; the result is a scalar (`Point`) of the vector's dimension.
`%` binds like `*` and `/`, requires two dimensionless scalars, and yields a
dimensionless scalar.

### Quantity suffixes

```text
quantity-suffix = immediate-dimension | immediate-bare-unit ;
immediate-dimension = ? a dimension literal with no whitespace before "<" ? ;
immediate-bare-unit = ? an identifier with no whitespace before it, starting
                        with a letter, containing only alphanumerics, and not
                        one of the reserved words below ? ;
```

The reserved words that cannot be bare units are `in`, `over`, `where`,
`conserves`, `on`, `for`, `via`, `refine`, `surrogate`, `embedded_in`, `true`,
and `false`. Thus `5<cm>`, `5cm`, and `293.15<K>` are quantities, but `5 <cm>`
is a comparison and `5 < cm` does not form a quantity. A bracket suffix may
follow a parenthesised tuple, as in `(0, 0)<m/s>`; a bare unit may not.

### Strings

A quoted string without an unescaped `{` is an `Expr::String`. A quoted string
with one or more `{expression}` slots is an `Expr::InterpolatedString` whose
parts are `StringPart::Literal` and `StringPart::Expr` entries. The slot
expressions use the full expression grammar, so nested strings and braces are
allowed. Escapes are `\n`, `\t`, `\r`, `\"`, `\\`, `\{`, and `\}`. Only an
unescaped `{` starts a slot, so a bare `}` is literal text; the formatter emits
`\{` and `\}` for literal braces so a plain string cannot be mistaken for an
interpolated one.

A raw string (`r"..."` or `r#"..."#`) is also an `Expr::String`. Its contents
are kept verbatim: backslashes are not escapes and `{...}` is literal text, not
an interpolation slot. The formatter emits ordinary escaped quoted strings, so
raw and quoted strings with the same value have the same canonical form.
Strings are accepted as values for labels and name-like bindings (for example a
species `formula`), but a string is not a quantity.

### Groups, tuples, and implicit multiplication

```text
group-or-tuple  = "(", ")"
                | "(", expression, ")", [ dimension ]
                | "(", expression, { ",", expression }, ")", [ dimension ] ;
```

`()` is the empty tuple, `(x)` is a group, and `(x, y, ...)` is a tuple. A
group whose value is a bare `∇` or a dot product whose right operand is a bare
`∇`, followed by a primary, is turned into a multiplication. That special case
is what allows the advection spelling `(v · ∇)v`. Separately, a bare numeric
literal followed by a group is implicit multiplication at `*` precedence, as in
`2(x + 1)` or `2 (x + 1)`. There is no other implicit multiplication: in
particular, `2x` and `2<m>` are quantity suffixes, not products.

Two ASCII derivative spellings are word primaries:

```text
ascii-derivative = ( ( "d", "/", "dt" ) | ( "D", "/", "Dt" ) ),
                   "(", [ call-args ], ")" ;
material-short   = "D", ident-rest, "/", "Dt" ;
ident-rest       = ? the non-empty characters after the leading "D" in a
                      single identifier ? ;
```

`d/dt(T)` and `D/Dt(T)` are the parenthesised forms. `DT_s/Dt` is the
unparenthesised Lagrangian form: the lexer produces one identifier `DT_s`, and
the parser recognises the leading `D` and the trailing `/Dt`. `d/dt` always
records the variable `t`; `∂x/∂y` records whatever identifier follows `∂`.

Calls named `grad`, `div`, `curl`, `dot`, and `cross` are rewritten into the
corresponding calculus or binary AST nodes when all arguments are positional
and the arity matches (one, one, one, two, two). Any other call keeps the
generic `Expr::Call` form. This is why `grad(T)` and `∇T` produce equal ASTs.

The frame conversions are written as calls too:

```text
frame-conversion = ( "eulerian" | "lagrangian" ), "(", expression, ")" ;
```

With one positional argument, `eulerian(f)` and `lagrangian(f)` are rewritten
into `Expr::FrameConversion` nodes. The parser does not decide whether the
operand's frame is right; `physis-physir` checks that the conversion changes
frame, preserves dimension and topological form, and is not a no-op. A call
with another arity stays in the generic `Expr::Call` form and is rejected by
the checker.

## Parser recovery

`parse` never stops at the first error. A failed item is discarded until the
next top-level declaration word, and a failed statement is discarded until the
next `}`, `;`, or end of input. The returned `Result<Vec<Item>, Vec<ParseError>>`
contains every error collected in one pass. Each `ParseError` has a byte span
into the source. `physis check` renders that span as a 1-based line and
character column.

## Differences from the blueprint

- The blueprint talks about seven declaration groups; the parser has eleven
  keywords: `domain`, `material`, `species`, `field`, `body`, `population`,
  `law`, `reaction`, `couple`, `solve`, and `function` (`fn` is accepted as a
  synonym in the same position).
- There is no `frame` declaration. A field may carry an explicit
  `[frame: eulerian|lagrangian]` attribute after its type; it must match the
  frame inferred from its declaration site. A material or phase binding may
  also carry the attribute after its value, recording which frame its
  constitutive quantity is evaluated in. Frame conversions use the calls
  `eulerian(f)` and `lagrangian(f)`. There is no type or topological check in
  the grammar: `Scalar`, `Flux`, `Vector`, and `SymTensor` are ordinary type
  names, and `@Cell` is an ordinary marker.
- Unit literals are opaque text. `physis-core::parse_unit` defines the real unit
  language, but the syntax grammar accepts any non-empty balanced text.
- The ASCII spellings are `grad`, `div`, `curl`, `dot`, `cross`, `d/dt`,
  `D/Dt`, and the `integral` prefix. Call syntax still takes precedence, so
  `integral(x)` is an ordinary call.
- There is no control-flow production. A `function` declaration is a single
  expression, not a block, and its parameters are positional. String literals
  interpolate `{expr}`.
