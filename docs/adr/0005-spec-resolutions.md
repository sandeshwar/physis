# 0005: Stage 1 checker spec resolutions

## Context

The parser and the typed symbolic layer landed before the checker. That exposed
five questions the outline in `docs/language-reference.md` leaves open:
topological markers, which terms satisfy a `conserves` claim, how reaction
species resolve, how frames behave at interfaces, and what a domain set
difference or a boundary variable means. The checker settles them in
`crates/physis-physir/src/check/`; this record states the decisions so the
grammar and the checker stay aligned.

## 1. `@` markers are the primary topological form and are cross-checked

The `@` marker is the primary topological form: `@Cell` is a Cell (3-form),
`@Face` a Face (2-form), `@Edge` an Edge (1-form), and `@Point`/`@Vertex`/`@Node`
a Point (0-form). A known type name is cross-checked against the marker, and a
contradiction such as `Scalar @Edge` is a topological-form error. `Scalar @Cell`
is the conventional cell-centred scalar and remains a Point (0-form) so the
reference laws can differentiate and add temperatures as ordinary scalars. An
unknown type name falls back to the marker's form; a known type with an
unrecognised marker keeps its type form.

## 2. A `conserves` claim needs a matching flux or density rate

Each supported claim has a canonical density and flux: energy `J/m³` and
`J/(m²·s)`, momentum `kg/(m²·s)` and `Pa`, mass `kg/m³` and `kg/(m²·s)`,
charge `A·s/m³` and `A/m²`, amount `mol/m³` and `mol/(m²·s)`, angular
momentum `kg/(m·s)` and `kg/s²`. A law satisfies `conserves X` when one
equation side contains a divergence whose dimension is `X`'s density rate or
whose flux dimension is `X`'s flux, or contains a time derivative and the
equation's dimension is `X`'s density rate. Both `∂ρ/∂t = ∇·σ` and
`∂ρ/∂t + ∇·J = 0` are accepted; contradictory signs are errors. If a law has
divergences but none matches, the claim reports the flux mismatch; a claim with
no supporting term at all is an error. **A nonzero source/sink term makes a
strict conservation claim an error even when a matching divergence is present**
(so `conserves momentum` with a body force is rejected; omit the claim for a
balanced-with-source law). Unknown claim names remain warnings rather than
guesses for laws, while reaction claims are restricted to the checkable
`atoms`, `mass` and `charge` (see §3).

## 3. Species resolve through the builtin table, declarations, and domain suffixes

The builtin table is Glucose `C6H12O6`, O2, CO2, H2O, ATP (`C10H12N5O13P3`,
charge -4), ADP (`C10H12N5O10P2`, charge -3), Pi (`HO4P`, charge -2) and H
(`H`, charge +1). A `species` declaration overrides a builtin through `formula`
(a string or bare token) and dimensionless integer-valued `charge` expressions
(so `1.0` and `1<1>` are evaluated, not treated as zero; non-integers and
dimensioned charges are rejected). The separate `atoms` binding is rejected:
use `formula`. A reaction name such as `O2_tissue` resolves exactly first, then
by stripping a suffix only when it names a declared domain/body; undeclared
suffixes are not stripped. An unresolved species is an error when the reaction
makes a conservation claim and a warning otherwise; under a claim no balance is
silently skipped. Reaction `conserves` accepts only `atoms`, `mass` and
`charge`; other names (for example `energy`) are errors because the solver has
no enthalpy model to verify them. The reference aerobic-respiration reaction is
balanced without ATP (`Glucose + 6 O2 -> 6 CO2 + 6 H2O`); ATP hydrolysis is
represented separately as `ATP + H2O -> ADP + Pi + H` where a model needs it.
Stoichiometric coefficients must be positive integers and reaction order is
computed from them. Mass is summed from standard atomic weights in micrograms
per mole.

## 4. Frame rules apply to laws and `let` values, not to `couple` bodies

Inside a law, `∂/∂t` is legal only on Eulerian fields, `D/Dt` only on
Lagrangian (body or population) fields, and one equation may not mix the two
without an explicit material derivative. A `let` value obeys the same rules.
`couple` blocks are interface equations: `v|_S == Sphere.vel` intentionally
relates a Eulerian field to a Lagrangian body property across the boundary, so
the frame-mixing rule is not applied there. This keeps the interface honest
without forbidding the conversion the language exists to express.

## 5. Set differences restrict fields; boundary variables must be declared

For `law ... over A \ B`, `self` in a body or population field resolves to its
owning entity, and mentioning a field whose declared `over` domain is in `B`
is an error. Domain-set names may denote domains, bodies or populations, so
`∂(Tank ∩ Sphere)` accepts a fluid `Tank` and a rigid `Sphere`. In a `couple`,
every restricted variable `x|_S` whose base is an identifier or member path
must resolve to a declared field or body member; dimension agreement is checked
when both sides of a boundary equation are typeable. The `flux(...)` operator
remains opaque to the dimension checker, but every identifier in its equation
must be declared. The single exception is `permeability` in a reaction wall
flux: it is a documented optional parameter, and omitting its declaration
selects the fixed-concentration `p → ∞` wall (a typo such as `permeabilty` is
still an undefined reference). All other free identifiers in flux equations
are reported.

## Consequences

- The checker's decisions are explicit and testable; the negative corpus pins
  each one to a typed diagnostic.
- `Scalar<U> @Cell` remains a scalar in laws as the cell-centred 0-form even
  though the marker is otherwise primary; a future discrete-forms stage may
  reintroduce a separate storage form without changing the symbolic algebra.
- Unknown species and conservation names degrade to warnings only when no
  balance or strict conservation is claimed; with a reaction conservation claim,
  an unknown species is an error.
- Interface equations are exempt from the frame-mixing rule by construction,
  not by a special case in the frame walker.
