# Diagnostics reference

`physis check` reports each problem as one variant of
`physis_physir::check::DiagnosticKind` (defined in
`crates/physis-physir/src/check/mod.rs`), together with the declaration name and
a source span. The
[language reference](../language-reference.md#what-physis-check-does) describes
how the message is rendered; this page is the complete catalogue of the
variants and the CLI exit codes.

Every variant is an **error** unless the table marks it **warning**. Warnings
are printed but do not make `physis check` fail; any error does. Diagnostics are
reported in declaration order.

## Exit codes

| Code | Meaning | Cause |
| --- | --- | --- |
| `0` | Ok | `physis check` found no errors (warnings are allowed); `physis fmt` accepted the file; `physis run` finished its solve. |
| `1` | Diagnostics | Syntax or semantic errors from `physis check`, `physis fmt` or `physis run`, including every error variant below. |
| `2` | Usage or lowering refused | Invalid CLI usage (unknown flag or argument, bad flag value); an input file that cannot be read; `physis run` refused to lower the module or rejected a flag combination (for example `--mpm` without a `SoftBody`, a scene that lacks a material value, `--tiles` or `--amr` on a lowerer that does not support them, or an unsupported export or upscale request). |

## Units and dimensions

| Variant | Severity | Meaning |
| --- | --- | --- |
| `DimensionMismatch` | error | Two values that must agree carry different canonical dimensions: equation sides, annotations, bindings or attributes. |
| `UnitNotParseable` | error | A unit expression in a field, law quantity, annotation or attribute does not parse. |
| `Dimensional` | error | A dimensional or algebraic error found while typing an expression, such as adding incompatible terms or an out-of-range `max_courant`. |

An unknown unit reports `UnitNotParseable`, and an unbalanced equation reports
`DimensionMismatch`:

```text
domain Tank : Volume3D<m>
field T : Scalar<furlong> @Cell over Tank = 1<furlong>
law Broken over Tank { 1<m> == 1<s> }
```

## Conservation claims

The checker validates each name in a `conserves` clause against a sign-consistent
flux divergence or conserved-density time derivative in the law. The variants
distinguish why that validation failed.

| Variant | Severity | Meaning |
| --- | --- | --- |
| `ConservationMissing` | error | A `conserves` clause has no matching divergence or conserved-density time derivative. |
| `ConservationFluxMismatch` | error | A `conserves` clause has divergences, but only of quantities other than the claimed flux. |
| `ConservationSign` | error | Contradictory signs: within one equation the conserved-density rates disagree in sign, or multiple matching flux divergences disagree. Both standard balance forms (`∂ρ/∂t = ∇·σ` and `∂ρ/∂t + ∇·J = 0`) are accepted. |
| `ConservationSource` | error | The equation carries a nonzero source/sink alongside the conserved-density rate or claimed flux divergence; strict conservation does not allow an unaccounted source even when a divergence is also present. |
| `ConservationBoundary` | error | The clause has a non-zero boundary term whose cancellation the checker cannot prove. |
| `ConservationFluxSymbol` | error | Matching divergences name different flux symbols, or a boundary flux is not the divergence's flux. |
| `UnknownConservation` | warning | The checker has no dimension table for the claimed conserved quantity. |
| `MaterialProperty` | error | A material binding violates physical admissibility (for example nonpositive density/heat capacity/modulus or out-of-range Poisson ratio). |

For example, `law L over Tank conserves energy { ∂T/∂t == 0<K/s> }` reports
`ConservationMissing`: the law has no energy-density rate or energy-flux
divergence.

## Reactions and stoichiometry

A reaction with a `conserves` claim is balanced for atoms, molar mass and charge;
unknown or unformulated species are errors under a claim (warning only without one).
The allowed claims are `atoms`, `mass` and `charge`; `energy` and other names are
rejected. The rate law is checked separately.

| Variant | Severity | Meaning |
| --- | --- | --- |
| `AtomImbalance` | error | A reaction does not balance one element; the variant carries the element and the reactant and product atom counts. |
| `MassImbalance` | error | Reactant and product molar masses (in µg/mol) differ. |
| `ChargeImbalance` | error | Reactant and product electric charges differ. |
| `UnknownSpecies` | error with a conservation claim, warning otherwise | A species has no formula in the builtin or declared table. Under a claim, balances are not silently skipped; without a claim the reference is only advisory. |
| `BadCoefficient` | error | A stoichiometric coefficient is not a positive integer (zero, negative and fractional coefficients are rejected). |
| `SpeciesProperty` | error | A species binding is unsupported or invalid (for example the `atoms` binding, which is replaced by `formula`; charges must be finite integers). |
| `UnknownRateLaw` | error | A `rate` binding names a rate law other than `mass_action`, `michaelis_menten` or a supported plain expression. |
| `RateLaw` | error | A `rate` binding is malformed, repeats, uses unsupported `arrhenius` or `rate_law`, or has a missing/nonpositive/duplicate argument. |
| `ReactionConservation` | error | A reaction `conserves` claim names a quantity other than `atoms`, `mass` or `charge` (for example `energy`), or otherwise cannot be checked. |
| `UnverifiableBalance` | error | A claimed `conserves mass`/`atoms` balance involves an element missing from the checker table, so it cannot be verified. |

`reaction Burn over Tissue { 2 O2 -> O2 }` reports `AtomImbalance` (four oxygen
atoms on the left, two on the right).

## Frames and operator forms

| Variant | Severity | Meaning |
| --- | --- | --- |
| `FrameViolation` | error | A term mixes Eulerian and Lagrangian quantities, or uses the wrong time derivative for the frame. |
| `TopologicalForm` | error | An operand form is illegal for a differential operator, or a term's static type disagrees with its operands. |

For example, applying an Eulerian `∂T_s/∂t` to a field of a `body` reports
`FrameViolation`; see [Frames](../language-reference.md#frames).

## Couples and boundaries

A `couple` names a `∂(…)` interface surface, and its body must agree with the
described set and the conserving laws over it.

| Variant | Severity | Meaning |
| --- | --- | --- |
| `CoupleDimensionMismatch` | error | The two sides of a `couple` equation disagree in dimension across the boundary. |
| `CoupleSurfaceNotBoundary` | error | A couple's `on` set is not a `∂(…)` boundary. |
| `CoupleSurfaceUnrelatedEntity` | error | The `on` surface names a domain or body that the couple body never references. |
| `CoupleSurfaceMissingEntity` | error | The couple body references a domain or body that the `on` surface does not name. |
| `CoupleSurfaceSelfIntersection` | error | A boundary intersection names the same entity on both sides, as in `∂(A ∩ A)`. |
| `CoupleFluxSignMismatch` | error | The two sides of a flux-continuity couple carry opposite signs. |
| `CoupleFluxFormMismatch` | error | The two sides of a flux-continuity couple carry different topological forms. |
| `CoupleFluxMismatch` | error | A flux-continuity boundary flux has a different dimension from the conserved flux the `conserves` law on that side declares. |
| `CoupleFluxSymbolMismatch` | error | A flux-continuity boundary flux uses symbols that do not match the divergence flux of the conservation law on that side. |
| `CoupleTractionMismatch` | error | A `traction` binding does not carry force per area (`Pa`). |
| `CoupleTractionFormMismatch` | error | A `traction` binding is not a vector. |
| `UndeclaredBoundaryVariable` | error | A restricted boundary variable such as `T|_S` is not declared. |
| `RemovedSetReference` | error | A law over a set difference mentions a field restricted to the removed set. |

## Names, domains and materials

| Variant | Severity | Meaning |
| --- | --- | --- |
| `DuplicateName` | error | A declaration repeats a name of the same kind, or a scope repeats a binding or solve setting. A species and its concentration field may share a name. |
| `MixedModule` | error | `import`, `object` or `scene` stands in a module with other declarations. What is wrong inside such [building blocks](../language-reference.md#building-blocks) is reported in the same form, but without a variant. |
| `UndefinedReference` | error | A referenced domain, material, body, field, species, rate-law parameter, constitutive target or boundary variable is not declared. |
| `UnknownGeometryType` | error | A domain type or body shape name is not a known geometry. |
| `DomainBoxArity` | error | A `box:` attribute does not have one range per space dimension. |
| `DomainAttribute` | error | A domain attribute has the wrong shape or an out-of-range value (for example `adaptive` or `inflow`). |
| `BindingDimension` | error | A material, phase or species binding carries the wrong dimension. |
| `BindingType` | error | A material, phase, species, reaction or domain binding has the wrong kind of value, such as a number where a string label or formula is expected. |
| `DuplicatePhase` | error | A material declares the same phase more than once. |
| `ConstitutiveDimension` | error | A `constitutive` equation's right-hand side has the wrong dimension for its target binding. |

## Bodies

| Variant | Severity | Meaning |
| --- | --- | --- |
| `ShapeArity` | error | A body shape call does not have one coordinate per space dimension. |
| `MissingShapeArgument` | error | A body shape call omits a required argument. |
| `MissingBodyMaterial` | error | A `SoftBody` omits its `<Material>` type argument. |
| `MissingBodyShape` | error | A `SoftBody` omits its `shape` property. |
| `BodyOutsideDomain` | error | A body's shape region is not contained in a domain's box. |
| `BodyProperty` | error | A body property has the wrong shape, dimension or value, such as a non-vector `gravity`. |

For example, `gravity: "down"` on a `SoftBody` reports `BodyProperty`.

## Populations

| Variant | Severity | Meaning |
| --- | --- | --- |
| `PopulationSpecies` | error | A population omits its species or names an undeclared one. |
| `PopulationProperty` | error | A population property is missing or malformed, for example `count`, `birth` or `death`. |

## Simulation experiments

| Variant | Severity | Meaning |
| --- | --- | --- |
| `Experiment` | error | A standalone simulation names an unknown model or parameter, uses a value with the wrong type, units or range, duplicates a setting, or mixes incompatible declarations. |

For example, `experiment plates { gap: 1<s> }` gives the gap a time unit.
Use a length such as `1<cm>`.

## Solve settings

| Variant | Severity | Meaning |
| --- | --- | --- |
| `UnknownTimestepMethod` | error | A `timestep` setting names a method other than `local_cfl`. |
| `InvalidSolveSetting` | error | A recognised solve setting does not have the shape the checker expects. |
