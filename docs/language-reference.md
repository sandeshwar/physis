# Physis language reference

Status: outline. Section 5 of the blueprint is the source of truth; the parser
work turns this outline into a normative grammar with examples.

A Physis module is an ordered sequence of declarations. Keywords are ASCII;
Unicode operators (`∇`, `∂`, `·`, `×`, `∫`) have ASCII spellings (`grad`, `d/dt`,
`dot`, `cross`, `integral`) and either form parses to the same AST.

## Declarations

### `domain`

Names a manifold the simulation lives in: a 3D volume, a 2D surface, or an
embedded network such as a vascular tree. Carries the coordinate unit and an
adaptive resolution range.

```
domain Tank : Volume3D<m> [box: (0..2, 0..2, 0..2), adaptive: 2mm..5cm]
```

### `material` / `species`

`material` groups physical constants and constitutive parameters for a
substance or phase. `species` names a chemical or biological entity, its
conserved atoms and charge, and the domain it occupies.

```
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)> }
```

### `field` / `body` / `population`

Eulerian `field`s live on a domain and carry a unit, a topological form and a
reference frame. Lagrangian `body`s are rigid or soft matter with pose and
velocity. `population`s are stochastic particle or cellular ensembles.

```
field T : Scalar<K> @Cell over Tank = 293.15<K>
body Sphere : RigidBody<Steel> { shape: Sphere3D(radius: 5<cm>), ... }
```

### `law`

Declares a governing PDE, ODE or constitutive relation over one or more
domains, with explicit `conserves` clauses. Inside a law, `let` introduces
intermediate quantities with mandatory units; `==` asserts a balance equation.

```
law FluidThermal(m: Water) over Tank \ Sphere conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}
```

### `reaction`

Declares a chemical, metabolic or phase transition with stoichiometry, a rate
law and the invariants the transition must preserve.

```
reaction AerobicRespiration over Tissue conserves atoms, energy {
    Glucose + 6 O2_tissue -> 6 CO2 + 6 H2O + 32 ATP
    rate : michaelis_menten(Vmax: 1.2<mol/(m³*s)>, Km: 0.015<mol/m³>, substrate: O2_tissue)
}
```

### `couple`

Declares boundary conditions on the intersection of two domains, with flux
continuity and Newton's third law enforced on both sides.

```
couple CapillaryWall on M = ∂(Vessel ∩ Tissue) {
    flux(O2)|_M == permeability * (O2_blood|_M - O2_tissue|_M)
}
```

### `solve`

Separates compute strategy from physics: time horizon or step count, refinement
triggers, local time-stepping, sleep thresholds, surrogate substitution and
hardware target.

```
solve ThermalDrop for 5.0<s> {
    timestep : local_cfl(max_courant: 0.5)
    target   : gpu_auto(precision: mixed_f32_f64, tolerance: 1e-4)
}
```

## Dimensional type system

Every value carries a dimension: a rational exponent over the seven SI bases
`L` (length), `M` (mass), `T` (time), `I` (current), `Θ` (temperature),
`N` (amount) and `J` (luminous intensity). Derived units (`N`, `Pa`, `J`, `W`,
`K`, `mol/L`) are aliases that unify to their base expansion. Dimensions
multiply, divide and take rational powers; addition, comparison and assignment
require equal dimensions. Dimensionless ratios (`Angle`, `Strain`,
`Stoichiometry`) are distinct types that convert to plain numbers explicitly.

## Topological forms

| Type construct | Form | Meaning |
| --- | --- | --- |
| `Scalar<U> @Cell` | 3-form | Volume integral, e.g. density, pressure, temperature |
| `Flux<U> @Face` | 2-form | Surface integral, e.g. mass or heat flux |
| `Vector<U> @Edge` | 1-form | Line integral, e.g. velocity, electric field |
| `SymTensor<U>` | rank-2 symmetric | Stress, strain, diffusion tensors |
| `Reaction<A -> B>` | stoichiometric map | State transition with conserved atoms |

Forms encode discrete exterior calculus so that `∇ · (∇ × F) ≡ 0` and
conservation laws hold exactly on the discrete complex.

## Examples

To be filled by the parser work. The two reference programs (hot steel sphere in
water, and vascular oxygenation of living tissue) currently live in section 5
of the blueprint and will move to `examples/` as parser fixtures.
