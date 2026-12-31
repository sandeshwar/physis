# 0008: Reaction kinetics and the stochastic-to-continuum bridge

## Context

Blueprint 5.4 models vascular oxygenation and tissue metabolism with two
declarations this crate has to execute:

```
reaction AerobicRespiration over Tissue conserves atoms {
    Glucose + 6 O2_tissue -> 6 CO2 + 6 H2O
    rate : michaelis_menten(Vmax: 1.2<mol/(m³*s)>, Km: 0.015<mol/m³>, substrate: O2_tissue)
}

couple CapillaryWall on M = ∂(Vessel ∩ Tissue) {
    let permeability : Scalar<m/s> = 5.0e-3<m/s>
    flux(O2_tissue)|_M == permeability * (O2_blood|_M - O2_tissue|_M)
}
```

Blueprint 6.2 lets the discretizer choose Gillespie or tau-leaping for
biochemical reactions, and 6.3 requires a sparse adaptive runtime. The first
question is not which solver to pick but whether one numerical kernel can serve
both the continuum limit and the molecule-count regime in one simulation, and
what that kernel may assume about conservation.

Per ADR 0004 the numerical stages live in their own crate. Dimensional and
stoichiometric validation happens in `physis-physir` (a balancer is being
written there in parallel), so this crate must not duplicate it. It consumes
species *names* and integer stoichiometry.

## Decision

Add `crates/physis-reaction`, which depends on nothing outside `std` (no
external crates), with six modules:

| Module | Decision |
| --- | --- |
| `rate` | Four laws, all `f64`: mass action `k ∏ cᵢ`; Michaelis–Menten `Vmax cₛ/(Km + cₛ)` with `substrate` addressing a position in the expanded substrate list (resolved by species name when the reaction is added); Arrhenius `A e^(−Ea/RT) ∏ cᵢ` with `GAS_CONSTANT = 8.31446261815324 J/(mol K)`; power law `k ∏ cᵢ^pᵢ`. |
| `network` | Dense reaction network over named species. Coefficients must be non-negative integers; an integer coefficient `m` is expanded into `m` substrate entries so `2 A → B` sees `k c_A²`. Integer net stoichiometry is stored per reaction, which makes SSA events exact. |
| `deterministic` | RK4 with step doubling: one step of `h` versus two of `h/2`, Richardson-extrapolated, error estimate `\|c_half − c_full\|/15` reported per accepted and per rejected attempt. PI-free I-controller with exponents 1/5 and 1/4, growth clamped to `[0.2, 5]`. |
| `stochastic` | Gillespie direct method with `O(R)` linear channel search; fixed-step tau-leaping with Poisson firings, tau-halving on negative populations, and an explicit accuracy caveat. |
| `rng` | xoshiro256\*\* seeded by SplitMix64, written in-crate. All arithmetic is `u64` or exact IEEE-754 conversion, so streams are bit-identical across platforms. A golden-vector test pins the first eight outputs for state `[1,2,3,4]` against the published reference algorithm. |
| `bridge` | 1D cell-centred reaction–diffusion (explicit RK4, CFL-checked); blueprint 5.4's permeability wall as `J = p (c_out − c_in)` entering the boundary cell as `J/dx`; and a hybrid solver that keeps integer counts and switches per cell. |

### Stability and conservation rules

- **Diffusion CFL:** `dt ≤ dx²/(2D)`; a larger step returns
  `BridgeError::CflViolated { dt, max_dt }` instead of producing garbage.
- **Wall coupling:** the permeable wall injects at rate `p/dx`, so the explicit
  limit is also `dt ≤ dx/(2p)`. `ContinuumBridge::max_stable_dt` takes the
  smallest of the two and a bound from the speed of the kinetics at the current
  concentrations. A step that still ends below zero is an error and changes
  nothing. Without this bound the O2 cell overshoots the blood
  concentration and RK4 stages go negative (this was hit during development).
- **Hybrid switch:** a cell is stochastic when its total molecule count is below
  a threshold (default 64) and continuum otherwise. Stochastic cells run exact
  Gillespie reactions over the step; continuum cells use the ODE rate and
  materialise it into integer firings through a fractional residual. Only the
  fraction is carried: firings that found no reactant are dropped, not saved up.
  Diffusion
  is binomial hopping between two stochastic cells and a residual-carrying
  rounded flux on every other edge. Every update moves an integer number of
  molecules between two cells or applies integer stoichiometry inside one cell,
  so the total molecule count is conserved exactly, not merely to roundoff,
  across any number of region switches. Species totals are therefore integer
  too.
- **RNG determinism:** the RNG state is checkpointed (`Rng: Clone`) so a
  rejected tau-leap step is redrawn from the same state with a smaller step.

### What is deliberately not here

- No spatial SSA. Stochastic treatment is per well-mixed cell; molecules do not
  diffuse stochastically through separate spatial channels.
- No adaptive tau selection (Cao–Gillespie–Petzold) and no post-leap projection;
  only fixed tau with halve-and-redraw.
- No GPU path and no lowering from DiscIR. The crate is the CPU reference the
  future lowering must reproduce.
- No dimensional or stoichiometric checking: `physis-physir` owns the balancer,
  and this crate accepts integer coefficients after those checks.

## Measured results

Machine: Apple M4 Max, macOS 27.3, `rustc` 1.95.0, release build for timings.
All numbers below are asserted by `cargo test -p physis-reaction`, whose test
names state the acceptance bound.

| Acceptance test | Measured |
| --- | --- |
| `A → B` decay vs `exp(−kt)` at `k=0.7`, `t=2` (bound 1e-6 relative) | relative error **1.04e-12**, 74 accepted steps, 0 rejected, max step error 8.7e-13 |
| `A ⇌ B` equilibrium ratio `k₁/k₂ = 4` at `t=50` (bound 1e-3 relative) | `B/A = 4.000000000000`, relative error **0** (below 1e-16), 328 steps |
| Michaelis–Menten at `[S] = 100·Km` (bound 1%) | rate `1.188118811881` vs `Vmax = 1.2`, relative error **9.901e-3**; identical through the 5.4 `AerobicRespiration` network |
| Michaelis–Menten at `[S] = Km` (bound 1%) | rate `0.6` vs `Vmax/2 = 0.6`, relative error **0** |
| SSA stationary mean, seed `0xC0FFEE`, `N=40`, `k₁=0.3`, `k₂=0.7`, window 1900 s (bound 3 SE) | mean **28.039421** vs 28, deviation **0.0394** vs 3 SE **0.282**; 33,572 events |
| SSA stationary variance (bound 10%) | **8.4851** vs 8.4, relative error **1.01%** |
| Tau-leap vs SSA ensemble mean, 100 runs each, `N=500`, `k₁=0.2`, `k₂=0.1`, `τ=0.02`, `t=10` (bound 5%) | tau-leap **316.24** vs SSA **316.68**, relative difference **1.39e-3**; analytic 316.74 |
| Hybrid bridge total molecule count (exact) | **10520 → 10520** across a region switch, 19 stochastic steps, 242 Gillespie events, then the cell is continuum |

Cost at this scale: 33.6k-event SSA path in 5 ms; 100 SSA + 100 tau-leap
trajectories in 11.5 ms; 2000 hybrid steps in 1 ms (release build).

## Consequences

- A reaction declaration only needs species names, integer stoichiometry and a
  rate law to reach this crate. `ReactionSpec::new(..).with_law(..)` plus
  `ReactionNetwork::add_reaction` is the whole linking surface; the `substrate`
  name in a Michaelis–Menten law is resolved to the expanded substrate position
  at add time.
- The same `ReactionNetwork` drives the deterministic, stochastic and hybrid
  solvers, so a solver switch cannot change the chemistry.
- The hybrid bridge is a first-order-in-time scheme for continuum cells; its
  continuum reaction update is Euler with residual carry, while the pure
  continuum solver is RK4. Tightening the hybrid time step is the only accuracy
  knob today.
- Tau-leaping is validated only within the ensemble-mean tolerance above; the
  documented caveat asks callers to calibrate tau against SSA per system.

## Alternatives rejected

- **`rand` / `rand_distr` dependency:** a few hundred lines of xoshiro plus
  Poisson/binomial samplers buy bit-reproducible replay with no dependency
  tree, matching the workspace's minimal-dependency rule.
- **Fixed-step RK4 with no error estimate:** cheaper, but blueprint 6.2's
  method selection needs a per-step error signal for adaptivity, and the
  acceptance criteria require it.
- **Tau-leaping as the default stochastic solver:** faster on large systems but
  biased; Gillespie is the reference and tau-leaping must be validated against
  it, as done here.
- **Floating-point hybrid counts:** would make the switch lossless only to
  roundoff. Integer counts per cell make conservation exact and testable.
- **Duplicating the stoichiometry balancer:** explicitly out of scope; the
  crate takes integer coefficients and trusts `physis-physir`.
