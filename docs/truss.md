# Axial truss finite elements

## Define a structure in a Physis file

The [truss module](../examples/simulation/truss.phys) defines the same
bridge as the Rust example. Lower the peak force in the pulse to compare
failure with an elastic response.

```sh
target/release/physis run examples/simulation/truss.phys --csv bars.csv --profile-run
```

* Each `node` gives three position coordinates in metres, three restraint
  flags (1 fixes that direction, 0 releases it), and a payload in kg.
  Node IDs start at zero in declaration order.
* Each `bar` gives two node IDs and a positive cross-sectional area in m².
  All bars share `density` and `young` in kg/m³ and Pa.
* Optional `plastic` gives yield stress and hardening modulus in Pa.
  Optional `softening` gives onset strain and failure opening in metres
  and requires plasticity. Optional `fatigue` gives reference stress in Pa,
  life in cycles and the exponent. Omit all three for elasticity alone.
* Each `pulse` gives one node, three peak force components in newtons
  and a start and end in seconds. The force varies as sin² over that
  interval, and simultaneous pulses add. Gravity defaults to 9.81 m/s².
* `duration` and `max_dt` are in seconds. The integrator subdivides each
  output interval to satisfy the elastic stability limit, the time step
  ceiling and at least 32 steps per pulse. Changing `frames` can affect
  that subdivision. The run rejects more than ten million internal steps.

CSV contains one row per bar at each output time and each step with a
new failure. It includes both endpoint positions, strain, stress, signed
plastic strain, damage fractions and a broken flag. A failed bar's frozen
history is retained while the endpoints continue moving.

## Rust API and validation

Use `physis_sim::truss::Truss` for pin-jointed networks in 3D. The
[bridge example](../crates/physis-sim/examples/truss_bridge.rs) models a
40 m Warren truss, with 33 nodes and 63 bars. The left end is pinned,
the right end is on a horizontal roller, and motion is confined to the
vertical plane. Gravity acts from rest. The downward load at midspan follows
a squared sine pulse between 0.20 and 0.35 seconds.

```sh
cargo run --release -p physis-sim --example truss_bridge -- 100000 > light.csv
cargo run --release -p physis-sim --example truss_bridge -- 800000 > overload.csv
cargo run --release -p physis-sim --example truss_bridge -- 800000 2 > refined.csv
cargo test -p physis-sim --test truss --example truss_bridge
```

The optional arguments are the peak force in newtons and a step refinement
factor. Each CSV includes midspan height, pulse load sampled at the midpoint
of the step, peak accumulated plastic strain, largest damage and count of
broken bars. Rows appear every 2 ms and at each failure.

| Peak load | Step (µs) | First break (s) | Broken at 0.6 s | Peak downward travel (m) |
| --- | ---: | ---: | ---: | ---: |
| 100 kN | 100 | none | 0 | 0.059074 |
| 800 kN | 100 | 0.295700 | 2 | 2.959672 |
| 800 kN | 50 | 0.295650 | 2 | 2.959668 |
| 800 kN | 25 | 0.295625 | 2 | 2.959669 |
| 800 kN | 12.5 | 0.295625 | 2 | 2.959668 |

These are numerical checks for an illustrative load and material. The
example has no collision, bending, joint eccentricity, member buckling,
self-contact or measured material calibration. Do not use the results
to determine a real structure's safe load.

## Model and API

1. Pass nodes and bars in SI units to `Truss::new`. Initial separations give
   stress-free lengths L. Each end gets half the member mass ρ A L in
   addition to its payload. Parallel members can share the same pair of nodes.
2. Call `step(dt, &forces)` with one point force per node, held constant
   over the step. For gravity, multiply `masses()` by the acceleration.
   `step_prescribed` accepts end positions for fixed coordinates, for example
   in a tensile test. Prescribed directions have zero stored velocity.
3. Read `nodes()`, `internal_forces()` and `states()`. Positive stress denotes
   tension. For stationary supports the reaction in a fixed direction is
   minus the sum of the applied load and the internal force. Failed bars
   permanently lose force while their mass remains at the nodes.

An element has engineering strain ε = (l − L)/L with current length l.
It assembles equal and opposite forces along the current axis. The
velocity Verlet step reuses the previously assembled force and evaluates
one new force per active bar. Work and storage scale linearly with nodes
plus elements. Two preallocated state buffers allow failed steps to roll
back without a copy of the whole solver. `dt_limit()` is 90% of a conservative
linear elastic stability limit derived from the incident stiffness sums.
Use smaller steps to resolve load reversals, softening and large rotations.
Check convergence with time and spatial refinement.

### Plasticity, fracture and fatigue

* The trial stress E (ε − εp) is returned to the expanding yield surface
  Y + H p whenever its magnitude exceeds that limit. The plastic multiplier
  is the excess divided by E + H. Add its signed value to plastic strain εp
  and its magnitude to cumulative plastic strain p. Tension and compression
  have the same yield and ductile failure law.
* Ductile damage rises from zero to one as L (p − onset) rises from zero
  to the specified opening. Under monotonic loading with perfect plasticity
  and no fatigue, the post-peak work per reference area is Y × opening / 2
  for a single softening element. This length correction does not determine
  where damage will localise across a network.
* Fatigue uses linear damage accumulation on successive monotonic segments
  of the **undamaged** stress. For a segment of range R the cost is
  (R / (2 S))^m / (2 N), where S is reference amplitude, N is the life in
  full cycles at S, and m is the exponent. The first segment starts from
  zero. During each segment only increases in this cost are charged.
  A repeated constant stress does not consume extra cycles. This simple
  reversal model omits rainflow counting and mean-stress corrections.
* The remaining force fraction is (1 − ductile damage) × (1 − fatigue
  damage). A broken bar's last state stays available for inspection.

[Verification tests](../crates/physis-sim/tests/truss.rs) check a standing
wave against the analytic wave speed √(E/ρ), energy and momentum of a free
bar, rigid rotation, unloading and reverse yield, post-peak work at three
lengths, half-cycle damage at three resolutions, gravity, boundary reactions,
failure isolation and invalid inputs.
