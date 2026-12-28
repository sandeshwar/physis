# Earthquake response of a building

Physis computes the sideways motion of rigid floors joined by flexible
storeys. One horizontal ground acceleration drives the entire foundation.
Use this model to study resonance, relative floor movement and damping.
A [3D frame analysis](truss.md#frame-bending-and-buckling) instead resolves
individual member forces in a static structure.

## Reproduce the eight-storey example

```sh
cargo run --release -p physis-sim --example earthquake -- \
    --storeys 8 --peak 3 --frequency 1.5 > building.csv
cargo test -p physis-sim --test seismic --example earthquake
```

The default excitation is a synthetic Ricker pulse with a peak acceleration
of 3 m/s² and dominant frequency of 1.5 Hz. It is the second derivative of
a Gaussian displacement. Each floor has a mass of 100,000 kg. Each storey
has a height of 3.2 m and lateral stiffness of 120 MN/m. The example uses
gravity of 9.81 m/s² and 5% damping. The fundamental period is 0.990477 s.

| Maximum step setting | Actual step | Peak roof travel | Peak storey drift | Peak base shear |
| ---: | ---: | ---: | ---: | ---: |
| 2 ms | 1.4286 ms | 106.311 mm | 0.575651% | 2204.49 kN |
| 0.715 ms | 0.7143 ms | 106.313 mm | 0.575652% | 2204.48 kN |
| 0.358 ms | 0.3571 ms | 106.313 mm | 0.575651% | 2204.48 kN |

Roof travel is displacement relative to the ground. Storey drift is the
difference in movement between consecutive floors divided by the storey
height. A 0.576% drift over 3.2 m corresponds to about 18.4 mm of relative
motion. The base shear is the force of the foundation on the building,
equal to the sum of floor mass times absolute horizontal acceleration.
The CSV includes these values at every step, the one-based storey ID
with the largest absolute drift, roof absolute acceleration and energies.

## Supply a measured motion

```sh
cargo run --release -p physis-sim --example earthquake -- \
    --record east.txt --sample-dt 0.01 --step 0.001 --tail 8 \
    --storeys 5 --height 3.2 --mass 95000 --stiffness 110000000 \
    --damping 0.04 --gravity 9.81 > east-response.csv
```

Provide at least two evenly spaced samples of one horizontal acceleration
in m/s², one number per line. Blank lines and text following a `#` are
ignored. Use records with known units, baseline correction and a suitable
sample rate. Multiply values supplied in g by 9.80665 to convert to m/s².
The first sample is at zero seconds. The record uses linear interpolation
between samples and zero excitation outside the interval. The example
subdivides each sample interval to satisfy `--step` and resolve the fastest
elastic mode. `--tail` adds seconds of free vibration after the record.

## Solver

Supply `physis_sim::seismic::Building::new` with a bottom-to-top slice of
`Storey` values. Mass, height and stiffness can vary by storey. A storey
with stiffness k, height h and tributary gravity load P has effective
stiffness k − P/h. P includes the current floor and all floors above it.
The model rejects loss of positive lateral stiffness. For the resulting
mass and stiffness matrices M and K, the relative displacement u satisfies

```text
M u'' + C u' + K u = −M 1 a_ground
C = α M + β K
```

The Rayleigh coefficients fit the specified damping fraction at modes
1 and min(3, floor count). Other modes generally have different damping.
The solver obtains frequencies by bisection on the tridiagonal Sturm count.
Create a `Record` from samples or `Record::ricker`. Initialize the building
at rest with `set_ground_acceleration(record.acceleration(0.))`, then
call `step(dt, record.acceleration(t + dt))`. The returned floor
accelerations are relative to the base. Add the current ground acceleration
to recover absolute values.

The Newmark average-acceleration scheme uses β = 1/4 and γ = 1/2. A
midpoint-velocity formulation avoids differences of nearly equal positions.
A cached tridiagonal factorization and reusable buffers keep stepping cost
and storage linear in the number of floors. Failed steps retain the last
valid state. The work of the equivalent excitation balances relative
kinetic energy, gravity-adjusted spring energy and energy dissipated by
damping, with forcing and dissipation evaluated at the midpoint.

[Reference tests](../crates/physis-sim/tests/seismic.rs) compare natural
periods with the uniform building formula, the two-floor response with
modal superposition and the damped one-floor response with its exact
solution under constant acceleration. Halving the step reduces the latter
displacement error by approximately four. Further checks cover gravity
instability, variable steps, energy balance, force balance and invalid
inputs.

These checks verify the numerical model. Its one horizontal degree of
freedom per floor excludes twisting, soil interaction, vertical excitation,
yielding, fracture and collapse. A synthetic pulse does not establish the
hazard at a site. Use measured properties, appropriate ground motions and
independent engineering review for real structures.
