# Gravity, orbits and starlight

[Run the Sun, Earth and Moon example](../crates/physis-sim/examples/orbit.rs)
for one Julian year and write a table of positions, velocities, radiation
and energy error every six hours.

```sh
cargo run --release --locked -p physis-sim --example orbit > orbit.csv
cargo test --release --locked -p physis-sim --test orbit
```

The solar example starts with two approximately circular orbits. Earth
and the Moon orbit their common centre of mass, which orbits the Sun. All
three bodies accelerate. The initial Earth–Moon distance is 384,400 km and
the lunar plane tilts 5.145° from the solar orbit. The initial positions are
idealized. There is no calendar epoch or measured ephemeris.

## Reading the results

- Positions are metres from the system barycentre. Subtract Earth's position
  from the Moon's to see the lunar orbit.
- Initial solar irradiance at Earth is about 1361 W/m². The corresponding
  equilibrium temperature is about 255 K with a Bond albedo of 0.30.
  Temperature here expresses radiative balance for a planet without an
  atmosphere. Surface temperatures depend on weather, greenhouse gases,
  thermal inertia and local solar angle.
- The Sun's intrinsic luminosity of 3.828 × 10²⁶ W and radius of 695,700 km
  give an effective temperature of approximately 5772 K. The example assigns
  zero intrinsic luminosity to Earth and the Moon. Their `effective_K` column
  is therefore zero. Use `equilibrium_K` for the effect of sunlight.
- The relative mechanical energy change should remain small between impacts.
  A small drift alone does not guarantee accurate orbital phase. Repeat a run
  with half the timestep to check positions at the same physical times.

## Constructing a system

Use SI units with the `physis_sim::orbit` module. Choose positive masses and
radii. The initial state below puts a planet one astronomical unit from a
star, with a circular relative velocity. Both objects move in the simulation.

```rust
use physis_sim::orbit::{AU, Body, DAY, G, System};

let mut star = Body::new("Star", 1.99e30, 7e8, [0.; 3], [0.; 3]);
star.set_effective_temperature(5800.).unwrap();
let mut planet = Body::new("Planet", 6e24, 6.4e6, [AU, 0., 0.], [0.; 3]);
planet.velocity[1] = (G * (star.mass + planet.mass) / AU).sqrt();
planet.albedo = 0.3;
let mut system = System::new(vec![star, planet]).unwrap();
system.step(DAY).unwrap();
let gravity = system.bodies()[1].surface_gravity().unwrap();
let sunlight = system.flux(1).unwrap();
let balance = system.equilibrium_temperature(1).unwrap();
let totals = system.diagnostics();
```

Irradiance sums `L / (4πr²)` from every other body. Equilibrium temperature
is `((1 - albedo) * irradiance / (4σ))^(1/4)`, assuming uniform redistribution
and unit thermal emissivity. Luminosity and intrinsic effective temperature
obey `L = 4πR²σT⁴`. Radiation is instantaneous and unshadowed. This version
omits eclipses, stellar evolution, radiation pressure and atmospheric transfer.
The surface gravity estimate uses `GM/R²` and excludes rotation.

## Dynamics and limits

Gravity is Newtonian with no force softening. Direct pair evaluation costs
O(N²) per substep and uses O(N) scratch storage for N bodies. This suits
small planetary systems. Momentum and angular momentum diagnostics include
all bodies. Angular momentum includes the intrinsic spin vector in kg m²/s.

Smooth trajectories use Yoshida's fourth-order symplectic composition of
leapfrog steps. The symplectic property applies at a fixed timestep. To
resolve fast pairs the solver limits each substep to 10% of the smaller of
the separation crossing time and the inverse angular frequency of a circular
orbit. Within twice the sum of two radii it uses a 1% limit for that pair
and switches the entire system to second-order leapfrog. The solver rejects
an unsafe high-order drift, a nonfinite state or a request for more than
100,000 substeps. A rejected step leaves the published state unchanged.

Close encounters check the first swept contact along each linear drift.
Touching spheres merge inelastically. The new body retains the combined
mass, volume, luminosity and linear momentum. Orbital angular momentum
about its centre is added to the spin. Albedo is mass weighted. Initially
overlapping bodies also merge. Equal-time contacts use deterministic pair
order. The resulting name joins both names with `+`, and later indices can
shift. Mergers omit fragments, tidal disruption and shock heating. The
energy diagnostic includes point-pair potential, translational kinetic
energy and uniform-sphere rotation. It excludes self-binding and thermal
energy, so the mechanical total can jump at a merger.

[Tests](../crates/physis-sim/tests/orbit.rs) check Kepler's period for an
inclined eccentric binary, fourth-order convergence, energy and angular
momentum over 100 circular orbits, off-centre mergers, near misses,
multiple luminous sources, thermal balance and rollback. The model omits
relativistic corrections and non-spherical gravitational moments.
