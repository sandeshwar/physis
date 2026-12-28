# Coastal environment and orbital replay

A 1.6 km synthetic coast ties together a mountain slope, a building, a stand
of trees, weather, an aircraft, a rockfall and an offshore school of fish.
The Sun, Earth and Moon supply a gravity and irradiance reference. A second
run follows all three bodies over a Julian year. Neither run is a forecast.

## Run locally

Use a fresh output path for each CSV and HTML file. The replay builder
requires Python 3.10 or later and the standard library. Open the resulting
HTML in a local browser, choose a view, and press Play or scrub the timeline.

```sh
cargo build --release --locked -p physis-cli
target/release/physis environment --csv coast.csv --profile-run
cargo run --release --locked -p physis-sim --example orbit > orbit.csv
python3 examples/simulation/coast.py coast.csv orbit.csv coast.html
```

The default simulation lasts 16 s. Try `--seconds 20 --wind 14 --quake 5`
for stronger forcing or `--wind 0 --quake 0` to remove the background
wind and ground motion. Buoyancy can still generate wind, and the boulders
are already moving at release. This experiment accepts 1–20 s, −10 to
14 m/s eastward wind, and a synthetic pulse with peak acceleration 0–5 m/s².
Those limits cover the demonstration's flight path and sampling window.
Individual solvers expose their own time controls through Rust.

### Driving the same experiment with site data

* `--terrain elevations.csv` reads 65 rows from south to north. Each
  contains 65 comma-separated elevations in metres from west to east.
  Samples are 25 m apart, starting at (0,0), with mean sea level at zero.
  Use elevations between −1000 and 1500 m. No header or missing samples.
  Resample projected survey data into this local frame before import.
* `--record acceleration.txt` replaces the synthetic pulse with one
  horizontal acceleration in m/s² per line at 100 Hz. Supply 2–2001
  samples, starting at t=0. The record is linearly interpolated and zero
  outside its duration. Remove instrument bias and filter frequencies
  above Nyquist before resampling. Do not combine this flag with `--quake`.
* Both files allow blank lines and comments starting with a hash, and each
  must fit within 1 MB. Inputs change terrain or shaking within the fixed
  layout. Check compatibility before interpreting a result. The building
  is at (545,650), tree bases span (450,880) to (695,985), the school
  starts close to (120,800) at about 4 m depth, and the aircraft starts
  at (100,800,410). Boulders start around (916,798), 6–7 m above ground.
  Keep the offshore patch deep, the town dry and the flight path clear.
  An aircraft impact or a boulder leaving the domain ends the run with
  an error. The terrain does not evolve.

## How the models interact

Coordinates are east, north, up with SI units. The local terrain joins
samples using two triangular facets per square. Elevation queries and
contact use the same triangulation. The side view shows the profile at
northing 800 m. Objects are projected from different northings.

| System | Inputs and numerical model | Limits |
| --- | --- | --- |
| [Sun, Earth and Moon](orbit.md) | Direct Newtonian gravity, point-source radiation, idealized near-circular initial conditions | No measured ephemeris, stellar evolution or relativistic corrections |
| Clouds | Three-dimensional 10³ moist convection with a seeded cloud, warm rain, wind and 65% of initial solar irradiance applied above the box | Flat-bottom atmosphere, fixed solar incidence and no topographic wind feedback |
| [Ground and tower](seismic.md) | Eight elastic storeys, gravity stiffness correction, damping and base acceleration at 100 Hz | No soil model, cracking or collapse |
| Trees | Crown mass on an elastic trunk under horizontal base acceleration, wind drag and damping, advanced by implicit midpoint | One lateral bending mode and small deflections, with a 10% height guard |
| [Boulders](contact-solver.md) | Twelve 2 m radius spheres with friction, spin and restitution on a triangular slope, in the accelerating ground frame | No fragmentation, drag, water entry or interaction with trees and buildings |
| Aircraft | Prescribed lift coefficient and thrust, parabolic drag, sampled 3D wind, RK4 at 20 Hz | Point mass with fixed density, no attitude dynamics or post-stall flight. Surface checks use each short step's chord |
| [Marine life](marine.md) | 48 fish swimming under buoyancy, drag and neighbour steering, in a linear deep-water wave with wind-driven drift | Prescribed flow, no back-reaction or ecological dynamics |

The atmosphere advances at 10 Hz. Its staggered wind field is interpolated
to the plane, tree crowns and offshore sampling point. The ground-relative
tree model subtracts base velocity from the incident wind. The local
gravity for mechanical models is GM/R² at Earth's mean radius. The
weather and fish solvers use their standard near-Earth gravity constants.
Solar forcing is held at its initial value for this short local run.
The separate [3D dam-release solver](fluids.md) resolves vertical water
motion and uses its own boundary conditions.

## Interpreting output

The CLI writes a JSON summary, with optional timing and process memory
on stderr. The contact count includes repeated support resolutions.
It cannot be interpreted as the number of distinct impacts. Horizontal
rock travel measures distance from the release point. Roof displacement
and storey drift peaks are sampled at 100 Hz. The 10 Hz playback can miss
short peaks. Clearance is sampled at playback times.

CSV columns contain time, kind, index within that kind, position, velocity
and a kind-specific measurement. Terrain appears only at t=0. The
measurement is mass in kg for orbiting bodies and rocks, solar irradiance
in W/m² for the plane, ground acceleration in m/s² for the base, drift
ratio for floors, bending stress in Pa for tree crowns and cloud water
mixing ratio in kg/kg for clouds. Unused fields are zero. Cloud cells
below 1e−6 kg/kg are omitted from the replay. Orbital coordinates are
barycentric. The base, tower, trees and rocks follow the ground frame.

## Verification scope

```sh
cargo test --locked --release -p physis-sim --test coast --test landscape --test marine --test orbit --test seismic
cargo test --locked --release -p physis-cli --test environment
```

The tests check level flight, bank acceleration, terrain intersection,
tree equilibrium and free oscillation, orbital energy and momentum,
structural response, water balance, swimming and reversed winds. An
independent tower time-step study is in [the seismic guide](seismic.md).
The validation covers these cases. Predictive use at a real site requires
measured boundary conditions, calibrated parameters, convergence studies
and comparisons against independent observations.
