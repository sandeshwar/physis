# Physis capability matrix

This inventory describes selected capabilities at revision `85fdff4`. Each
row links to implementation evidence and identifies a boundary of the model.
A passing test covers its stated inputs and observables. It does not establish
accuracy across a whole domain.

The inventory is maintained by hand. Formal ratings under the proposed
[scientific validation guide](scientific-validation.md) remain unassigned.
The [roadmap](scientific-roadmap.md) describes how to expand coverage and
generate the inventory from reviewed evidence records.

## Equations and numerical methods

| Area | Working examples and tests | Scope and next work |
| --- | --- | --- |
| [Equation compiler](equations.md) | [Vector laws](../crates/physis-equations/tests/vector_laws.rs), [coupled rates](../crates/physis-equations/tests/mass_matrix.rs) and [region masks](../crates/physis-equations/tests/region.rs) | First-order evolution on Cartesian 2D and 3D grids with periodic or no-flux boundaries. Extend geometry and boundary conditions. |
| Time integration | [Implicit and explicit splitting](../crates/physis-equations/tests/imex.rs) and [global Newton iteration](../crates/physis-equations/tests/global_newton.rs) | Global Newton couples nonlinear reactions and diffusion. Advection remains explicit and can limit the time step. |
| [Solid heat transfer](solid.md) | [Tetrahedral finite elements](../crates/physis-equations/tests/tetra.rs) | One scalar heat field with uniform material and insulated boundaries. Extend material variation and boundary loads. |
| [Grid exchange](grid-exchange.md) | [Overlapping thermal grids](../crates/physis-equations/tests/overlap.rs) and [3D particle coupling](../crates/physis-mpm/tests/coupling3d.rs) | These exchanges have specific field and transfer rules. A general interaction graph with rollback remains planned. |
| Continuum flow and heat | [Cavity flow](../crates/physis-discir/tests/flow_cavity.rs), [cylinder drag](../crates/physis-discir/tests/cylinder_drag.rs) and [3D heat mode](../crates/physis-discir/tests/heat3d_mode.rs) | Match the benchmark geometry, resolution and flow regime before comparing results. Extend benchmarks to turbulent regimes. |

## Physical models

| Area | Working examples and tests | Scope and next work |
| --- | --- | --- |
| [Rigid contact](contact-solver.md) and [fracture](fracture.md) | [Mesh contact](../crates/physis-sim/tests/contact.rs), [inertia tensors](../crates/physis-sim/tests/contact_tensor.rs) and [fracture](../crates/physis-sim/tests/fracture.rs) | Check penetration and impulse balance for the chosen geometry and step size. Fracture predictions require material calibration. |
| [Structures](truss.md) and [earthquakes](seismic.md) | [Trusses](../crates/physis-sim/tests/truss.rs), [frames](../crates/physis-sim/tests/frame.rs) and [building response](../crates/physis-sim/tests/seismic.rs) | Elastic frame buckling and prescribed ground motion have separate models. Nonlinear building collapse and soil interaction need additional physics. |
| Deformable materials | [Wave propagation](../crates/physis-mpm/tests/wave_speed.rs) and [plastic damage](../crates/physis-mpm/tests/plastic_damage.rs) | Material-point tests exercise specific constitutive laws. Compare damage and failure against independent measurements for each material. |
| [Water and flooding](fluids.md) | [Shallow water](../crates/physis-sim/tests/shallow.rs) and [3D flooding](../crates/physis-sim/tests/flood3d.rs) | Shallow water averages over depth. The 3D flood model uses whole-cell terrain and omits resolved air and surface tension. |
| Gas and reactions | [Compressible flow](../crates/physis-sim/tests/gas.rs), [gas chemistry](../crates/physis-sim/tests/gas_chemistry.rs) and [spatial reactions](../crates/physis-reaction/tests/spatial.rs) | Simplified rate laws require separate checks for each fuel, mixture and temperature range. |
| [Weather](weather-profile.md) | [Clouds and precipitation](../crates/physis-sim/tests/weather.rs) and [frozen water](../crates/physis-sim/tests/weather_frozen.rs) | The moist atmosphere uses a flat lower boundary. Terrain forcing and comparison with observed weather remain open. |
| [Integrated environments](environment.md) | [Coastal scenario](../crates/physis-sim/tests/coast.rs) and [landscape](../crates/physis-sim/tests/landscape.rs) | Trees use a single bending mode. Aircraft use point-mass motion with prescribed forces. Detailed tree mechanics and aircraft attitude dynamics remain open. |
| [Marine motion](marine.md) | [Buoyancy and schooling](../crates/physis-sim/tests/marine.rs) | Fish respond to prescribed flow. Two-way feedback on the water requires further coupling. |
| Electrical and thermal fields | [Electrostatics](../crates/physis-sim/tests/electrostatic.rs) and [electrothermal heating](../crates/physis-sim/tests/electrothermal.rs) | Check the supported conductivity and boundary assumptions before applying the heating model to new devices. |
| Sound, light and electromagnetic waves | [Rigid duct](../crates/physis-sim/tests/acoustics.rs), [ray optics](../crates/physis-sim/tests/optics.rs) and [grid waves](../crates/physis-sim/tests/em.rs) | Ray interface tests cover refraction and reflection. Wave propagation requires separate resolution and dispersion checks. |
| [Gravity and orbits](orbit.md) | [Orbital motion](../crates/physis-sim/tests/orbit.rs) and [solar radiation](../crates/physis-sim/tests/solar.rs) | Newtonian gravity and idealized radiation support orbital examples. Stellar interiors and evolution remain planned. |

## Execution and tools

| Area | Working examples and tests | Scope and next work |
| --- | --- | --- |
| [Parallel execution](parallel.md) | [CPU decomposition](../crates/physis-discir/tests/parallel.rs) and [GPU diffusion](../crates/physis-gpu/tests/diffusion.rs) | Distributed diffusion covers uniform 2D grids. Measure scaling and numerical agreement on the target hardware for each operator. |
| Interfaces and inspection | [JSON output](reference/json.md), [C interface](../bindings/include/physis.h) and [Studio](studio.md) | Offline inspection and local bindings are available. A common simulation session and portable restart format remain planned. |
| [Surrogate models](reference/surrogate.md) | Guarded diffusion and transport examples | Check error and fallback behavior within the documented parameter range before using a surrogate in a coupled run. |

## Reproduce selected checks

Run these commands from the repository root to exercise the tetrahedral heat
and structural frame models independently.

```sh
cargo test --locked --release -p physis-equations --test tetra
cargo test --locked --release -p physis-sim --test frame
```

For a quantitative claim, record the revision, inputs, hardware, precision,
measured errors and comparison criteria using the
[evidence record](scientific-validation.md#evidence-record). See the
[benchmark baselines](benchmarks.md) for existing measurements.
