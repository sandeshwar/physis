# Heat exchange between overlapping grids

Two pieces of material can use different grid spacings. For example, a
thin heater might need small cells to resolve a hot spot while a larger
layer beneath it changes more slowly. The two equation programs can keep
their own grids and time steps. Heat flows only where active cells overlap.
Either domain can use a static [region](equations.md#irregular-domains).
The overlap plan counts intersections between active cells and rejects
empty intersections. Each mean uses that side's active cells. With
`--overlap`, CSV output lists the active cells of each domain. For matching
grids without that flag the CSV lists pairs active on both sides.

## Run a comparison

From the repository root, build the release CLI and run

```sh
cargo build --locked --release -p physis-cli
target/release/physis simulate exchange \
    --left examples/equations/hot_layer.phys --left-grid 12 \
    --right examples/equations/cold_layer.phys --right-grid 19 \
    --overlap --left-capacity 1000 --right-capacity 2000 \
    --conductance 1000 --duration 1 --frames 20 --csv layers.csv
```

Both layers cover the same square metre. The 12 × 12 layer starts at
320 K on average and the 19 × 19 layer at 290 K. Their final means should
be about 304.463 K and 297.769 K. The weighted mean remains 300 K, since
warming the second layer by one degree takes twice as much energy.
The example transfers about 15,537 J per metre of depth to the second layer.

In an [exchange module](../examples/simulation/layers.phys), replace
`grid: 24` with `overlap: true, left_grid: 12, right_grid: 19` to get the same
configuration. A common `--grid` override sets both resolutions. Omit the
individual grid settings to keep the resolutions from the equation files.
Overlap CSV rows store one temperature per cell at its own centre, with
`side` equal to 0 for the left program and 1 for the right. The default
exchange mode still requires matching cells and writes both temperatures
on one row.

## Physical assumptions

- Both programs must evolve a temperature field named `temp` and use
  axis-aligned boxes in the same dimension. The boxes may be offset or
  have unequal extents. They need positive shared area in 2D or volume in
  3D. Touching faces alone transfer no heat in this volumetric model.
  Periodic boundaries apply inside each program. Overlap uses one copy of
  each physical box.
- Each side has a constant heat capacity per volume, in J/(m³ K).
  Conductance per volume is in W/(m³ K). For each pair of intersecting
  cells the heat flow rate is the conductance times the common volume
  times the temperature difference. Each cell's **entire** heat capacity
  determines its temperature change, even with partial coverage.
- Heat lost on the left is added on the right. A negative net transfer
  means heat travelled to the left. The individual programs may also have
  their own sources or sinks. Each cell has one temperature, so a coarse
  cell can redistribute heat among several finer cells. Check spatial
  accuracy by refining each grid independently.
- Each interval applies half the exchange, advances both programs, then
  applies the remaining half. Increase `frames` to resolve interactions
  with the programs' own dynamics. A failed interval leaves both solution
  states unchanged.

## Using the Rust API

With a `HeatExchange` value named `link` and two compiled programs,
construct the plan once and reuse it. The Rust API accepts any names for
the two evolving temperature fields.

```rust
let plan = link.overlap(&left, &right)?;
let mut a = Evolution::new(&left)?;
let mut b = Evolution::new(&right)?;
let mut heat = 0.;
for frame in 1..=20 {
    let end = frame as f64 / 20.;
    heat += plan.advance_to(&mut a, "temp", &mut b, "temp", end)?;
}
```

The [plan](../crates/physis-equations/src/coupling/overlap.rs) sweeps
the two sets of faces along each axis. It stores the one-dimensional
overlaps and visits their Cartesian product during integration. Plan
storage grows with the sum of side lengths in cells. Each sweep costs
linear work in the cell and intersection counts. Matching grids reuse
the original analytic solver.

For unequal grids the solver evaluates the exponential of the linear
heat-transfer operator by uniformization. Each mixing step is a weighted
average of a cell and its neighbours. The weights depend on coverage and
capacity. A Poisson distribution over the number of steps gives the
exponential solution, up to truncation and roundoff. This preserves the
temperature bounds of pure exchange and avoids choosing a preferred
direction for processing the cells. The implementation supports up to
134,217,728 cell intersections and 16,384 sweeps per half interval. For
a very stiff problem that reaches the sweep limit, increase `frames`.
