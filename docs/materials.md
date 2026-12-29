# Materials: versioned records, builtin library and assignments

The `physis-materials` crate owns traceable material data for Physis:
revisioned property records with sources, uncertainties and applicable
ranges, a format-versioned JSON registry, and assignment of named
materials to mesh elements with provenance validation. It is
dependency-free (standard library only, including its hand-rolled JSON
codec). The decision record is
[ADR 0016](adr/0016-mesh-materials-crates.md).

## Honest limits first

The builtin values are **handbook nominal values with typical-range
uncertainties, not certified design data**. Each record's `source`
names the kind of reference the values were taken from (handbook or
textbook, e.g. Callister and Rethwisch typical values, EN 1992 for
C30 concrete, USDA Wood Handbook for oak), and each property's
`uncertainty` is a typical spread across grades, compositions and
sources — explicitly *not* a standard uncertainty of a single
measurement, and not fabricated precision. Temperature dependence is
a quadratic model per property (below); for nearly every builtin
property both coefficients are zero, meaning temperature independence
*inside the stated range* is a deliberate simplification of this
dataset, not a physical claim.

## Record schema

A `MaterialRecord` carries:

| Field | Meaning |
| --- | --- |
| `id` | Stable machine-readable id, e.g. `structural_steel` (nonempty ignoring surrounding whitespace) |
| `name` | Human-readable display name |
| `class` | One of 13 `MaterialClass` values (below) |
| `revision` | Record revision, at least 1; bumped when values change (see registry semantics) |
| `source` | Reference kind the values come from, naming that they are typical handbook values |
| `properties` | List of `Property` values, each nominal at `REFERENCE_TEMP_K` (see below) |
| `min_temp_k` / `max_temp_k` | Inclusive applicable temperature range in kelvin |
| `min_pressure_pa` / `max_pressure_pa` | Inclusive applicable pressure range in pascals (for solids, wide hydrostatic bounds, not strength limits) |
| `constitutive` | Constitutive-model label, e.g. `linear_elastic_isotropic`, `thermal_only`, `incompressible_newtonian` |
| `notes` | Free-form scope limits and modelling assumptions not captured numerically — anisotropy caveats, moisture dependence, what the numbers do *not* represent |

A `Property` is `name` (e.g. `density`, `youngs_modulus`), nominal
`value` at the reference temperature, `unit` string (e.g. `kg/m^3`,
`Pa`, `W/(m*K)`, `-` for dimensionless), typical absolute `uncertainty`
in the same unit, and the temperature-model coefficients
`temp_coeff_per_k` (`c1`) and `temp_coeff2_per_k2` (`c2`).

`validate()` enforces internal consistency: nonempty id, revision at
least 1, finite and ordered temperature/pressure ranges, finite
property values, finite nonnegative uncertainties, finite temperature
coefficients. Violations are `MaterialError::InvalidRecord`.

The 13 classes are `metal`, `concrete`, `masonry`, `wood`, `soil`,
`rock`, `liquid`, `gas`, `glass`, `ceramic`, `polymer`, `composite` and
`semiconductor` (lowercase labels via `as_str`/`from_label`; unknown
labels — including capitalised ones — parse to `None`).

## Temperature model

All property values are nominal at `REFERENCE_TEMP_K = 293.15 K`
(20 degC). `property_at(name, T)` applies the quadratic model

```text
value(T) = value * (1 + c1 * (T - REFERENCE_TEMP_K) + c2 * (T - REFERENCE_TEMP_K)^2)
```

with `c1 = temp_coeff_per_k` and `c2 = temp_coeff2_per_k2`. The
quadratic coefficient exists so individual records can model curvature
without a format change; **every builtin property currently carries
`c2 = 0`**, so builtin records follow the previous linear model
exactly, and only the two properties below carry a nonzero `c1`.
`validate()` checks both coefficients are finite.

and rejects `T` outside the inclusive `[min_temp_k, max_temp_k]` range
with `MaterialError::OutOfApplicableRange` (`what = "temperature"`,
carrying material, value and bounds); non-finite temperatures are
rejected the same way, and the range is checked before the property
lookup. An unknown property name is `MaterialError::NotFound(name)`.
`validate_at(T, P)` applies the same inclusive checks to both
temperature and pressure (`what = "pressure"` for the latter).

Only two builtin properties carry a nonzero coefficient, and tests pin
both exactly:

- liquid water density: `-2.1e-4` per K (checked at 373 K against the
  formula recomputed from the record fields);
- dry air density: `-1/293.15` per K, the constant-pressure ideal-gas
  approximation — note `property_at` takes no pressure argument, so
  this coefficient implicitly assumes roughly constant pressure.

Every other builtin property is temperature independent within its
range. That is the honest extent of the T-dependence in this dataset:
a linear coefficient per property (mostly zero) plus a quadratic
coefficient that is zero for every builtin property. There is no
pressure dependence model at all beyond range checking.

## Builtin catalog (20 materials, all 13 classes)

All records are revision 1, validate, and are applicable at reference
conditions (293.15 K, 101325 Pa) — tests assert each of these facts.
The original 14 records (through `silicon`) were joined by six more:
`stainless_steel_304`, `titanium_ti6al4v` and `copper_c110` (metal),
`hdpe` and `polycarbonate` (polymer), and `basalt` (rock) — metals now
appear five times, polymers three times, rock twice, every other class
once.

| Id | Name | Class | Constitutive | T range (K) | P range (Pa) |
| --- | --- | --- | --- | --- | --- |
| `structural_steel` | Structural steel | Metal | `linear_elastic_isotropic` | 200 - 800 | 0 - 1e9 |
| `aluminium_alloy` | Aluminium alloy | Metal | `linear_elastic_isotropic` | 200 - 600 | 0 - 5e8 |
| `concrete_c30` | Concrete C30 | Concrete | `linear_elastic_isotropic` | 233 - 600 | 0 - 1e8 |
| `clay_brick` | Fired clay brick | Masonry | `linear_elastic_isotropic` | 233 - 1000 | 0 - 1e8 |
| `oak_along_grain` | Oak along grain | Wood | `orthotropic_linear_elastic` | 233 - 450 | 0 - 1e8 |
| `dry_soil` | Dry soil | Soil | `thermal_only` | 253 - 400 | 0 - 1e7 |
| `granite` | Granite | Rock | `linear_elastic_isotropic` | 233 - 800 | 0 - 5e8 |
| `water_liquid` | Liquid water | Liquid | `incompressible_newtonian` | 273.15 - 373.15 | 1000 - 1e8 |
| `dry_air` | Dry air | Gas | `ideal_gas_newtonian` | 180 - 350 | 100 - 1e7 |
| `soda_lime_glass` | Soda-lime glass | Glass | `linear_elastic_isotropic` | 233 - 750 | 0 - 1e8 |
| `alumina_ceramic` | Alumina ceramic | Ceramic | `linear_elastic_isotropic` | 200 - 1200 | 0 - 1e9 |
| `pmma` | PMMA acrylic | Polymer | `linear_elastic_isotropic` | 233 - 380 | 0 - 1e8 |
| `cfrp_quasi_isotropic` | CFRP quasi-isotropic laminate | Composite | `quasi_isotropic_linear_elastic` | 233 - 450 | 0 - 5e8 |
| `silicon` | Silicon | Semiconductor | `linear_elastic_isotropic` | 200 - 600 | 0 - 1e9 |
| `stainless_steel_304` | Stainless steel 304 | Metal | `linear_elastic_isotropic` | 200 - 800 | 0 - 1e9 |
| `titanium_ti6al4v` | Titanium Ti-6Al-4V | Metal | `linear_elastic_isotropic` | 200 - 750 | 0 - 8e8 |
| `copper_c110` | Copper C110 | Metal | `linear_elastic_isotropic` | 200 - 600 | 0 - 5e8 |
| `hdpe` | HDPE | Polymer | `linear_elastic_isotropic` | 233 - 350 | 0 - 1e8 |
| `polycarbonate` | Polycarbonate | Polymer | `linear_elastic_isotropic` | 233 - 390 | 0 - 1e8 |
| `basalt` | Basalt | Rock | `linear_elastic_isotropic` | 233 - 800 | 0 - 5e8 |

Representative values (nominal at 293.15 K): structural steel density
7850 kg/m^3, Young's modulus 200 GPa, Poisson ratio 0.30, thermal
conductivity 50 W/(m*K), specific heat 490 J/(kg*K), thermal expansion
12e-6 1/K. The records' `notes` carry the caveats that matter:
oak values are along-grain only (strong anisotropy and moisture
dependence not represented); dry soil claims thermal properties only;
concrete is uncracked/pre-cracking only; granite is intact-specimen
values, not a jointed rock mass; PMMA is short-term stiffness (it
creeps, and softens near its ~378 K glass transition, hence the
380 K bound); CFRP values are laminate-averaged in-plane only;
silicon stiffness is orientation dependent (roughly 130-188 GPa) with
170 GPa nominal; water viscosity is deliberately not asserted because
its strong temperature dependence does not fit the linear model.
Read the `notes` of the specific record (`physis materials show`
prints them) before using any number.

## Registry: format v1 JSON and revision semantics

`MaterialLibrary` is a validated, id-sorted, duplicate-free collection
of records (`new` validates every record, sorts by id, and rejects a
duplicate id with `MaterialError::DuplicateId`). `REGISTRY_FORMAT_VERSION
= 1`. `to_json` writes one compact object with keys in a fixed order:

```text
{"format_version":1,"materials":[{"id":"...","name":"...","class":"metal","revision":1,"source":"...","properties":[{"name":"density","value":7850,"unit":"kg/m^3","uncertainty":50,"temp_coeff_per_k":0,"temp_coeff2_per_k2":0}],"min_temp_k":200,"max_temp_k":800,"min_pressure_pa":0,"max_pressure_pa":1000000000,"constitutive":"...","notes":"..."}]}
```

Floats use Rust's shortest-round-trip Display representation; strings
escape quote, backslash, newline, carriage return and tab by name and
any other control character as `\uXXXX`. The writer always emits
`temp_coeff2_per_k2`. **Backward compatibility:** the format version
stays 1 — `from_json` accepts a property object that omits
`temp_coeff2_per_k2` (as registries written before the quadratic
coefficient existed do) and treats the missing coefficient as zero, so
pre-quadratic v1 files still parse with identical values. `from_json`
tolerates whitespace between tokens and object keys in any order, but
rejects unknown, missing or duplicate keys (the omitted
`temp_coeff2_per_k2` above is the one exception), malformed or
non-finite numbers, trailing characters and unknown classes
(`InvalidRecord`), and any `format_version` other than 1
(`MaterialError::UnsupportedFormat(v)`, tested with 99). Parsed records
go through `new`, so validation and duplicate-id checks apply on the
way in. Round-trip (including the omitted-coefficient form), escape
and by-class tests cover this in `registry.rs`.

**Revision bump semantics.** A record's `revision` identifies the
version of its *values*. `bump_revision(id)` increments it (checked
addition; overflow is `InvalidRecord`, unknown id is `NotFound`) and
returns the new revision. Bumping is the mechanism by which a changed
value set becomes a new version — and it deliberately invalidates
existing assignments (next section): there is no silent adoption of
new values by old pins. `format_version` (the JSON schema version) and
record `revision` (the data version) are different counters; only the
former gates parsing.

The hand-rolled codec is deliberate and consistent with the runtime
checkpoint codec (ADR 0015): the workspace carries no serde/JSON
dependency, and this schema is small and fixed. See ADR 0016.

## Assignment provenance validation

A `MaterialAssignment` pins one material id, at one record revision,
to a nonempty set of element ids. `validate_assignment` checks, in
order: nonempty element list; the material exists in the library
(`NotFound` propagates); the assignment revision equals the library
record revision (a mismatch is an *outdated/stale* assignment —
rejected, with both revisions in the message); every element id is
in range for the mesh; and no element id repeats. All but the
`NotFound` case are `InvalidRecord`.

`assignments_cover` additionally requires the set to cover every
element exactly once: an element assigned twice is an *overlap*, an
element assigned never is *uncovered*, both reported with counts
(including the trivially exact zero-elements/zero-assignments cover).
The test in `assignment.rs` pins the lifecycle: assign steel to
elements 0 and 2 of 3 (valid), bump the steel record's revision, the
old assignment is now rejected as outdated, and a refreshed assignment
at the new revision validates again. That is the provenance contract:
an assignment is only valid against the exact library revision it was
made with.

## CLI: `physis materials list|show`

```sh
cargo run --locked -p physis-cli -- materials list
cargo run --locked -p physis-cli -- materials show structural_steel
cargo run --locked -p physis-cli -- materials show water_liquid --temperature 373
```

`list` prints one line per builtin material — id, name, class,
revision — sorted by id. `show` prints the full record (id, name,
class, revision, source, temperature/pressure ranges, constitutive
label, notes) and its properties with units; with `--temperature K`,
each property is evaluated through `property_at`. Unknown ids and
out-of-range temperatures exit with status 2 and an error naming the
material, before anything is printed (tested in
`crates/physis-cli/tests/mesh_materials_cli.rs`, including that
10000 K is outside every builtin range).

Note the asymmetry the CLI inherits from the model: `show
--temperature` evaluates the linear model, but there is no pressure
argument, because the registry has no pressure-dependence model —
pressure appears only as an applicable-range check (`validate_at`).

## Errors

`MaterialError` cases: `NotFound(name)` (unknown property or material
id), `OutOfApplicableRange { material, what, value, min, max }`
(temperature/pressure outside the inclusive range), `InvalidRecord(s)`
(internally inconsistent record, malformed registry JSON, stale or
non-covering assignment), `DuplicateId(id)` (registry construction),
and `UnsupportedFormat(version)` (registry JSON with
`format_version != 1`).

## Reproduce

```sh
cargo test --locked -p physis-materials
cargo test --locked -p physis-cli --test mesh_materials_cli
cargo run --locked -p physis-cli -- materials list
cargo run --locked -p physis-cli -- materials show structural_steel
```

Unit tests plus doctests live in `materials.rs`, `registry.rs` and
`assignment.rs`: class coverage over all 20 builtin records,
validation, the quadratic temperature model (with the linear special
case at its two modelled properties), range inclusivity, JSON
round-trip/rejection including pre-quadratic files, revision bumping
and assignment/cover provenance.

