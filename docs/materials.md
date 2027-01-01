# Materials: versioned records, builtin library and assignments

The `physis-materials` crate owns traceable material data for Physis:
revisioned property records with sources, uncertainties and applicable
ranges, a format-versioned JSON registry, and assignment of named
materials to mesh elements with provenance validation. It is
std-only except for the workspace `physis-core` crate, which it uses to
parse and convert property units; its JSON codec remains hand-rolled.
The decision record is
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
a quadratic model per property (below); most builtin properties have
zero coefficients, meaning temperature independence *inside the stated
range* is a deliberate simplification of this dataset, not a physical
claim. The exceptions are liquid-water and dry-air density, whose
linear and quadratic coefficients are fitted over their stated ranges.

Strength, toughness, friction and bounce are stricter: each value names its own
source, the conditions it holds for and the published range. Where no range was
found, the value is left out, and [the gaps are listed](#missing-values).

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
`temp_coeff_per_k` (`c1`) and `temp_coeff2_per_k2` (`c2`). Two fields are
optional: `source`, when the value has its own source instead of the record's
(`source_of(name)` returns whichever applies), and `temp_range_k`, when the
value is valid in a narrower range than the record.

`validate()` enforces internal consistency and physical admissibility:
nonempty id, revision at least 1, finite and ordered temperature bounds
with `min_temp_k > 0`, finite pressure bounds with
`min_pressure_pa >= 0`, nonempty and uniquely named properties with
finite values, finite nonnegative uncertainties and finite temperature
coefficients, units that parse through `physis-core` and are canonical
SI (call `canonicalize_units()` to convert convertible spellings), and
admissible values at the reference temperature, both range endpoints
and any quadratic turning point: density > 0, specific heat > 0,
thermal conductivity >= 0, viscosity >= 0, elastic moduli > 0, strengths
and fracture toughness > 0 and Poisson ratio strictly between -1 and 0.5. A
property's own temperature range must lie inside the record's. Violations
are `MaterialError::InvalidRecord`.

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
quadratic coefficient lets records model curvature without a format
change. Most builtin properties carry `c1 = c2 = 0` (temperature
independent within their stated range); only liquid-water density and
dry-air density carry nonzero `c1` and `c2`, as described below.
`validate()` checks both coefficients are finite and that the property
stays physically admissible across the full range, including any
interior turning point of the quadratic.

and rejects `T` outside the inclusive `[min_temp_k, max_temp_k]` range
with `MaterialError::OutOfApplicableRange` (`what = "temperature"`,
carrying material, value and bounds); non-finite temperatures are
rejected the same way, and the range is checked before the property
lookup. An unknown property name is `MaterialError::NotFound(name)`. A
property with its own `temp_range_k` is then checked against that range
(`what = "temperature for yield_strength"`, for example).

A calculation that cannot do without a property should call `require(name)` or
`require_at(name, T)`. Their error, `MaterialError::MissingProperty`, names both
the material and the property.

`validate_at(T, P)` applies the same inclusive checks to both
temperature and pressure (`what = "pressure"` for the latter).

Only two builtin density properties carry temperature coefficients,
and tests pin both the coefficients and endpoint accuracy:

- **liquid water density** (`water_liquid`): a minimax relative-error
  quadratic fit to atmospheric-pressure tabulated values over
  273.15–373.15 K, with `c1 = -2.01205945486232e-4 1/K` and
  `c2 = -3.84810350310288e-6 1/K²`. Its maximum relative deviation from
  the reference table is about 0.084% (≤0.84 kg/m³), including at 4 °C
  and at both endpoints (e.g. ≈957.55 kg/m³ at 373.15 K versus ≈958.35).
  A quadratic cannot reproduce the asymmetric 4 °C maximum exactly: the
  fitted turning point lies below 0 °C, but the value error stays within
  the stated 0.084% across the range. The previous linear coefficient
  gave ≈981.4 kg/m³ at 373.15 K (+2.4%).
- **dry air density** (`dry_air`): a minimax relative-error quadratic fit
  to the constant-pressure ideal-gas relation `rho = p/(R_d T)` at
  101325 Pa and `R_d = 287.058 J/(kg K)` over 180–350 K, with
  `c1 = -3.58502454737181e-3 1/K` and `c2 = 1.59088751269915e-5 1/K²`.
  Its maximum relative deviation is about 1.2% (1/T is not quadratic),
  versus ≈14.9% for the old linear coefficient at 180 K. Because
  `property_at` takes no pressure argument, the fit implicitly assumes
  about 101325 Pa.

Every other builtin property is temperature independent within its
range. There is no pressure-dependence model at all beyond range
checking.

## Builtin catalog (21 materials, all 13 classes)

`concrete_c30`, `clay_brick`, `pmma`, `polycarbonate` and `hdpe` are revision 3, the
other 11 records with strength or toughness values are revision 2, and `dry_soil`,
`water_liquid`, `dry_air`, `cfrp_quasi_isotropic` and `epoxy_adhesive` are revision 1. All
validate and are applicable at reference
conditions (293.15 K, 101325 Pa) — tests assert each of these facts.
The original 14 records (through `silicon`) were joined by seven more:
`stainless_steel_304`, `titanium_ti6al4v` and `copper_c110` (metal),
`hdpe`, `polycarbonate` and `epoxy_adhesive` (polymer), and `basalt` (rock) — metals
now appear five times, polymers four times, rock twice, every other class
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
| `epoxy_adhesive` | Epoxy adhesive | Polymer | `linear_elastic_isotropic` | 233 - 323 | 0 - 1e8 |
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
its strong temperature dependence is not modelled by this dataset's
quadratic fit.
Read the `notes` of the specific record (`physis materials show`
prints them) before using any number.

## Strength and toughness

Values are in MPa, and MPa·m^½ for toughness, at 10 to 30 °C unless noted. That
range is a choice of this library for values measured at room temperature. "±" is
half the published range or the stated uncertainty, not a safety margin. `physis
materials show <id>` prints the source of each value.

| Material | Yield | Tensile | Compressive | Bending | Toughness |
| --- | --- | --- | --- | --- | --- |
| `structural_steel` (S355) | 355 ± 60 | 550 ± 80 | | | |
| `aluminium_alloy` (6061-T6) | 276 ± 21 | 310 ± 20 | | | |
| `stainless_steel_304` (annealed) | 230 ± 23 | 580 ± 63 | | | |
| `titanium_ti6al4v` (annealed) | 910 ± 55 | | | | 49 ± 7 |
| `copper_c110` (soft) | | 220 ± 42 | | | |
| `concrete_c30` | | 2.9 ± 0.9 | 38 ± 8 | | ² |
| `clay_brick` | | | 26.5 ± 17.6 | 2.4 ± 0.85 | 0.49 ± 0.16 |
| `granite` | | 10.2 ± 1.6 | 145.5 ± 32 | | 1.5 ± 0.4 |
| `basalt` | | 18.5 ± 7.5 | 280 ± 199 | | 2.6 ± 1.2 |
| `oak_along_grain` | | 95 ± 24 | 46.6 ± 8.4 | 99 ± 15.8 | |
| `alumina_ceramic` | | 267 ± 30 ¹ | 3000 ± 500 | 380 ± 50 ¹ | 3.5 ± 0.5 ¹ |
| `soda_lime_glass` | | | | | 0.75 ± 0.05 |
| `silicon` | | | | | 1.0 ± 0.2 |
| `pmma` | | 75 ± 5 | | | 1.28 ± 0.48 |
| `polycarbonate` | | 65 ± 10 | | | 3.0 ± 0.3 |
| `hdpe` | | 27.5 ± 12.5 | | | ³ |
| `epoxy_adhesive` | | 26.3 ± 4.7 | | | ³ |

¹ Valid up to 773 K, where the source also gives values.
² Concrete has a fracture energy instead, 100 ± 30 J/m²: the energy that a crack
needs per area.
³ A fracture energy as well: 13.5 ± 6.5 kJ/m² for HDPE and 430 ± 20 J/m² for the
adhesive.

The property names are `yield_strength`, `tensile_strength`,
`compressive_strength`, `flexural_strength`, `fracture_toughness` and
`fracture_energy`. For the other materials a crack needs about `K²(1 − ν²)/E` per
area, with toughness `K`, stiffness `E` and Poisson ratio `ν`.

Three cautions. The steel yield strength is the minimum the standard guarantees, so
real steel is usually stronger. Brittle materials have no single tensile
strength: larger pieces, and pieces with deeper scratches, break at lower stress.
The bricks tested for toughness were stronger than those tested for bending, and
the energy that follows, about 16 J/m², is probably on the low side.

`epoxy_adhesive` is one product, Araldite 2015, and stands for a toughened two-part
epoxy. Its strength is that of the adhesive itself: a joint on a dirty or smooth
surface lets go earlier. Its heat values are those of epoxies in general.

### Missing values

| Missing | Why |
| --- | --- |
| Toughness of structural steel, 304 and copper | They yield before they crack, so a valid plane-strain value needs very thick specimens; none was found |
| Toughness of aluminium | Published as a single 29 MPa·m^½ for 6061-T6, without a range |
| Toughness of concrete | It depends on the size of the sample, so the library has the fracture energy |
| Toughness of oak | Published values, about 0.4 MPa·m^½ or 0.3 to 0.6 kJ/m², are for splitting between fibres, not for the along-grain loading of this record. Across the fibres, values were found for teak and spruce (18 and 32 kJ/m²: twice the work per crack face in Jeronimidis, Leiden Botanical Series 3, 253, 1976), but not for oak. A scene can assume one of them |
| Thermal expansion of the adhesive | Only a single value for epoxies in general was found |
| Strength of glass and silicon | Set by surface flaws. Two faces of the same float glass can differ by a factor of two; use the toughness with a flaw size |
| Yield strength of copper | 69 MPa when soft and 255 MPa when half hard, and the record does not fix which |
| Tensile strength of titanium | Two sources both give 1000 MPa, without a range |
| Tensile strength of brick | Only bending strength was found |
| Everything for the carbon-fibre laminate | Depends on fibre, resin and layup, which the record does not fix |
| Everything for dry soil | The record holds thermal properties only |

## Friction and bounce

These belong to two materials, so they are in `pairs::PairLibrary` and not in a
material record. `require(a, b, property)` accepts the materials in either order
and returns `MissingProperty` naming both when the value is not there.
Restitution is the rebound speed divided by the impact speed. It falls with
speed, so each value states the speeds tested, and `restitution_at` refuses
others.

| Pair | At rest | Sliding | Restitution |
| --- | --- | --- | --- |
| steel, steel | 0.65 ± 0.15 | 0.52 ± 0.10 | 0.62 ± 0.06 at 1.4 to 4.8 m/s |
| oak, steel | 0.4 ± 0.2 | | |
| oak, oak | 0.58 ± 0.04 | 0.40 ± 0.08 | |
| oak, granite | 0.3 ± 0.1 | | |
| steel, concrete | 0.635 ± 0.065 | | |
| aluminium, aluminium | 1.2 ± 0.15 | | |
| glass, glass | 0.95 ± 0.05 | | |
| glass, steel | 0.6 ± 0.1 | | 0.70 ± 0.02 at 3.2 to 4.4 m/s |
| glass, granite | | | 0.945 ± 0.03 at 1.74 to 2.43 m/s |
| PMMA, steel | 0.45 ± 0.05 | | |
| alumina, alumina | | 0.40 ± 0.05 | |

Friction values are for clean, dry surfaces. Oil, dust, paint or rust changes them
by more than the spread. Bounce was measured with small balls; other shapes and
sizes will differ. Values published as one number without a range, such as
aluminium on steel (0.61), are left out.

The [building blocks](blocks.md) read these values. The contact solver itself still
takes its coefficients from the caller. Pairs have no JSON format.

### Sources

- Steel: [ArcelorMittal, S355](https://constructalia.arcelormittal.com/en/steel-grades/s355)
- Aluminium: [6061-T6 data sheet](https://www.aerospacemetals.com/wp-content/uploads/2023/06/Aluminum-6061-T6-6061-T651.pdf)
  and [Hibbeler's table](https://sokocalo.engr.ucdavis.edu/~jeremic/Classes/ENG104/MofM_material_properties.pdf)
- 304, titanium and plastics: MakeItFrom ([304](https://www.makeitfrom.com/material-properties/Annealed-304-Stainless-Steel),
  [Ti-6Al-4V](https://www.makeitfrom.com/material-properties/Annealed-Grade-5-Titanium),
  [PMMA](https://www.makeitfrom.com/material-properties/Polymethylmethacrylate-PMMA-Acrylic)),
  [Lewis 1976](https://store.astm.org/stp28655s.html) and
  [Professional Plastics](https://www.professionalplastics.com/professionalplastics/content/downloads/MechanicalPropertiesofPlastics.pdf)
- Copper: [Aurubis C11000](https://aurubis.com/dam/jcr:ec116d17-1541-419a-a897-ad31b4fa6c93/c11000-cu-etp-us.pdf)
- Concrete: [EN 1992-1-1 values](https://cdn.eurocodeapplied.com/design/en1992/concrete-design-properties)
- Brick: [weak brick](https://link.springer.com/article/10.1617/s11527-020-01493-w),
  [strong brick](https://pmc.ncbi.nlm.nih.gov/articles/PMC8585325/)
- Oak: USDA Wood Handbook, FPL-GTR-190, chapter 5
- Granite: [strength, G603](https://adgeo.copernicus.org/articles/62/11/2023/),
  [strength, Malaysia](https://www.ukm.my/jsm/english_journals/vol41num2_2012/vol41num2_2012pg193-198.html),
  [toughness](https://doi.org/10.1007/s00024-006-0064-8)
- Basalt: [toughness](https://oro.open.ac.uk/5495); strengths from a compilation of
  Hanford basalt tests citing Schultz (1993, 1995)
- Alumina: [NIST data summary](https://srdata.nist.gov/CeramicDataPortal/Pds/Scdaos)
- Glass toughness: [Quinn and Swab](https://www.researchgate.net/publication/317141188_Fracture_toughness_of_glasses_as_measured_by_the_SCF_and_SEPB_methods),
  read from a search extract, not the full paper
- Silicon toughness: [NASA](https://ntrs.nasa.gov/citations/19800047921),
  [IEEJ](https://www.jstage.jst.go.jp/article/ieejsmas/125/7/125_7_307/_article)
- Friction: [Engineering ToolBox](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html),
  [Wikipedia](https://en.wikipedia.org/wiki/Friction),
  [steel on concrete](https://ascelibrary.com/doi/10.1061/%28ASCE%290733-9445%281985%29111%3A3%28505%29)
- Bounce: [on mild steel](https://iopscience.iop.org/article/10.1088/1742-6596/2730/1/012008),
  [glass on granite](https://pmc.ncbi.nlm.nih.gov/articles/PMC7079616/)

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
pre-quadratic v1 files still parse with identical values. A property's
`source` and `temp_range_k` (`[min, max]`) are optional as well and are
written, before `temp_coeff2_per_k2`, only when set. Versions of Physis
before these keys existed reject files that contain them. `from_json`
tolerates whitespace between tokens and object keys in any order, but
rejects unknown, missing or duplicate keys (the three optional keys above
may be missing), malformed or
non-finite numbers, trailing characters and unknown classes
(`InvalidRecord`), and any `format_version` other than 1
(`MaterialError::UnsupportedFormat(v)`, tested with 99). Parsed records
go through `new`, which canonicalizes property units into coherent SI
and then validates every record and rejects duplicate ids. Round-trip
(including the omitted-coefficient form), non-SI unit conversion,
escape and by-class tests cover this in `registry.rs`.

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

## CLI: `physis materials list|show|pair`

```sh
cargo run --locked -p physis-cli -- materials list
cargo run --locked -p physis-cli -- materials show structural_steel
cargo run --locked -p physis-cli -- materials show water_liquid --temperature 373
cargo run --locked -p physis-cli -- materials pair structural_steel oak_along_grain
```

`list` prints one line per builtin material — id, name, class,
revision — sorted by id. `show` prints the full record (id, name,
class, revision, source, temperature/pressure ranges, constitutive
label, notes) and its properties with units; with `--temperature K`,
each property is evaluated through `property_at`; one that is valid only in a
narrower range is printed as `not known`, with that range. Values with their own
source also print spread, valid range and source. `pair` prints friction and
bounce for two materials and writes `missing` for each value the library does not
have. Unknown ids and
out-of-range temperatures exit with status 2 and an error naming the
material, before anything is printed (tested in
`crates/physis-cli/tests/mesh_materials_cli.rs`, including that
10000 K is outside every builtin range).

Note the asymmetry the CLI inherits from the model: `show
--temperature` evaluates the quadratic temperature model, but there is
no pressure argument, because the registry has no pressure-dependence model —
pressure appears only as an applicable-range check (`validate_at`).

## Errors

`MaterialError` cases: `NotFound(name)` (unknown property or material
id), `MissingProperty { material, property }` (a needed value that a
material or pair does not have), `OutOfApplicableRange { material, what, value, min, max }`
(temperature, pressure or impact speed outside the inclusive range), `InvalidRecord(s)`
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

Unit tests plus doctests live in `materials.rs`, `pairs.rs`, `registry.rs` and
`assignment.rs`: a spread and source for every value, the exact list of missing
strengths and toughnesses, class coverage over all 21 builtin records,
validation, the quadratic temperature model (with the linear special
case at its two modelled properties), range inclusivity, JSON
round-trip/rejection including pre-quadratic files, revision bumping
and assignment/cover provenance.
