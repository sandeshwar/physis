# Evidence registry (Wave 1, Phase 0)

The evidence registry is the machine-readable companion to the
hand-maintained [capability matrix](../capability-matrix.md), at revision
`2026-12-29-review` (the 2026-12-29 evidence audit at HEAD `fc22a10` plus
the working-tree review fixes). Wave 1 (Phase 0, scientific foundations)
needs every existing solver to have a reproducible example, an owner, a mathematical
formulation, limitations, linked tests and an assessed evidence level —
see [Phase 0](../scientific-roadmap.md#phase-0--scientific-foundations-and-engineering-reliability)
in the roadmap. This directory is that record, split into one slice JSON
file per workstream so parallel work does not collide, plus a merged
registry generated from the slices.

The registry records *where the evidence is and what level was assessed*.
It does not by itself prove accuracy (see [Honest limits](#honest-limits)).

Wave-1 integration status: the Wave-1 entries were independently reviewed
([equations](../reviews/wave1-equations.md),
[physical](../reviews/wave1-physical.md),
[execution/engineering/CI](../reviews/wave1-execution-engineering.md))
and corrected where overstated (notably EQ-04 raised to bounded E2;
EQ-05 cylinder/Clever & Busse subclaims downgraded from E3). Constants:
production `g` has been migrated from `9.81` to the defined `9.80665`
(CONST-01) with dependent test/doc outputs re-pinned. Freshness gate:
`scripts/check-evidence.py --check-registry` regenerates the merged
registry in memory and fails if `docs/evidence-registry.json` is
missing or stale. There is no CI workflow in the tree (a draft was
removed before push — the push token lacked the `workflow` scope), so
run the freshness check locally; do not claim CI gating.

**Review status (2026-12-29).** Every entry now carries `review_status`.
Exactly 27 entries are `independent`: the Wave-1 reviewed set
EQ-01…EQ-05, PM-01…PM-12, EX-01…EX-03 and EN-01…EN-07. The other 64
entries are `provisional`: owner-assessed from their linked tests but
not independently reviewed. The eight constants are a separately
owner-audited slice and are not counted in the 92 entries or the
review-status totals. All slices must share the current audit revision
(`2026-12-29-review`); the checker errors on a mismatch and the merged
registry takes its revision from the slices.

## File layout

| File | Slice | Contents | ID prefix |
| --- | --- | --- | --- |
| `docs/evidence/equations.json` | `equations` | Equation compiler and numerical-method entries | `EQ-` |
| `docs/evidence/physical.json` | `physical` | Physical-model entries | `PM-` |
| `docs/evidence/execution.json` | `execution` | Execution/tool entries | `EX-` |
| `docs/evidence/engineering.json` | `engineering` | Engineering entries | `EN-` |
| `docs/evidence/constants.json` | `constants` | Physical constants | `CONST-` |
| `docs/evidence-registry.json` | — | Generated merge of all slices; do not edit by hand | — |
| `docs/evidence/README.md` | — | This file | — |
| `scripts/check-evidence.py` | — | Validator and registry writer (stdlib only) | — |

## Schema

Every slice file is a JSON object with `slice` (must equal the file name)
and `revision` (currently `2026-12-29-review`, shared by all slices), plus
`entries` (or `constants`).

### Entries (`equations`, `physical`, `execution`, `engineering`)

| Field | Meaning |
| --- | --- |
| `id` | Unique across all slices, e.g. `EQ-001`. Prefix must match the slice (table above). Never reuse an existing ID. |
| `area` | Area label, aligned with the `Area` column of the same-named row in the [capability matrix](../capability-matrix.md) (see `--check-matrix`). |
| `evidence_level` | One of `E0`, `E1`, `E2`, `E3`, `E4`, `E5`, `Unassessed`. Definitions: [scientific validation guide](../scientific-validation.md#evidence-levels). |
| `level_scope` | What the level actually covers: named check, geometry, regime and quantity — not a whole domain. |
| `review_status` | `independent` or `provisional`. Only the 27 Wave-1 reviewed entries (table above / reviews) may be `independent`; every other entry is `provisional` (owner-assessed, not independently reviewed). The checker errors on any other value or on promoting an unreviewed entry. |
| `formulation_doc` | Path (repository-root relative) to the formulation doc; must exist. |
| `tests` | List of paths (repository-root relative) to tests/examples; each must exist. |
| `reproduce` | Non-empty command/instructions that reproduce the linked check. |
| `limitations` | Known omissions and bounds. Required in substance for `E4`/`E5` (see Honest limits). |
| `owner` | Owning workstream role (see [Owner convention](#owner-convention)). |
| `next_work` | What would raise the level or widen the scope. |

### Constants (`constants` slice)

| Field | Meaning |
| --- | --- |
| `id` | Unique across all slices, `CONST-` prefix, e.g. `CONST-001`. |
| `name` / `symbol` | E.g. speed of light in vacuum, `c`. |
| `value` | Numeric value (number or string) in the stated `unit`. |
| `unit` | Unit of `value`, e.g. `m/s`. |
| `uncertainty` | Uncertainty of `value` in the same unit, or `null`/note if exact by definition. |
| `source` | Reference for the value and uncertainty. |
| `code_locations` | Paths in code, optionally `path:line`; the part before `:` must exist. |
| `notes` | Scope, provenance or caveats. |

### Generated registry

`docs/evidence-registry.json` is written by
`scripts/check-evidence.py --write-registry` as
`{"revision": "2026-12-29-review", "generated_by": "scripts/check-evidence.py --write-registry", "slices": {<slice name>: <slice object>, ...}}`
with sorted keys and 2-space indent, so regeneration is deterministic.

## How to add an entry

1. Pick the slice (and therefore the ID prefix) from the layout table.
2. Copy a nearby entry in the same slice as a template and copy its ID
   *format/prefix* — then assign a new, never-used ID. Do not copy an
   existing ID verbatim.
3. Fill every field. Keep `area` wording aligned with the capability
   matrix row (markdown links and case/whitespace are normalized by
   `--check-matrix`; otherwise matrix areas must match exactly or by
   substring). Point `formulation_doc` and every `tests` path at files
   that exist, and write a concrete non-empty `reproduce` command.
   Set `review_status` to `provisional` unless the entry was covered by a
   recorded independent review; an `independent` entry requires updating
   the Wave-1 reviewed table in `scripts/check-evidence.py` (which pins
   the set to the 27 reviewed IDs) and is rejected otherwise.
4. For a constant, set `code_locations` to `path` or `path:line` entries
   whose path part exists.
5. Update the registry and check it (next section). Edit only your slice
   JSON; the merged registry is generated.

## How to update

```sh
# 1. Edit the slice JSON in docs/evidence/<slice>.json
# 2. Regenerate the merged registry (validates first; refuses on error)
python3 scripts/check-evidence.py --write-registry
# 3. Re-check, including matrix cross-check and registry freshness
python3 scripts/check-evidence.py --check --check-matrix --check-registry
```

Modes: with no flags (or `--check`) the script validates the slices
present in `docs/evidence/*.json` — JSON parses, required keys, unique
prefixed IDs, allowed evidence levels, valid `review_status` matching the
Wave-1 reviewed set, a shared revision equal to the current audit label
(`2026-12-29-review`), existing `formulation_doc` / `tests` /
`code_locations` paths, non-empty `reproduce` — prints per-slice counts and
the independent/provisional totals, and exits 1 with `file:id` messages on
any error.
`--write-registry` additionally merges the slices into
`docs/evidence-registry.json` (only if validation passes).
`--check-matrix` additionally verifies, in both directions, that every
`Area` row in the capability-matrix tables has a registry entry whose area
matches (normalized whitespace/markdown/case, substring match) and vice
versa. `--check-registry` additionally regenerates the merged registry in
memory and fails if `docs/evidence-registry.json` is missing or differs
from it (including a revision mismatch), so a slice edit cannot land
without regenerating the merged file.
Run everything from the repository root.

Missing slices: the five expected files above are required. If one has not
landed yet, the checker lists each missing file by name, still validates
what is present, exits 1, and refuses to write a partial registry. That is
deliberate — a merged registry from partial slices would look complete.

## Evidence levels

Levels `E0`–`E5` and `Unassessed` are defined in the
[scientific validation guide](../scientific-validation.md#evidence-levels):
E0 experimental, E1 functionally tested, E2 numerically verified,
E3 independently benchmarked, E4 experimentally validated,
E5 application qualified. A level applies only to the named check,
geometry, regime and quantity (`level_scope`), never to a whole domain.

## Owner convention

`owner` is a workstream-role label, not a personal name — e.g. `TOOL` for
the registry tooling itself, or the accountable workstream from the
roadmap's delivery-and-governance table for the slice. Use one stable
spelling per role. The checker requires a non-empty owner; it does not
validate the vocabulary, so keep role names consistent within a slice.

## Honest limits

- **27 independent, 65 provisional entries.** Levels were assessed by the
  owning workstream from the linked tests. The 27 Wave-1 entries were then
  independently reviewed (see [reviews](../reviews/)) and corrected where
  overstated (EQ-04, EQ-05) without claiming any E4/E5. The remaining 64
  entries carry `review_status: provisional`: their E-level is an
  owner self-assessment for the named scope, not an independent review
  result, and should be treated as unconfirmed. The eight constants are
  owner-audited, not independently reviewed.
- **No CI workflow in the tree.** The `--check-registry` freshness gate
  and the other engineering gates run locally
  (`scripts/check-evidence.py`, `scripts/fresh-build.sh`). A drafted
  GitHub Actions workflow was removed before push (token lacks the
  `workflow` scope); do not claim CI gating until a workflow exists and
  has a green run.
- **No E4/E5 claimed.** At this revision the tree contains no
  measurement-with-uncertainty validation (E4) or expert/application
  review (E5) evidence, matching the capability matrix. The checker only
  *warns* if an E4/E5 entry's `limitations` are empty or mention neither
  measurements nor review; a warning is not proof of E4/E5.
- **The registry does not prove accuracy.** `--check` proves schema,
  ID, path-existence and matrix-consistency only. It does not run the
  linked tests or the `reproduce` commands, and does not check numeric
  agreement between a constant's `value` and the code at its
  `code_locations`. A passing test covers its stated inputs and
  observables; it does not establish accuracy across a whole domain.
- **Matrix matching is fuzzy on purpose.** Substring matching after
  normalization can both miss creative rewordings and false-match short
  area names. Keep `area` aligned with the matrix row wording.
