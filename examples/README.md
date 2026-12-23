# Physis examples

Complete `.physis` programs that exercise the language end to end. The two
reference programs are defined in section 5 of the blueprint: the hot steel
sphere cooling in a water tank (fluid, rigid-body and thermal coupling) and
vascular oxygenation in living tissue (reaction and membrane coupling).

Both files parse with `physis check` and round-trip through `physis fmt`.

## Files

- `hot_sphere_2d.phys` — Example A from the blueprint, reduced to 2D
- `capillary_o2.phys` — Example B from the blueprint

Examples may not use constructs that the current parser does not accept; each
example is added alongside the feature it demonstrates.
