# Physis examples

Complete `.physis` programs that exercise the language end to end. The two
reference programs are defined in section 5 of the blueprint: the hot steel
sphere cooling in a water tank (fluid, rigid-body and thermal coupling) and
vascular oxygenation in living tissue (reaction and membrane coupling).

Nothing runs yet. The lexer and parser land first, then `physis check` and
`physis fmt` are wired to these files as fixtures.

## Planned files

- `hot_sphere.physis` — Example A from the blueprint
- `tissue_oxygen.physis` — Example B from the blueprint

Examples may not use constructs that the current parser does not accept; each
example is added alongside the feature it demonstrates.
