# Physis examples

Two complete `.phys` programs adapted from the blueprint. Both parse with
`physis check`, round-trip through `physis fmt`, and are re-parsed by the
`docs_snippets` test on every `cargo test --workspace`.

| File | Blueprint | Demonstrates |
| --- | --- | --- |
| `hot_sphere_2d.phys` | Example A, reduced to 2D | domains, materials, fields, a rigid body, three laws, a fluid-solid couple, and a solve block |
| `capillary_o2.phys` | Example B | embedded tube network, scalar fields, a stoichiometric reaction, a membrane couple, and a surrogate solve clause |

Run the parser on either one:

```sh
cargo run -p physis-cli -- check examples/hot_sphere_2d.phys
cargo run -p physis-cli -- check examples/capillary_o2.phys
```

These programs exercise syntax only. The dimensional checker and runtime are
not implemented yet; see [the language reference](../docs/language-reference.md)
for the exact current scope. An example may not use a construct the parser does
not accept, and each example is added alongside the feature it demonstrates.
