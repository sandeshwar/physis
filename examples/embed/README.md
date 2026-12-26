# Embedding Physis in a C host

`check.c` links the static library, checks a module in memory and prints the
diagnostics in the same `path:line:column: severity: message` shape as
`physis check`. Each `physis_diagnostic` carries the message text, severity and
the 1-based `line`/`column` of the offending span.

```sh
cargo build -p physis-ffi
cc -std=c11 -Wall -Wextra -I bindings/include examples/embed/check.c \
   target/debug/libphysis_ffi.a -o target/physis-check
./target/physis-check examples/hot_sphere_2d.phys
```

The last command prints `ok: no diagnostics (physis 0.2.1)` and exits `0`.
Point it at a module with a type error to see the diagnostics on stderr and an
exit status of `1`:

```sh
$ ./target/physis-check broken.phys
broken.phys:1:9: error: X: equation `1<m> == 1<s>` is dimensionally unbalanced
```

On Linux the same command may need `-lpthread -ldl -lm` after the static
library. The library also builds as `libphysis_ffi.dylib` / `libphysis_ffi.so`
for hosts that prefer dynamic loading.

See `bindings/include/physis.h` for the full ABI, including how
`physis_run_file` reports the required JSON buffer size and how to release the
diagnostics batch. The Python host under `bindings/python` wraps the same
library; its demo (`PYTHONPATH=bindings/python python3 -m physis`) runs the
hot-sphere example and prints the headline fields of the `physis run --json`
report, including the coupled flow figures and the solver notes.
