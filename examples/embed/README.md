# Embedding Physis in a C host

`check.c` links the static library, checks a module in memory and prints the
diagnostics in the same `path: severity: message` shape as `physis check`.

```sh
cargo build -p physis-ffi
cc -std=c11 -Wall -Wextra -I bindings/include examples/embed/check.c \
   target/debug/libphysis_ffi.a -o target/physis-check
./target/physis-check examples/hot_sphere_2d.phys
```

The last command prints `ok: no diagnostics (physis 0.2.1)` and exits `0`.
Point it at a module with a type error to see the diagnostics on stderr and an
exit status of `1`.

On Linux the same command may need `-lpthread -ldl -lm` after the static
library. The library also builds as `libphysis_ffi.dylib` / `libphysis_ffi.so`
for hosts that prefer dynamic loading.

See `bindings/include/physis.h` for the full ABI, including how
`physis_run_file` reports the required JSON buffer size and how to release the
diagnostics batch.
