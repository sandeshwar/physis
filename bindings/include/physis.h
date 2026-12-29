/*
 * physis.h - C ABI for embedding the Physis compiler and reference solver.
 *
 * Link against the static library (`libphysis_ffi.a`) or the shared library
 * (`libphysis_ffi.dylib` / `libphysis_ffi.so`). All functions catch Rust panics
 * and report them as PHYSIS_ERROR_PANIC instead of unwinding into the host.
 *
 * The layout of every struct and enum here matches crates/physis-ffi/src/ffi.rs
 * exactly; change both together.
 */
#ifndef PHYSIS_H
#define PHYSIS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Severity of one diagnostic. */
typedef enum physis_severity {
    PHYSIS_SEVERITY_ERROR = 0,
    PHYSIS_SEVERITY_WARNING = 1
} physis_severity;

/* One diagnostic: a NUL-terminated UTF-8 message, its severity and the
   1-based line and column of the offending span. Together they reproduce the
   `path:line:column: severity: message` line `physis check` prints. */
typedef struct physis_diagnostic {
    const char *message;
    physis_severity severity;
    size_t line;
    size_t column;
} physis_diagnostic;

/* A batch of diagnostics owned by the library until physis_diagnostics_free. */
typedef struct physis_diagnostics {
    size_t count;
    physis_diagnostic *items;
    int status;
} physis_diagnostics;

/* Status codes returned by physis_check, physis_run_file and physis_run_source. */
enum physis_status {
    PHYSIS_OK = 0,
    /* At least one error-severity diagnostic (equivalent to `physis check`
       exiting 1). */
    PHYSIS_ERROR_CHECK = 1,
    /* The module file could not be read. */
    PHYSIS_ERROR_IO = 2,
    /* The reference solver rejected a step. */
    PHYSIS_ERROR_SOLVER = 3,
    /* The JSON buffer is missing or too small; *json_len holds the needed
       size. */
    PHYSIS_ERROR_BUFFER_TOO_SMALL = 4,
    /* A null or otherwise unusable pointer argument. */
    PHYSIS_ERROR_INVALID_ARGUMENT = -1,
    /* A source or path argument was not valid UTF-8. */
    PHYSIS_ERROR_UTF8 = -2,
    /* A panic was caught before it could cross the boundary. */
    PHYSIS_ERROR_PANIC = -3
};

/* Version of the linked library, as a static NUL-terminated string. */
const char *physis_version(void);

/*
 * Parses and type-checks `len` bytes of `source` (UTF-8, not NUL-terminated).
 *
 * Returns a diagnostics batch. `status` is PHYSIS_OK when no error-severity
 * diagnostics were found, PHYSIS_ERROR_CHECK when at least one was, and a
 * negative code for unusable input. `message` is the text `physis check` prints
 * after its `path:line:column: severity:` prefix, and `line`/`column` are the
 * 1-based location it prints in that prefix. Both syntax and semantic
 * diagnostics carry a location.
 *
 * The caller must release the batch with physis_diagnostics_free.
 */
physis_diagnostics physis_check(const char *source, size_t len);

/*
 * Frees a batch returned by physis_check. Every field is reset, so a second
 * call is harmless. Returns immediately for a null pointer. Diagnostics that
 * are still live when the process exits leak; free them explicitly.
 */
void physis_diagnostics_free(physis_diagnostics *diagnostics);

/*
 * Runs the module at `path` and writes the same JSON object that
 * `physis run --json` prints into `json_out`.
 *
 * The host path always runs the reference CPU solver, so the report's
 * `backend` field reads "cpu" even when `physis run` would default to a GPU.
 *
 * `*json_len` is the capacity of `json_out` in bytes on entry and the required
 * size in bytes on return; both counts include the terminating NUL. To query
 * the size, pass json_out = NULL and *json_len = 0: the call writes the
 * requirement to *json_len and returns PHYSIS_ERROR_BUFFER_TOO_SMALL. A too
 * small buffer is not written and likewise returns PHYSIS_ERROR_BUFFER_TOO_SMALL.
 * A size query runs the full simulation. Allow extra space on retry because
 * the length of elapsed_seconds may vary.
 *
 * Notes that `physis run` prints to stderr are not printed; they are part of
 * the JSON `notes` array.
 */
int physis_run_file(const char *path, char *json_out, size_t *json_len);

/*
 * Runs the module held in memory at `source` and writes the same JSON object
 * that `physis run --json` prints into `json_out`.
 *
 * `source` is a NUL-terminated UTF-8 string (unlike physis_check, which takes
 * an explicit byte length). The host path always runs the reference CPU
 * solver, so the report's `backend` field reads "cpu".
 *
 * `json_cap` is the capacity of `json_out` in bytes on entry and `*json_len`
 * holds the required size in bytes on return; both counts include the
 * terminating NUL. To query the size, pass json_out = NULL and json_cap = 0
 * with a valid json_len: the call writes the requirement to *json_len and
 * returns PHYSIS_ERROR_BUFFER_TOO_SMALL. A too small buffer is not written
 * and likewise returns PHYSIS_ERROR_BUFFER_TOO_SMALL. A size query runs the
 * full simulation. Allow extra space on retry because the length of
 * elapsed_seconds may vary. A null `json_len` is PHYSIS_ERROR_INVALID_ARGUMENT.
 *
 * Notes that `physis run` prints to stderr are not printed; they are part of
 * the JSON `notes` array.
 */
int physis_run_source(const char *source, char *json_out, size_t json_cap,
                      size_t *json_len);

/*
 * Runs the module held in memory at `source` with its solve horizon
 * overridden to `duration_seconds`, writing the `physis run --json` report
 * into `json_out`. Buffer semantics are identical to physis_run_source.
 *
 * A duration_seconds of zero or less means "use the model's own solve
 * horizon" and is the same as calling physis_run_source. NaN or infinite
 * durations return PHYSIS_ERROR_INVALID_ARGUMENT. A positive duration
 * replaces the horizon of every `solve` declaration before lowering, so it
 * applies to every solver path.
 */
int physis_run_source_with_duration(const char *source, double duration_seconds,
                                    char *json_out, size_t json_cap,
                                    size_t *json_len);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PHYSIS_H */
