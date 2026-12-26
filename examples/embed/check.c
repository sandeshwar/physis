/*
 * Host embedding example: link against the static Physis library, check one
 * module and print its diagnostics the way `physis check` does.
 *
 *   cc -std=c11 -Wall -Wextra -I bindings/include examples/embed/check.c \
 *      target/debug/libphysis_ffi.a -o target/physis-check
 *   ./target/physis-check examples/hot_sphere_2d.phys
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "physis.h"

static int read_file(const char *path, char **out, size_t *len) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "physis-check: %s: cannot open file\n", path);
        return -1;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return -1;
    }
    long size = ftell(file);
    if (size < 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return -1;
    }
    char *buffer = malloc((size_t)size + 1);
    if (buffer == NULL) {
        fclose(file);
        return -1;
    }
    if (fread(buffer, 1, (size_t)size, file) != (size_t)size) {
        free(buffer);
        fclose(file);
        return -1;
    }
    fclose(file);
    buffer[size] = '\0';
    *out = buffer;
    *len = (size_t)size;
    return 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "examples/hot_sphere_2d.phys";
    char *source = NULL;
    size_t length = 0;
    if (read_file(path, &source, &length) != 0) {
        return 2;
    }

    physis_diagnostics diagnostics = physis_check(source, length);
    free(source);

    if (diagnostics.status == PHYSIS_ERROR_PANIC) {
        fprintf(stderr, "physis-check: %s: internal error caught at the FFI boundary\n", path);
        return 3;
    }
    if (diagnostics.status < 0) {
        fprintf(stderr, "physis-check: %s: check failed with status %d\n", path, diagnostics.status);
        physis_diagnostics_free(&diagnostics);
        return 2;
    }

    int failed = 0;
    for (size_t index = 0; index < diagnostics.count; index++) {
        const physis_diagnostic *item = &diagnostics.items[index];
        failed |= item->severity == PHYSIS_SEVERITY_ERROR;
        fprintf(stderr, "%s:%zu:%zu: %s: %s\n", path, item->line, item->column,
                item->severity == PHYSIS_SEVERITY_ERROR ? "error" : "warning",
                item->message);
    }
    physis_diagnostics_free(&diagnostics);

    if (failed) {
        return 1;
    }
    printf("ok: no diagnostics (physis %s)\n", physis_version());
    return 0;
}
