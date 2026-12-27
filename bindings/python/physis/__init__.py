"""ctypes bindings for the Physis C ABI.

No third-party dependency: the package loads the shared library built by
``cargo build -p physis-ffi`` and exposes ``check``, ``run_file`` and
``version``.

    >>> import physis
    >>> physis.check(open("examples/hot_sphere_2d.phys").read())
    []
    >>> physis.run_file("examples/hot_sphere_2d.phys")["mass_drift"]
    0.0

The library is looked up in ``$PHYSIS_LIB`` first, then next to this package and
in the checkout's ``target/debug`` and ``target/release`` directories.

Run ``python3 -m physis`` (with ``PYTHONPATH=bindings/python``) to see the
demo print the headline fields of the ``physis run --json`` report.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

__all__ = [
    "check",
    "run_file",
    "version",
    "PHYSIS_OK",
    "PHYSIS_ERROR_CHECK",
    "PHYSIS_ERROR_IO",
    "PHYSIS_ERROR_SOLVER",
    "PHYSIS_ERROR_BUFFER_TOO_SMALL",
    "PHYSIS_ERROR_INVALID_ARGUMENT",
    "PHYSIS_ERROR_UTF8",
    "PHYSIS_ERROR_PANIC",
]

PHYSIS_OK = 0
PHYSIS_ERROR_CHECK = 1
PHYSIS_ERROR_IO = 2
PHYSIS_ERROR_SOLVER = 3
PHYSIS_ERROR_BUFFER_TOO_SMALL = 4
PHYSIS_ERROR_INVALID_ARGUMENT = -1
PHYSIS_ERROR_UTF8 = -2
PHYSIS_ERROR_PANIC = -3

_STATUS_NAMES = {
    PHYSIS_ERROR_CHECK: "check failed",
    PHYSIS_ERROR_IO: "cannot read module",
    PHYSIS_ERROR_SOLVER: "solver step failed",
    PHYSIS_ERROR_BUFFER_TOO_SMALL: "JSON buffer too small",
    PHYSIS_ERROR_INVALID_ARGUMENT: "invalid argument",
    PHYSIS_ERROR_UTF8: "invalid UTF-8",
    PHYSIS_ERROR_PANIC: "panic caught at the FFI boundary",
}

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LIBRARY_NAMES = ("libphysis_ffi.dylib", "libphysis_ffi.so", "physis_ffi.dll")


class _Diagnostic(ctypes.Structure):
    _fields_ = [
        ("message", ctypes.c_char_p),
        ("severity", ctypes.c_int),
        ("line", ctypes.c_size_t),
        ("column", ctypes.c_size_t),
    ]


class _Diagnostics(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_size_t),
        ("items", ctypes.POINTER(_Diagnostic)),
        ("status", ctypes.c_int),
    ]


def _candidates():
    override = os.environ.get("PHYSIS_LIB")
    if override:
        yield Path(override)
    here = Path(__file__).resolve().parent
    for directory in (here, _REPO_ROOT / "target" / "debug", _REPO_ROOT / "target" / "release"):
        for name in _LIBRARY_NAMES:
            yield directory / name


def _load():
    tried = []
    for candidate in _candidates():
        if candidate.is_file():
            try:
                return ctypes.CDLL(str(candidate))
            except OSError as error:
                tried.append(f"{candidate}: {error}")
        else:
            tried.append(f"{candidate}: not found")
    raise OSError(
        "cannot load the Physis library; build it with "
        "`cargo build -p physis-ffi` or set PHYSIS_LIB. Tried:\n  "
        + "\n  ".join(tried)
    )


_lib = _load()
_lib.physis_version.argtypes = []
_lib.physis_version.restype = ctypes.c_char_p
_lib.physis_check.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
_lib.physis_check.restype = _Diagnostics
_lib.physis_diagnostics_free.argtypes = [ctypes.POINTER(_Diagnostics)]
_lib.physis_diagnostics_free.restype = None
_lib.physis_run_file.argtypes = [
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_char),
    ctypes.POINTER(ctypes.c_size_t),
]
_lib.physis_run_file.restype = ctypes.c_int


def version() -> str:
    """Return the linked library version."""
    raw = _lib.physis_version()
    return raw.decode("utf-8") if raw else ""


def _raise_for(status: int) -> None:
    if status != PHYSIS_OK:
        name = _STATUS_NAMES.get(status, f"unknown status {status}")
        raise RuntimeError(f"physis: {name}")


def check(source) -> list[str]:
    """Parse and type-check ``source`` and return its diagnostic messages.

    ``source`` may be ``str`` or UTF-8 ``bytes``. Each message is the text
    ``physis check`` prints after its ``path:line:column: severity:`` prefix;
    the 1-based line and column live on the diagnostic struct. Invalid input
    (bad UTF-8, a caught panic) raises :class:`RuntimeError`; ordinary checker
    errors are returned as messages.
    """
    data = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    diagnostics = _lib.physis_check(data, len(data))
    status = diagnostics.status
    messages = []
    try:
        for index in range(diagnostics.count):
            message = diagnostics.items[index].message
            messages.append(message.decode("utf-8", "replace") if message else "")
    finally:
        _lib.physis_diagnostics_free(ctypes.byref(diagnostics))
    if status < 0:
        _raise_for(status)
    return messages


def run_file(path) -> dict:
    """Run the module at ``path`` and return the ``physis run --json`` report.

    The host path always runs the reference CPU solver, so ``report["backend"]``
    is ``"cpu"`` even when ``physis run`` would default to a GPU.
    """
    encoded = os.fsencode(path)
    if b"\0" in encoded:
        raise ValueError("embedded null byte in path")
    # Even a size query runs the full simulation. Start with room for a
    # typical report and use the returned size if a larger buffer is needed.
    capacity = 64 * 1024
    for _ in range(3):
        needed = ctypes.c_size_t(capacity)
        buffer = ctypes.create_string_buffer(capacity)
        status = _lib.physis_run_file(encoded, buffer, ctypes.byref(needed))
        if status == PHYSIS_OK:
            return json.loads(buffer.value.decode("utf-8"))
        if status != PHYSIS_ERROR_BUFFER_TOO_SMALL:
            _raise_for(status)
        # elapsed_seconds can gain digits on the next run.
        capacity = max(2 * capacity, needed.value + 64)
    raise RuntimeError("physis: report size kept changing; the buffer was never large enough")
