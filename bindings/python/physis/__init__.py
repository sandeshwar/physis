"""ctypes bindings for the Physis C ABI.

No third-party dependency: the package loads the shared library built by
``cargo build -p physis-ffi`` and exposes ``check``, ``run_file`` and
``version``, plus the object API -- ``Model(source).check()``,
``Plan(model).run(duration)`` returning a ``Result``, and ``load(path)``.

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
import math
import os
from pathlib import Path

__all__ = [
    "Model",
    "Plan",
    "Result",
    "check",
    "checkpoint_info",
    "load",
    "run_file",
    "run_source",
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
_lib.physis_run_source.argtypes = [
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_char),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]
_lib.physis_run_source.restype = ctypes.c_int
_lib.physis_run_source_with_duration.argtypes = [
    ctypes.c_char_p,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_char),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]
_lib.physis_run_source_with_duration.restype = ctypes.c_int


def version() -> str:
    """Return the linked library version."""
    raw = _lib.physis_version()
    return raw.decode("utf-8") if raw else ""


def _raise_for(status: int) -> None:
    if status != PHYSIS_OK:
        name = _STATUS_NAMES.get(status, f"unknown status {status}")
        raise RuntimeError(f"physis: {name}")


_SEVERITY_NAMES = {0: "error", 1: "warning"}


def _check_diagnostics(source) -> list[dict]:
    """Diagnostics for ``source`` as dicts with message/severity/line/column."""
    data = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    diagnostics = _lib.physis_check(data, len(data))
    status = diagnostics.status
    items: list[dict] = []
    try:
        for index in range(diagnostics.count):
            item = diagnostics.items[index]
            message = item.message
            items.append({
                "message": message.decode("utf-8", "replace") if message else "",
                "severity": _SEVERITY_NAMES.get(item.severity, str(item.severity)),
                "line": item.line,
                "column": item.column,
            })
    finally:
        _lib.physis_diagnostics_free(ctypes.byref(diagnostics))
    if status < 0:
        _raise_for(status)
    return items


def check(source) -> list[str]:
    """Parse and type-check ``source`` and return its diagnostic messages.

    ``source`` may be ``str`` or UTF-8 ``bytes``. Each message is the text
    ``physis check`` prints after its ``path:line:column: severity:`` prefix;
    the 1-based line and column live on the diagnostic struct (see
    ``Model.check`` for the structured form). Invalid input
    (bad UTF-8, a caught panic) raises :class:`RuntimeError`; ordinary checker
    errors are returned as messages.
    """
    return [item["message"] for item in _check_diagnostics(source)]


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


def _validate_duration(duration) -> float | None:
    """Return ``duration`` as a positive finite float, or None for the default."""
    if duration is None:
        return None
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise TypeError("duration must be a number of seconds or None")
    value = float(duration)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            "duration must be a positive finite number of seconds "
            "(or None to use the model's solve horizon)"
        )
    return value


def _run_source_report(source, duration: float | None) -> dict:
    """Run in-memory ``source`` through the C ABI and return the report dict."""
    encoded = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    if b"\0" in encoded:
        raise ValueError("embedded null byte in source")
    # Even a size query runs the full simulation; start with room for a
    # typical report and use the returned size if a larger buffer is needed.
    capacity = 64 * 1024
    for _ in range(3):
        needed = ctypes.c_size_t(capacity)
        buffer = ctypes.create_string_buffer(capacity)
        if duration is None:
            status = _lib.physis_run_source(encoded, buffer, capacity, ctypes.byref(needed))
        else:
            status = _lib.physis_run_source_with_duration(
                encoded, ctypes.c_double(duration), buffer, capacity, ctypes.byref(needed)
            )
        if status == PHYSIS_OK:
            return json.loads(buffer.value.decode("utf-8"))
        if status != PHYSIS_ERROR_BUFFER_TOO_SMALL:
            _raise_for(status)
        # elapsed_seconds can gain digits on the next run.
        capacity = max(2 * capacity, needed.value + 64)
    raise RuntimeError("physis: report size kept changing; the buffer was never large enough")


def run_source(source, duration=None) -> dict:
    """Run the module held in memory at ``source`` and return the report dict.

    This is the in-memory counterpart of :func:`run_file`: ``source`` is the
    module text (``str`` or UTF-8 ``bytes``), and the result is the parsed
    ``physis run --json`` report. ``duration`` (seconds) optionally replaces
    the model's ``solve ... for <duration>`` horizon; ``None`` (the default)
    runs the model's own horizon. The host path always runs the reference
    CPU solver, so ``report["backend"]`` is ``"cpu"``.
    """
    return _run_source_report(source, _validate_duration(duration))


class Model:
    """A Physis module held in memory.

    ``source`` is the module text as ``str`` (UTF-8 ``bytes`` are decoded).
    Use :meth:`check` for structured diagnostics, or wrap the model in a
    :class:`Plan` to run it. For a module on disk, prefer the explicit
    ``Model(Path(path).read_text())`` or :func:`load` with a path.
    """

    def __init__(self, source):
        if isinstance(source, str):
            self._source = source
        elif isinstance(source, (bytes, bytearray)):
            self._source = bytes(source).decode("utf-8")
        else:
            raise TypeError("Model source must be str or UTF-8 bytes")

    @property
    def source(self) -> str:
        """The module text this model was created from."""
        return self._source

    def check(self) -> list[dict]:
        """Parse and type-check this model's source.

        Returns a list of diagnostic dicts, each with ``message`` (the text
        ``physis check`` prints after its ``path:line:column: severity:``
        prefix), ``severity`` (``"error"`` or ``"warning"``) and the
        1-based ``line`` and ``column`` of the offending span. An empty list
        means no diagnostics. Invalid input (bad UTF-8, a caught panic)
        raises :class:`RuntimeError`; ordinary checker errors are returned.
        """
        return _check_diagnostics(self._source)


class Plan:
    """A runnable plan for a :class:`Model`.

        >>> result = Plan(Model(source)).run()
        >>> result.json["backend"]
        'cpu'
    """

    def __init__(self, model):
        if not isinstance(model, Model):
            raise TypeError("Plan requires a Model; use Plan(Model(source)) or Plan(load(path))")
        self.model = model

    def run(self, duration=None) -> "Result":
        """Run this plan's model on the reference CPU solver.

        ``duration`` (seconds) optionally replaces the model's
        ``solve ... for <duration>`` horizon; ``None`` (the default) runs
        the model's own horizon. A non-positive or non-finite duration
        raises :class:`ValueError` here rather than silently meaning
        "default" as it does at the C ABI. Returns a :class:`Result`;
        solver/check failures raise :class:`RuntimeError`.
        """
        return Result(_run_source_report(self.model.source, _validate_duration(duration)))


class Result:
    """The parsed ``physis run --json`` report of a completed run.

    Constructed by :meth:`Plan.run` from the report dict; may also be built
    from a report dict or JSON text for inspection/testing.
    """

    def __init__(self, report):
        if isinstance(report, (str, bytes, bytearray)):
            text = bytes(report).decode("utf-8") if isinstance(report, (bytes, bytearray)) else report
            parsed = json.loads(text)
        elif isinstance(report, dict):
            parsed = dict(report)
        else:
            raise TypeError("Result report must be a dict or JSON str/bytes")
        if not isinstance(parsed, dict):
            raise ValueError("malformed report: expected a JSON object")
        self._report = parsed

    @property
    def json(self) -> dict:
        """The parsed ``physis run --json`` report as a dict."""
        return self._report

    @property
    def conservation(self) -> dict | None:
        """Drift figures from the report, or ``None`` when it carries none.

        Collects the top-level ``*_drift`` / ``*_drift_relative`` fields
        (``mass_drift``, ``energy_drift``, ``element_drift``, ...). Reports
        without any -- compiled equation systems, for example -- return
        ``None`` rather than an empty dict.
        """
        drifts = {
            key: value
            for key, value in self._report.items()
            if key.endswith("_drift") or key.endswith("_drift_relative")
        }
        return drifts or None

    @property
    def validation_status(self) -> str:
        """``"ok"`` for a completed run, or the report's own status.

        A ``Result`` only exists for a run that completed (failures raise
        from :meth:`Plan.run`), so the status is ``"ok"`` unless the report
        itself carries an explicit ``validation_status`` string, which is
        then returned as-is.
        """
        status = self._report.get("validation_status")
        return status if isinstance(status, str) and status else "ok"

    def to_json(self) -> str:
        """Serialize the report dict to a JSON string."""
        return json.dumps(self._report, indent=2)

    def export(self, path):
        """Write this report as JSON to ``path`` and return the target path.

        Only JSON paths (``.json``, or no suffix) are supported: this build
        links no HDF5/NetCDF backend (``physis-io`` formats report
        ``UnsupportedBackend``), so ``.h5``/``.hdf5`` (and ``.nc``) paths
        raise :class:`ValueError` honestly instead of writing JSON under a
        binary name, as do any other suffixes.
        """
        target = Path(path)
        suffix = target.suffix.lower()
        if suffix in (".h5", ".hdf5", ".nc"):
            raise ValueError(
                f"HDF5/NetCDF export is unsupported in this build (no HDF5 library "
                f"is linked; physis-io formats UnsupportedBackend): cannot write "
                f"{target}; use a .json path instead"
            )
        if suffix not in ("", ".json"):
            raise ValueError(
                f"unsupported export format {suffix!r} for {target}; "
                "Result.export writes the JSON report, use a .json path"
            )
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return target

    def export_json(self, path):
        """Alias for :meth:`export` (which writes the JSON report)."""
        return self.export(path)


def load(source_or_path) -> Model:
    """Build a :class:`Model` from an existing file path or from source text.

    If ``source_or_path`` is a ``str``/path naming an existing file, the file
    is read (UTF-8) and used as the model source. Otherwise the argument is
    treated as literal source text (``str`` or UTF-8 ``bytes``). That is
    inherently ambiguous -- a source string that happens to equal an
    existing path is read as that file -- so prefer the explicit forms when
    it matters: ``load(path)``/``load(Path(...))`` for files on disk, and
    ``Model(source)`` for literal source text.
    """
    if isinstance(source_or_path, (str, os.PathLike)) and not isinstance(source_or_path, (bytes, bytearray)):
        candidate = Path(source_or_path)
        try:
            is_file = candidate.is_file()
        except (OSError, ValueError):
            is_file = False
        if is_file:
            return Model(candidate.read_text(encoding="utf-8"))
    return Model(source_or_path)


def checkpoint_info(path) -> dict:
    """Inspect a runtime checkpoint JSON file.

    Reads a checkpoint written by ``physis run --checkpoint-out`` (the
    ``physis-runtime`` checkpoint shape) using only the stdlib ``json``
    parser; no FFI call is made. Returns a dict with ``format_version``,
    ``solver_id``, ``step``, ``time``, ``rng_state``, ``fields`` (field
    name -> number of values) and ``pending_events`` (the number of
    pending events).

    Raises :class:`ValueError` on malformed checkpoint JSON or an
    unsupported ``format_version`` (anything other than 1). A missing
    file raises :class:`OSError`.
    """
    with open(path, encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as error:
            raise ValueError(f"malformed checkpoint JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError("malformed checkpoint: expected a JSON object")
    for key in ("format_version", "solver_id", "step", "time", "rng_state", "fields", "pending_events"):
        if key not in data:
            raise ValueError(f"malformed checkpoint: missing key '{key}'")
    version = data["format_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"malformed checkpoint: format_version must be an integer, got {version!r}")
    if version != 1:
        raise ValueError(f"unsupported checkpoint format version {version} (expected 1)")
    solver_id = data["solver_id"]
    if not isinstance(solver_id, str):
        raise ValueError(f"malformed checkpoint: solver_id must be a string, got {solver_id!r}")
    step = data["step"]
    rng_state = data["rng_state"]
    for key, value in (("step", step), ("rng_state", rng_state)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"malformed checkpoint: {key} must be a non-negative integer, got {value!r}")
    time = data["time"]
    if isinstance(time, bool) or not isinstance(time, (int, float)) or not math.isfinite(time):
        raise ValueError(f"malformed checkpoint: time must be a finite number, got {time!r}")
    raw_fields = data["fields"]
    field_lengths: dict = {}
    if isinstance(raw_fields, dict):
        field_items = iter(raw_fields.items())
    elif isinstance(raw_fields, list):
        def _pairs():
            for entry in raw_fields:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    raise ValueError(f"malformed checkpoint: each field must be a [name, values] pair, got {entry!r}")
                yield entry[0], entry[1]

        field_items = _pairs()
    else:
        raise ValueError(f"malformed checkpoint: fields must be a list of [name, values] pairs, got {raw_fields!r}")
    for name, values in field_items:
        if not isinstance(name, str):
            raise ValueError(f"malformed checkpoint: field name must be a string, got {name!r}")
        if not isinstance(values, list) or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            for value in values
        ):
            raise ValueError(f"malformed checkpoint: field '{name}' must be a list of finite numbers")
        field_lengths[name] = len(values)
    pending_events = data["pending_events"]
    if not isinstance(pending_events, list):
        raise ValueError(f"malformed checkpoint: pending_events must be a list, got {pending_events!r}")
    return {
        "format_version": version,
        "solver_id": solver_id,
        "step": step,
        "time": time,
        "rng_state": rng_state,
        "fields": field_lengths,
        "pending_events": len(pending_events),
    }
