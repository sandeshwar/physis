"""Physis flagship materials-design loop driver (step 3).

Drives the Rust example end-to-end and verifies its outputs:

    cargo run --quiet -p physis-sim --example materials_design -- <out>

then checks <out>/loop_summary.json, <out>/materials_registry.json and
<out>/displacement.npy against the agreed schema below. Stdlib only.

Agreed schema
-------------
loop_summary.json keys:
    material_id, density_kg_m3, youngs_pa, poisson, bulk_pa,
    c11_pa, c12_pa, fem_youngs_check_pa, fem_rel_diff,
    optimum_aspect, optimum_mass_kg, optimum_stiffness_n_m,
    required_stiffness_n_m

materials_registry.json: a record for material "lj_fcc_argon_model" at
revision 1 with positive density, youngs_modulus, poisson_ratio and
bulk_modulus properties. The registry may be a list of records, a
{"materials": [...]} object, an object keyed by material id, or a single
record object; properties may be an object or a list of
{"name": ..., "value": ...} objects (the physis-materials
registry format). Common property key aliases are accepted
(see _registry_props).

displacement.npy: a real NumPy .npy file (magic bytes, size > 100 bytes).

Verification rules
------------------
* registry record present, revision == 1, four properties positive
* youngs_pa in [0.5e9, 20e9] Pa (argon-like solid); other MD moduli in
  sane GPa ranges; density positive; 0 < poisson < 0.5
* FEM check rel diff < 0.05 (reported and recomputed)
* optimum_aspect in [1.3, 1.7]
* optimum_stiffness_n_m >= required_stiffness_n_m

Note on the Rust side: crates/physis-sim/examples/materials_design.rs
landed after this driver was first drafted; its loop_summary.json
keys were confirmed to match the schema above exactly, and its
materials_registry.json uses the physis-materials list form handled
by _registry_props. If key spellings ever drift, extend the alias
maps there rather than loosening the numeric checks.

Usage
-----
    python3 examples/materials_design_loop.py [--out DIR] [--verbose]
    python3 examples/materials_design_loop.py --skip-run --out DIR
    python3 examples/materials_design_loop.py --self-test

--self-test writes a synthetic fixture (summary JSON + registry JSON +
a dummy .npy with a struct-packed header) into a temp dir and runs
verify_outputs on it, proving driver logic without cargo. That fixture
is synthetic evidence only; a real cargo run is the real evidence.

Exit 0 only if all checks pass; otherwise FAIL lines and exit 1.
Expected verification failures never raise tracebacks.
"""

import argparse
import json
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

EXPECTED_MATERIAL_ID = "lj_fcc_argon_model"
EXPECTED_REVISION = 1
NPY_MAGIC = bytes([0x93]) + b"NUMPY"

SUMMARY_NUMERIC_KEYS = (
    "density_kg_m3",
    "youngs_pa",
    "poisson",
    "bulk_pa",
    "c11_pa",
    "c12_pa",
    "fem_youngs_check_pa",
    "fem_rel_diff",
    "optimum_aspect",
    "optimum_mass_kg",
    "optimum_stiffness_n_m",
    "required_stiffness_n_m",
)

REGISTRY_PROPERTY_ALIASES = {
    "density": ("density", "density_kg_m3", "rho"),
    "youngs_modulus": ("youngs_modulus", "youngs_pa", "youngs", "young_modulus", "E"),
    "poisson_ratio": ("poisson_ratio", "poisson", "nu"),
    "bulk_modulus": ("bulk_modulus", "bulk_pa", "bulk", "K"),
}


def find_repo_root(start):
    """Walk up from start looking for a Cargo.toml workspace manifest."""
    current = Path(start).resolve()
    for directory in [current] + list(current.parents):
        cargo_toml = directory / "Cargo.toml"
        if cargo_toml.is_file():
            try:
                text = cargo_toml.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "[workspace]" in text:
                return directory
    return None


def _num(mapping, *keys):
    """Return the first numeric value among keys, or None."""
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        if key not in mapping:
            continue
        value = mapping[key]
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, dict):
            nested = _num(value, "value", "amount", "si_value", "magnitude")
            if nested is not None:
                return nested
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _load_json(path, failures):
    if not path.is_file():
        failures.append("missing file: " + str(path))
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as exc:
        failures.append(path.name + " unreadable or invalid JSON: " + str(exc))
        return None


def _record_id(candidate):
    if not isinstance(candidate, dict):
        return None
    for key in ("id", "material_id", "name"):
        value = candidate.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _find_registry_record(data, material_id):
    """Find the record for material_id in any common registry shape."""
    candidates = []
    if isinstance(data, list):
        candidates = [item for item in data if isinstance(item, dict)]
    elif isinstance(data, dict):
        direct = data.get(material_id)
        if isinstance(direct, dict):
            record = dict(direct)
            record.setdefault("id", material_id)
            return record
        for key in ("materials", "records", "entries", "items"):
            value = data.get(key)
            if isinstance(value, list):
                candidates = [item for item in value if isinstance(item, dict)]
                break
            if isinstance(value, dict):
                candidates = [item for item in value.values() if isinstance(item, dict)]
                break
        if not candidates:
            candidates = [data]
    for candidate in candidates:
        if _record_id(candidate) == material_id:
            return candidate
        for inner_key in ("material", "record"):
            inner = candidate.get(inner_key)
            if isinstance(inner, dict) and _record_id(inner) == material_id:
                return inner
    return None


def _registry_props(record):
    """Merge a registry record with its properties, if any.

    Properties may be an object mapping names to numbers (or to
    {"value": ...} objects), or a list of {"name": ..., "value": ...}
    objects as written by the physis-materials registry. Nested
    properties win over top-level keys. Aliases such as density_kg_m3
    for density or youngs_pa for youngs_modulus are handled by
    REGISTRY_PROPERTY_ALIASES at lookup time.
    """
    if not isinstance(record, dict):
        return {}
    merged = dict(record)
    for key in ("properties", "props", "values"):
        inner = record.get(key)
        if isinstance(inner, dict):
            merged.update(inner)
        elif isinstance(inner, list):
            for item in inner:
                if not isinstance(item, dict):
                    continue
                prop_name = item.get("name") or item.get("key") or item.get("id")
                if not isinstance(prop_name, str) or not prop_name:
                    continue
                prop_value = _num(item, "value", "amount", "si_value", "magnitude")
                if prop_value is not None:
                    merged[prop_name] = prop_value
    return merged


def _fmt(value):
    if value is None:
        return "missing"
    return format(value, ".4g")


def verify_outputs(outdir, verbose=False):
    """Verify loop outputs in outdir. Return 0 on PASS, 1 on FAIL.

    All expected failures are reported as FAIL lines; this function
    does not raise tracebacks for bad or missing outputs.
    """
    out = Path(outdir)
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)
        return bool(condition)

    summary = _load_json(out / "loop_summary.json", failures)
    if summary is not None and not isinstance(summary, dict):
        failures.append("loop_summary.json top level is not a JSON object")
        summary = None
    registry_data = _load_json(out / "materials_registry.json", failures)

    record = None
    props = {}
    reg_vals = {}
    revision = None
    if registry_data is not None:
        record = _find_registry_record(registry_data, EXPECTED_MATERIAL_ID)
        check(
            record is not None,
            "materials_registry.json: no record for material " + EXPECTED_MATERIAL_ID,
        )
    if record is not None:
        props = _registry_props(record)
        revision = _num(record, "revision", "rev", "version")
        if revision is None:
            revision = _num(props, "revision", "rev", "version")
        check(
            revision == EXPECTED_REVISION,
            "registry revision for " + EXPECTED_MATERIAL_ID
            + " is " + _fmt(revision) + ", expected 1",
        )
        for canonical, aliases in REGISTRY_PROPERTY_ALIASES.items():
            value = _num(props, *aliases)
            reg_vals[canonical] = value
            check(
                value is not None and value > 0,
                "registry property " + canonical + " missing or not positive: " + _fmt(value),
            )
        poisson_reg = reg_vals.get("poisson_ratio")
        check(
            poisson_reg is None or 0 < poisson_reg < 1.0,
            "registry poisson_ratio out of sane range: " + _fmt(poisson_reg),
        )

    vals = {}
    recomputed_rel_diff = None
    if summary is not None:
        material_id = summary.get("material_id")
        check(
            material_id == EXPECTED_MATERIAL_ID,
            "loop_summary.json material_id is " + repr(material_id)
            + ", expected " + repr(EXPECTED_MATERIAL_ID),
        )
        for key in SUMMARY_NUMERIC_KEYS:
            value = _num(summary, key)
            vals[key] = value
            check(value is not None, "loop_summary.json missing numeric field " + key)
        youngs = vals.get("youngs_pa")
        check(
            youngs is not None and 0.5e9 <= youngs <= 20e9,
            "youngs_pa=" + _fmt(youngs) + " outside sane argon range [5.0e8, 2.0e10] Pa",
        )
        c11 = vals.get("c11_pa")
        check(
            c11 is not None and 0.1e9 <= c11 <= 50e9,
            "c11_pa=" + _fmt(c11) + " outside sane range [1.0e8, 5.0e10] Pa",
        )
        c12 = vals.get("c12_pa")
        check(
            c12 is not None and 0 <= c12 <= 50e9,
            "c12_pa=" + _fmt(c12) + " missing or outside sane range [0, 5.0e10] Pa",
        )
        check(
            c11 is None or c12 is None or c12 < c11,
            "c12_pa should be below c11_pa for this cubic solid",
        )
        bulk = vals.get("bulk_pa")
        check(
            bulk is not None and 0.1e9 <= bulk <= 50e9,
            "bulk_pa=" + _fmt(bulk) + " outside sane range [1.0e8, 5.0e10] Pa",
        )
        density = vals.get("density_kg_m3")
        check(
            density is not None and 100.0 <= density <= 5000.0,
            "density_kg_m3=" + _fmt(density) + " outside sane range [100, 5000]",
        )
        poisson = vals.get("poisson")
        check(
            poisson is not None and 0 < poisson < 0.5,
            "poisson=" + _fmt(poisson) + " outside (0, 0.5)",
        )
        fem_youngs = vals.get("fem_youngs_check_pa")
        check(
            fem_youngs is not None and fem_youngs > 0,
            "fem_youngs_check_pa=" + _fmt(fem_youngs) + " missing or not positive",
        )
        rel_diff = vals.get("fem_rel_diff")
        check(
            rel_diff is not None and 0 <= rel_diff < 0.05,
            "fem_rel_diff=" + _fmt(rel_diff) + " not in [0, 0.05)",
        )
        if youngs is not None and fem_youngs is not None and youngs > 0:
            recomputed_rel_diff = abs(fem_youngs - youngs) / youngs
            check(
                recomputed_rel_diff < 0.05,
                "recomputed FEM rel diff " + _fmt(recomputed_rel_diff) + " not < 0.05",
            )
        aspect = vals.get("optimum_aspect")
        check(
            aspect is not None and 1.3 <= aspect <= 1.7,
            "optimum_aspect=" + _fmt(aspect) + " outside [1.3, 1.7]",
        )
        mass = vals.get("optimum_mass_kg")
        check(
            mass is not None and mass > 0,
            "optimum_mass_kg=" + _fmt(mass) + " missing or not positive",
        )
        stiffness = vals.get("optimum_stiffness_n_m")
        required = vals.get("required_stiffness_n_m")
        check(
            stiffness is not None and required is not None and required > 0
            and stiffness >= required,
            "optimum_stiffness_n_m=" + _fmt(stiffness)
            + " below required_stiffness_n_m=" + _fmt(required),
        )

    npy_path = out / "displacement.npy"
    npy_size = None
    npy_magic_ok = False
    if not npy_path.is_file():
        failures.append("missing file: " + str(npy_path))
    else:
        npy_size = npy_path.stat().st_size
        with npy_path.open("rb") as handle:
            magic = handle.read(len(NPY_MAGIC))
        npy_magic_ok = magic == NPY_MAGIC
        check(npy_size > 100, "displacement.npy size " + str(npy_size) + " <= 100 bytes")
        check(npy_magic_ok, "displacement.npy does not start with NumPy magic bytes")

    print("Materials design loop results")
    print("  out dir: " + str(out))
    print("  stage          detail")
    mid_text = "missing"
    if summary is not None:
        mid_text = str(summary.get("material_id"))
    print(
        "  MD estimate    material=" + mid_text
        + " density=" + _fmt(vals.get("density_kg_m3")) + " kg/m3"
        + " E=" + _fmt(vals.get("youngs_pa")) + " Pa"
        + " nu=" + _fmt(vals.get("poisson"))
        + " K=" + _fmt(vals.get("bulk_pa")) + " Pa"
        + " C11=" + _fmt(vals.get("c11_pa")) + " Pa"
        + " C12=" + _fmt(vals.get("c12_pa")) + " Pa"
    )
    print(
        "  Registry       id=" + EXPECTED_MATERIAL_ID
        + " revision=" + _fmt(revision)
        + " density=" + _fmt(reg_vals.get("density"))
        + " youngs_modulus=" + _fmt(reg_vals.get("youngs_modulus"))
        + " poisson_ratio=" + _fmt(reg_vals.get("poisson_ratio"))
        + " bulk_modulus=" + _fmt(reg_vals.get("bulk_modulus"))
    )
    print(
        "  FEM check      E_fem=" + _fmt(vals.get("fem_youngs_check_pa")) + " Pa"
        + " rel_diff=" + _fmt(vals.get("fem_rel_diff"))
        + " recomputed=" + _fmt(recomputed_rel_diff) + " (must be < 0.05)"
    )
    print(
        "  Optimum        aspect=" + _fmt(vals.get("optimum_aspect"))
        + " mass=" + _fmt(vals.get("optimum_mass_kg")) + " kg"
        + " stiffness=" + _fmt(vals.get("optimum_stiffness_n_m")) + " N/m"
        + " required=" + _fmt(vals.get("required_stiffness_n_m")) + " N/m"
    )
    if npy_size is None:
        print("  Displacement   displacement.npy missing")
    else:
        print(
            "  Displacement   displacement.npy size=" + str(npy_size) + " bytes"
            + " magic_ok=" + str(npy_magic_ok)
        )
    if verbose and summary is not None:
        print("  verbose summary.json: " + json.dumps(summary, sort_keys=True)[:500])
    if verbose and registry_data is not None:
        print("  verbose materials_registry.json: " + json.dumps(registry_data, sort_keys=True)[:500])

    if failures:
        for message in failures:
            print("FAIL: " + message)
        print("RESULT: FAIL (" + str(len(failures)) + " check(s) failed)")
        return 1
    print("RESULT: PASS (all checks passed)")
    return 0


def _run_cargo(out_dir, verbose=False):
    """Run the Rust materials_design example, streaming its output."""
    script_dir = Path(__file__).resolve().parent
    root = find_repo_root(script_dir)
    if root is None:
        print("FAIL: could not locate workspace repo root above " + str(script_dir))
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "cargo", "run", "--quiet", "-p", "physis-sim",
        "--example", "materials_design", "--", str(out_dir),
    ]
    print("Running Rust example: " + " ".join(cmd))
    if verbose:
        print("  cwd=" + str(root))
    start = time.monotonic()
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(root), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
    except OSError as exc:
        print("FAIL: could not start cargo: " + str(exc))
        return 1
    if proc.stdout is not None:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
    return_code = proc.wait()
    elapsed = time.monotonic() - start
    if return_code != 0:
        print("FAIL: cargo run exited with status " + str(return_code) + " after " + format(elapsed, ".1f") + "s")
        return return_code if return_code > 0 else 1
    print("cargo run completed in " + format(elapsed, ".1f") + "s")
    return 0


def _write_dummy_npy(path):
    """Write a minimal valid .npy v1 file: struct header + float64 zeros."""
    header = "{'descr': '<f8', 'fortran_order': False, 'shape': (16, 3), }"
    while (10 + len(header) + 1) % 64 != 0:
        header += " "
    header += chr(10)
    data = struct.pack("<48d", *([0.0] * 48))
    with path.open("wb") as handle:
        handle.write(NPY_MAGIC)
        handle.write(bytes([1, 0]))
        handle.write(struct.pack("<H", len(header)))
        handle.write(header.encode("ascii"))
        handle.write(data)


def _self_test(verbose=False):
    """Fabricate synthetic outputs in a temp dir and verify them."""
    print("SELF-TEST: fabricating synthetic fixture in a temp dir (no cargo run)")
    print("SELF-TEST: fixture is synthetic; a real cargo run is the real evidence")
    summary = {
        "material_id": EXPECTED_MATERIAL_ID,
        "density_kg_m3": 1620.0,
        "youngs_pa": 3.4e9,
        "poisson": 0.33,
        "bulk_pa": 2.667e9,
        "c11_pa": 5.0e9,
        "c12_pa": 1.5e9,
        "fem_youngs_check_pa": 3.434e9,
        "fem_rel_diff": 0.01,
        "optimum_aspect": 1.5,
        "optimum_mass_kg": 0.42,
        "optimum_stiffness_n_m": 1.2e6,
        "required_stiffness_n_m": 1.0e6,
    }
    registry = {
        "materials": [
            {
                "id": EXPECTED_MATERIAL_ID,
                "revision": 1,
                "properties": {
                    "density": 1620.0,
                    "youngs_modulus": 3.4e9,
                    "poisson_ratio": 0.33,
                    "bulk_modulus": 2.667e9,
                },
            }
        ]
    }
    with tempfile.TemporaryDirectory(prefix="materials_loop_selftest_") as tmp:
        out = Path(tmp) / "fake_out"
        out.mkdir()
        (out / "loop_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out / "materials_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
        _write_dummy_npy(out / "displacement.npy")
        print("SELF-TEST: fake outputs in " + str(out))
        return_code = verify_outputs(out, verbose=verbose)
    if return_code == 0:
        print("SELF-TEST: PASS")
    else:
        print("SELF-TEST: FAIL")
    return return_code


def main(argv=None):
    default_out = str(Path(tempfile.gettempdir()) / "materials_loop_out")
    parser = argparse.ArgumentParser(
        description="Drive the Physis materials_design Rust example and verify its outputs."
    )
    parser.add_argument("--out", default=default_out, help="output directory (default: %(default)s)")
    parser.add_argument("--skip-run", action="store_true", help="verify existing outputs in --out without running cargo")
    parser.add_argument("--verbose", action="store_true", help="print extra detail")
    parser.add_argument("--self-test", action="store_true", help="verify a synthetic fixture in a temp dir without cargo")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(verbose=args.verbose)

    out_dir = Path(args.out).expanduser().resolve()
    if not args.skip_run:
        return_code = _run_cargo(out_dir, verbose=args.verbose)
        if return_code != 0:
            return return_code
    elif args.verbose:
        print("--skip-run: verifying existing outputs in " + str(out_dir))
    return verify_outputs(out_dir, verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())
