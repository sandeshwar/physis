"""Build a self-contained, offline gallery from Physis CSV data (Python 3.9+)."""

import argparse
import array
import base64
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PRISM = str(HERE / "prism.obj")

# The gallery shares the studio's canonical 256-entry inferno LUT and video
# constants (see studio.py); both are injected into the page by assemble_page.
from studio import INFERNO as INFERNO_LUT


# Each entry: CLI options, expected row count and the CSV columns to keep, by
# header name. Headers are resolved by name, so a reordered/retyped CSV cannot
# silently plot the wrong variable; duplicate or missing names are errors.
RUNS = {
    "splash": (["--frames", "64"], 65 * 2099, ["x_m", "y_m", "z_m"]),
    "collide": (["--frames", "240"], 241 * 3, ["x_m", "z_m"]),
    "weather": (["--duration", "240", "--frames", "96"], 97 * 48**2,
                ["smoke", "cloud_kg_kg", "rain_kg_kg"]),
    "blast": (["--grid", "28", "--frames", "32"], 33 * 28**3, ["pressure_Pa"]),
    "wave": (["--steps", "144", "--grid", "160"], 145 * 160, ["Ey_V_m", "Bz_T"]),
    "plates": ([], 17**3, ["voltage_V", "Ex_V_m"]),
    "mesh": ([PRISM], 24, ["x_m", "y_m", "z_m"]),
    "optics": (["--mesh", PRISM], 3, ["x_m", "y_m", "out_x", "out_y", "reflected", "reflected_power"]),
}


# These additional scenes use the checked .phys modules, including paths
# relative to the source file. Keep all three coordinates for the plume.
EXTENDED = {
    "prisms": (["collide.phys"], 41 * 2, ["z_m", "vz_m_s"]),
    "cloud3d": (["weather.phys"], 25 * 16**3, ["smoke", "cloud_kg_kg", "rain_kg_kg"]),
    "burn": (["blast.phys"], 13 * 16**3, ["density_kg_m3", "pressure_Pa", "unburned_kg_m3"]),
}


REALISM = {
    "rotors": (["rotors.phys"], 91 * 2, ["x_m", "y_m", "z_m", "wz_rad_s", "qw", "qx", "qy", "qz"]),
    "cross": ([str(HERE / "cross.obj")], 60 * 3, ["x_m", "y_m", "z_m"]),
    "cloud": (["cloud.phys"], 61 * 48**2, ["smoke", "cloud_kg_kg", "rain_kg_kg"]),
    "reaction": (["reaction.phys"], 25 * 24**3, ["density_kg_m3", "products_kg_m3", "temperature_K"]),
}


FIELDS = {
    "layers": (["layers.phys"], 21 * 24**2, ["left_K", "right_K"]),
    "electrothermal": (["electrothermal.phys"], 13 * 12**3, ["temperature_K", "heating_W_m3"]),
    "snow": (["snow.phys"], 97 * 32**2, ["ice_kg_kg", "snow_kg_kg"]),
    "sound": (["sound.phys"], 12 * 32**3, ["active", "pressure_Pa"]),
    "diffraction": (["diffraction.phys"], 39 * 120**2, ["active", "electric_V_m"]),
}
ENGINEERING = {
    # Extra truss samples capture failure times between regular frames.
    "truss": (["truss.phys"], None, ["time_s", "ax_m", "az_m", "bx_m", "bz_m", "stress_Pa", "damage", "broken"]),
    "flood": (["flood.phys"], 31 * 100 * 50, ["bed_m", "depth_m", "vx_m_s", "vy_m_s"]),
    "viscous": (["viscous.phys"], 13 * 20**3, ["pressure_Pa", "vx_m_s", "vy_m_s"]),
}
SLICES = {"viscous": 20, "blast": 28, "reaction": 24, "sound": 32, "electrothermal": 12}


def read_columns(path, names, slice_width=None):
    """Read CSV columns by header name; return (float32 samples, rows, times).

    Every value is validated: the header must contain every requested name,
    every row must have the header's field count, and every selected value
    must parse as a number (or true/false -> 1/0). ``times`` holds the unique
    simulated times from ``time_s`` in row order (empty when the file has no
    time column). 3D fields keep only the z layer above the mid-plane when
    ``slice_width`` is given, matching the packed layout the page expects.
    """
    path = Path(path)
    with path.open(newline="") as source:
        reader = csv.reader(source)
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError(f"{path}: empty CSV, expected a header row") from error
        if not header:
            raise ValueError(f"{path}: CSV header is empty")
        missing = [name for name in names if name not in header]
        if missing:
            raise ValueError(f"{path}: CSV header is missing {missing}; header is {header}")
        indexes = [header.index(name) for name in names]
        time_index = header.index("time_s") if "time_s" in header else None
        samples = array.array("f")
        times = []
        rows = 0
        for rows, row in enumerate(reader, 1):
            if len(row) != len(header):
                raise ValueError(f"{path}: row {rows + 1} has {len(row)} fields, expected {len(header)}")
            if slice_width and (rows - 1) // (slice_width * slice_width) % slice_width != slice_width // 2:
                continue
            for index in indexes:
                item = row[index].strip()
                if item in ("true", "false"):
                    samples.append(float(item == "true"))
                else:
                    try:
                        samples.append(float(item))
                    except ValueError as error:
                        raise ValueError(f"{path}: row {rows + 1} column {header[index]!r} is not numeric: {item!r}") from error
            if time_index is not None:
                try:
                    time = float(row[time_index])
                except ValueError as error:
                    raise ValueError(f"{path}: row {rows + 1} has a non-numeric time") from error
                if not times or time != times[-1]:
                    times.append(time)
        if rows == 0:
            raise ValueError(f"{path}: CSV has a header but no data rows")
    return samples, rows, times


def read_time_max(path, names):
    """Largest time across the named time columns (e.g. wave t_E_s / t_B_s)."""
    path = Path(path)
    with path.open(newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        indexes = []
        for name in names:
            if name not in header:
                raise ValueError(f"{path}: CSV header is missing time column {name!r}; header is {header}")
            indexes.append(header.index(name))
        largest = None
        for line, row in enumerate(reader, 2):
            for index in indexes:
                try:
                    value = float(row[index])
                except (ValueError, IndexError) as error:
                    raise ValueError(f"{path}: row {line} has a bad time value") from error
                largest = value if largest is None else max(largest, value)
    if largest is None:
        raise ValueError(f"{path}: no time samples")
    return largest


def pack(directory, executable, extended=False, gpu_wave=False, realism=False, fields=False, engineering=False):
    """Run or read every scene and return ({name: base64 float32}, {name: times})."""
    data = {}
    times = {}
    runs = RUNS | EXTENDED if extended else RUNS
    if realism or fields:
        runs = REALISM if realism else FIELDS
    if engineering:
        runs = ENGINEERING
    for name, (options, count, columns) in runs.items():
        path = directory / (name + ".csv")
        if executable:
            if name == "cross":
                command = ["simulate", "mesh", *options]
            elif name in EXTENDED or name in REALISM or name in FIELDS or name in ENGINEERING:
                command = ["run", str(HERE / options[0]), "--backend", "cpu"]
            elif name == "wave" and gpu_wave:
                command = ["run", str(HERE / "wave.phys"), "--backend", "gpu"]
            else:
                command = ["simulate", name, *options]
            subprocess.run([executable, *command, "--csv", str(path)], check=True)
        if name == "wave":
            samples, n, _ = read_columns(path, columns)
            times[name] = [0.0, read_time_max(path, ("t_E_s", "t_B_s"))]
        else:
            samples, n, unique_times = read_columns(path, columns, SLICES.get(name))
            if unique_times:
                times[name] = unique_times
        if name == "truss":
            history = times.get(name, [])
            if n % 63 or not 301 <= len(history) <= 364 or any(b <= a for a, b in zip(history, history[1:])):
                raise ValueError(f"invalid truss history in {path}")
        if (count is not None and n != count) or not all(map(math.isfinite, samples)):
            raise ValueError(f"unexpected data in {path}")
        if sys.byteorder != "little":
            samples.byteswap()
        data[name] = base64.b64encode(samples).decode("ascii")
    return data, times


def assemble_page(template, measurements, times, view, backend):
    """Fill the gallery template with packed data, timestamps, LUT and labels."""
    page = template.replace("/*BACKEND*/", backend).replace("/*VIEW*/", view)
    page = page.replace("/*MEASUREMENTS*/", json.dumps(measurements))
    page = page.replace("/*TIMES*/{}", json.dumps(times))
    page = page.replace("/*LUT*/null", json.dumps([list(rgb) for rgb in INFERNO_LUT]))
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/physis")
    parser.add_argument("--output", type=Path, default=Path("physis-gallery.html"))
    parser.add_argument("--samples", type=Path, help="reuse CSV files from these exact runs")
    views = parser.add_mutually_exclusive_group()
    views.add_argument("--engineering", action="store_true", help="play truss failure, flooding and a gas pressure wave")
    views.add_argument("--realism", action="store_true", help="play rotating crosses, warm rain and reacting gas")
    views.add_argument("--fields", action="store_true", help="play heat exchange, current, snow, sound and diffraction")
    views.add_argument("--extended", action="store_true", help="add moving prisms, 3D weather and combustion")
    parser.add_argument("--gpu-wave", action="store_true", help="run the electromagnetic wave on a GPU backend")
    args = parser.parse_args()
    if args.gpu_wave and (args.samples or args.realism or args.fields or args.engineering):
        parser.error("--gpu-wave requires a fresh run that includes the wave")
    with tempfile.TemporaryDirectory() as temp:
        measurements, times = pack(args.samples or Path(temp), None if args.samples else args.binary,
                                   args.extended, args.gpu_wave, args.realism, args.fields, args.engineering)
    template = (HERE / "gallery.html.in").read_text(encoding="utf-8")
    backend = "GPU wave, CPU for other models" if args.gpu_wave else "CPU simulations"
    if args.samples:
        backend = "Saved samples"
    if args.fields:
        view = "Heat, snow and waves"
    elif args.realism:
        view = "Spinning solids, clouds and combustion"
    elif args.engineering:
        view = "Structures and flow"
    elif args.extended:
        view = "Extended experiments"
    else:
        view = "Experiments"
    page = assemble_page(template, measurements, times, view, backend)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(page)
    print(args.output)
