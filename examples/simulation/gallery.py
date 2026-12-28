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
# Each entry specifies CLI options, expected row count and columns to keep.
RUNS = {
    "splash": (["--frames", "64"], 65 * 2099, [2, 3, 4]),
    "collide": (["--frames", "240"], 241 * 3, [2, 4]),
    "weather": (["--duration", "240", "--frames", "96"], 97 * 48**2, [4, 6, 7]),
    "blast": (["--grid", "28", "--frames", "32"], 33 * 28**3, [5]),
    "wave": (["--steps", "144", "--grid", "160"], 145 * 160, [3, 6]),
    "plates": ([], 17**3, [3, 4]),
    "mesh": ([PRISM], 24, [2, 3, 4]),
    "optics": (["--mesh", PRISM], 3, [1, 2, 4, 5, 7, 8]),
}


# These additional scenes use the checked .phys modules, including paths
# relative to the source file. Keep all three coordinates for the plume.
EXTENDED = {
    "prisms": (["collide.phys"], 41 * 2, [4, 7]),
    "cloud3d": (["weather.phys"], 25 * 16**3, [5, 7, 8]),
    "burn": (["blast.phys"], 13 * 16**3, [4, 5, 9]),
}


REALISM = {
    "rotors": (["rotors.phys"], 91 * 2, [2, 3, 4, 10, 11, 12, 13, 14]),
    "cross": ([str(HERE / "cross.obj")], 60 * 3, [2, 3, 4]),
    "cloud": (["cloud.phys"], 61 * 48**2, [4, 6, 7]),
    "reaction": (["reaction.phys"], 25 * 24**3, [4, 11, 12]),
}


FIELDS = {
    "layers": (["layers.phys"], 21 * 24**2, [4, 5]),
    "electrothermal": (["electrothermal.phys"], 13 * 12**3, [4, 6]),
    "snow": (["snow.phys"], 97 * 32**2, [8, 9]),
    "sound": (["sound.phys"], 12 * 32**3, [4, 5]),
    "diffraction": (["diffraction.phys"], 39 * 120**2, [4, 5]),
}
ENGINEERING = {
    # Extra truss samples capture failure times between regular frames.
    "truss": (["truss.phys"], None, [0, 4, 6, 7, 9, 11, 13, 15]),
    "flood": (["flood.phys"], 31 * 100 * 50, [3, 4, 5, 6]),
    "viscous": (["viscous.phys"], 13 * 20**3, [5, 6, 7]),
}
SLICES = {"viscous": 20, "blast": 28, "reaction": 24, "sound": 32, "electrothermal": 12}


def pack(directory, executable, extended=False, gpu_wave=False, realism=False, fields=False, engineering=False):
    data = {}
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
        samples = array.array("f")
        with path.open(newline="") as source:
            rows = csv.reader(source)
            next(rows)
            width = SLICES.get(name)
            n = 0
            for n, row in enumerate(rows, 1):
                # Keep the first z layer above the mid-plane for 3D slices.
                if width and (n - 1) // (width * width) % width != width // 2:
                    continue
                for j in columns:
                    item = row[j]
                    samples.append(float(item == "true") if item in ("true", "false") else float(item))
        if name == "truss":
            times = samples[::63*len(columns)]
            if n % 63 or not 301 <= len(times) <= 364 or any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError(f"invalid truss history in {path}")
        if (count is not None and n != count) or not all(map(math.isfinite, samples)):
            raise ValueError(f"unexpected data in {path}")
        if sys.byteorder != "little":
            samples.byteswap()
        data[name] = base64.b64encode(samples).decode("ascii")
    return data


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
        measurements = pack(args.samples or Path(temp), None if args.samples else args.binary,
                            args.extended, args.gpu_wave, args.realism, args.fields, args.engineering)
    template = (HERE / "gallery.html.in").read_text(encoding="utf-8")
    backend = "GPU wave, CPU for other models" if args.gpu_wave else "CPU simulations"
    if args.samples:
        backend = "Saved samples"
    template = template.replace("/*BACKEND*/", backend)
    if args.realism or args.fields or args.engineering:
        title = "Heat, snow and waves" if args.fields else "Spinning solids, clouds and combustion"
        if args.engineering:
            title = "Structures and flow"
        template = template.replace("Eight experiments", title)
        template = template.replace("The mesh, ray and voltage views explore static results.", "")
    with args.output.open("x", encoding="utf-8") as out:
        out.write(template.replace("/*MEASUREMENTS*/", json.dumps(measurements)))
    print(args.output)
