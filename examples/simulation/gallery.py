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


def pack(directory, executable):
    data = {}
    for name, (options, count, columns) in RUNS.items():
        path = directory / (name + ".csv")
        if executable:
            subprocess.run(
                [executable, "simulate", name, *options, "--csv", str(path)], check=True
            )
        samples = array.array("f")
        with path.open(newline="") as source:
            rows = csv.reader(source)
            next(rows)
            n = 0
            for n, row in enumerate(rows, 1):
                # Use one near-central z layer for the pressure map.
                if name == "blast" and (n - 1) // (28 * 28) % 28 != 14:
                    continue
                for j in columns:
                    item = row[j]
                    samples.append(float(item == "true") if item in ("true", "false") else float(item))
        if n != count or not all(map(math.isfinite, samples)):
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
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        measurements = pack(args.samples or Path(temp), None if args.samples else args.binary)
    template = (HERE / "gallery.html.in").read_text(encoding="utf-8")
    with args.output.open("x", encoding="utf-8") as out:
        out.write(template.replace("/*MEASUREMENTS*/", json.dumps(measurements)))
    print(args.output)
