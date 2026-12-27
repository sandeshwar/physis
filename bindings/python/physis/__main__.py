"""Demo: run the hot-sphere example through the C ABI and print the drift.

    PYTHONPATH=bindings/python python3 -m physis [examples/hot_sphere_2d.phys]
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import run_file, version


def main(argv: list[str]) -> int:
    repo = Path(__file__).resolve().parents[3]
    path = Path(argv[1]) if len(argv) > 1 else repo / "examples" / "hot_sphere_2d.phys"
    report = run_file(path)
    print(f"physis {version()} - {path}")
    if "grid" in report:
        grid = report["grid"]
        axes = [axis for axis in "xyz" if f"n{axis}" in grid]
        shape = " x ".join(str(grid[f"n{axis}"]) for axis in axes)
        spacing = [grid.get(f"d{axis}", grid["dx"]) for axis in axes]
        sizes = str(grid["dx"]) if len(set(spacing)) == 1 else " x ".join(map(str, spacing))
        print(f"grid: {shape} cells ({sizes} m per cell)")
    print(f"steps: {report['steps']}")
    print(f"simulated seconds: {report['simulated_seconds']}")
    if "max_courant" in report:
        print(f"max CFL: {report['max_courant']}")
    for quantity in ("mass", "energy", "element"):
        key = f"{quantity}_drift"
        if key in report:
            line = f"{quantity} drift: {report[key]}"
            relative = f"{key}_relative"
            if relative in report:
                line += f" (relative {report[relative]})"
            print(line)
    for region in ("sphere", "water"):
        key = f"{region}_mean_temperature"
        if key in report:
            print(f"{region} mean temperature: {report[key]} K")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
