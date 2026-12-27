"""Demo: run the hot-sphere example through the C ABI and print the report.

    PYTHONPATH=bindings/python python3 -m physis [examples/hot_sphere_2d.phys]

The numbers are the fields of the ``physis run --json`` report, so the demo
shows the same solver figures as the CLI (with the CPU backend the host uses).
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
    if "backend" in report:
        print(f"backend: {report['backend']}")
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
    if "max_velocity" in report:
        print(f"max velocity: {report['max_velocity']} m/s")
    if "plume_cells" in report:
        print(f"plume cells: {report['plume_cells']}")
        print(f"body position: {report['body_position']} m")
        print(f"body traction: {report['body_traction']}")
        print(f"body net force: {report['body_net_force']} N")
        print(f"body torque: {report['body_torque']} N m")
    if "pressure_iterations_mean" in report:
        print(
            "pressure iterations mean/max: "
            f"{report['pressure_iterations_mean']} / {report['pressure_iterations_max']}"
        )
        print(f"max divergence: {report['max_divergence']} 1/s")
    if "operator_split" in report:
        print(f"operator split: {report['operator_split']}")
    for note in report.get("notes", []):
        print(f"note: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
