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
    grid = report["grid"]
    print(f"physis {version()} - {path}")
    print(f"backend: {report['backend']}")
    print(f"grid: {grid['nx']} x {grid['ny']} cells ({grid['dx']} m per cell)")
    print(f"steps: {report['steps']}")
    print(f"simulated seconds: {report['simulated_seconds']}")
    print(f"max CFL: {report['max_courant']}")
    print(
        f"mass drift: {report['mass_drift']} "
        f"(relative {report['mass_drift_relative']})"
    )
    print(
        f"energy drift: {report['energy_drift']} "
        f"(relative {report['energy_drift_relative']})"
    )
    if "sphere_mean_temperature" in report:
        print(f"sphere mean temperature: {report['sphere_mean_temperature']} K")
        print(f"water mean temperature: {report['water_mean_temperature']} K")
    if "max_velocity" in report:
        print(f"max velocity: {report['max_velocity']} m/s")
        print(f"plume cells: {report['plume_cells']}")
        print(f"body position: {report['body_position']} m")
        print(f"body traction: {report['body_traction']}")
        print(f"body net force: {report['body_net_force']} N")
        print(f"body torque: {report['body_torque']} N m")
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
