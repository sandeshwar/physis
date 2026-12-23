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
    grid = report["grid"]
    print(f"physis {version()} - {path}")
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
    print(f"sphere mean temperature: {report['sphere_mean_temperature']} K")
    print(f"water mean temperature: {report['water_mean_temperature']} K")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
