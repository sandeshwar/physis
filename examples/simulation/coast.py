"""Build a self-contained coastal and solar replay from the two solver CSVs."""
import argparse
import csv
import json
import math
from pathlib import Path


def load_coast(path):
    frames = {}
    ridge = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            t = float(row["time_s"])
            frame = frames.setdefault(t, {"time": t})
            kind = row["kind"]
            values = [float(row[k]) for k in
                      ("x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s", "measurement_si")]
            if not all(math.isfinite(x) for x in values):
                raise ValueError("non-finite coastal observation")
            if kind == "terrain":
                if values[1] == 800:
                    ridge.append(values[:3])
            elif kind in {"rock", "aircraft", "tree", "floor", "base", "fish", "cloud"}:
                frame.setdefault(kind, []).append([round(x, 9) for x in values])
    if len(ridge) != 65 or len(frames) < 2:
        raise ValueError("expected a coastal recording with the ridge profile")
    for i, (t, frame) in enumerate(frames.items()):
        if t != i / 10 or any(len(frame.get(k, [])) != n for k, n in
                              (("rock", 12), ("tree", 32), ("fish", 48),
                               ("floor", 8), ("aircraft", 1), ("base", 1))):
            raise ValueError(f"incomplete coastal recording at {t} seconds")
    return list(frames.values()), ridge


def load_orbit(path):
    days = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            days.setdefault(float(row["day"]), {})[row["body"]] = [
                float(row[k]) for k in ("x_m", "y_m", "irradiance_W_m2", "effective_K")]
    result = []
    for day, bodies in sorted(days.items()):
        sun, earth, moon = (bodies[name] for name in ("Sun", "Earth", "Moon"))
        result.append([day, earth[0]-sun[0], earth[1]-sun[1],
                       moon[0]-earth[0], moon[1]-earth[1], earth[2], sun[3]])
    if len(result) != 1462 or result[-1][0] != 365.25:
        raise ValueError("expected one Julian year with six-hour samples")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coast", type=Path)
    parser.add_argument("orbit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frames, ridge = load_coast(args.coast)
    payload = json.dumps([frames, ridge, load_orbit(args.orbit)], allow_nan=False,
                         separators=(",", ":"))
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    with args.output.open("x", encoding="utf-8") as out:
        out.write(template.replace("/*RECORDING*/", payload))


if __name__ == "__main__":
    main()
