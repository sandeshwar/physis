"""Build a self-contained, offline WebGL2 cinematic viewer from Physis runs.

Usage (from the repository root):

    python3 examples/simulation/cinematic.py --binary target/debug/physis \
        --output /tmp/physis-cinematic.html

The script runs the existing Physis CLI into a temporary directory, validates
and quantises the CSV samples, and writes one HTML file that embeds the
renderer (examples/simulation/renderer.js), the page shell
(examples/simulation/cinematic.html.in) and all packed data. There are no
network requests, external libraries, fonts, textures or CDN dependencies.

Scenes
------
rigid    simulate collide: five PBR bodies (three spheres, two crates) over a
         slate floor. Instanced GGX metallic-roughness shading, procedural
         environment IBL, soft PCF shadow map, ACES tone mapping, orbit camera.
splash   simulate splash (2,099 WCSPH particles): screen-space fluid surface -
         depth splat, separable bilateral depth smoothing, normals from the
         smoothed depth, Fresnel reflection of the environment, screen-space
         refraction of the opaque tank/floor, Beer-Lambert tint, foam from
         particle speed and soft depth against geometry.
gas      simulate blast --finite-rate --muscl (grid 28 by default): volumetric
         ray marching of density, pressure, temperature, fuel and products.
         Modes: blackbody fire + soot-like extinction, Schlieren-style density
         gradient line integral, and false-colour pressure.
weather  run examples/simulation/weather.phys (grid 16 by default): volumetric
         cloud / rain / smoke ray marching with directional sun, Henyey-
         Greenstein scattering, extinction and self-shadowing.

Packing and data contract (physis-cinematic/1)
----------------------------------------------
All buffers are little-endian arrays decoded in the browser; each buffer is a
base64 string plus an explicit shape and encoding. Scalar channels are
quantised to uint16 over the exact min/max observed in the CSV (documented in
the JSON as "range" or "bounds") and decoded back to physical units before
upload to RGBA16F 3D textures. Nothing is clipped or rescaled silently: the
ranges come from the data and are exposed in the HUD colour bars. Splash
positions are uint16 over the observed per-axis bounds, speed is uint8 over
[0, max speed], and rigid transforms are float32 (small).

CSS/HTML colours and lighting are deliberately cinematic; transfer functions
for the volumes (emission gain, extinction per metre, foam thresholds) are
illustrative visual mappings rather than calibrated radiative transfer. They
are listed in the scene metadata and the viewer's "About this view" text.

For fast iteration on the renderer, pass --cache DIR to reuse CSV files (and
captured stdout) from a previous run with identical simulation parameters.
"""
from __future__ import annotations

import argparse
import array
import base64
import csv
import datetime
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORMAT = "physis-cinematic/1"
SCENE_IDS = ("rigid", "splash", "gas", "weather")
GRAVITY = 9.80665

RIGID = {
    "duration": 2.0,
    "restitution": 0.55,
    "friction": 0.5,
    "spheres": [
        {"name": "Chrome steel sphere", "material": 0, "x": -1.15, "y": -0.10, "z": 2.95,
         "r": 0.42, "m": 7.5, "v": [0.10, 0.0, 0.0]},
        {"name": "Gold sphere", "material": 1, "x": 0.05, "y": -0.30, "z": 3.45,
         "r": 0.32, "m": 4.8, "v": [0.0, 0.08, 0.0]},
        {"name": "Glazed terracotta sphere", "material": 2, "x": 1.15, "y": 0.10, "z": 2.60,
         "r": 0.28, "m": 1.6, "v": [0.0, 0.0, 0.0]},
    ],
    "boxes": [
        {"name": "Walnut crate", "material": 3, "x": 0.62, "y": 1.00, "z": 3.25,
         "half": [0.40, 0.40, 0.40], "m": 3.5, "v": [0.0, 0.0, 0.0]},
        {"name": "Dark oak crate", "material": 4, "x": -0.62, "y": 1.00, "z": 3.65,
         "half": [0.32, 0.32, 0.32], "m": 2.4, "v": [0.0, 0.0, 0.0]},
    ],
    "floor_material": 5,
}

# albedo is linear RGB; pattern 0 plain, 1 wood, 2 slate/concrete (see renderer.js).
RIGID_MATERIALS = [
    {"name": "Chrome steel", "albedo": [0.78, 0.80, 0.84], "metallic": 1.0,
     "roughness": 0.07, "pattern": 0, "patternScale": 1.0, "patternSeed": 0.0},
    {"name": "Brushed gold", "albedo": [1.00, 0.70, 0.28], "metallic": 1.0,
     "roughness": 0.14, "pattern": 0, "patternScale": 1.0, "patternSeed": 0.0},
    {"name": "Glazed terracotta", "albedo": [0.42, 0.055, 0.035], "metallic": 0.0,
     "roughness": 0.16, "pattern": 0, "patternScale": 1.0, "patternSeed": 0.0},
    {"name": "Walnut", "albedo": [0.36, 0.20, 0.09], "metallic": 0.0,
     "roughness": 0.50, "pattern": 1, "patternScale": 1.0, "patternSeed": 0.0},
    {"name": "Dark oak", "albedo": [0.20, 0.12, 0.065], "metallic": 0.0,
     "roughness": 0.62, "pattern": 1, "patternScale": 1.25, "patternSeed": 3.0},
    {"name": "Studio slate", "albedo": [0.048, 0.052, 0.062], "metallic": 0.0,
     "roughness": 0.68, "pattern": 2, "patternScale": 1.0, "patternSeed": 0.0},
]

TANK = [1.2, 0.8, 1.0]
SPLASH_SPACING = 0.05

BLACKBODY_TMIN = 550.0


def unit(v):
    length = math.sqrt(sum(c * c for c in v))
    if length <= 0.0:
        raise ValueError("zero vector")
    return [c / length for c in v]


def approx(x, digits=6):
    return round(float(x), digits)


def fmt_arg(value):
    return format(float(value), ".10g")


def pack_buffer(typecode, encoding, data, shape, **extra):
    arr = array.array(typecode, data)
    if typecode == "H" and arr.itemsize != 2:
        raise RuntimeError("this platform does not provide 16-bit array items")
    if typecode == "f" and arr.itemsize != 4:
        raise RuntimeError("this platform does not provide 32-bit float array items")
    if sys.byteorder != "little" and arr.itemsize > 1:
        arr.byteswap()
    info = {
        "encoding": encoding,
        "shape": [int(v) for v in shape],
        "count": len(arr),
        "data": base64.b64encode(arr.tobytes()).decode("ascii"),
    }
    info.update(extra)
    return info


def quantize_axis(values, lo, hi):
    span = hi - lo
    if span <= 0.0:
        return [0] * len(values)
    inv = 65535.0 / span
    out = []
    for value in values:
        q = int(round((value - lo) * inv))
        out.append(0 if q < 0 else (65535 if q > 65535 else q))
    return out


def quantize_u8(values, hi):
    if hi <= 0.0:
        return [0] * len(values)
    inv = 255.0 / hi
    out = []
    for value in values:
        q = int(round(value * inv))
        out.append(0 if q < 0 else (255 if q > 255 else q))
    return out


def read_table(path, required):
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(str(path) + ": empty CSV") from None
        index = {name: i for i, name in enumerate(header)}
        missing = [name for name in required if name not in index]
        if missing:
            raise ValueError(str(path) + ": missing CSV columns " + repr(missing)
                               + "; header is " + repr(header))
        rows = list(reader)
    for n, row in enumerate(rows, 2):
        if len(row) != len(header):
            raise ValueError(str(path) + ":" + str(n) + ": wrong number of columns")
    return header, index, rows


def num(text, what):
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise ValueError(what + ": not a number (" + repr(text) + ")") from None
    if not math.isfinite(value):
        raise ValueError(what + ": non-finite value")
    return value


def group_frames(rows, time_index, path):
    groups = []
    last = None
    for n, row in enumerate(rows, 2):
        t = num(row[time_index], str(path) + ":" + str(n) + " time_s")
        if last is None or t != last:
            if last is not None and t <= last:
                raise ValueError(str(path) + ":" + str(n) + ": times are not strictly increasing")
            groups.append((t, []))
            last = t
        groups[-1][1].append(row)
    if not groups:
        raise ValueError(str(path) + ": no samples")
    return groups


def grid_axes(frame_rows, cols, axes, path):
    xs = sorted({num(row[cols[axes[0]]], str(path) + " x") for row in frame_rows})
    ys = sorted({num(row[cols[axes[1]]], str(path) + " y") for row in frame_rows})
    zs = sorted({num(row[cols[axes[2]]], str(path) + " z") for row in frame_rows})
    if len(xs) * len(ys) * len(zs) != len(frame_rows):
        raise ValueError(str(path) + ": sample count is not a Cartesian grid")
    return xs, ys, zs


def check_grid_order(frame_rows, cols, xs, ys, zs, axes, path, frame):
    k = 0
    for z in zs:
        for y in ys:
            for x in xs:
                row = frame_rows[k]
                k += 1
                gx = num(row[cols[axes[0]]], str(path) + " x")
                gy = num(row[cols[axes[1]]], str(path) + " y")
                gz = num(row[cols[axes[2]]], str(path) + " z")
                tol = 1e-9 * max(1.0, abs(x), abs(y), abs(z))
                if abs(gx - x) > tol or abs(gy - y) > tol or abs(gz - z) > tol:
                    raise ValueError(
                        str(path) + ": frame " + str(frame)
                        + ": rows are not x-fastest, then y, then z grid ordered")


def axis_extent(values):
    if len(values) < 2:
        return [values[0] - 0.5, values[0] + 0.5], 1.0
    step = (values[-1] - values[0]) / (len(values) - 1)
    return [values[0] - 0.5 * step, values[-1] + 0.5 * step], step


def fit_camera(points, fov_deg, yaw_deg, pitch_deg, margin=1.05, target=None, min_radius=0.2):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    if target is None:
        target = [(min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5]
    radius = max(math.dist(target, p) for p in points)
    radius = max(radius, min_radius)
    distance = radius / math.sin(math.radians(fov_deg) * 0.5) * margin
    return {
        "target": [approx(c, 4) for c in target],
        "distance": approx(distance, 4),
        "yawDeg": yaw_deg,
        "pitchDeg": pitch_deg,
        "fovDeg": fov_deg,
        "minDistance": approx(max(0.15, distance * 0.35), 4),
        "maxDistance": approx(distance * 3.5, 4),
    }


def resolve_binary(path):
    p = Path(path)
    if p.is_absolute():
        if not p.is_file():
            raise FileNotFoundError("physis binary not found: " + str(p))
        return p
    if p.is_file():
        return p.resolve()
    candidate = ROOT / p
    if candidate.is_file():
        return candidate.resolve()
    raise FileNotFoundError(
        "physis binary not found: " + str(path)
        + " (build it first, e.g. cargo build -p physis-cli, or pass --binary)")


def run_physis(binary, args, label, timeout):
    cmd = [str(binary), *args]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(label + " timed out after " + str(timeout) + " s: " + " ".join(cmd)) from None
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError("physis " + label + " failed with exit code "
                           + str(result.returncode) + ": " + " ".join(cmd)
                           + (("\n" + detail[-2000:]) if detail else ""))
    return result.stdout


def cached_run(binary, args, csv_path, cache_dir, name, label, timeout, log):
    """Run physis into csv_path, reusing DIR/name.csv + DIR/name.log with --cache."""
    cache_csv = cache_dir / (name + ".csv") if cache_dir else None
    cache_log = cache_dir / (name + ".log") if cache_dir else None
    if cache_csv is not None and cache_csv.is_file() and cache_log.is_file():
        shutil.copyfile(cache_csv, csv_path)
        log("  " + label + ": reused " + str(cache_csv))
        return cache_log.read_text(encoding="utf-8")
    stdout = run_physis(binary, [*args, "--csv", str(csv_path)], label, timeout)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(csv_path, cache_csv)
        cache_log.write_text(stdout, encoding="utf-8")
    return stdout


# ---------------------------------------------------------------------------
# rigid impact


def rigid_args(frames):
    args = [
        "simulate", "collide", "--floor=0",
        "--gravity=" + fmt_arg(GRAVITY),
        "--restitution=" + fmt_arg(RIGID["restitution"]),
        "--friction=" + fmt_arg(RIGID["friction"]),
        "--duration=" + fmt_arg(RIGID["duration"]),
        "--frames=" + str(int(frames)),
    ]
    for s in RIGID["spheres"]:
        args.append("--sphere=" + ",".join(fmt_arg(v) for v in (
            s["x"], s["y"], s["z"], s["r"], s["m"], *s["v"])))
    for b in RIGID["boxes"]:
        args.append("--box=" + ",".join(fmt_arg(v) for v in (
            b["x"], b["y"], b["z"], *b["half"], b["m"], *b["v"])))
    return args


def rigid_bodies():
    bodies = []
    ident = 0
    for s in RIGID["spheres"]:
        bodies.append({
            "id": ident, "kind": "sphere", "name": s["name"], "material": s["material"],
            "radius": s["r"], "half": [s["r"], s["r"], s["r"]], "mass": s["m"], "fixed": False,
        })
        ident += 1
    for b in RIGID["boxes"]:
        bodies.append({
            "id": ident, "kind": "box", "name": b["name"], "material": b["material"],
            "radius": None, "half": list(b["half"]), "mass": b["m"], "fixed": False,
        })
        ident += 1
    bodies.append({
        "id": ident, "kind": "floor", "name": "Studio floor", "material": RIGID["floor_material"],
        "radius": None, "half": [0.0, 0.0, 0.0], "mass": 0.0, "fixed": True,
    })
    return bodies


def pack_rigid(binary, work, frames, cache_dir, log):
    frames = max(1, int(frames))
    csv_path = work / "rigid.csv"
    args = rigid_args(frames)
    stdout = cached_run(binary, args, csv_path, cache_dir, "rigid", "rigid impact", 300, log)
    header, cols, rows = read_table(csv_path, [
        "time_s", "id", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s"])
    groups = group_frames(rows, cols["time_s"], csv_path)
    if len(groups) != frames + 1:
        raise ValueError(str(csv_path) + ": expected " + str(frames + 1)
                         + " samples (initial state plus frames), found " + str(len(groups)))
    bodies = rigid_bodies()
    body_ids = [b["id"] for b in bodies]
    count = len(bodies)
    has_quat = all(key in cols for key in ("qw", "qx", "qy", "qz"))
    times = []
    positions = []
    rotations = []
    max_speed = []
    max_height = []
    for f, (t, frame_rows) in enumerate(groups):
        if len(frame_rows) != count:
            raise ValueError(str(csv_path) + ": frame " + str(f) + " has " + str(len(frame_rows))
                             + " rows; expected " + str(count) + " bodies")
        by_id = {}
        for row in frame_rows:
            ident = int(num(row[cols["id"]], "body id"))
            if ident in by_id:
                raise ValueError(str(csv_path) + ": duplicate body id " + str(ident))
            by_id[ident] = row
        if sorted(by_id) != body_ids:
            raise ValueError(str(csv_path) + ": body ids " + repr(sorted(by_id))
                             + " do not match the scene specification")
        times.append(t)
        speed_peak = 0.0
        height_peak = 0.0
        for body in bodies:
            row = by_id[body["id"]]
            x = num(row[cols["x_m"]], "x_m")
            y = num(row[cols["y_m"]], "y_m")
            z = num(row[cols["z_m"]], "z_m")
            positions.extend((x, y, z))
            if has_quat:
                q = [num(row[cols[key]], key) for key in ("qw", "qx", "qy", "qz")]
                norm = math.sqrt(sum(c * c for c in q))
                if abs(norm - 1.0) > 1e-4:
                    raise ValueError(str(csv_path) + ": unnormalised orientation quaternion")
                rotations.extend(q)
            if not body["fixed"]:
                vx = num(row[cols["vx_m_s"]], "vx_m_s")
                vy = num(row[cols["vy_m_s"]], "vy_m_s")
                vz = num(row[cols["vz_m_s"]], "vz_m_s")
                speed_peak = max(speed_peak, math.sqrt(vx * vx + vy * vy + vz * vz))
                height_peak = max(height_peak, z)
        max_speed.append(approx(speed_peak, 4))
        max_height.append(approx(height_peak, 4))
    if len(positions) != len(times) * count * 3:
        raise ValueError("rigid transform buffer size mismatch")
    if not (all(v >= 0 for v in max_height)):
        raise ValueError(str(csv_path) + ": body below the floor plane")

    # Camera framing from the actual body extents (all frames, plus radii).
    points = []
    for f in range(len(times)):
        for body in bodies:
            if body["fixed"]:
                continue
            base = (f * count + body["id"]) * 3
            x, y, z = positions[base:base + 3]
            ext = body["half"] if body["kind"] == "box" else [body["radius"]] * 3
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        points.append([x + sx * ext[0], y + sy * ext[1], z + sz * ext[2]])
    camera = fit_camera(points, fov_deg=39.0, yaw_deg=-67.0, pitch_deg=15.0, margin=0.86)
    # Frame slightly below the bounding-box centre so the floor anchors the shot.
    camera["target"][2] = approx(max(min(camera["target"][2], 1.95), 1.55), 4)

    contact_match = re.search(r"(\d+) contact samples", stdout)
    contacts = int(contact_match.group(1)) if contact_match else None
    buffers = {
        "transforms": pack_buffer("f", "f32le", positions, [len(times), count, 3]),
    }
    if has_quat:
        buffers["rotations"] = pack_buffer("f", "f32le", rotations, [len(times), count, 4])

    env = {
        "mode": "studio",
        "studio": 1.0,
        "zenith": [0.010, 0.014, 0.026],
        "horizon": [0.035, 0.042, 0.056],
        "ground": [0.005, 0.005, 0.007],
        "sunDir": unit([-0.45, -0.50, 0.74]),
        "sunColor": [5.6, 5.0, 4.2],
    }
    scene = {
        "id": "rigid",
        "kind": "rigid",
        "title": "Impact study",
        "eyebrow": "RIGID BODY · CONTACT",
        "subtitle": "Three spheres and two crates drop, bounce and settle on a slate floor.",
        "about": "Physis impulse-based 3D contact with Coulomb friction and restitution. "
                 "Shading is an offline PBR approximation: GGX metallic-roughness, a "
                 "procedural studio environment for image-based lighting, and a soft PCF "
                 "shadow map. Positions come from the CSV; orientations are identity "
                 "because no rotating mesh is present in this run.",
        "times": times,
        "playbackSeconds": 6.2,
        "camera": camera,
        "env": env,
        "exposure": 0.94,
        "bloom": 0.32,
        "limits": [
            "Sphere/box orientation is not in the CSV for this run; all bodies are drawn axis-aligned (spheres are rotationally symmetric).",
            "Contact samples are counted by the solver; contact manifolds, rolling resistance and friction are not drawn.",
        ],
        "rigid": {
            "frames": frames,
            "duration": RIGID["duration"],
            "gravity": GRAVITY,
            "restitution": RIGID["restitution"],
            "friction": RIGID["friction"],
            "contactSamples": contacts,
            "materials": RIGID_MATERIALS,
            "bodies": bodies,
            "floorExtent": 14.0,
            "floorZ": 0.0,
            "hasRotations": has_quat,
            "frameStats": {
                "maxSpeedMps": max_speed,
                "maxHeightM": max_height,
            },
            "buffers": buffers,
            "sim": {"command": "physis " + " ".join(args)},
        },
    }
    log("  rigid: " + str(len(times)) + " frames, " + str(count) + " bodies, "
        + ("reused" if cache_dir and (cache_dir / "rigid.csv").is_file() else "simulated"))
    return scene


# ---------------------------------------------------------------------------
# splash


def pack_splash(binary, work, frames, cache_dir, log):
    frames = max(1, int(frames))
    csv_path = work / "splash.csv"
    args = ["simulate", "splash", "--frames", str(frames)]
    stdout = cached_run(binary, args, csv_path, cache_dir, "splash", "splash", 1200, log)
    header, cols, rows = read_table(csv_path, [
        "time_s", "id", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s"])
    groups = group_frames(rows, cols["time_s"], csv_path)
    if len(groups) != frames + 1:
        raise ValueError(str(csv_path) + ": expected " + str(frames + 1)
                         + " samples (initial state plus frames), found " + str(len(groups)))
    count = None
    times = []
    xs = []
    ys = []
    zs = []
    speeds = []
    max_speed = []
    mean_height = []
    max_height = []
    for f, (t, frame_rows) in enumerate(groups):
        n = len(frame_rows)
        if count is None:
            count = n
        elif n != count:
            raise ValueError(str(csv_path) + ": particle count changed between frames")
        ids = set()
        frame_speeds = []
        heights = []
        for row in frame_rows:
            ident = int(num(row[cols["id"]], "particle id"))
            if ident < 0 or ident >= n or ident in ids:
                raise ValueError(str(csv_path) + ": particle ids are not 0..N-1 in each frame")
            ids.add(ident)
            x = num(row[cols["x_m"]], "x_m")
            y = num(row[cols["y_m"]], "y_m")
            z = num(row[cols["z_m"]], "z_m")
            vx = num(row[cols["vx_m_s"]], "vx_m_s")
            vy = num(row[cols["vy_m_s"]], "vy_m_s")
            vz = num(row[cols["vz_m_s"]], "vz_m_s")
            xs.append(x)
            ys.append(y)
            zs.append(z)
            speed = math.sqrt(vx * vx + vy * vy + vz * vz)
            speeds.append(speed)
            frame_speeds.append(speed)
            heights.append(z)
        times.append(t)
        max_speed.append(approx(max(frame_speeds), 4))
        mean_height.append(approx(sum(heights) / len(heights), 4))
        max_height.append(approx(max(heights), 4))
    if count is None or count < 2000:
        raise ValueError(str(csv_path) + ": splash scene needs at least 2,000 particles (found "
                         + str(count) + "); screen-space fluid reconstruction targets ~2,099")
    if count != 2099 and count < 2099:
        raise ValueError(str(csv_path) + ": expected the 2,099-particle Liquid::splash setup")
    for axis, values in (("x", xs), ("y", ys), ("z", zs)):
        span = max(values) - min(values)
        if span <= 0.0:
            raise ValueError(str(csv_path) + ": degenerate " + axis + " extent")
    vmax = max(speeds)
    if vmax <= 0.0:
        raise ValueError(str(csv_path) + ": particles never move; cannot drive foam")
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    zmin, zmax = min(zs), max(zs)
    bounds = {"min": [approx(xmin, 4), approx(ymin, 4), approx(zmin, 4)],
              "max": [approx(xmax, 4), approx(ymax, 4), approx(zmax, 4)]}
    qx = quantize_axis(xs, xmin, xmax)
    qy = quantize_axis(ys, ymin, ymax)
    qz = quantize_axis(zs, zmin, zmax)
    positions = array.array("H")
    for f in range(len(times)):
        base = f * count
        for i in range(count):
            j = base + i
            positions.append(qx[j])
            positions.append(qy[j])
            positions.append(qz[j])
    speed_q = array.array("B", quantize_u8(speeds, vmax))
    # Foam weighting is a smoothstep on speed; store the thresholds as fractions.
    foam_start = 0.36
    foam_full = 0.82
    spacing = SPLASH_SPACING
    particle_radius = spacing * (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
    splash = {
        "frames": frames,
        "count": count,
        "duration": times[-1] + (times[1] - times[0] if len(times) > 1 else 0.0),
        "tank": TANK,
        "spacingM": spacing,
        "particleRadiusM": approx(particle_radius, 5),
        "splatRadiusM": approx(spacing * 0.96, 5),
        "restDensityKgM3": 1000.0,
        "kinematicViscosityM2S": 1e-6,
        "gravityMps2": GRAVITY,
        "surfaceTensionNm": 0.0,
        "airDensityKgM3": 0.0,
        "bounds": bounds,
        "speedRange": [0.0, approx(vmax, 5)],
        "foamSpeed": [approx(foam_start * vmax, 4), approx(foam_full * vmax, 4)],
        "foamRange": [foam_start, foam_full],
        "frameStats": {
            "maxSpeedMps": max_speed,
            "meanHeightM": mean_height,
            "maxHeightM": max_height,
        },
        "buffers": {
            "positions": pack_buffer("H", "u16le", positions, [len(times), count, 3]),
            "speed": pack_buffer("B", "u8le", speed_q, [len(times), count]),
        },
        "sim": {"command": "physis " + " ".join(args)},
    }
    points = []
    for x in (0.0, TANK[0]):
        for y in (0.0, TANK[1]):
            for z in (0.0, TANK[2]):
                points.append([x, y, z])
    camera = fit_camera(points, fov_deg=34.0, yaw_deg=-55.0, pitch_deg=22.0, margin=1.16,
                        target=[0.60, 0.40, 0.44])
    env = {
        "mode": "sky",
        "studio": 0.0,
        "zenith": [0.10, 0.18, 0.32],
        "horizon": [0.62, 0.68, 0.76],
        "ground": [0.045, 0.05, 0.055],
        "sunDir": unit([-0.55, -0.40, 0.73]),
        "sunColor": [7.4, 6.4, 5.2],
    }
    scene = {
        "id": "splash",
        "kind": "splash",
        "title": "Tank splash",
        "eyebrow": "FREE SURFACE · WCSPH",
        "subtitle": "A 2,099-particle water drop strikes a shallow pool in a 1.2 m tank.",
        "about": "Physis 3D weakly compressible SPH, rendered as a screen-space fluid: "
                 "particles splat depth and thickness, a separable bilateral filter smooths "
                 "the depth, normals are reconstructed from that depth, and the surface "
                 "reflects the procedural sky while refracting the opaque tank/floor with "
                 "Fresnel and Beer-Lambert tinting. Foam is driven by particle speed. "
                 "Surface tension and air drag are off in this run (CLI defaults), so the "
                 "particles are coarse (5 cm spacing) and the surface is a reconstruction, "
                 "not a resolved interface.",
        "times": times,
        "playbackSeconds": 5.6,
        "camera": camera,
        "env": env,
        "exposure": 0.92,
        "bloom": 0.42,
        "limits": [
            "The particle set is coarse (5 cm spacing); the smooth surface is a screen-space reconstruction of the particle cloud, not a converged free-surface solution.",
            "Surface tension and air drag are disabled by this run's CLI defaults.",
            "Refraction is screen-space: only opaque surfaces already visible on screen are refracted; off-screen samples fall back to the procedural sky.",
            "Water absorption is exaggerated for readability (real pure water absorbs much less red light over a 1 m tank).",
        ],
        "colorbar": {
            "label": "Particle speed · foam source",
            "unit": "m/s",
            "min": 0.0,
            "max": approx(vmax, 4),
            "ramp": "foam",
        },
        "splash": splash,
    }
    log("  splash: " + str(len(times)) + " frames, " + str(count) + " particles, vmax "
        + str(approx(vmax, 2)) + " m/s")
    return scene


# ---------------------------------------------------------------------------
# gas blast / combustion


def gas_args(grid, frames):
    return [
        "simulate", "blast", "--grid", str(int(grid)), "--frames", str(int(frames)),
        "--finite-rate", "--muscl",
    ]


def gradient_max(density_frames, nx, ny, nz, cell):
    best = 0.0
    for rho in density_frames:
        for z in range(nz):
            zm = (z - 1 if z > 0 else z) * ny
            zp = (z + 1 if z + 1 < nz else z) * ny
            for y in range(ny):
                ym = (y - 1 if y > 0 else y)
                yp = (y + 1 if y + 1 < ny else y)
                base = (z * ny + y) * nx
                base_mz = (zm + y) * nx
                base_pz = (zp + y) * nx
                base_my = (z * ny + ym) * nx
                base_py = (z * ny + yp) * nx
                for x in range(nx):
                    xm = x - 1 if x > 0 else x
                    xp = x + 1 if x + 1 < nx else x
                    gx = (rho[base + xp] - rho[base + xm]) / (2.0 * cell)
                    gy = (rho[base_py + x] - rho[base_my + x]) / (2.0 * cell)
                    gz = (rho[base_pz + x] - rho[base_mz + x]) / (2.0 * cell)
                    mag = math.sqrt(gx * gx + gy * gy + gz * gz)
                    if mag > best:
                        best = mag
    return best


def pack_gas(binary, work, grid, frames, cache_dir, log):
    grid = max(4, int(grid))
    frames = max(1, int(frames))
    csv_path = work / "gas.csv"
    args = gas_args(grid, frames)
    stdout = cached_run(binary, args, csv_path, cache_dir, "gas", "blast", 900, log)
    header, cols, rows = read_table(csv_path, [
        "time_s", "x_m", "y_m", "z_m", "density_kg_m3", "pressure_Pa",
        "fuel_kg_m3", "products_kg_m3", "temperature_K"])
    groups = group_frames(rows, cols["time_s"], csv_path)
    if len(groups) != frames + 1:
        raise ValueError(str(csv_path) + ": expected " + str(frames + 1)
                         + " samples, found " + str(len(groups)))
    axes = ("x_m", "y_m", "z_m")
    xs, ys, zs = grid_axes(groups[0][1], cols, axes, csv_path)
    nx, ny, nz = len(xs), len(ys), len(zs)
    if nx * ny * nz != len(groups[0][1]):
        raise ValueError(str(csv_path) + ": not a cubic grid of the expected size")
    times = []
    field_a = array.array("H")
    field_b = array.array("H")
    density_frames = []
    ranges = {"density": [math.inf, -math.inf], "pressure": [math.inf, -math.inf],
              "temperature": [math.inf, -math.inf], "fuel": [math.inf, -math.inf],
              "products": [math.inf, -math.inf]}
    raw_a = []  # per frame: [density[], pressure[], temperature[], fuel[]]
    raw_products = []
    stats = {"maxTemperatureK": [], "maxPressurePa": [], "maxProductsKgM3": [], "maxSpeedMps": []}
    content_min = [math.inf, math.inf, math.inf]
    content_max = [-math.inf, -math.inf, -math.inf]
    p_ref = None
    for f, (t, frame_rows) in enumerate(groups):
        if len(frame_rows) != nx * ny * nz:
            raise ValueError(str(csv_path) + ": frame " + str(f) + " has the wrong grid size")
        check_grid_order(frame_rows, cols, xs, ys, zs, axes, csv_path, f)
        density = []
        pressure = []
        temperature = []
        fuel = []
        products = []
        speeds = []
        for row in frame_rows:
            density.append(num(row[cols["density_kg_m3"]], "density_kg_m3"))
            pressure.append(num(row[cols["pressure_Pa"]], "pressure_Pa"))
            temperature.append(num(row[cols["temperature_K"]], "temperature_K"))
            fuel.append(num(row[cols["fuel_kg_m3"]], "fuel_kg_m3"))
            products.append(num(row[cols["products_kg_m3"]], "products_kg_m3"))
            vx = num(row[cols["vx_m_s"]], "vx_m_s")
            vy = num(row[cols["vy_m_s"]], "vy_m_s")
            vz = num(row[cols["vz_m_s"]], "vz_m_s")
            speeds.append(math.sqrt(vx * vx + vy * vy + vz * vz))
        if p_ref is None:
            p_ref = pressure[0]
        times.append(t)
        density_frames.append(density)
        raw_a.append([density, pressure, temperature, fuel])
        raw_products.append(products)
        for key, values in (("density", density), ("pressure", pressure),
                            ("temperature", temperature), ("fuel", fuel),
                            ("products", products)):
            lo, hi = ranges[key]
            ranges[key] = [min(lo, min(values)), max(hi, max(values))]
        stats["maxTemperatureK"].append(approx(max(temperature), 4))
        stats["maxPressurePa"].append(approx(max(pressure), 4))
        stats["maxProductsKgM3"].append(approx(max(products), 6))
        stats["maxSpeedMps"].append(approx(max(speeds), 4))
        # Content bounds for camera framing (hot, burning or compressed gas).
        for k, row in enumerate(frame_rows):
            hot = temperature[k] > 420.0 or products[k] > 0.002 or abs(pressure[k] - p_ref) > 0.02 * abs(p_ref)
            if hot:
                x = xs[k % nx]
                y = ys[(k // nx) % ny]
                z = zs[k // (nx * ny)]
                content_min[0] = min(content_min[0], x)
                content_min[1] = min(content_min[1], y)
                content_min[2] = min(content_min[2], z)
                content_max[0] = max(content_max[0], x)
                content_max[1] = max(content_max[1], y)
                content_max[2] = max(content_max[2], z)
    for key, (lo, hi) in ranges.items():
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError("gas: missing channel " + key)
    def quant_all(values, lo, hi):
        return quantize_axis(values, lo, hi)
    for f in range(len(times)):
        density, pressure, temperature, fuel = raw_a[f]
        products = raw_products[f]
        qd = quant_all(density, *ranges["density"])
        qp = quant_all(pressure, *ranges["pressure"])
        qt = quant_all(temperature, *ranges["temperature"])
        qf = quant_all(fuel, *ranges["fuel"])
        qpr = quant_all(products, *ranges["products"])
        for i in range(nx * ny * nz):
            field_a.extend((qd[i], qp[i], qt[i], qf[i]))
            field_b.append(qpr[i])
    xext, dx = axis_extent(xs)
    yext, dy = axis_extent(ys)
    zext, dz = axis_extent(zs)
    cell = (dx + dy + dz) / 3.0
    grad = gradient_max(density_frames, nx, ny, nz, cell)
    extent = [[approx(xext[0], 6), approx(xext[1], 6)],
              [approx(yext[0], 6), approx(yext[1], 6)],
              [approx(zext[0], 6), approx(zext[1], 6)]]
    if not (math.isfinite(content_min[0]) and len(raw_a) >= 0) or content_min[0] == math.inf:
        content = extent
    else:
        content = [[approx(content_min[0] - 0.5 * dx, 5), approx(content_max[0] + 0.5 * dx, 5)],
                   [approx(content_min[1] - 0.5 * dy, 5), approx(content_max[1] + 0.5 * dy, 5)],
                   [approx(content_min[2] - 0.5 * dz, 5), approx(content_max[2] + 0.5 * dz, 5)]]
    points = []
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                points.append([content[0][ix], content[1][iy], content[2][iz]])
    camera = fit_camera(points, fov_deg=38.0, yaw_deg=-50.0, pitch_deg=19.0, margin=1.10)
    # Frame the 1 m cube tightly; the ray marcher does not need the whole bounding sphere.
    camera["distance"] = approx(min(camera["distance"], 2.15), 4)
    camera["minDistance"] = approx(camera["distance"] * 0.35, 4)
    camera["maxDistance"] = approx(camera["distance"] * 3.5, 4)
    camera["target"][2] = approx(max(camera["target"][2], 0.50), 4)
    max_t = max(stats["maxTemperatureK"])
    t_display_min = approx(max(BLACKBODY_TMIN, 0.30 * max_t), 2)
    p_lo, p_hi = ranges["pressure"]
    schli_max = approx(max(grad, 1e-6), 4)
    heat = re.search(r"heat released ([0-9.eE+-]+) J", stdout)
    modes = [
        {"id": "fire", "label": "Fire & soot", "shader": 0,
         "colorbar": {"label": "Temperature · blackbody", "unit": "K",
                      "min": t_display_min, "max": approx(max_t, 1), "ramp": "blackbody"}},
        {"id": "schlieren", "label": "Schlieren", "shader": 1,
         "colorbar": {"label": "|grad rho| · line integral", "unit": "kg/m^4",
                      "min": 0.0, "max": schli_max, "ramp": "ice"}},
        {"id": "pressure", "label": "Pressure", "shader": 2,
         "colorbar": {"label": "Pressure · log scale", "unit": "kPa",
                      "min": approx(p_lo / 1000.0, 2), "max": approx(p_hi / 1000.0, 2),
                      "ramp": "inferno", "log": True}},
    ]
    gas = {
        "frames": frames,
        "grid": [nx, ny, nz],
        "extent": extent,
        "cellM": [approx(dx, 6), approx(dy, 6), approx(dz, 6)],
        "ranges": {key: [approx(lo, 8), approx(hi, 8)] for key, (lo, hi) in ranges.items()},
        "channels": {
            "density": {"unit": "kg/m^3", "buffer": "fieldA", "slot": 0, "range": [approx(ranges["density"][0], 8), approx(ranges["density"][1], 8)]},
            "pressure": {"unit": "Pa", "buffer": "fieldA", "slot": 1, "range": [approx(ranges["pressure"][0], 8), approx(ranges["pressure"][1], 8)]},
            "temperature": {"unit": "K", "buffer": "fieldA", "slot": 2, "range": [approx(ranges["temperature"][0], 8), approx(ranges["temperature"][1], 8)]},
            "fuel": {"unit": "kg/m^3", "buffer": "fieldA", "slot": 3, "range": [approx(ranges["fuel"][0], 8), approx(ranges["fuel"][1], 8)]},
            "products": {"unit": "kg/m^3", "buffer": "fieldB", "slot": 0, "range": [approx(ranges["products"][0], 8), approx(ranges["products"][1], 8)]},
        },
        "schliRange": [0.0, schli_max],
        "pressureRef": approx(p_ref, 4),
        "contentExtent": content,
        "frameStats": stats,
        "modes": modes,
        "buffers": {
            "fieldA": pack_buffer("H", "u16le", field_a, [len(times), nz, ny, nx, 4]),
            "fieldB": pack_buffer("H", "u16le", field_b, [len(times), nz, ny, nx, 1]),
        },
        "sim": {
            "command": "physis " + " ".join(args),
            "finiteRate": True,
            "muscl": True,
            "heatReleasedJ": float(heat.group(1)) if heat else None,
        },
    }
    env = {
        "mode": "studio",
        "studio": 0.35,
        "zenith": [0.018, 0.022, 0.034],
        "horizon": [0.07, 0.07, 0.085],
        "ground": [0.006, 0.006, 0.008],
        "sunDir": unit([-0.50, -0.35, 0.78]),
        "sunColor": [4.6, 4.0, 3.3],
    }
    scene = {
        "id": "gas",
        "kind": "gas",
        "title": "Blast & combustion",
        "eyebrow": "COMPRESSIBLE GAS · FINITE-RATE",
        "subtitle": "A 4x over-pressure hot sphere expands and burns in a sealed 1 m cube.",
        "about": "Physis 3D compressible finite-volume solver with HLLC fluxes, MUSCL "
                 "reconstruction and finite-rate fuel/oxidizer chemistry. The volume ray "
                 "marcher integrates emission and Beer-Lambert extinction through the "
                 "packed fields. Fire uses blackbody emission from temperature with soot "
                 "extinction from products and unburned fuel; Schlieren integrates the "
                 "density-gradient magnitude along the view ray; Pressure maps the pressure "
                 "field on a log scale. Transfer gains and absorption coefficients are "
                 "illustrative, not a calibrated radiation model.",
        "times": times,
        "playbackSeconds": 5.2,
        "camera": camera,
        "env": env,
        "exposure": 0.84,
        "bloom": 0.50,
        "limits": [
            "Single-step finite-rate chemistry is illustrative; no soot model exists in the simulation, so products are used as a soot proxy.",
            "Schlieren is an approximate line integral of |grad rho|, not a knife-edge deflection solve or shadowgraph.",
            "Emission strength and extinction coefficients are visual gains chosen for readability, not calibrated radiative transfer.",
            "The volume is sampled on the solver grid (28^3) with trilinear interpolation; shocks are smoothed by both the scheme and the interpolation.",
        ],
        "modes": modes,
        "gas": gas,
    }
    log("  gas: " + str(len(times)) + " frames, " + str(nx) + "^3 grid, Tmax "
        + str(approx(max_t, 0)) + " K, |grad rho|max " + str(schli_max) + " kg/m^4")
    return scene


# ---------------------------------------------------------------------------
# weather


def weather_module(work, grid, frames, duration):
    grid = int(grid)
    if grid == 16 and frames is None and duration is None:
        return HERE / "weather.phys", []
    text = (HERE / "weather.phys").read_text(encoding="utf-8")
    overrides = []
    text, n = re.subn(r"(grid:\s*)\d+", lambda m: m.group(1) + str(grid), text)
    if n != 1:
        raise ValueError("could not override grid in weather.phys")
    overrides.append("grid=" + str(grid))
    if frames is not None:
        text, n = re.subn(r"(frames:\s*)\d+", lambda m: m.group(1) + str(int(frames)), text)
        if n != 1:
            raise ValueError("could not override frames in weather.phys")
        overrides.append("frames=" + str(int(frames)))
    if duration is not None:
        text, n = re.subn(r"(duration:\s*)[0-9.]+", lambda m: m.group(1) + fmt_arg(duration), text)
        if n != 1:
            raise ValueError("could not override duration in weather.phys")
        overrides.append("duration=" + fmt_arg(duration))
    path = work / "weather-override.phys"
    path.write_text(text, encoding="utf-8")
    return path, overrides


def pack_weather(binary, work, grid, frames, duration, cache_dir, log):
    grid = max(4, int(grid))
    module, overrides = weather_module(work, grid, frames, duration)
    # Cache key includes overrides so smoke parameters never poison a full build.
    key = "weather" if not overrides else "weather-" + "-".join(overrides)
    key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
    csv_path = work / "weather.csv"
    args = ["run", str(module), "--backend", "cpu"]
    stdout = cached_run(binary, args, csv_path, cache_dir, key, "weather", 900, log)
    header, cols, rows = read_table(csv_path, [
        "time_s", "x_m", "y_m", "height_m", "smoke", "cloud_kg_kg", "rain_kg_kg"])
    groups = group_frames(rows, cols["time_s"], csv_path)
    expected_frames = int(frames) if frames is not None else 24
    if len(groups) != expected_frames + 1:
        raise ValueError(str(csv_path) + ": expected " + str(expected_frames + 1)
                         + " samples (initial state plus frames), found " + str(len(groups))
                         + "; if using --cache, clear the cached weather files")
    axes = ("x_m", "y_m", "height_m")
    xs, ys, zs = grid_axes(groups[0][1], cols, axes, csv_path)
    nx, ny, nz = len(xs), len(ys), len(zs)
    times = []
    quant = array.array("H")
    ranges = {"smoke": [math.inf, -math.inf], "cloud": [math.inf, -math.inf],
              "rain": [math.inf, -math.inf]}
    stats = {"maxSmoke": [], "maxCloud": [], "maxRain": [], "meanSmokeHeightM": []}
    content_min = [math.inf, math.inf, math.inf]
    content_max = [-math.inf, -math.inf, -math.inf]
    for f, (t, frame_rows) in enumerate(groups):
        if len(frame_rows) != nx * ny * nz:
            raise ValueError(str(csv_path) + ": frame " + str(f) + " has the wrong grid size")
        check_grid_order(frame_rows, cols, xs, ys, zs, axes, csv_path, f)
        smoke = []
        cloud = []
        rain = []
        for row in frame_rows:
            smoke.append(num(row[cols["smoke"]], "smoke"))
            cloud.append(num(row[cols["cloud_kg_kg"]], "cloud_kg_kg"))
            rain.append(num(row[cols["rain_kg_kg"]], "rain_kg_kg"))
        times.append(t)
        for key, values in (("smoke", smoke), ("cloud", cloud), ("rain", rain)):
            lo, hi = ranges[key]
            ranges[key] = [min(lo, min(values)), max(hi, max(values))]
        stats["maxSmoke"].append(approx(max(smoke), 5))
        stats["maxCloud"].append(approx(max(cloud), 8))
        stats["maxRain"].append(approx(max(rain), 9))
        total_smoke = sum(smoke)
        if total_smoke > 0.0:
            mean_h = sum(s * z for s, z in zip(smoke, [zs[i // (nx * ny)] for i in range(nx * ny * nz)])) / total_smoke
        else:
            mean_h = 0.0
        stats["meanSmokeHeightM"].append(approx(mean_h, 3))
        for k in range(nx * ny * nz):
            if smoke[k] > 0.01 or cloud[k] > 1e-6 or rain[k] > 1e-7:
                x = xs[k % nx]
                y = ys[(k // nx) % ny]
                z = zs[k // (nx * ny)]
                content_min[0] = min(content_min[0], x)
                content_min[1] = min(content_min[1], y)
                content_min[2] = min(content_min[2], z)
                content_max[0] = max(content_max[0], x)
                content_max[1] = max(content_max[1], y)
                content_max[2] = max(content_max[2], z)
    for key, (lo, hi) in ranges.items():
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError("weather: missing channel " + key)
        if lo < 0.0:
            raise ValueError("weather: negative " + key + " mixing ratio")
    # Encode per-frame triplets: [smoke_q, cloud_q, rain_q] with each channel range.
    # Re-read the rows in one pass for quantisation (cheap compared with simulation).
    q_smoke = []
    q_cloud = []
    q_rain = []
    for f, (t, frame_rows) in enumerate(groups):
        smoke = [num(row[cols["smoke"]], "smoke") for row in frame_rows]
        cloud = [num(row[cols["cloud_kg_kg"]], "cloud_kg_kg") for row in frame_rows]
        rain = [num(row[cols["rain_kg_kg"]], "rain_kg_kg") for row in frame_rows]
        q_smoke.extend(quantize_axis(smoke, *ranges["smoke"]))
        q_cloud.extend(quantize_axis(cloud, *ranges["cloud"]))
        q_rain.extend(quantize_axis(rain, *ranges["rain"]))
    for i in range(len(q_smoke)):
        quant.extend((q_smoke[i], q_cloud[i], q_rain[i]))
    xext, dx = axis_extent(xs)
    yext, dy = axis_extent(ys)
    zext, dz = axis_extent(zs)
    extent = [[approx(xext[0], 6), approx(xext[1], 6)],
              [approx(yext[0], 6), approx(yext[1], 6)],
              [approx(zext[0], 6), approx(zext[1], 6)]]
    if content_min[0] == math.inf:
        content = extent
    else:
        content = [[approx(content_min[0] - 0.5 * dx, 5), approx(min(content_max[0] + 0.5 * dx, xext[1]), 5)],
                   [approx(content_min[1] - 0.5 * dy, 5), approx(min(content_max[1] + 0.5 * dy, yext[1]), 5)],
                   [approx(max(content_min[2] - 0.5 * dz, zext[0]), 5), approx(min(content_max[2] + 0.5 * dz, zext[1]), 5)]]
    # Keep the ground in frame for context if the content is high above it.
    content[2][0] = approx(max(zext[0], content[2][0] - 0.5 * (content[2][1] - content[2][0])), 5)
    points = []
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                points.append([content[0][ix], content[1][iy], content[2][iz]])
    camera = fit_camera(points, fov_deg=36.0, yaw_deg=-52.0, pitch_deg=7.0, margin=1.06)
    camera["distance"] = approx(camera["distance"] * 0.86, 4)
    camera["target"][2] = approx(max(camera["target"][2], 320.0), 4)
    camera["minDistance"] = approx(camera["distance"] * 0.35, 4)
    camera["maxDistance"] = approx(camera["distance"] * 3.5, 4)
    smoke_max = max(ranges["smoke"][1], 1e-9)
    cloud_max = max(ranges["cloud"][1], 1e-12)
    rain_max = max(ranges["rain"][1], 1e-12)
    modes = [
        {"id": "combined", "label": "Cloud · rain · smoke", "shader": 0,
         "legend": [
             {"label": "Cloud water", "value": "<=" + format(cloud_max * 1000.0, ".3g") + " g/kg", "color": "#e8eefc"},
             {"label": "Rain water", "value": "<=" + format(rain_max * 1e6, ".3g") + " mg/kg", "color": "#7fb6ff"},
             {"label": "Smoke tracer", "value": "<=" + format(smoke_max, ".3g"), "color": "#a89580"},
         ]},
        {"id": "cloud", "label": "Cloud", "shader": 1,
         "colorbar": {"label": "Cloud water", "unit": "g/kg", "min": 0.0,
                      "max": approx(cloud_max * 1000.0, 5), "ramp": "cloud"}},
        {"id": "rain", "label": "Rain", "shader": 2,
         "colorbar": {"label": "Rain water", "unit": "mg/kg", "min": 0.0,
                      "max": approx(rain_max * 1e6, 5), "ramp": "rain"}},
        {"id": "smoke", "label": "Smoke", "shader": 3,
         "colorbar": {"label": "Smoke tracer", "unit": "fraction", "min": 0.0,
                      "max": approx(smoke_max, 5), "ramp": "smoke"}},
    ]
    weather = {
        "frames": int(frames) if frames is not None else 24,
        "grid": [nx, ny, nz],
        "extent": extent,
        "cellM": [approx(dx, 6), approx(dy, 6), approx(dz, 6)],
        "ranges": {"smoke": [approx(ranges["smoke"][0], 8), approx(ranges["smoke"][1], 8)],
                   "cloud": [approx(ranges["cloud"][0], 10), approx(ranges["cloud"][1], 10)],
                   "rain": [approx(ranges["rain"][0], 12), approx(ranges["rain"][1], 12)]},
        "contentExtent": content,
        "frameStats": stats,
        "modes": modes,
        "buffers": {
            "fields": pack_buffer("H", "u16le", quant, [len(times), nz, ny, nx, 3]),
        },
        "sim": {
            "command": "physis " + " ".join(
                ["run", "examples/simulation/weather.phys" if not overrides else str(module.name),
                 "--backend", "cpu"] + (["grid=" + overrides[0].split("=")[1]] if overrides else [])),
            "overrides": overrides,
        },
    }
    env = {
        "mode": "sky",
        "studio": 0.0,
        "zenith": [0.030, 0.065, 0.150],
        "horizon": [0.20, 0.26, 0.34],
        "ground": [0.05, 0.06, 0.075],
        "sunDir": unit([-0.42, 0.36, 0.58]),
        "sunColor": [7.2, 5.8, 4.3],
    }
    scene = {
        "id": "weather",
        "kind": "weather",
        "title": "Moist convection",
        "eyebrow": "WEATHER · 3D VOLUME",
        "subtitle": "A buoyant smoke plume drives cloud and warm rain in a 1000 m cube.",
        "about": "Physis 3D Boussinesq moist convection (Atmosphere3D) on a 16-cubed "
                 "grid: smoke tracer, cloud water and rain mixing ratios plus temperature. "
                 "The renderer ray-marches extinction and single scattering with a "
                 "directional sun, Henyey-Greenstein phase functions and a short sun-march "
                 "for self-shadowing. Extinction gains and multiple-scattering boost are "
                 "illustrative so the coarse-grid fields read on screen. "
                 "Weather fields are illustrative, not a forecast.",
        "times": times,
        "playbackSeconds": 8.5,
        "camera": camera,
        "env": env,
        "exposure": 0.84,
        "bloom": 0.40,
        "limits": [
            "Fields are illustrative 16^3 reduced moist convection, not a forecast or a validated cloud microphysics model.",
            "Extinction gains are illustrative: cloud 110 m^2/kg at 1.2 kg/m^3 air density, smoke 0.04 per unit tracer, rain 2500 per (kg/kg).",
            "Single scattering with a 4-step light march approximates self-shadowing; multiple scattering is not modelled.",
            "Opacity, exposure and bloom are cinematic controls and are not part of the physical fields.",
        ],
        "modes": modes,
        "weather": weather,
    }
    log("  weather: " + str(len(times)) + " frames, " + str(nx) + "^3 grid, cloud max "
        + format(cloud_max, ".3g") + " kg/kg, rain max " + format(rain_max, ".3g")
        + " kg/kg, smoke max " + format(smoke_max, ".3g"))
    return scene


# ---------------------------------------------------------------------------
# HTML assembly


def build(binary, output, scenes, *, collide_frames=100, splash_frames=48,
          blast_grid=28, blast_frames=16, weather_grid=16, weather_frames=None,
          weather_duration=None, cache_dir=None, template_path=None, renderer_path=None,
          quiet=False):
    """Build one self-contained HTML file; returns a summary dict."""
    binary_arg = str(binary)
    binary_path = resolve_binary(binary)
    output = Path(output)
    selected = [s.strip() for s in scenes if s.strip()]
    if not selected:
        raise ValueError("no scenes selected")
    unknown = [s for s in selected if s not in SCENE_IDS]
    if unknown:
        raise ValueError("unknown scenes: " + repr(unknown) + "; choose from " + repr(SCENE_IDS))
    selected = [s for s in SCENE_IDS if s in selected]
    template_file = Path(template_path) if template_path else HERE / "cinematic.html.in"
    renderer_file = Path(renderer_path) if renderer_path else HERE / "renderer.js"
    template = template_file.read_text(encoding="utf-8")
    renderer = renderer_file.read_text(encoding="utf-8")
    for token in ("__PHYSIS_DATA__", "__PHYSIS_RENDERER__"):
        if template.count(token) != 1:
            raise ValueError("template " + str(template_file) + " must contain " + token + " exactly once")
    cache = Path(cache_dir) if cache_dir else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)

    def log(message):
        if not quiet:
            print(message, flush=True)

    built = []
    summary = {"scenes": [], "bytes": 0, "output": str(output)}
    with tempfile.TemporaryDirectory(prefix="physis-cinematic-") as temp:
        work = Path(temp)
        for scene_id in selected:
            if scene_id == "rigid":
                scene = pack_rigid(binary_path, work, collide_frames, cache, log)
            elif scene_id == "splash":
                scene = pack_splash(binary_path, work, splash_frames, cache, log)
            elif scene_id == "gas":
                scene = pack_gas(binary_path, work, blast_grid, blast_frames, cache, log)
            elif scene_id == "weather":
                scene = pack_weather(binary_path, work, weather_grid, weather_frames,
                                     weather_duration, cache, log)
            else:  # pragma: no cover - guarded above
                raise ValueError(scene_id)
            built.append(scene)
            summary["scenes"].append(scene["id"])
    payload = {
        "format": FORMAT,
        "title": "Physis · Cinematic",
        "generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "binary": binary_arg,
        "contract": {
            "version": FORMAT,
            "coordinates": "+z up, metres; time in seconds; fields SI unless noted per channel",
            "buffers": "little-endian base64; shape and quantisation range are explicit per buffer",
            "camera": "orbit camera; fovDeg is the vertical field of view",
        },
        "notes": [
            "All numeric fields and times come from CSVs written by the Physis CLI during this build.",
            "Lighting, exposure, bloom, extinction gains and colour ramps are illustrative cinematic controls, not measurements.",
            "WebGL2 only, no network access, no external libraries or assets.",
        ],
        "scenes": built,
    }
    data_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    html = template.replace("__PHYSIS_DATA__", data_json).replace("__PHYSIS_RENDERER__", renderer)
    if "__PHYSIS_DATA__" in html or "__PHYSIS_RENDERER__" in html:
        raise RuntimeError("placeholder replacement failed")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    summary["bytes"] = len(html.encode("utf-8"))
    summary["size_mb"] = approx(summary["bytes"] / (1024.0 * 1024.0), 2)
    if summary["bytes"] > 30 * 1024 * 1024:
        print("warning: output is " + str(summary["size_mb"]) + " MB (target < 30 MB)", file=sys.stderr)
    log("wrote " + str(output) + " (" + str(summary["size_mb"]) + " MB, scenes: "
        + ", ".join(summary["scenes"]) + ")")
    return summary


def parse_scenes(text):
    return [part.strip() for part in text.split(",") if part.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", default="target/debug/physis",
                        help="Physis CLI binary (default: target/debug/physis)")
    parser.add_argument("--output", type=Path, default=Path("physis-cinematic.html"),
                        help="output HTML path (default: physis-cinematic.html)")
    parser.add_argument("--scenes", default=",".join(SCENE_IDS),
                        help="comma-separated subset of: " + ", ".join(SCENE_IDS))
    parser.add_argument("--collide-frames", type=int, default=100)
    parser.add_argument("--splash-frames", type=int, default=48)
    parser.add_argument("--blast-grid", type=int, default=28)
    parser.add_argument("--blast-frames", type=int, default=16)
    parser.add_argument("--weather-grid", type=int, default=16)
    parser.add_argument("--weather-frames", type=int, default=None,
                        help="override weather.phys frames (used for smoke tests)")
    parser.add_argument("--weather-duration", type=float, default=None,
                        help="override weather.phys duration in seconds (used for smoke tests)")
    parser.add_argument("--cache", type=Path, default=None,
                        help="reuse/store CSV + stdout from earlier runs with the same parameters")
    parser.add_argument("--template", type=Path, default=None)
    parser.add_argument("--renderer", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    scenes = parse_scenes(args.scenes)
    if any(s not in SCENE_IDS for s in scenes):
        parser.error("--scenes must be a subset of " + ",".join(SCENE_IDS))
    try:
        build(
            args.binary, args.output, scenes,
            collide_frames=args.collide_frames, splash_frames=args.splash_frames,
            blast_grid=args.blast_grid, blast_frames=args.blast_frames,
            weather_grid=args.weather_grid, weather_frames=args.weather_frames,
            weather_duration=args.weather_duration, cache_dir=args.cache,
            template_path=args.template, renderer_path=args.renderer, quiet=args.quiet,
        )
    except (ValueError, RuntimeError, OSError) as error:
        print("cinematic: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
