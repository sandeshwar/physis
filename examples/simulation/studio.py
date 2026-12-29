"""Local 3D scene editor for Physis. Python 3.9+, no packages required.

Scenes are edited with add_body()/remove_body()/move_body()/
set_velocity() (POST /edit/add, /edit/remove, /edit/move and
/edit/velocity), persisted with load_scene()/save_scene(), and
exported to video with export_video() (POST /edit/export-video or
studio.py --export-video out.mp4 --frames-dir DIR), which needs
an ffmpeg executable on PATH. Visualisation streamlines are
computed by compute_streamlines() (POST /viz/streamlines); see its
docstring for the documented toy velocity field.
General field viewing (density/velocity ``.npy`` files, usually
written by physis-io formats) is provided by parse_npy_bytes(),
encode_png(), apply_viz_field() (POST /viz/field),
apply_viz_field_streamlines() (POST /viz/field-streamlines) and
apply_viz_raymarch() (POST /viz/raymarch); see their docstrings
for the shape/index conventions. Field viewing needs this server:
the offline file:// page says so instead of parsing .npy in JS.
"""
import argparse
import ast
import base64
import binascii
import copy
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
from time import perf_counter
import tempfile
import zlib

HERE = Path(__file__).resolve().parent


def number(x, low, high):
    if type(x) not in (int, float) or not low <= x <= high or not math.isfinite(x):
        raise ValueError(f"Expected a number from {low} to {high}")
    return str(x)


def command(binary, scene):
    """Accept only numeric scene settings. The caller never supplies a path."""
    objects = scene["bodies"]
    if not isinstance(objects, list) or not 1 <= len(objects) <= 24:
        raise ValueError("Select 1 to 24 bodies")
    args = [str(binary), "simulate", "collide", "--floor=0", "--frames=180",
            "--duration=" + number(scene["duration"], 0.1, 10),
            "--friction=" + number(scene.get("friction", 0.3), 0, 5),
            "--gravity=" + number(scene["gravity"], 0, 40),
            "--restitution=" + number(scene["bounce"], 0, 1)]
    for b in objects:
        x, y, z, size, mass, u, v, w = b["data"]
        p = [number(q, -10, 10) for q in (x, y, z)]
        velocity = [number(q, -20, 20) for q in (u, v, w)]
        radius = number(size, 0.05, 2)
        m = number(mass, 0, 100)
        if mass == 0 and any((u, v, w)):
            raise ValueError("A fixed object needs zero velocity")
        if b["kind"] not in ("box", "sphere"):
            raise ValueError("Unknown shape")
        half = [radius] * (3 if b["kind"] == "box" else 1)
        args.append("--" + b["kind"] + "=" + ",".join(p + half + [m] + velocity))
    # UI indices follow insertion order. The solver always places spheres
    # before boxes, preserving insertion order within each shape.
    order = sorted(range(len(objects)), key=lambda k: objects[k]["kind"] == "box")
    links = scene.get("links", [])
    if not isinstance(links, list) or len(links) > 48:
        raise ValueError("Use at most 48 links")
    seen = set()
    for link in links:
        a, b, limit = link
        if any(type(i) is not int or not 0 <= i < len(objects) for i in (a, b)) or a == b:
            raise ValueError("A rod must connect two different objects")
        pair = tuple(sorted((a, b)))
        if pair in seen:
            raise ValueError("Duplicate rod")
        seen.add(pair)
        length = math.dist(objects[a]["data"][:3], objects[b]["data"][:3])
        args.append("--link=" + ",".join((str(order.index(a)), str(order.index(b)),
                                         number(length, 1e-8, 40), number(limit, 0, 1e5))))
    return args


def simulate(binary, scene, stats=None):
    args = command(binary, scene)
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work) / "results.csv"
        start = perf_counter()
        result = subprocess.run([*args, "--csv", str(dest)], capture_output=True,
                                text=True, timeout=10, cwd=work)
        if result.returncode:
            raise ValueError(result.stderr[:512])
        if stats is not None:
            stats["wall_ms"] = round((perf_counter() - start) * 1000, 3)
            contacts = re.search(r"(\d+) contact samples", result.stdout)
            stats["contacts"] = int(contacts.group(1)) if contacts else None
            events = re.findall(r"^link (\d+) broken by frame (\d+)$", result.stdout, re.M)
            stats["breaks"] = {int(k): int(f) for k, f in events}
        return dest.read_text(encoding="utf8")


SUPPORTED_KINDS = ("sphere", "box")


def _finite_number(value, name, low, high):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name + " must be a finite number")
    if not low <= value <= high:
        raise ValueError(f"{name} must be from {low} to {high}")
    return value


def _finite_vector(value, name, low, high):
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be a list of three numbers")
    return [_finite_number(item, name, low, high) for item in value]


def _scene_bodies(scene):
    if not isinstance(scene, dict):
        raise ValueError("Scene must be an object with a 'bodies' list")
    bodies = scene.get("bodies")
    if not isinstance(bodies, list):
        raise ValueError("Scene must have a 'bodies' list")
    for body in bodies:
        if not isinstance(body, dict):
            raise ValueError("Each body in a scene must be an object")
    return bodies


def _ensure_ids(scene):
    """Give every body a stable integer id and remember the next free id.

    Legacy scenes have no per-body id (the insertion index was the
    id). Materialising ids in insertion order preserves those ids
    and then keeps them stable across removals, while
    scene['next_id'] makes sure an id is never reused after its
    body is deleted. Existing consumers (command(), the web UI)
    ignore the extra keys.
    """
    bodies = _scene_bodies(scene)
    seen = set()
    highest = -1
    for body in bodies:
        body_id = body.get("id")
        if type(body_id) is int:
            if body_id < 0:
                raise ValueError(f"Body id must be a non-negative integer, got {body_id}")
            if body_id in seen:
                raise ValueError(f"Duplicate body id: {body_id}")
            seen.add(body_id)
            highest = max(highest, body_id)
    stored = scene.get("next_id")
    next_id = max(stored if type(stored) is int else 0, highest + 1)
    for body in bodies:
        if type(body.get("id")) is not int:
            body["id"] = next_id
            next_id += 1
    scene["next_id"] = next_id
    return scene


def _find_body(scene, body_id):
    if type(body_id) is not int:
        raise ValueError(f"Unknown body id: {body_id!r}")
    for index, body in enumerate(scene["bodies"]):
        if body.get("id") == body_id:
            data = body.get("data")
            if not isinstance(data, list) or len(data) != 8:
                raise ValueError(f"Body {body_id} has invalid data: expected [x, y, z, size, mass, vx, vy, vz]")
            return index, body
    raise ValueError(f"Unknown body id: {body_id}")


def add_body(scene, kind, position, velocity=None, radius=None, size=None, mass=1.0):
    """Return a copy of scene with a new body appended.

    kind must be "sphere" or "box" (the kinds command() and the UI
    support; rods/links are not bodies). position is [x, y, z] in
    metres and velocity is [vx, vy, vz] in m/s (default zero). Pass
    the radius (half size for a box) as radius or size (default
    0.2) and mass in kg (default 1). The new body gets a stable id
    in body["id"] and scene["next_id"] is advanced so ids are
    never reused. The input scene is not modified.
    """
    if kind not in SUPPORTED_KINDS:
        raise ValueError(f"Unknown body kind {kind!r}: supported kinds are 'sphere' and 'box'")
    if radius is not None and size is not None and radius != size:
        raise ValueError("Pass only one of radius and size, or pass the same value for both")
    chosen = radius if radius is not None else size
    if chosen is None:
        chosen = 0.2
    size_value = _finite_number(chosen, "radius/size", 0.05, 2)
    position = _finite_vector(position, "position", -10, 10)
    velocity = [0, 0, 0] if velocity is None else _finite_vector(velocity, "velocity", -20, 20)
    mass = _finite_number(mass, "mass", 0, 100)
    if mass == 0 and any(velocity):
        raise ValueError("A fixed object (mass 0) needs zero velocity")
    new_scene = copy.deepcopy(scene)
    bodies = _scene_bodies(new_scene)
    if len(bodies) >= 24:
        raise ValueError("Scene already has the maximum of 24 bodies")
    _ensure_ids(new_scene)
    bodies.append({"id": new_scene["next_id"], "kind": kind,
                   "data": [*position, size_value, mass, *velocity]})
    new_scene["next_id"] += 1
    return new_scene


def remove_body(scene, body_id):
    """Return a copy of scene without the body with id body_id.

    Rods attached to the removed body are dropped and the indices
    of the remaining links are remapped to the new insertion
    order. The input scene is not modified.
    """
    new_scene = copy.deepcopy(scene)
    bodies = _scene_bodies(new_scene)
    _ensure_ids(new_scene)
    index, _body = _find_body(new_scene, body_id)
    if len(bodies) <= 1:
        raise ValueError("Scene must keep at least one body")
    del bodies[index]
    if "links" in new_scene:
        links = new_scene["links"]
        if not isinstance(links, list):
            raise ValueError("Scene links must be a list")
        remapped = []
        for link in links:
            try:
                a, b, limit = link
            except (TypeError, ValueError):
                raise ValueError(f"Invalid link in scene: {link!r}")
            if a == index or b == index:
                continue
            if type(a) is not int or type(b) is not int or not 0 <= a <= len(bodies) or not 0 <= b <= len(bodies):
                raise ValueError(f"Link in scene references an unknown body: {link!r}")
            remapped.append([a - 1 if a > index else a, b - 1 if b > index else b, limit])
        new_scene["links"] = remapped
    return new_scene


def move_body(scene, body_id, position):
    """Return a copy of scene with body body_id moved to position [x, y, z]."""
    position = _finite_vector(position, "position", -10, 10)
    new_scene = copy.deepcopy(scene)
    _scene_bodies(new_scene)
    _ensure_ids(new_scene)
    _index, body = _find_body(new_scene, body_id)
    body["data"][0:3] = position
    return new_scene


def set_velocity(scene, body_id, velocity):
    """Return a copy of scene with body body_id's velocity set to [vx, vy, vz]."""
    velocity = _finite_vector(velocity, "velocity", -20, 20)
    new_scene = copy.deepcopy(scene)
    _scene_bodies(new_scene)
    _ensure_ids(new_scene)
    _index, body = _find_body(new_scene, body_id)
    if body["data"][4] == 0 and any(velocity):
        raise ValueError("A fixed object (mass 0) needs zero velocity")
    body["data"][5:8] = velocity
    return new_scene


def _validate_scene(scene):
    bodies = _scene_bodies(scene)
    if not 1 <= len(bodies) <= 24:
        raise ValueError("Scene must contain from 1 to 24 bodies")
    ranges = [(-10, 10), (-10, 10), (-10, 10), (0.05, 2),
              (0, 100), (-20, 20), (-20, 20), (-20, 20)]
    for i, body in enumerate(bodies):
        if body.get("kind") not in SUPPORTED_KINDS:
            raise ValueError(f"Body {i} has unknown kind {body.get('kind')!r}: supported kinds are 'sphere' and 'box'")
        data = body.get("data")
        if not isinstance(data, list) or len(data) != 8:
            raise ValueError(f"Body {i} data must be [x, y, z, size, mass, vx, vy, vz]")
        for j, (value, (low, high)) in enumerate(zip(data, ranges)):
            _finite_number(value, f"Body {i} data[{j}]", low, high)
        if data[4] == 0 and any(data[5:]):
            raise ValueError(f"Body {i} is fixed (mass 0) but has a non-zero velocity")
    links = scene.get("links", [])
    if not isinstance(links, list) or len(links) > 48:
        raise ValueError("Scene links must be a list of at most 48 links")
    for link in links:
        try:
            a, b, limit = link
        except (TypeError, ValueError):
            raise ValueError(f"Invalid link in scene: {link!r}")
        if type(a) is not int or type(b) is not int or not 0 <= a < len(bodies) or not 0 <= b < len(bodies) or a == b:
            raise ValueError(f"Invalid link in scene: {link!r}")
        _finite_number(limit, "link limit", 0, 1e5)


def load_scene(path):
    """Read a scene JSON file written by save_scene() and return the scene."""
    scene = json.loads(Path(path).read_text(encoding="utf8"))
    _validate_scene(scene)
    return scene


def save_scene(scene, path):
    """Validate scene and write it as JSON to path. Returns the path."""
    _validate_scene(scene)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(scene, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return dest


def apply_edit(path, payload):
    """Apply one /edit/* request body to its scene and return the reply dict.

    The payload is {"scene": ..., ...} as sent by the web UI; the
    reply is {"scene": updated_scene} plus an "id" for a newly
    added body.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    scene = payload.get("scene")
    if not isinstance(scene, dict):
        raise ValueError("Request must include a 'scene' object")
    body_id = payload["body_id"] if "body_id" in payload else payload.get("id")
    if path == "/edit/add":
        new_scene = add_body(scene, payload.get("kind"), payload.get("position"),
                             velocity=payload.get("velocity"), radius=payload.get("radius"),
                             size=payload.get("size"), mass=payload.get("mass", 1.0))
        return {"scene": new_scene, "id": new_scene["bodies"][-1]["id"]}
    if path == "/edit/remove":
        return {"scene": remove_body(scene, body_id)}
    if path == "/edit/move":
        return {"scene": move_body(scene, body_id, payload.get("position"))}
    if path == "/edit/velocity":
        return {"scene": set_velocity(scene, body_id, payload.get("velocity"))}
    raise ValueError(f"Unknown edit path: {path}")


def _idw_velocity(sources, x, y):
    """Inverse-distance-weighted body velocity at (x, y).

    sources are (body_x, body_y, vx, vy) tuples. Each weight is
    1 / (distance^2 + 1e-9) (power-2 Shepard weighting with a small
    smoothing constant so a point exactly at a body centre takes
    that body's velocity). The result is the weighted average of
    the body (vx, vy) vectors, so a uniform set of body velocities
    reproduces that velocity exactly at every point.
    """
    total = weighted_x = weighted_y = 0.0
    for body_x, body_y, vx, vy in sources:
        dx = x - body_x
        dy = y - body_y
        weight = 1.0 / (dx * dx + dy * dy + 1e-9)
        total += weight
        weighted_x += weight * vx
        weighted_y += weight * vy
    return weighted_x / total, weighted_y / total


def _validate_dt_steps(dt, steps):
    if type(dt) not in (int, float) or not math.isfinite(dt) or not 0 < dt <= 1:
        raise ValueError("dt must be a finite number greater than 0 and at most 1")
    if type(steps) is not int or not 0 <= steps <= 200:
        raise ValueError("steps must be an integer from 0 to 200")


def _validate_seeds(seeds):
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, (list, tuple)) or not 1 <= len(seeds) <= 1024:
        raise ValueError("seeds must be a list of 1 to 1024 [x, y] points")
    clean = []
    for seed in seeds:
        if isinstance(seed, (str, bytes)) or not isinstance(seed, (list, tuple)) or len(seed) not in (2, 3):
            raise ValueError(f"Seed must be an [x, y] point, got {seed!r}")
        point = [_finite_number(seed[0], "seed x", -1e308, 1e308),
                 _finite_number(seed[1], "seed y", -1e308, 1e308)]
        if len(seed) == 3:
            _finite_number(seed[2], "seed z", -1e308, 1e308)
        clean.append(point)
    return clean


def _validate_domain(domain):
    if isinstance(domain, (str, bytes)) or not isinstance(domain, (list, tuple)) or len(domain) != 4:
        raise ValueError("domain must be [xmin, xmax, ymin, ymax]")
    bounds = [_finite_number(value, "domain bound", -1e308, 1e308) for value in domain]
    if not bounds[0] < bounds[1] or not bounds[2] < bounds[3]:
        raise ValueError("domain must satisfy xmin < xmax and ymin < ymax")
    return tuple(float(value) for value in bounds)


def _validate_velocity_grid(velocity_grid):
    """Validate (u, v, nx, ny) or {"u":, "v":, "nx":, "ny":} grid data."""
    if isinstance(velocity_grid, dict):
        u_raw = velocity_grid.get("u", velocity_grid.get("u_values"))
        v_raw = velocity_grid.get("v", velocity_grid.get("v_values"))
        nx = velocity_grid.get("nx")
        ny = velocity_grid.get("ny")
    elif isinstance(velocity_grid, (list, tuple)) and len(velocity_grid) == 4:
        u_raw, v_raw, nx, ny = velocity_grid
    else:
        raise ValueError("velocity_grid must be (u_values, v_values, nx, ny) or a dict with u/v/nx/ny")
    if type(nx) is not int or type(ny) is not int or nx <= 0 or ny <= 0:
        raise ValueError("velocity grid nx and ny must be positive integers")
    cleaned = []
    for name, raw in (("u", u_raw), ("v", v_raw)):
        if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)) or len(raw) != nx * ny:
            raise ValueError(f"velocity grid {name} must have nx * ny ({nx * ny}) values")
        cleaned.append([float(_finite_number(value, "velocity grid value", -1e308, 1e308)) for value in raw])
    return cleaned[0], cleaned[1], nx, ny


def _bilinear_grid(values, nx, ny, gx, gy):
    if nx == 1:
        i0 = i1 = 0
        fx = 0.0
    else:
        i0 = min(int(math.floor(gx)), nx - 2)
        i1 = i0 + 1
        fx = min(1.0, max(0.0, gx - i0))
    if ny == 1:
        j0 = j1 = 0
        fy = 0.0
    else:
        j0 = min(int(math.floor(gy)), ny - 2)
        j1 = j0 + 1
        fy = min(1.0, max(0.0, gy - j0))
    lo = values[j0 * nx + i0] + (values[j0 * nx + i1] - values[j0 * nx + i0]) * fx
    hi = values[j1 * nx + i0] + (values[j1 * nx + i1] - values[j1 * nx + i0]) * fx
    return lo + (hi - lo) * fy


def _grid_velocity_sampler(u_values, v_values, nx, ny):
    """Bilinear sampler for velocities stored at cell centres.

    Cell (i, j) centre is at index coordinate (i + 0.5, j + 0.5), so
    the grid domain is [0, nx] x [0, ny]; coordinates inside the
    half-cell border around the outermost centres clamp to those
    centres (no extrapolation).
    """
    def velocity(x, y):
        gx = 0.0 if nx == 1 else min(max(x - 0.5, 0.0), float(nx - 1))
        gy = 0.0 if ny == 1 else min(max(y - 0.5, 0.0), float(ny - 1))
        return (_bilinear_grid(u_values, nx, ny, gx, gy),
                _bilinear_grid(v_values, nx, ny, gx, gy))
    return velocity


def _sampler_velocity(sampler):
    if not callable(sampler):
        raise ValueError("velocity_sampler must be callable")
    def velocity(x, y):
        try:
            result = sampler(x, y)
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"velocity sampler failed at ({x!r}, {y!r}): {error}") from error
        if isinstance(result, (str, bytes)) or not isinstance(result, (list, tuple)) or len(result) != 2:
            raise ValueError(f"velocity sampler must return [vx, vy], got {result!r}")
        return (_finite_number(result[0], "velocity x", -1e308, 1e308),
                _finite_number(result[1], "velocity y", -1e308, 1e308))
    return velocity


def compute_streamlines(scene, seeds, dt=0.05, steps=40, velocity_grid=None,
                        velocity_sampler=None, domain=None):
    """Advect streamlines through a toy velocity field built from bodies.

    Collision scenes have no continuous velocity field, wind or
    density: the scene schema is bodies ([x, y, z, size, mass, vx,
    vy, vz] each), links and scalar settings (gravity, bounce,
    friction, duration) only. The visualisation field is therefore
    defined, honestly, as the rigid-translation field of the bodies
    interpolated by inverse-distance weighting: at (x, y) the field
    is the power-2 IDW average (see _idw_velocity) of the bodies'
    (vx, vy) projected onto the z=0 plane. It visualises the
    current body velocities; it is not physics (no flow, pressure
    or z motion) and there is no density field to raymarch.

    Advancing mirrors physis_io::viz::streamlines: classical RK4,
    each line starts at its seed, gains one point per step (up to
    steps steps), and stops before the first point that would
    leave the domain. The domain here is [-10, 10]^2 (the valid
    body extent) instead of the Rust unit square, and a seed
    outside it yields an empty line. Uniform body velocities give
    exact straight lines (the IDW average of equal vectors).

    seeds are [x, y] points (a third component, if present, is
    ignored). dt must be a finite number with 0 < dt <= 1, steps
    an int with 0 <= steps <= 200, and there must be 1..1024
    seeds. Returns [[[x, y], ...], ...], one line per seed. The
    scene is validated with _validate_scene() and not modified,
    unless an explicit velocity source is given (then scene may
    be None and is ignored).

    Explicit velocity sources (used by /viz/field-streamlines):
    velocity_grid=(u, v, nx, ny) with flat row-major u/v lists of
    length nx*ny (x fastest, stored index j*nx+i) sampled bilinearly
    at cell centres (i+0.5, j+0.5); the domain is [0, nx] x [0, ny]
    in index coordinates, seeds and returned points are in those
    index coordinates, and a caller (JS) scales them to pixels.
    velocity_sampler is a callable (x, y) -> (vx, vy); with a scene
    its domain is [-10, 10]^2 and without one it is [0, 1]^2. An
    explicit domain=[xmin, xmax, ymin, ymax] overrides either.
    """
    if velocity_grid is not None and velocity_sampler is not None:
        raise ValueError("Pass only one of velocity_grid and velocity_sampler")
    grid_data = None
    sampler_velocity = None
    sources = None
    if velocity_grid is not None:
        grid_data = _validate_velocity_grid(velocity_grid)
        bounds = (_validate_domain(domain) if domain is not None
                  else (0.0, float(grid_data[2]), 0.0, float(grid_data[3])))
    elif velocity_sampler is not None:
        sampler_velocity = _sampler_velocity(velocity_sampler)
        if domain is not None:
            bounds = _validate_domain(domain)
        elif scene is not None:
            _validate_scene(scene)
            bounds = (-10.0, 10.0, -10.0, 10.0)
        else:
            bounds = (0.0, 1.0, 0.0, 1.0)
    else:
        _validate_scene(scene)
        bounds = _validate_domain(domain) if domain is not None else (-10.0, 10.0, -10.0, 10.0)
        sources = [(body["data"][0], body["data"][1], body["data"][5], body["data"][6])
                   for body in scene["bodies"]]
    _validate_dt_steps(dt, steps)
    clean = _validate_seeds(seeds)
    xmin, xmax, ymin, ymax = bounds

    def inside(x, y):
        return xmin <= x <= xmax and ymin <= y <= ymax

    if grid_data is not None:
        grid_velocity = _grid_velocity_sampler(grid_data[0], grid_data[1], grid_data[2], grid_data[3])
        def velocity(x, y):
            return grid_velocity(x, y)
    elif sampler_velocity is not None:
        velocity = sampler_velocity
    else:
        def velocity(x, y):
            return _idw_velocity(sources, x, y)

    lines = []
    for seed in clean:
        if not inside(seed[0], seed[1]):
            lines.append([])
            continue
        line = [[seed[0], seed[1]]]
        x, y = seed
        for _step in range(steps):
            k1x, k1y = velocity(x, y)
            k2x, k2y = velocity(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y)
            k3x, k3y = velocity(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y)
            k4x, k4y = velocity(x + dt * k3x, y + dt * k3y)
            next_x = x + dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6
            next_y = y + dt * (k1y + 2 * k2y + 2 * k3y + k4y) / 6
            if not inside(next_x, next_y):
                break
            line.append([float(next_x), float(next_y)])
            x, y = next_x, next_y
        lines.append(line)
    return lines


def apply_viz_streamlines(payload):
    """Return {"lines": ...} for a /viz/streamlines request body.

    The payload is {"scene": ..., "seeds": [[x, y], ...]} with
    optional "dt" and "steps"; see compute_streamlines().
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    scene = payload.get("scene")
    if not isinstance(scene, dict):
        raise ValueError("Request must include a 'scene' object")
    lines = compute_streamlines(scene, payload.get("seeds"),
                                payload.get("dt", 0.05), payload.get("steps", 40))
    return {"lines": lines}


# --- General field viewing: .npy payloads, PNG images, ray marching ---
#
# Shape conventions (matching physis-io field dims/values): a 2D field
# has shape (nx, ny) and a 3D field (nx, ny, nz), stored C-order with
# x fastest: values[(k * ny + j) * nx + i] for cell (i, j, k). Image
# rows are written top-to-bottom with decreasing j (y increases
# upwards). A generic NumPy (ny, nx) image is therefore transposed;
# feed physis-io-shaped .npy payloads for the documented mapping.


def parse_npy_bytes(data):
    """Parse a NumPy ``.npy`` byte string to ``(shape, values)``.

    Pure stdlib subset, independent of physis-io but matching its
    writer expectations: versions 1.x, 2.x and 3.x headers, C order
    only (``fortran_order`` must be False), little-endian ``<f8``
    (also ``|f8``) and ``<f4`` (also ``|f4``) payloads decoded with
    ``struct``. ``shape`` is a tuple (``()`` for a scalar) and
    ``values`` is a list of floats in stored C order. Every
    validation failure (bad magic/version, missing or unsupported
    descr/fortran_order/shape, truncated header, or a payload whose
    length is not exactly shape-product * itemsize) raises
    ValueError; nothing is silently padded or truncated.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("NPY data must be bytes")
    raw = bytes(data)
    if len(raw) < 10:
        raise ValueError(f"truncated NumPy preamble: {len(raw)} bytes, expected at least 10")
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("not a NumPy .npy file (bad magic)")
    major, minor = raw[6], raw[7]
    if major == 1:
        preamble = 10
        header_len = struct.unpack_from("<H", raw, 8)[0]
    elif major in (2, 3):
        if len(raw) < 12:
            raise ValueError(f"truncated NumPy v{major} preamble: {len(raw)} bytes, expected at least 12")
        preamble = 12
        header_len = struct.unpack_from("<I", raw, 8)[0]
    else:
        raise ValueError(f"unsupported NumPy format version {major}.{minor} (only 1.x, 2.x and 3.x)")
    offset = preamble + header_len
    if offset > len(raw):
        raise ValueError(f"truncated NumPy header: {len(raw)} bytes available, header ends at {offset}")
    try:
        header_text = raw[preamble:offset].decode("utf-8")
    except UnicodeDecodeError as error:
        if major == 3:
            raise ValueError("NumPy v3 header is not valid UTF-8") from error
        header_text = raw[preamble:offset].decode("latin-1")
    try:
        header = ast.literal_eval(header_text.strip())
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError) as error:
        raise ValueError(f"malformed NumPy header: {error}") from error
    if not isinstance(header, dict):
        raise ValueError("NumPy header must be a dict literal")
    descr = header.get("descr")
    if descr not in ("<f8", "<f4", "|f8", "|f4"):
        raise ValueError(f"unsupported NumPy descr {descr!r}: only little-endian '<f8'/'<f4' (C order) is supported")
    if header.get("fortran_order") is not False:
        raise ValueError("Fortran-order NumPy data is not supported; expected 'fortran_order': False")
    shape_raw = header.get("shape")
    if not isinstance(shape_raw, (tuple, list)):
        raise ValueError(f"NumPy header has no valid 'shape' tuple, got {shape_raw!r}")
    shape = []
    for dim in shape_raw:
        if type(dim) is not int or dim < 0:
            raise ValueError(f"invalid NumPy shape element {dim!r}")
        shape.append(dim)
    shape = tuple(shape)
    count = 1
    for dim in shape:
        count *= dim
    fmt = "<d" if descr.endswith("f8") else "<f"
    itemsize = 8 if fmt == "<d" else 4
    payload = raw[offset:]
    if len(payload) != count * itemsize:
        raise ValueError(f"NumPy payload has {len(payload)} bytes for shape {shape}; expected {count} values ({count * itemsize} bytes)")
    values = [item[0] for item in struct.iter_unpack(fmt, payload)]
    return shape, values


def _decode_b64_npy(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a base64 string")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"{name} is not valid base64: {error}") from error
    try:
        return parse_npy_bytes(raw)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error


def _png_chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))


def encode_png(width, height, rows):
    """Encode 8-bit grayscale/RGB/RGBA rows as PNG bytes (stdlib only).

    rows is a sequence of height rows, top row first; each row is
    bytes (or ints 0..255) of length width*channels, channels being
    1 (grayscale, colour type 0), 3 (RGB, type 2) or 4 (RGBA,
    type 6), inferred from the first row. Filter type 0 per row.
    """
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("PNG width and height must be positive integers")
    if isinstance(rows, (str, bytes, bytearray)):
        raise ValueError("PNG rows must be a sequence of per-row bytes")
    try:
        row_list = list(rows)
    except TypeError as error:
        raise ValueError("PNG rows must be a sequence of per-row bytes") from error
    if len(row_list) != height:
        raise ValueError(f"PNG has {len(row_list)} rows, expected height {height}")
    converted = []
    channels = None
    for row in row_list:
        if isinstance(row, str):
            raise ValueError("PNG rows must be bytes or ints from 0 to 255")
        try:
            raw_row = bytes(row)
        except (TypeError, ValueError) as error:
            raise ValueError("PNG rows must be bytes or ints from 0 to 255") from error
        if len(raw_row) % width:
            raise ValueError("PNG row length must be a multiple of width")
        row_channels = len(raw_row) // width
        if channels is None:
            channels = row_channels
        elif row_channels != channels:
            raise ValueError("PNG rows have inconsistent channel counts")
        converted.append(raw_row)
    if channels not in (1, 3, 4):
        raise ValueError(f"PNG channel count must be 1, 3 or 4, got {channels}")
    colour_type = {1: 0, 3: 2, 4: 6}[channels]
    raw = b"".join(b"\x00" + row for row in converted)
    return (b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, colour_type, 0, 0, 0))
            + _png_chunk(b"IDAT", zlib.compress(raw, 6))
            + _png_chunk(b"IEND", b""))


def _png_data_url(png_bytes):
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _colormap_blue_red(t):
    """Simple linear blue (t=0) to red (t=1) ramp as an RGB tuple."""
    t = 0.0 if not math.isfinite(t) else min(1.0, max(0.0, t))
    return (int(round(255 * t)), 0, int(round(255 * (1.0 - t))))


def _finite_range(values):
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        raise ValueError("field has no finite values")
    return float(min(finite)), float(max(finite))


def _normalize_shape(shape, name):
    if isinstance(shape, (str, bytes)) or not isinstance(shape, (list, tuple)):
        raise ValueError(f"{name} shape must be a list of dimensions")
    dims = []
    for dim in shape:
        if type(dim) is not int or dim < 0:
            raise ValueError(f"{name} shape has invalid dimension {dim!r}")
        dims.append(dim)
    return tuple(dims)


def _slice_2d(shape, values, name):
    """Return (nx, ny, first-z-slice values) for a 2D/3D field shape."""
    dims = _normalize_shape(shape, name)
    if len(dims) == 2:
        nx, ny = dims
    elif len(dims) == 3:
        nx, ny, _nz = dims
    else:
        raise ValueError(f"{name} shape {dims} must be 2D (nx, ny) or 3D (nx, ny, nz)")
    if nx <= 0 or ny <= 0:
        raise ValueError(f"{name} shape {dims} has a zero dimension")
    expected = nx * ny * (dims[2] if len(dims) == 3 else 1)
    if len(values) != expected:
        raise ValueError(f"{name} has {len(values)} values for shape {dims}; expected {expected}")
    return nx, ny, list(values[:nx * ny])


def apply_viz_field(payload):
    """Return a rendered PNG for a /viz/field request body.

    The payload is {"npy_b64": base64 .npy string, "field": optional
    name}. Shapes follow the module convention above: 1D (nx,) is
    one row, 2D is (nx, ny), and 3D (nx, ny, nz) renders its first
    z slice (k=0), documented here and in the reply stats. Values
    are normalised by the whole array finite min/max (a constant or
    non-finite value maps to t=0) through a blue-red ramp. The reply
    is {"shape", "min", "max", "image" (PNG data URL), "field",
    "width", "height", "stats"} with stats mirroring shape/min/max.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    if "npy_b64" not in payload:
        raise ValueError("Request must include 'npy_b64' (base64 .npy string)")
    shape, values = _decode_b64_npy(payload.get("npy_b64"), "npy_b64")
    field_name = payload.get("field", "value")
    if field_name is None:
        field_name = "value"
    if not isinstance(field_name, str):
        raise ValueError("field must be a string name")
    dims = _normalize_shape(shape, "field")
    if len(dims) == 1:
        nx, ny = dims[0], 1
        if nx <= 0:
            raise ValueError(f"field shape {dims} has a zero dimension")
        slice_values = list(values)
    elif len(dims) in (2, 3):
        nx, ny, slice_values = _slice_2d(dims, values, "field")
    else:
        raise ValueError(f"field shape {dims} must be 1D, 2D (nx, ny) or 3D (nx, ny, nz)")
    low, high = _finite_range(values)
    span = high - low
    rows = []
    for j in range(ny - 1, -1, -1):
        row = bytearray()
        for i in range(nx):
            value = slice_values[j * nx + i]
            t = 0.0 if span == 0 or not math.isfinite(value) else (value - low) / span
            row.extend(_colormap_blue_red(t))
        rows.append(bytes(row))
    image = _png_data_url(encode_png(nx, ny, rows))
    stats = {"shape": list(dims), "min": low, "max": high, "width": nx, "height": ny}
    return {"shape": list(dims), "min": low, "max": high, "image": image,
            "field": field_name, "width": nx, "height": ny, "stats": stats}


def compute_field_streamlines(u_shape, u_values, v_shape, v_values, seeds, dt=0.5, steps=40):
    """Streamlines through an explicit (u, v) .npy velocity grid.

    Domain mapping (documented, also returned by the endpoint):
    grid velocities sit at cell centres (i+0.5, j+0.5) in index
    coordinates over [0, nx] x [0, ny] (2D shapes (nx, ny); 3D
    shapes (nx, ny, nz) use their first z slice and both shapes
    must match). Seeds are index coordinates, lines are returned
    in index coordinates, and the JS caller scales them to pixels.
    seeds=None generates a 5x5 grid of cell-centre seeds.
    """
    nx, ny, u_slice = _slice_2d(u_shape, u_values, "u")
    vx, vy, v_slice = _slice_2d(v_shape, v_values, "v")
    if _normalize_shape(u_shape, "u") != _normalize_shape(v_shape, "v"):
        raise ValueError(f"u and v shapes must match, got {tuple(u_shape)} and {tuple(v_shape)}")
    if seeds is None:
        seeds = [[(i + 0.5) * nx / 5, (j + 0.5) * ny / 5] for j in range(5) for i in range(5)]
    return compute_streamlines(None, seeds, dt=dt, steps=steps,
                               velocity_grid=(u_slice, v_slice, nx, ny))


def apply_viz_field_streamlines(payload):
    """Return {"lines", "shape", "domain", "stats"} for field streamlines.

    The payload is {"u_b64", "v_b64", "seeds" (index coordinates),
    optional "dt" (default 0.5) and "steps" (default 40)}; see
    compute_field_streamlines() for the domain mapping. A missing
    seeds generates a 5x5 seed grid on the server.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    if "u_b64" not in payload:
        raise ValueError("Request must include 'u_b64' (base64 .npy string)")
    if "v_b64" not in payload:
        raise ValueError("Request must include 'v_b64' (base64 .npy string)")
    u_shape, u_values = _decode_b64_npy(payload.get("u_b64"), "u_b64")
    v_shape, v_values = _decode_b64_npy(payload.get("v_b64"), "v_b64")
    nx, ny, _slice = _slice_2d(u_shape, u_values, "u")
    lines = compute_field_streamlines(u_shape, u_values, v_shape, v_values,
                                      payload.get("seeds"),
                                      dt=payload.get("dt", 0.5),
                                      steps=payload.get("steps", 40))
    shape = list(_normalize_shape(u_shape, "u"))
    return {"lines": lines, "shape": shape, "domain": [0.0, float(nx), 0.0, float(ny)],
            "stats": {"shape": shape, "nx": nx, "ny": ny}}


def _cross3(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _normalize3(v):
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length > 0 and math.isfinite(length):
        return [component / length for component in v]
    return [0.0, 0.0, 1.0]


def _axis_pair_unit(value, n):
    if n <= 1:
        return 0, 0, 0.0
    g = min(1.0, max(0.0, value)) * (n - 1)
    i0 = min(int(math.floor(g)), n - 2)
    return i0, i0 + 1, min(1.0, max(0.0, g - i0))


def _trilinear_unit(density, nx, ny, nz, p):
    i0, i1, fx = _axis_pair_unit(p[0], nx)
    j0, j1, fy = _axis_pair_unit(p[1], ny)
    k0, k1, fz = _axis_pair_unit(p[2], nz)
    def at(i, j, k):
        return density[(k * ny + j) * nx + i]
    def lerp(a, b, t):
        return a + (b - a) * t
    c00 = lerp(at(i0, j0, k0), at(i1, j0, k0), fx)
    c10 = lerp(at(i0, j1, k0), at(i1, j1, k0), fx)
    c01 = lerp(at(i0, j0, k1), at(i1, j0, k1), fx)
    c11 = lerp(at(i0, j1, k1), at(i1, j1, k1), fx)
    return lerp(lerp(c00, c10, fy), lerp(c01, c11, fy), fz)


def _box_chord(origin, direction):
    t_enter = -math.inf
    t_exit = math.inf
    for axis in range(3):
        if abs(direction[axis]) < 1e-15:
            if origin[axis] < 0.0 or origin[axis] > 1.0:
                return None
            continue
        t1 = (0.0 - origin[axis]) / direction[axis]
        t2 = (1.0 - origin[axis]) / direction[axis]
        t_enter = max(t_enter, min(t1, t2))
        t_exit = min(t_exit, max(t1, t2))
    if t_exit > t_enter and t_exit > 0.0:
        return max(t_enter, 0.0), t_exit
    return None


def _raymarch_image(shape, values, azimuth_deg, elevation_deg, steps=64):
    """Grayscale emission-absorption raymarching (PNG bytes + stats).

    Mirrors physis_io::viz::raymarch_volume: unit box [0, 1]^3,
    camera direction (cos el cos az, cos el sin az, sin el) with
    az/el converted from degrees, orthographic rays, white emission
    and trilinear density as absorption (negative/non-finite -> 0),
    image size nx by ny. Perf guard: pure Python, so any dimension
    over 64 (over 64^3 voxels) is rejected with ValueError.
    """
    dims = _normalize_shape(shape, "density")
    if len(dims) != 3:
        raise ValueError(f"density shape {dims} must be 3D (nx, ny, nz)")
    nx, ny, nz = dims
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"density shape {dims} has a zero dimension")
    if nx > 64 or ny > 64 or nz > 64 or nx * ny * nz > 64 ** 3:
        raise ValueError(f"density shape {dims} exceeds the 64^3 pure-Python raymarching limit (each dimension at most 64, at most 262144 voxels); downsample before raymarching")
    if len(values) != nx * ny * nz:
        raise ValueError(f"density has {len(values)} values for shape {dims}")
    if type(steps) is not int or not 1 <= steps <= 256:
        raise ValueError("steps must be an integer from 1 to 256")
    azimuth = math.radians(_finite_number(azimuth_deg, "azimuth_deg", -1e308, 1e308))
    elevation = math.radians(_finite_number(elevation_deg, "elevation_deg", -90, 90))
    to_camera = [math.cos(elevation) * math.cos(azimuth),
                 math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
    forward = [-component for component in to_camera]
    preferred_up = [1.0, 0.0, 0.0] if abs(forward[2]) > 0.9 else [0.0, 0.0, 1.0]
    right = _normalize3(_cross3(forward, preferred_up))
    up = _cross3(right, forward)
    centre = [0.5, 0.5, 0.5]
    base = [centre[axis] + to_camera[axis] * 2.0 for axis in range(3)]
    intensities = []
    rows = []
    for py in range(ny):
        t = 1.0 - ((py + 0.5) / ny) * 2.0
        row_values = []
        row = bytearray()
        for px in range(nx):
            s = ((px + 0.5) / nx) * 2.0 - 1.0
            origin = [base[axis] + right[axis] * s + up[axis] * t for axis in range(3)]
            chord = _box_chord(origin, forward)
            intensity = 0.0
            if chord is not None:
                t_enter, t_exit = chord
                length = t_exit - t_enter
                if length > 0 and math.isfinite(length):
                    dt = length / steps
                    transmittance = 1.0
                    for step in range(steps):
                        dist = t_enter + (step + 0.5) * dt
                        point = [origin[axis] + forward[axis] * dist for axis in range(3)]
                        sigma = _trilinear_unit(values, nx, ny, nz, point)
                        if not math.isfinite(sigma) or sigma <= 0:
                            sigma = 0.0
                        absorbed = math.exp(-sigma * dt)
                        intensity += transmittance * (1.0 - absorbed)
                        transmittance *= absorbed
                        if transmittance <= 0.0:
                            break
            intensity = min(1.0, max(0.0, intensity)) if math.isfinite(intensity) else 0.0
            row_values.append(intensity)
            row.append(int(round(intensity * 255)))
        intensities.append(row_values)
        rows.append(bytes(row))
    flat = [value for row_values in intensities for value in row_values]
    stats = {"center": intensities[ny // 2][nx // 2], "corner": intensities[0][0],
             "min": min(flat), "max": max(flat)}
    return encode_png(nx, ny, rows), stats


def apply_viz_raymarch(payload):
    """Return {"shape", "image", "stats", "center", "corner"} for raymarching.

    The payload is {"density_b64": base64 .npy string, "shape":
    optional [nx, ny, nz] which must match the .npy shape,
    "azimuth_deg" (default 0), "elevation_deg" (default 0,
    -90..90), optional "steps" (default 64)}. The image is a
    grayscale PNG data URL; stats are intensities in [0, 1] for the
    centre pixel (row ny//2, col nx//2), the corner pixel (0, 0)
    (top-left), and the whole image min/max.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    density_b64 = payload.get("density_b64", payload.get("npy_b64"))
    if density_b64 is None:
        raise ValueError("Request must include 'density_b64' (base64 .npy string)")
    shape, values = _decode_b64_npy(density_b64, "density_b64")
    if payload.get("shape") is not None:
        declared = _normalize_shape(payload.get("shape"), "shape")
        if declared != tuple(shape):
            raise ValueError(f"shape {list(declared)} does not match density_b64 shape {list(shape)}")
    azimuth_deg = payload.get("azimuth_deg", payload.get("azimuth", 0.0))
    elevation_deg = payload.get("elevation_deg", payload.get("elevation", 0.0))
    png, stats = _raymarch_image(shape, values, azimuth_deg, elevation_deg,
                                 steps=payload.get("steps", 64))
    return {"shape": list(shape), "image": _png_data_url(png), "stats": stats,
            "center": stats["center"], "corner": stats["corner"]}


def _decode_png_frame(value, index):
    if not isinstance(value, str) or not value.startswith("data:image/png;base64,"):
        raise ValueError(f"Frame {index} must be a PNG data URL")
    try:
        raw = base64.b64decode(value.split(",", 1)[1], validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"Frame {index} is not valid base64: {error}") from error
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Frame {index} is not a PNG image")
    return raw


def export_video(frames_dir, out_path, fps=12):
    """Encode the PNG frames in frames_dir as an H.264 mp4 at out_path.

    Frames are the PNG files in the directory, in filename order;
    frame_0000.png, frame_0001.png, ... is the naming the studio
    video endpoint writes. Raises RuntimeError when ffmpeg is not
    on PATH or encoding fails (never a fake success), and
    ValueError for a missing/empty frames directory or bad fps.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH: install ffmpeg to export video")
    if type(fps) not in (int, float) or not math.isfinite(fps) or not 0 < fps <= 240:
        raise ValueError("fps must be a finite number greater than 0 and at most 240")
    source = Path(frames_dir)
    if not source.is_dir():
        raise ValueError(f"Frames directory does not exist or is not a directory: {frames_dir}")
    frames = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not frames:
        raise ValueError(f"No PNG frames found in {source}: expected files such as frame_0000.png, frame_0001.png, ...")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fps_text = "%g" % fps
    with tempfile.TemporaryDirectory() as work:
        matches = [re.fullmatch(r"frame_(\d+)\.png", frame.name) for frame in frames]
        numbers = [int(m.group(1)) for m in matches] if all(matches) else []
        widths = {len(m.group(1)) for m in matches} if all(matches) else set()
        if numbers and len(widths) == 1 and numbers == sorted(numbers) and numbers == list(range(numbers[0], numbers[0] + len(numbers))):
            width = widths.pop()
            input_args = ["-framerate", fps_text, "-start_number", str(numbers[0]),
                          "-i", str(source / f"frame_%0{width}d.png")]
        else:
            listing = Path(work) / "frames.txt"
            duration_text = "%g" % (1.0 / fps)
            lines = []
            for frame in frames:
                escaped = str(frame.resolve()).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
                lines.append(f"duration {duration_text}")
            last = str(frames[-1].resolve()).replace("'", "'\\''")
            lines.append(f"file '{last}'")
            listing.write_text("\n".join(lines) + "\n", encoding="utf8")
            input_args = ["-f", "concat", "-safe", "0", "-i", str(listing)]
        args = [ffmpeg, "-y", *input_args, "-r", fps_text, "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
        result = subprocess.run(args, capture_output=True, text=True)
        if result.returncode:
            detail = (result.stderr or result.stdout or "").strip()
            suffix = f": {detail[-1000:]}" if detail else ""
            raise RuntimeError(f"ffmpeg failed to encode video{suffix}")
    if not dest.is_file() or not dest.stat().st_size:
        raise RuntimeError(f"ffmpeg did not create a video at {dest}")
    return dest


class Studio(BaseHTTPRequestHandler):
    def respond(self, content, mime, status=200, stats=None):
        data = content.encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if stats is not None:
            self.send_header("X-Physis-Stats", json.dumps(stats))
        self.end_headers()
        self.wfile.write(data)

    def respond_bytes(self, data, mime, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename is not None:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.respond(self.server.html, "text/html")

    def do_POST(self):
        edit_paths = ("/edit/add", "/edit/remove", "/edit/move", "/edit/velocity",
                      "/edit/export-video")
        viz_paths = ("/viz/streamlines", "/viz/field", "/viz/field-streamlines",
                     "/viz/raymarch")
        field_paths = ("/viz/field", "/viz/field-streamlines", "/viz/raymarch")
        if (self.path != "/run" and self.path not in edit_paths and self.path not in viz_paths
                or self.headers.get("Origin") != self.server.origin
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            if self.path == "/edit/export-video":
                limit = 134217728
            elif self.path in field_paths:
                # base64 .npy payloads: a guarded 64^3 f8 volume with one
                # or two components fits comfortably in 16 MiB.
                limit = 16777216
            else:
                limit = 16384
            if not 0 < size <= limit:
                return self.send_error(413)
            payload = json.loads(self.rfile.read(size))
            if self.path == "/run":
                stats = {}
                result = simulate(self.server.binary, payload, stats)
                return self.respond(result, "text/csv", stats=stats)
            if self.path == "/edit/export-video":
                return self._export_video_response(payload)
            if self.path == "/viz/streamlines":
                return self.respond(json.dumps(apply_viz_streamlines(payload)), "application/json")
            if self.path == "/viz/field":
                return self.respond(json.dumps(apply_viz_field(payload)), "application/json")
            if self.path == "/viz/field-streamlines":
                return self.respond(json.dumps(apply_viz_field_streamlines(payload)), "application/json")
            if self.path == "/viz/raymarch":
                return self.respond(json.dumps(apply_viz_raymarch(payload)), "application/json")
            return self.respond(json.dumps(apply_edit(self.path, payload)), "application/json")
        except RuntimeError as error:
            return self.respond(str(error), "text/plain", 500)
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError,
                subprocess.TimeoutExpired) as error:
            return self.respond(str(error), "text/plain", 400)

    def _export_video_response(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")
        frames = payload.get("frames")
        if not isinstance(frames, list) or not frames or len(frames) > 1000:
            raise ValueError("Request must include from 1 to 1000 PNG frames")
        with tempfile.TemporaryDirectory() as work:
            frames_dir = Path(work) / "frames"
            frames_dir.mkdir()
            for index, frame in enumerate(frames):
                (frames_dir / f"frame_{index:04d}.png").write_bytes(
                    _decode_png_frame(frame, index))
            video = export_video(frames_dir, Path(work) / "studio.mp4",
                                 payload.get("fps", 12))
            data = video.read_bytes()
        return self.respond_bytes(data, "video/mp4", filename="studio.mp4")
        self.respond(result, "text/csv", stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/physis"))
    parser.add_argument("--offline", type=Path, help="save an editor with a replay from Physis")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export-video", type=Path, metavar="MP4",
                        help="encode PNG frames in --frames-dir as an mp4 and exit")
    parser.add_argument("--frames-dir", type=Path,
                        help="directory of frame_0000.png, ... frames for --export-video")
    parser.add_argument("--video-fps", type=float, default=12,
                        help="frames per second for --export-video (default 12)")
    args = parser.parse_args()
    if args.export_video is not None:
        if args.frames_dir is None:
            parser.error("--export-video requires --frames-dir")
        print(export_video(args.frames_dir, args.export_video, args.video_fps), flush=True)
        return
    binary = args.binary.resolve(strict=True)
    html = (HERE / "studio.html").read_text(encoding="utf8")
    scene = json.loads(html.split('id="initial">')[1].split("</script>")[0])
    stats = {}
    samples = simulate(binary, scene, stats)
    html = html.replace("/*SAMPLES*/null", json.dumps(samples))
    html = html.replace("/*STATS*/null", json.dumps(stats))
    if args.offline:
        with args.offline.open("x", encoding="utf8") as out:
            out.write(html.replace("/*OFFLINE*/false", "true"))
        return
    with HTTPServer(("127.0.0.1", args.port), Studio) as server:
        server.origin = f"http://127.0.0.1:{server.server_port}"
        server.binary = binary
        server.html = html
        print(server.origin, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
