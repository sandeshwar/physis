"""Run with python3 examples/simulation/test_studio.py after a release build."""
import base64
import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from threading import Thread
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zlib

import studio

BINARY = Path(os.environ.get("PHYSIS_BINARY", studio.HERE.parents[1] / "target/release/physis")).resolve()


def srgb_byte(linear):
    """sRGB-encode a linear [0, 1] intensity the way the PNG renderer does."""
    v = min(1.0, max(0.0, linear))
    encoded = 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1.0 / 2.4) - 0.055
    return int(round(255 * encoded))


def initial():
    html = (studio.HERE / "studio.html").read_text(encoding="utf8")
    return json.loads(html.split('id="initial">')[1].split("</script>")[0])


def velocity_scene(bodies):
    """Scene with sphere bodies from [x, y, z, size, mass, vx, vy, vz] rows."""
    return {"duration": 1, "bounce": 0.5, "gravity": 9.81, "friction": 0, "links": [],
            "bodies": [{"kind": "sphere", "data": list(data)} for data in bodies]}


def write_png(path, color):
    try:
        from PIL import Image
    except ImportError:
        import struct
        import zlib

        def chunk(kind, data):
            return (struct.pack(">I", len(data)) + kind + data
                    + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

        raw = b"".join(b"\x00" + bytes(color) * 64 for _ in range(48))
        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 48, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
        Path(path).write_bytes(png)
    else:
        Image.new("RGB", (64, 48), color).save(path)


def write_npy_for_test(shape, values, descr="<f8", version=(1, 0)):
    """Write a minimal .npy payload (test-only counterpart of the parser)."""
    shape = tuple(shape)
    values = list(values)
    count = 1
    for dim in shape:
        count *= dim
    if len(values) != count:
        raise AssertionError(f"shape {shape} needs {count} values, got {len(values)}")
    if descr not in ("<f8", "<f4"):
        raise AssertionError(f"unsupported test descr {descr!r}")
    code = "d" if descr.endswith("f8") else "f"
    major, minor = version
    preamble_len = 10 if major == 1 else 12
    header = "{'descr': %r, 'fortran_order': False, 'shape': %r, }" % (descr, shape)
    header_len = len(header) + 1
    while (preamble_len + header_len) % 16:
        header_len += 1
    header = header + " " * (header_len - len(header) - 1) + "\n"
    prefix = bytes([0x93]) + b"NUMPY" + bytes([major, minor])
    if major == 1:
        prefix += struct.pack("<H", header_len)
    else:
        prefix += struct.pack("<I", header_len)
    payload = struct.pack("<" + code * len(values), *values) if values else b""
    return prefix + header.encode("utf-8") + payload


def npy_b64(shape, values, **kwargs):
    return base64.b64encode(write_npy_for_test(shape, values, **kwargs)).decode("ascii")


def decode_png_pixels(png):
    """Minimal PNG decoder for studio.encode_png output (filter 0 rows)."""
    if not png.startswith(bytes([0x89]) + b"PNG\r\n\x1a\n"):
        raise AssertionError("not a PNG image")
    pos = 8
    idat = bytearray()
    width = height = color_type = None
    while pos + 8 <= len(png):
        length = struct.unpack_from(">I", png, pos)[0]
        kind = png[pos + 4:pos + 8]
        data = png[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type, _c, _f, _i = struct.unpack(">IIBBBBB", data)
            if bit_depth != 8:
                raise AssertionError(f"unsupported PNG bit depth {bit_depth}")
        elif kind == b"IDAT":
            idat.extend(data)
        elif kind == b"IEND":
            break
    channels = {0: 1, 2: 3, 6: 4}[color_type]
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    rows = []
    offset = 0
    for _y in range(height):
        if raw[offset] != 0:
            raise AssertionError(f"unsupported PNG filter {raw[offset]}")
        rows.append(raw[offset + 1:offset + 1 + stride])
        offset += 1 + stride
    return width, height, color_type, rows


def png_pixel(rows, channels, x, y):
    start = x * channels
    return tuple(rows[y][start:start + channels])


def read_repo_file(relative):
    return (studio.HERE.parents[1] / relative).read_text(encoding="utf8")


class SharedConstants(unittest.TestCase):
    """The studio and the Rust library must agree on the LUT and video settings."""

    def test_inferno_lut_matches_rust_and_is_luminance_monotone(self):
        source = read_repo_file("crates/physis-io/src/heatmap.rs")
        block = re.search(r"pub const INFERNO: \[\[u8; 3\]; 256\] = \[(.*?)\n\];", source, re.S)
        self.assertIsNotNone(block, "INFERNO table not found in heatmap.rs")
        entries = [tuple(int(part) for part in match)
                   for match in re.findall(r"\[(\d+), (\d+), (\d+)\]", block.group(1))]
        self.assertEqual(len(entries), 256)
        self.assertEqual(tuple(studio.INFERNO), tuple(entries))
        self.assertEqual(studio.INFERNO[0], (0, 0, 4))
        self.assertEqual(studio.INFERNO[255], (252, 255, 164))
        self.assertEqual(studio._inferno(0.0), studio.INFERNO[0])
        self.assertEqual(studio._inferno(0.5), studio.INFERNO[128])
        self.assertEqual(studio._inferno(1.0), studio.INFERNO[255])
        self.assertEqual(studio._inferno(float("nan")), studio.INFERNO[128])

        def linear(channel):
            value = channel / 255.0
            return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

        luminance = [0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
                     for r, g, b in studio.INFERNO]
        for index in range(1, 256):
            self.assertGreater(luminance[index], luminance[index - 1], f"LUT entry {index}")
        self.assertGreater(luminance[-1], 0.9)

    def test_video_constants_match_rust(self):
        source = read_repo_file("crates/physis-io/src/viz.rs")
        constants = dict(re.findall(r'pub const (VIDEO_[A-Z_]+): &str\s*=\s*"([^"]*)"', source))
        expected = {
            "VIDEO_CRF": str(studio.VIDEO_CRF),
            "VIDEO_PIX_FMT": studio.VIDEO_PIX_FMT,
            "VIDEO_EVEN_FILTER": studio.VIDEO_EVEN_FILTER,
            "VIDEO_TAG_FILTER": studio.VIDEO_TAG_FILTER,
            "VIDEO_FILTER": studio.VIDEO_FILTER,
        }
        for key, value in expected.items():
            self.assertEqual(constants.get(key), value, key)
        self.assertEqual(studio.VIDEO_FILTER, studio.VIDEO_EVEN_FILTER + "," + studio.VIDEO_TAG_FILTER)
        for tag in ("bt709", "color_primaries", "color_trc", "colorspace"):
            self.assertIn(tag, studio.VIDEO_FILTER)
        self.assertIn("const videoFps=/*VIDEO_FPS*/12", (studio.HERE / "studio.html").read_text(encoding="utf8"))


def sphere_density(n=8, radius=2.0):
    values = []
    centre = (n - 1) / 2
    for k in range(n):
        for j in range(n):
            for i in range(n):
                values.append(1.0 if (i - centre) ** 2 + (j - centre) ** 2 + (k - centre) ** 2 <= radius ** 2 else 0.0)
    return values


class Commands(unittest.TestCase):
    def test_permutation(self):
        scene = initial()
        scene["bodies"][0]["kind"] = "box"
        args = studio.command(BINARY, scene)
        self.assertIn("--link=3,1,1.0,1.2", args)
        self.assertIn("--link=0,1,1.0,1.2", args)
        self.assertIn("--friction=0", args)

    def test_reject_invalid_rods(self):
        for links in [[[-1, 0, 0]], [[True, 2, 0]], [[0.5, 2, 0]], [[0, 4, 1]],
                      [[0, 1, "bad"]], [[1, 1, 0]], [[1, 0, -1]], [[1, 0, float("nan")]],
                      [[0, 2, 1], [2, 0, 10]], [[0, 1, 0]] * 49, None]:
            with self.subTest(links=links), self.assertRaises(ValueError):
                studio.command(BINARY, {**initial(), "links": links})

    def test_invalid_inputs_cannot_inject_args(self):
        scene = initial()
        for field in ("duration", "gravity", "bounce", "friction"):
            for value in (True, float("inf"), "--mesh=example.obj"):
                with self.assertRaises(ValueError):
                    studio.command(BINARY, {**scene, field: value})
        scene["bodies"][0]["kind"] = "mesh"
        with self.assertRaises(ValueError):
            studio.command(BINARY, scene)


@unittest.skipUnless(BINARY.is_file(), "build physis-cli in release mode first")
class Replay(unittest.TestCase):
    def test_live_server(self):
        with studio.HTTPServer(("127.0.0.1", 0), studio.Studio) as server:
            server.origin = f"http://127.0.0.1:{server.server_port}"
            server.binary = BINARY
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def request(scene, origin=server.origin):
                    return Request(server.origin + "/run", json.dumps(scene).encode(),
                                   {"Content-Type": "application/json", "Origin": origin})

                with self.assertRaises(HTTPError) as denied:
                    urlopen(request(initial(), "https://example.org"), timeout=3)
                self.assertEqual(denied.exception.code, 403)
                with self.assertRaises(HTTPError) as malformed:
                    urlopen(request({**initial(), "links": [[20, 1, 1]]}), timeout=3)
                self.assertEqual(malformed.exception.code, 400)
                with urlopen(request(initial()), timeout=12) as response:
                    stats = json.loads(response.headers["X-Physis-Stats"])
                    self.assertEqual(set(stats["breaks"]), {"0", "1"})
                    self.assertTrue(all(40 < f < 50 for f in stats["breaks"].values()))
                    self.assertGreater(stats["wall_ms"], 0)
                    self.assertGreater(stats["contacts"], 0)
                    self.assertEqual(len(response.read().splitlines()), 1 + 181 * 5)
            finally:
                server.shutdown()
                thread.join()


class SceneEditing(unittest.TestCase):
    def test_add_body_roundtrip_and_input_unchanged(self):
        scene = initial()
        before = copy.deepcopy(scene)
        added = studio.add_body(scene, "sphere", [1, 0.5, 2], velocity=[0, 0, -1], radius=0.3)
        self.assertEqual(scene, before)
        self.assertEqual(len(added["bodies"]), len(before["bodies"]) + 1)
        body = added["bodies"][-1]
        self.assertEqual(body["kind"], "sphere")
        self.assertEqual(body["data"], [1, 0.5, 2, 0.3, 1.0, 0, 0, -1])
        self.assertEqual(body["id"], 4)
        self.assertEqual(added["next_id"], 5)
        # The edited scene is still a scene command() accepts.
        args = studio.command(BINARY, added)
        self.assertIn("--sphere=1,0.5,2,0.3,1.0,0,0,-1", args)

    def test_add_box_with_size_alias(self):
        added = studio.add_body(initial(), "box", [0, 0, 1], size=0.25)
        body = added["bodies"][-1]
        self.assertEqual(body["kind"], "box")
        self.assertEqual(body["data"][3], 0.25)
        self.assertEqual(body["data"][5:], [0, 0, 0])

    def test_add_rejects_invalid_inputs(self):
        scene = initial()
        for kind in ("rod", "mesh", "", None, 3):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                studio.add_body(scene, kind, [0, 0, 1])
        for radius in (0, -1, float("nan"), float("inf"), "big", True, 3):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                studio.add_body(scene, "sphere", [0, 0, 1], radius=radius)
        for position in ([0, 0], [0, 0, 0, 0], [0, 0, float("nan")], [0, 0, "x"], "0,0,1", None, [0, 0, 99]):
            with self.subTest(position=position), self.assertRaises(ValueError):
                studio.add_body(scene, "sphere", position)
        for velocity in ([0, 0], [0, float("inf"), 0], [0, 0, True]):
            with self.subTest(velocity=velocity), self.assertRaises(ValueError):
                studio.add_body(scene, "sphere", [0, 0, 1], velocity=velocity)
        with self.assertRaises(ValueError):
            studio.add_body(scene, "sphere", [0, 0, 1], radius=0.2, size=0.3)
        with self.assertRaises(ValueError):
            studio.add_body(scene, "sphere", [0, 0, 1], velocity=[1, 0, 0], mass=0)

    def test_remove_body_remaps_links(self):
        scene = initial()
        removed = studio.remove_body(scene, 0)
        self.assertEqual(len(scene["bodies"]), 4)  # input unchanged
        self.assertEqual(len(removed["bodies"]), 3)
        self.assertEqual([b["kind"] for b in removed["bodies"]], ["sphere", "sphere", "sphere"])
        self.assertEqual(removed["links"], [[0, 1, 1.2]])
        self.assertEqual([b["id"] for b in removed["bodies"]], [1, 2, 3])
        with self.assertRaises(ValueError):
            studio.remove_body(scene, 999)
        with self.assertRaises(ValueError):
            studio.remove_body(scene, "0")

    def test_ids_not_reused_after_delete(self):
        scene = studio.add_body(initial(), "sphere", [0, 0, 1])
        self.assertEqual(scene["bodies"][-1]["id"], 4)
        scene = studio.remove_body(scene, 4)
        scene = studio.add_body(scene, "box", [0, 1, 1])
        self.assertEqual(scene["bodies"][-1]["id"], 5)
        self.assertEqual(scene["next_id"], 6)
        scene = studio.remove_body(scene, 0)
        scene = studio.add_body(scene, "sphere", [0, 2, 1])
        self.assertEqual(scene["bodies"][-1]["id"], 6)

    def test_move_and_velocity(self):
        scene = initial()
        moved = studio.move_body(scene, 3, [0.5, -1, 2.5])
        self.assertEqual(moved["bodies"][3]["data"][:3], [0.5, -1, 2.5])
        self.assertEqual(scene["bodies"][3]["data"][:3], [0, 0, 3])  # unchanged
        sped = studio.set_velocity(moved, 3, [1, 2, 3])
        self.assertEqual(sped["bodies"][3]["data"][5:], [1, 2, 3])
        args = studio.command(BINARY, sped)
        self.assertIn("--sphere=0.5,-1,2.5,0.18,2,1,2,3", args)
        with self.assertRaises(ValueError):
            studio.move_body(scene, 999, [0, 0, 1])
        with self.assertRaises(ValueError):
            studio.move_body(scene, 3, [0, 0, float("nan")])
        with self.assertRaises(ValueError):
            studio.set_velocity(scene, 999, [0, 0, 0])
        with self.assertRaises(ValueError):
            studio.set_velocity(scene, 3, [0, 0])
        # Body 0 in the initial scene is fixed (mass 0).
        with self.assertRaises(ValueError):
            studio.set_velocity(scene, 0, [1, 0, 0])
        self.assertEqual(studio.set_velocity(scene, 0, [0, 0, 0])["bodies"][0]["data"][5:], [0, 0, 0])

    def test_save_load_roundtrip(self):
        scene = studio.add_body(initial(), "box", [1, 1, 1], size=0.4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.json"
            studio.save_scene(scene, path)
            self.assertEqual(studio.load_scene(path), scene)
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json", encoding="utf8")
            with self.assertRaises(ValueError):
                studio.load_scene(bad)
            invalid = copy.deepcopy(scene)
            invalid["bodies"][0]["kind"] = "mesh"
            with self.assertRaises(ValueError):
                studio.save_scene(invalid, Path(tmp) / "mesh.json")


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not on PATH")
class VideoExport(unittest.TestCase):
    def test_export_video_produces_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = Path(tmp) / "frames"
            frames.mkdir()
            for i in range(3):
                write_png(frames / f"frame_{i:04d}.png", (40 * i + 20, 90, 140))
            out = studio.export_video(frames, Path(tmp) / "out.mp4", fps=12)
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 0)
            self.assertIn(b"ftyp", out.read_bytes()[:32])

    def test_export_video_concat_fallback_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = Path(tmp) / "frames"
            frames.mkdir()
            for name, color in (("first.png", (200, 30, 30)), ("second.png", (30, 30, 200))):
                write_png(frames / name, color)
            out = studio.export_video(frames, Path(tmp) / "out.mp4")
            self.assertGreater(out.stat().st_size, 0)

    def test_export_video_no_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                studio.export_video(Path(tmp), Path(tmp) / "out.mp4")

    def probe(self, path):
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,color_space,color_primaries,color_transfer:format=duration",
             "-of", "default=noprint_wrappers=1", str(path)],
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)

    @unittest.skipUnless(shutil.which("ffprobe"), "ffprobe is not on PATH")
    def test_export_video_ffprobe_fps_duration_colour_and_even_dimensions(self):
        # Odd 65x47 frames must be padded to 66x48 for yuv420p; 3 frames at
        # 12 fps last 0.25 s; H.264 carries BT.709 colour tags.
        with tempfile.TemporaryDirectory() as tmp:
            frames = Path(tmp) / "frames"
            frames.mkdir()
            for index in range(3):
                row = bytes((40 * index + 20, 90, 140)) * 65
                (frames / f"frame_{index:04d}.png").write_bytes(
                    studio.encode_png(65, 47, [row for _ in range(47)]))
            out = studio.export_video(frames, Path(tmp) / "out.mp4", fps=12)
            probe = self.probe(out)
            self.assertEqual(probe["codec_name"], "h264")
            self.assertEqual(probe["pix_fmt"], "yuv420p")
            self.assertEqual((probe["width"], probe["height"]), ("66", "48"))
            self.assertEqual(probe["r_frame_rate"], "12/1")
            self.assertEqual(probe["color_space"], "bt709")
            self.assertEqual(probe["color_primaries"], "bt709")
            self.assertEqual(probe["color_transfer"], "bt709")
            self.assertAlmostEqual(float(probe["duration"]), 3 / 12, delta=0.06)


class VideoExportWithoutFfmpeg(unittest.TestCase):
    def test_missing_ffmpeg_raises_runtime_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = Path(tmp) / "frames"
            frames.mkdir()
            write_png(frames / "frame_0000.png", (10, 20, 30))
            with mock.patch.object(studio.shutil, "which", return_value=None), \
                    self.assertRaises(RuntimeError):
                studio.export_video(frames, Path(tmp) / "out.mp4")


class EditEndpoints(unittest.TestCase):
    def setUp(self):
        self.server = studio.HTTPServer(("127.0.0.1", 0), studio.Studio)
        self.server.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.server.binary = BINARY
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, path, payload, origin=None):
        if origin is None:
            origin = self.server.origin
        return Request(self.server.origin + path, json.dumps(payload).encode(),
                       {"Content-Type": "application/json", "Origin": origin})

    def post_json(self, path, payload, origin=None):
        with urlopen(self.request(path, payload, origin), timeout=5) as response:
            return json.loads(response.read())

    def test_live_edit_endpoints(self):
        with self.assertRaises(HTTPError) as denied:
            urlopen(self.request("/edit/add", {"scene": initial(), "kind": "sphere",
                                                "position": [0, 0, 1]}, "https://example.org"), timeout=3)
        self.assertEqual(denied.exception.code, 403)
        denied.exception.close()
        reply = self.post_json("/edit/add", {"scene": initial(), "kind": "sphere",
                                             "position": [1, 2, 3], "radius": 0.3})
        scene = reply["scene"]
        self.assertEqual(reply["id"], 4)
        self.assertEqual(scene["bodies"][-1]["data"], [1, 2, 3, 0.3, 1.0, 0, 0, 0])
        scene = self.post_json("/edit/move", {"scene": scene, "id": 4, "position": [2, 0, 1]})["scene"]
        self.assertEqual(scene["bodies"][4]["data"][:3], [2, 0, 1])
        scene = self.post_json("/edit/velocity", {"scene": scene, "id": 4, "velocity": [1, 2, 3]})["scene"]
        self.assertEqual(scene["bodies"][4]["data"][5:], [1, 2, 3])
        with self.assertRaises(HTTPError) as fixed:
            urlopen(self.request("/edit/velocity", {"scene": scene, "id": 0, "velocity": [1, 0, 0]}), timeout=3)
        self.assertEqual(fixed.exception.code, 400)
        fixed.exception.close()
        scene = self.post_json("/edit/remove", {"scene": scene, "id": 4})["scene"]
        self.assertEqual(len(scene["bodies"]), 4)
        with self.assertRaises(HTTPError) as unknown:
            urlopen(self.request("/edit/remove", {"scene": scene, "id": 999}), timeout=3)
        self.assertEqual(unknown.exception.code, 400)
        unknown.exception.close()

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not on PATH")
    def test_live_export_video_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = []
            for i in range(3):
                path = Path(tmp) / f"frame_{i:04d}.png"
                write_png(path, (30 * i + 10, 80, 120))
                frames.append("data:image/png;base64," + base64.b64encode(path.read_bytes()).decode())
            with urlopen(self.request("/edit/export-video", {"fps": 12, "frames": frames}), timeout=30) as response:
                data = response.read()
                self.assertEqual(response.headers.get_content_type(), "video/mp4")
                self.assertGreater(len(data), 0)
                self.assertIn(b"ftyp", data[:32])


class Streamlines(unittest.TestCase):
    def test_uniform_body_velocities_are_exact_straight_lines(self):
        # Every body has (vx, vy) = (1, 0.5); vz differs and is ignored.
        # The IDW average of equal vectors is that vector everywhere, so
        # RK4 points are seed + k*dt*(1, 0.5) exactly (to float rounding).
        scene = velocity_scene([
            [0, 0, 1, 0.2, 1, 1, 0.5, 9],
            [3, -2, 1, 0.2, 1, 1, 0.5, -9],
            [-3, 2, 1, 0.2, 1, 1, 0.5, 0],
        ])
        seeds = [[0.1, 0.2], [-3, 1, 5]]  # a third seed component is ignored
        before_scene, before_seeds = copy.deepcopy(scene), copy.deepcopy(seeds)
        lines = studio.compute_streamlines(scene, seeds, dt=0.1, steps=10)
        self.assertEqual(scene, before_scene)  # pure function: inputs unchanged
        self.assertEqual(seeds, before_seeds)
        self.assertEqual(len(lines), 2)
        for seed, line in zip(seeds, lines):
            self.assertEqual(len(line), 11)
            for k, point in enumerate(line):
                self.assertAlmostEqual(point[0], seed[0] + k * 0.1 * 1, places=9)
                self.assertAlmostEqual(point[1], seed[1] + k * 0.1 * 0.5, places=9)

    def test_idw_field_bends_toward_other_moving_body(self):
        # Body A at the origin moves east, body B at (3, 0) moves north.
        # A seed west of A starts eastward (0.058 slope) but bends north as
        # B's IDW weight grows, ending well north of the straight east path
        # the single-moving-body (uniform) field would give (y stays 0).
        scene = velocity_scene([
            [0, 0, 1, 0.2, 1, 2, 0, 0],
            [3, 0, 1, 0.2, 1, 0, 2, 0],
        ])
        line = studio.compute_streamlines(scene, [[-1, 0]], dt=0.05, steps=40)[0]
        self.assertEqual(len(line), 41)
        first_slope = (line[1][1] - line[0][1]) / (line[1][0] - line[0][0])
        last_slope = (line[-1][1] - line[-2][1]) / (line[-1][0] - line[-2][0])
        self.assertGreater(last_slope, 1.0)
        self.assertGreater(last_slope, 10 * first_slope)
        straight = studio.compute_streamlines(velocity_scene([[0, 0, 1, 0.2, 1, 2, 0, 0]]),
                                              [[-1, 0]], dt=0.05, steps=40)[0]
        self.assertAlmostEqual(straight[-1][1], 0.0, places=9)
        self.assertGreater(line[-1][1], straight[-1][1] + 0.5)

    def test_stationary_domain_stop_and_validation(self):
        still = velocity_scene([[0, 0, 1, 0.2, 1, 0, 0, 0]])
        line = studio.compute_streamlines(still, [[1, 1]], dt=0.1, steps=3)[0]
        self.assertEqual(line, [[1, 1], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
        self.assertEqual(studio.compute_streamlines(still, [[1, 1]], dt=0.1, steps=0), [[[1, 1]]])
        # Seeds outside [-10, 10]^2 yield an empty line (Rust viz semantics).
        self.assertEqual(studio.compute_streamlines(still, [[20, 0], [-11, 0]], dt=0.1, steps=3), [[], []])
        # A line stops before the first point that would leave the domain.
        east = velocity_scene([[0, 0, 1, 0.2, 1, 5, 0, 0]])
        line = studio.compute_streamlines(east, [[9.5, 0]], dt=0.5, steps=10)[0]
        self.assertEqual(line, [[9.5, 0]])
        line = studio.compute_streamlines(east, [[0, 0]], dt=0.5, steps=10)[0]
        self.assertLess(len(line), 11)
        self.assertTrue(all(-10 <= point[0] <= 10 and -10 <= point[1] <= 10 for point in line))
        for dt in (0, -0.1, float("nan"), float("inf"), "1", True, 2):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                studio.compute_streamlines(still, [[0, 0]], dt=dt, steps=1)
        for steps in (-1, 201, 1.5, True, "10", None):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                studio.compute_streamlines(still, [[0, 0]], dt=0.1, steps=steps)
        for seeds in ([], "x", None, [[0]], [[0, 0, 0, 0]], [[0, "x"]],
                      [[0, float("nan")]], [[0, float("inf")]], [[True, 0]], [None]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                studio.compute_streamlines(still, seeds, dt=0.1, steps=1)
        with self.assertRaises(ValueError):
            studio.compute_streamlines({}, [[0, 0]])
        with self.assertRaises(ValueError):
            studio.compute_streamlines({"bodies": []}, [[0, 0]])


class StreamlineEndpoints(unittest.TestCase):
    def setUp(self):
        self.server = studio.HTTPServer(("127.0.0.1", 0), studio.Studio)
        self.server.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.server.binary = BINARY
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, payload, origin=None, content_type="application/json"):
        if origin is None:
            origin = self.server.origin
        return Request(self.server.origin + "/viz/streamlines", json.dumps(payload).encode(),
                       {"Content-Type": content_type, "Origin": origin})

    def post_json(self, payload, **kwargs):
        with urlopen(self.request(payload, **kwargs), timeout=5) as response:
            return json.loads(response.read())

    def test_live_streamlines_endpoint(self):
        scene = velocity_scene([
            [0, 0, 1, 0.2, 1, 1, 0.5, 0],
            [3, -2, 1, 0.2, 1, 1, 0.5, 0],
        ])
        reply = self.post_json({"scene": scene, "seeds": [[0.1, 0.2], [-3, 1]],
                                "dt": 0.1, "steps": 10})
        lines = reply["lines"]
        self.assertEqual(len(lines), 2)
        self.assertEqual(len(lines[0]), 11)
        self.assertAlmostEqual(lines[0][-1][0], 1.1, places=9)
        self.assertAlmostEqual(lines[0][-1][1], 0.7, places=9)
        # dt/steps default to 0.05/40; a stationary field repeats the seed.
        still = velocity_scene([[0, 0, 1, 0.2, 1, 0, 0, 0]])
        lines = self.post_json({"scene": still, "seeds": [[1, 2]]})["lines"]
        self.assertEqual(len(lines[0]), 41)
        self.assertTrue(all(point == [1.0, 2.0] or point == [1, 2] for point in lines[0]))
        # Same guards as the /edit endpoints: Origin and JSON content type.
        with self.assertRaises(HTTPError) as denied:
            urlopen(self.request({"scene": scene, "seeds": [[0, 0]]}, origin="https://example.org"), timeout=3)
        self.assertEqual(denied.exception.code, 403)
        denied.exception.close()
        with self.assertRaises(HTTPError) as denied:
            urlopen(self.request({"scene": scene, "seeds": [[0, 0]]}, content_type="text/plain"), timeout=3)
        self.assertEqual(denied.exception.code, 403)
        denied.exception.close()
        for payload in ({"scene": scene}, {"seeds": [[0, 0]]},
                        {"scene": scene, "seeds": "nope"},
                        {"scene": scene, "seeds": [[0, 0]], "dt": 0},
                        {"scene": scene, "seeds": [[0, 0]], "steps": -1}):
            with self.subTest(payload=payload), self.assertRaises(HTTPError) as failed:
                urlopen(self.request(payload), timeout=3)
            self.assertEqual(failed.exception.code, 400)
            failed.exception.close()


class NpyParser(unittest.TestCase):
    def test_roundtrip_f8_shapes_and_versions(self):
        cases = [
            ((), [3.5]),
            ((5,), [-1.5, 0.0, 2.5, 3.25, -0.75]),
            ((2, 3), [0.0, 1.0, -2.5, 3.75, 4.0, -5.25]),
            ((2, 3, 4), [float(i) - 12 for i in range(24)]),
        ]
        for shape, values in cases:
            with self.subTest(shape=shape):
                parsed_shape, parsed = studio.parse_npy_bytes(write_npy_for_test(shape, values))
                self.assertEqual(parsed_shape, tuple(shape))
                self.assertEqual(parsed, values)
        for version in ((1, 0), (2, 0), (3, 0)):
            with self.subTest(version=version):
                parsed_shape, parsed = studio.parse_npy_bytes(
                    write_npy_for_test((2, 2), [1.0, -2.0, 3.5, 4.25], version=version))
                self.assertEqual(parsed_shape, (2, 2))
                self.assertEqual(parsed, [1.0, -2.0, 3.5, 4.25])

    def test_roundtrip_f4(self):
        parsed_shape, parsed = studio.parse_npy_bytes(
            write_npy_for_test((2, 2), [1.5, -2.25, 0.0, 100.0], descr='<f4'))
        self.assertEqual(parsed_shape, (2, 2))
        self.assertEqual(parsed, [1.5, -2.25, 0.0, 100.0])

    def test_rejects_bad_inputs(self):
        good = write_npy_for_test((2, 2), [1.0, 2.0, 3.0, 4.0])
        bad_version = bytearray(good)
        bad_version[6] = 9
        bad_inputs = [
            b'NOPE' + good[4:],
            good[:-1],
            good + b'\x00',
            good.replace(b'False', b'True ', 1),
            good.replace(b'<f8', b'<i8', 1),
            bytes(bad_version),
            b'',
            b'\x93NUMPY\x01',
        ]
        for payload in bad_inputs:
            with self.subTest(payload=payload[:12]), self.assertRaises(ValueError):
                studio.parse_npy_bytes(payload)
        for payload in ('text', None, 123, [1, 2]):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                studio.parse_npy_bytes(payload)


class FieldEndpoints(unittest.TestCase):
    def setUp(self):
        self.server = studio.HTTPServer(('127.0.0.1', 0), studio.Studio)
        self.server.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.server.binary = BINARY
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, path, payload, origin=None, content_type='application/json'):
        if origin is None:
            origin = self.server.origin
        return Request(self.server.origin + path, json.dumps(payload).encode(),
                       {'Content-Type': content_type, 'Origin': origin})

    def post_json(self, path, payload, **kwargs):
        with urlopen(self.request(path, payload, **kwargs), timeout=10) as response:
            return json.loads(response.read())

    def png_bytes(self, reply):
        self.assertTrue(reply['image'].startswith('data:image/png;base64,'))
        return base64.b64decode(reply['image'].split(',', 1)[1])

    def test_field_slice_selection_range_lut_and_transparency(self):
        # Shape (2, 2, 2): slice 0 = 0..3, slice 1 = 10..13.
        values = [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0]
        payload = {'npy_b64': npy_b64((2, 2, 2), values), 'field': 'temperature', 'width': 16}
        reply = self.post_json('/viz/field', payload)
        self.assertEqual(reply['shape'], [2, 2, 2])
        self.assertEqual((reply['slice'], reply['nz'], reply['range']), (0, 2, 'slice'))
        self.assertEqual((reply['min'], reply['max']), (0.0, 3.0))
        self.assertEqual((reply['slice_min'], reply['slice_max']), (0.0, 3.0))
        self.assertEqual((reply['field_min'], reply['field_max']), (0.0, 13.0))
        self.assertEqual(reply['colorbar']['lut'], 'inferno')
        self.assertEqual((reply['width'], reply['height']), (16, 16))
        width, height, color_type, rows = decode_png_pixels(self.png_bytes(reply))
        self.assertEqual((width, height, color_type), (16, 16, 6))
        # Top-right is slice0[j=1, i=1] = 3 (max -> LUT[255]); bottom-left is 0.
        self.assertEqual(tuple(rows[0][60:64]), (*studio.INFERNO[255], 255))
        self.assertEqual(tuple(rows[15][0:4]), (*studio.INFERNO[0], 255))
        # Select slice z=1 with the whole-field range: colours map to 0..13.
        reply = self.post_json('/viz/field', {**payload, 'z': 1, 'range': 'field'})
        self.assertEqual((reply['slice'], reply['range']), (1, 'field'))
        self.assertEqual((reply['min'], reply['max']), (0.0, 13.0))
        self.assertEqual((reply['slice_min'], reply['slice_max']), (10.0, 13.0))
        _w, _h, _ct, rows = decode_png_pixels(self.png_bytes(reply))
        self.assertEqual(tuple(rows[15][0:4]), (*studio._inferno(10.0 / 13.0), 255))
        self.assertEqual(tuple(rows[0][60:64]), (*studio.INFERNO[255], 255))
        # Slice-local range rescales slice 1 to its own 10..13 span.
        reply = self.post_json('/viz/field', {**payload, 'z': 1, 'range': 'slice'})
        self.assertEqual((reply['min'], reply['max']), (10.0, 13.0))
        _w, _h, _ct, rows = decode_png_pixels(self.png_bytes(reply))
        self.assertEqual(tuple(rows[15][0:4]), (*studio.INFERNO[0], 255))
        self.assertEqual(tuple(rows[0][60:64]), (*studio.INFERNO[255], 255))
        for bad in ({**payload, 'z': 2}, {**payload, 'z': -1}, {**payload, 'z': 1.5},
                    {**payload, 'range': 'auto'}, {**payload, 'width': 8},
                    {'npy_b64': npy_b64((2, 2), values[:4]), 'z': 1}):
            with self.subTest(bad=bad), self.assertRaises(HTTPError) as failed:
                urlopen(self.request('/viz/field', bad), timeout=5)
            self.assertEqual(failed.exception.code, 400)
            failed.exception.close()

    def test_field_nan_constant_area_average_and_alpha(self):
        # NaN is transparent (never mapped to the low end); constant fields sit
        # at the ramp midpoint; minification area-averages.
        values = [0.0, float('nan'), 10.0]
        reply = self.post_json('/viz/field', {'npy_b64': npy_b64((3, 1), values), 'width': 16})
        self.assertEqual((reply['width'], reply['height']), (16, 5))
        _w, _h, _ct, rows = decode_png_pixels(self.png_bytes(reply))
        self.assertEqual(tuple(rows[2][0:4]), (*studio.INFERNO[0], 255))
        self.assertEqual(rows[2][5 * 4 + 3], 0)   # NaN cell: alpha 0
        self.assertEqual(rows[2][10 * 4 + 3], 0)  # last pixel of the NaN cell
        self.assertEqual(tuple(rows[2][11 * 4:11 * 4 + 4]), (*studio.INFERNO[255], 255))
        # 32x1 [0, 10, 0, 10, ...] -> 16 pixels: area average 5 -> t=0.5 each
        # (nearest would sample the odd cells at 10 -> LUT[255]).
        reply = self.post_json('/viz/field', {
            'npy_b64': npy_b64((32, 1), [0.0, 10.0] * 16), 'width': 16})
        self.assertEqual(reply['resampling'], 'area')
        _w, _h, _ct, rows = decode_png_pixels(self.png_bytes(reply))
        self.assertEqual(tuple(rows[0][0:4]), (*studio.INFERNO[128], 255))
        self.assertEqual(tuple(rows[0][60:64]), (*studio.INFERNO[128], 255))
        # Constant field -> midpoint, not the low end.
        reply = self.post_json('/viz/field', {'npy_b64': npy_b64((2, 2), [5.0] * 4), 'width': 16})
        self.assertEqual((reply['min'], reply['max']), (5.0, 5.0))
        _w, _h, _ct, rows = decode_png_pixels(self.png_bytes(reply))
        self.assertEqual(tuple(rows[0][0:4]), (*studio.INFERNO[128], 255))
        # All-NaN field: transparent, no finite range, empty colourbar ticks.
        reply = self.post_json('/viz/field', {'npy_b64': npy_b64((2, 2), [float('nan')] * 4), 'width': 16})
        self.assertIsNone(reply['min'])
        self.assertIsNone(reply['max'])
        self.assertEqual(reply['colorbar']['ticks'], [])
        _w, _h, _ct, rows = decode_png_pixels(self.png_bytes(reply))
        self.assertTrue(all(rows[y][x * 4 + 3] == 0 for y in range(16) for x in range(16)))

    def test_field_fixed_resolution_aspect_axes_and_sidecar(self):
        values = [float(i) for i in range(8 * 8)]
        base = {'npy_b64': npy_b64((8, 8), values), 'field': 'raw', 'width': 320}
        reply = self.post_json('/viz/field', base)
        self.assertEqual((reply['width'], reply['height']), (320, 320))
        self.assertFalse(reply['physical'])
        self.assertEqual(reply['extent'], [8.0, 8.0])
        self.assertEqual(reply['axes']['x']['ticks'][1]['label'], '4')
        self.assertEqual(reply['axes']['y']['ticks'][2]['label'], '8')
        self.assertEqual(reply['colorbar']['label'], 'raw')
        # Non-square cells via sidecar: 8x8 cells over 4 m x 2 m -> 2:1 image.
        meta = {'field': 'temperature', 'unit': 'K', 'axis_unit': 'm', 'origin': [1.0, 2.0],
                'extent': [4.0, 2.0], 'shape': [8, 8]}
        reply = self.post_json('/viz/field', {**base, 'meta': meta})
        self.assertTrue(reply['physical'])
        self.assertEqual((reply['width'], reply['height']), (320, 160))
        self.assertEqual(reply['field'], 'temperature')
        self.assertEqual(reply['unit'], 'K')
        self.assertEqual(reply['extent'], [4.0, 2.0])
        self.assertEqual(reply['spacing'], [0.5, 0.25])
        self.assertEqual(reply['axes']['x']['min'], 1.0)
        self.assertEqual(reply['axes']['x']['max'], 5.0)
        self.assertEqual([t['label'] for t in reply['axes']['x']['ticks']], ['1', '3', '5'])
        self.assertEqual([t['label'] for t in reply['axes']['y']['ticks']], ['2', '3', '4'])
        self.assertEqual(reply['colorbar']['unit'], 'K')
        self.assertEqual(reply['colorbar']['label'], 'temperature')
        self.assertEqual(reply['colorbar']['ticks'][2]['label'], '63')
        self.assertEqual(reply['colorbar']['range'], 'slice')
        # Spacing form and a JSON-string sidecar give the same physical layout.
        reply = self.post_json('/viz/field', {**base, 'meta': json.dumps(
            {'unit': 'K', 'origin': [1.0, 2.0], 'spacing': [0.5, 0.25]})})
        self.assertEqual((reply['width'], reply['height']), (320, 160))
        self.assertEqual(reply['extent'], [4.0, 2.0])
        self.assertEqual(reply['spacing'], [0.5, 0.25])
        # Mismatched shape, extent/spacing disagreement and bad types are rejected.
        for bad in ({'shape': [8, 9]}, {'extent': [4.0, 2.0], 'spacing': [0.5, 0.5]},
                    {'extent': [4.0]}, {'extent': [-4.0, 2.0]}, {'unit': 3},
                    {'origin': [0.0, float('nan')]}):
            with self.subTest(bad=bad), self.assertRaises(HTTPError) as failed:
                urlopen(self.request('/viz/field', {**base, 'meta': bad}), timeout=5)
            self.assertEqual(failed.exception.code, 400)
            failed.exception.close()

    def test_field_streamlines_uniform_grid_are_straight(self):
        u = npy_b64((6, 5), [2.0] * 30)
        v = npy_b64((6, 5), [1.0] * 30)
        reply = self.post_json('/viz/field-streamlines', {
            'u_b64': u, 'v_b64': v, 'seeds': [[0.5, 0.5], [1, 4], [99, 0]],
            'dt': 0.25, 'steps': 4})
        self.assertEqual(reply['shape'], [6, 5])
        self.assertEqual(reply['domain'], [0, 6, 0, 5])
        lines = reply['lines']
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[2], [])  # seed outside [0, nx] x [0, ny]
        for seed, line in zip([[0.5, 0.5], [1, 4]], lines[:2]):
            self.assertEqual(len(line), 5)
            for k, point in enumerate(line):
                self.assertAlmostEqual(point[0], seed[0] + k * 0.25 * 2.0, places=9)
                self.assertAlmostEqual(point[1], seed[1] + k * 0.25 * 1.0, places=9)
        # Missing seeds generates a 5x5 grid server-side.
        reply = self.post_json('/viz/field-streamlines', {'u_b64': u, 'v_b64': v})
        self.assertEqual(len(reply['lines']), 25)
        # The same grid through the generalised compute_streamlines().
        lines = studio.compute_streamlines(
            None, [[0.5, 0.5]], dt=0.25, steps=2,
            velocity_grid=([2.0] * 30, [1.0] * 30, 6, 5))
        self.assertEqual(len(lines[0]), 3)
        self.assertAlmostEqual(lines[0][-1][0], 1.5, places=9)
        self.assertAlmostEqual(lines[0][-1][1], 1.0, places=9)
        # A sampler with an explicit scene keeps the [-10, 10]^2 domain;
        # without a scene the sampler domain is the unit square.
        scene = velocity_scene([[0, 0, 1, 0.2, 1, 1, 0, 0]])
        line = studio.compute_streamlines(
            scene, [[0, 0.5]], dt=0.1, steps=2,
            velocity_sampler=lambda x, y: (1, 0))[0]
        self.assertAlmostEqual(line[-1][0], 0.2, places=9)
        line = studio.compute_streamlines(
            None, [[0, 0.5]], dt=0.1, steps=20,
            velocity_sampler=lambda x, y: (1, 0))[0]
        self.assertLess(len(line), 21)
        self.assertTrue(all(0 <= p[0] <= 1 and 0 <= p[1] <= 1 for p in line))
        with self.assertRaises(ValueError):
            studio.compute_streamlines(None, [[0, 0]], velocity_grid=([1.0] * 4, [1.0] * 4, 2, 2), velocity_sampler=lambda x, y: (0, 0))
        with self.assertRaises(ValueError):
            studio.compute_streamlines(None, [[0, 0]], velocity_sampler='east')
        with self.assertRaises(ValueError):
            studio.compute_field_streamlines((6, 5), [2.0] * 30, (5, 6), [1.0] * 30, [[0.5, 0.5]])

    def test_raymarch_endpoint_centre_brighter_than_corner(self):
        # Density 4 inside the sphere: optical depth along the centre ray
        # is ~1.4 (the same sphere at density 1 gives centre ~0.30, still
        # well above the corner), so the centre pixel is unambiguously lit.
        density = npy_b64((8, 8, 8), [4.0 * value for value in sphere_density(8)])
        reply = self.post_json('/viz/raymarch', {
            'density_b64': density, 'shape': [8, 8, 8],
            'azimuth_deg': 0, 'elevation_deg': 0})
        self.assertEqual(reply['shape'], [8, 8, 8])
        stats = reply['stats']
        self.assertGreater(stats['center'], 0.5)
        self.assertGreater(stats['center'], stats['corner'])
        self.assertLess(stats['corner'], 0.1)
        self.assertEqual(reply['center'], stats['center'])
        png = self.png_bytes(reply)
        self.assertEqual(png[:8], bytes([0x89]) + b"PNG\r\n\x1a\n")
        width, height, color_type, rows = decode_png_pixels(png)
        self.assertEqual((width, height, color_type), (8, 8, 0))
        centre_byte = png_pixel(rows, 1, 4, 4)[0]
        corner_byte = png_pixel(rows, 1, 0, 0)[0]
        self.assertGreater(centre_byte, corner_byte)
        # PNG bytes are sRGB-encoded; API stats remain linear intensities.
        self.assertEqual(centre_byte, srgb_byte(stats['center']))
        self.assertEqual(corner_byte, srgb_byte(stats['corner']))
        # Perf guard and shape agreement, direct and over HTTP.
        big = npy_b64((65, 2, 2), [0.0] * 260)
        with self.assertRaises(ValueError) as raised:
            studio.apply_viz_raymarch({'density_b64': big, 'shape': [65, 2, 2]})
        self.assertIn('64^3', str(raised.exception))
        with self.assertRaises(HTTPError) as failed:
            urlopen(self.request('/viz/raymarch', {
                'density_b64': big, 'shape': [65, 2, 2]}), timeout=5)
        self.assertEqual(failed.exception.code, 400)
        failed.exception.close()
        with self.assertRaises(ValueError):
            studio.apply_viz_raymarch({
                'density_b64': density, 'shape': [4, 4, 4]})

    def test_field_streamlines_select_z_slice(self):
        # u = 1 on slice 0 and 2 on slice 1, v = 0: z=1 moves twice as fast.
        u_values = [1.0] * 16 + [2.0] * 16
        v_values = [0.0] * 32
        reply = self.post_json('/viz/field-streamlines', {
            'u_b64': npy_b64((4, 4, 2), u_values), 'v_b64': npy_b64((4, 4, 2), v_values),
            'seeds': [[0.5, 0.5]], 'dt': 0.25, 'steps': 4, 'z': 1})
        self.assertEqual(reply['slice'], 1)
        self.assertAlmostEqual(reply['lines'][0][-1][0], 0.5 + 4 * 0.25 * 2.0, places=9)
        with self.assertRaises(HTTPError) as failed:
            urlopen(self.request('/viz/field-streamlines', {
                'u_b64': npy_b64((4, 4, 2), u_values),
                'v_b64': npy_b64((4, 4, 2), v_values), 'z': 2}), timeout=5)
        self.assertEqual(failed.exception.code, 400)
        failed.exception.close()

    def test_raymarch_top_row_is_the_up_side(self):
        # Camera on +x with up = +z. Density fills the upper half (z >= 0.5),
        # so the image top (row 0) is bright and the bottom is dark. This pins
        # the Python mirror to the Rust raymarch row order.
        n = 4
        values = [4.0 if k >= 2 else 0.0
                  for k in range(n) for _j in range(n) for _i in range(n)]
        png, stats = studio._raymarch_image((n, n, n), values, 0.0, 0.0, steps=16)
        width, height, color_type, rows = decode_png_pixels(png)
        self.assertEqual((width, height, color_type), (n, n, 0))
        top = sum(sum(r) for r in rows[:2]) / (2 * width)
        bottom = sum(sum(r) for r in rows[2:]) / (2 * width)
        self.assertGreater(top, 200)
        self.assertGreater(top, 2 * bottom)
        self.assertEqual(srgb_byte(stats['center']), rows[height // 2][width // 2])

    def test_field_endpoint_guards(self):
        payloads = {
            '/viz/field': {'npy_b64': npy_b64((2, 2), [0.0, 1.0, 2.0, 3.0])},
            '/viz/field-streamlines': {
                'u_b64': npy_b64((2, 2), [1.0] * 4),
                'v_b64': npy_b64((2, 2), [0.0] * 4), 'seeds': [[0.5, 0.5]]},
            '/viz/raymarch': {
                'density_b64': npy_b64((2, 2, 2), [0.0] * 8), 'shape': [2, 2, 2]},
        }
        for path, payload in payloads.items():
            with self.subTest(path=path), self.assertRaises(HTTPError) as denied:
                urlopen(self.request(path, payload, origin='https://example.org'), timeout=3)
            self.assertEqual(denied.exception.code, 403)
            denied.exception.close()
        with self.assertRaises(HTTPError) as denied:
            urlopen(self.request('/viz/field', payloads['/viz/field'],
                                 content_type='text/plain'), timeout=3)
        self.assertEqual(denied.exception.code, 403)
        denied.exception.close()
        for path, payload in (('/viz/field', {}),
                              ('/viz/field', {'npy_b64': 'not base64!'}),
                              ('/viz/field-streamlines', {'u_b64': payloads['/viz/field']['npy_b64']}),
                              ('/viz/raymarch', {}),
                              ('/viz/raymarch', {'density_b64': payloads['/viz/raymarch']['density_b64'], 'shape': [3, 3, 3]})):
            with self.subTest(path=path, payload=payload), self.assertRaises(HTTPError) as failed:
                urlopen(self.request(path, payload), timeout=3)
            self.assertEqual(failed.exception.code, 400)
            failed.exception.close()


class StudioHtmlViz(unittest.TestCase):
    def test_viz_controls_present_and_script_parses(self):
        # Probe/streamline drawing is JS-only, so no Python behaviour test is
        # possible for it; guard the controls/readout text here and rely on
        # `node --check` for the extracted script's syntax.
        html = (studio.HERE / "studio.html").read_text(encoding="utf8")
        for marker in ('id="streamlines"', 'id="probe"', 'id="probe-readout"',
                       "/viz/streamlines", "Probe · no body within 1.0 m",
                       "distance from click", " m/s", " kg", "highlightedId",
                       'id="field-file"', 'id="field-v-file"', 'id="field-streamlines"',
                       'id="field-raymarch"', 'id="field-az"', 'id="field-el"',
                       'id="field-img"', 'id="field-lines"', 'id="field-status"',
                       "/viz/field", "/viz/field-streamlines", "/viz/raymarch",
                       "Field viewing needs the local studio.py server",
                       'id="field-z"', 'id="field-range"', 'id="field-width"',
                       'id="field-meta-file"', 'id="field-plot"', 'id="field-axes"',
                       'id="field-legend"', 'id="field-colorbar"',
                       'id="field-colorbar-ticks"', 'id="field-range-note"',
                       'id="streamline-note"', "illustrative IDW",
                       "const LUT=/*LUT*/null", "const videoFps=/*VIDEO_FPS*/12",
                       "devicePixelRatio", "capture=2", "offCtx.drawImage",
                       "Math.sqrt(3)", "0.88*Math.min(VIEW_W/2,VIEW_H/2)",
                       "sizeCanvases", "drawFieldAxes", "drawFieldColorbar",
                       "field-meta-file", "whole-field", "shown slice",
                       'id="field-viewer"', "fitView"):
            self.assertIn(marker, html)
        scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
        self.assertEqual(len(scripts), 1)
        if shutil.which("node") is None:
            self.skipTest("node is not on PATH for --check")
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "studio.js"
            script.write_text(scripts[0], encoding="utf8")
            result = subprocess.run(["node", "--check", str(script)],
                                    capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
