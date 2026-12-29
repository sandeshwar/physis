"""Run with python3 examples/simulation/test_studio.py after a release build."""
import base64
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
from threading import Thread
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import studio

BINARY = Path(os.environ.get("PHYSIS_BINARY", studio.HERE.parents[1] / "target/release/physis")).resolve()


def initial():
    html = (studio.HERE / "studio.html").read_text(encoding="utf8")
    return json.loads(html.split('id="initial">')[1].split("</script>")[0])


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


if __name__ == "__main__":
    unittest.main()
