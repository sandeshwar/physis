"""Run with python3 examples/simulation/test_studio.py after a release build."""
import json
import os
from pathlib import Path
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import studio

BINARY = Path(os.environ.get("PHYSIS_BINARY", studio.HERE.parents[1] / "target/release/physis")).resolve()


def initial():
    html = (studio.HERE / "studio.html").read_text(encoding="utf8")
    return json.loads(html.split('id="initial">')[1].split("</script>")[0])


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


if __name__ == "__main__":
    unittest.main()
