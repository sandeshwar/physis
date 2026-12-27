"""Regression tests for the ctypes wrapper. Build physis-ffi before running."""

import ctypes
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import physis
from physis import __main__ as demo


class HostTests(unittest.TestCase):
    def test_path_with_embedded_null_never_reaches_c(self):
        with patch.object(physis._lib, "physis_run_file") as run:
            with self.assertRaises(ValueError):
                physis.run_file(b"real.phys\0other")
            run.assert_not_called()

    def test_run_file_solves_once_unless_the_report_grows(self):
        for size, calls in [(100, 1), (200_000, 2)]:
            with self.subTest(size=size):
                payload = b'{"steps": 42}' + b" " * size

                def solve(path, buffer, length):
                    count = ctypes.cast(length, ctypes.POINTER(ctypes.c_size_t))
                    self.assertEqual(count[0], len(buffer))
                    count[0] = len(payload) + 1
                    if len(buffer) < count[0]:
                        return physis.PHYSIS_ERROR_BUFFER_TOO_SMALL
                    buffer.value = payload
                    return physis.PHYSIS_OK

                with patch.object(physis._lib, "physis_run_file", side_effect=solve) as run:
                    self.assertEqual(physis.run_file("example.phys"), {"steps": 42})
                    self.assertEqual(run.call_count, calls)

    def test_demo_handles_nonthermal_3d_reports(self):
        report = {
            "grid": {"nx": 3, "ny": 4, "nz": 5, "dx": 1, "dy": 2, "dz": 3},
            "steps": 12,
            "simulated_seconds": 0.5,
            "element_drift": 0.0,
        }
        output = io.StringIO()
        with patch.object(demo, "run_file", return_value=report), redirect_stdout(output):
            self.assertEqual(demo.main(["physis", "example.phys"]), 0)
        self.assertIn("grid: 3 x 4 x 5 cells (1 x 2 x 3 m per cell)", output.getvalue())
        self.assertIn("element drift: 0.0", output.getvalue())

    def test_channel_report_has_no_body_or_plume(self):
        report = {
            "steps": 1,
            "simulated_seconds": 0.02,
            "max_velocity": 0.5,
            "pressure_iterations_mean": 6.0,
            "pressure_iterations_max": 6,
            "max_divergence": 1e-9,
        }
        output = io.StringIO()
        with patch.object(demo, "run_file", return_value=report), redirect_stdout(output):
            self.assertEqual(demo.main(["physis", "channel.phys"]), 0)
        self.assertIn("max velocity: 0.5 m/s", output.getvalue())
        self.assertIn("pressure iterations mean/max: 6.0 / 6", output.getvalue())
        self.assertNotIn("plume cells", output.getvalue())
