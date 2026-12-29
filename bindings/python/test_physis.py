"""Regression tests for the ctypes wrapper. Build physis-ffi before running."""

import ctypes
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import physis
from physis import __main__ as demo

REPO_ROOT = Path(__file__).resolve().parents[2]
OSCILLATOR_PATH = REPO_ROOT / "examples" / "equations" / "oscillator.phys"
OSCILLATOR_SOURCE = OSCILLATOR_PATH.read_text(encoding="utf-8")
BROKEN_SOURCE = "law X { 1<m> == 1<s> }\n"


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


class ModelPlanTests(unittest.TestCase):
    def test_model_check_on_valid_source_is_clean(self):
        self.assertEqual(physis.Model(OSCILLATOR_SOURCE).check(), [])
        # Backward compatible module-level helper still works.
        self.assertEqual(physis.check(OSCILLATOR_SOURCE), [])

    def test_model_check_on_invalid_source_reports_structured_diagnostics(self):
        diagnostics = physis.Model(BROKEN_SOURCE).check()
        self.assertEqual(len(diagnostics), 1)
        (diagnostic,) = diagnostics
        self.assertIn("dimensionally unbalanced", diagnostic["message"])
        self.assertEqual(diagnostic["severity"], "error")
        self.assertEqual((diagnostic["line"], diagnostic["column"]), (1, 9))
        self.assertEqual(physis.check(BROKEN_SOURCE), [diagnostic["message"]])

    def test_plan_run_returns_result_with_report_keys(self):
        result = physis.Plan(physis.Model(OSCILLATOR_SOURCE)).run()
        self.assertIsInstance(result, physis.Result)
        report = result.json
        self.assertIsInstance(report, dict)
        self.assertEqual(report["backend"], "cpu")
        self.assertGreater(report["steps"], 0)
        self.assertAlmostEqual(report["simulated_seconds"], 1.5707963267948966, places=12)
        self.assertIn("displacement", report["fields"])
        self.assertIn("speed", report["fields"])
        # The compiled-equations report carries no drift fields.
        self.assertIsNone(result.conservation)
        self.assertEqual(result.validation_status, "ok")

    def test_plan_run_with_duration_shortens_the_run(self):
        plan = physis.Plan(physis.Model(OSCILLATOR_SOURCE))
        default = plan.run()
        short = plan.run(duration=0.01)
        self.assertLess(short.json["steps"], default.json["steps"])
        self.assertLessEqual(short.json["simulated_seconds"], 0.01 + 1e-9)

    def test_plan_run_rejects_a_bad_duration(self):
        plan = physis.Plan(physis.Model(OSCILLATOR_SOURCE))
        for duration in (0, -1.0, math.inf, math.nan):
            with self.subTest(duration=duration):
                with self.assertRaises(ValueError):
                    plan.run(duration=duration)
        for duration in ("1", True):
            with self.subTest(duration=duration):
                with self.assertRaises(TypeError):
                    plan.run(duration=duration)

    def test_plan_requires_a_model(self):
        with self.assertRaises(TypeError):
            physis.Plan(OSCILLATOR_SOURCE)

    def test_run_source_matches_plan_run(self):
        report = physis.run_source(OSCILLATOR_SOURCE)
        self.assertEqual(report["backend"], "cpu")
        self.assertGreater(report["steps"], 0)
        short = physis.run_source(OSCILLATOR_SOURCE, duration=0.01)
        self.assertLessEqual(short["simulated_seconds"], 0.01 + 1e-9)
        self.assertLess(short["steps"], report["steps"])

    def test_source_with_embedded_null_never_reaches_c(self):
        with patch.object(physis._lib, "physis_run_source_with_duration") as run:
            with self.assertRaises(ValueError):
                physis.Plan(physis.Model("law X { }\0")).run(duration=1.0)
            run.assert_not_called()

    def test_run_source_grows_the_buffer_when_the_report_is_larger(self):
        payload = b'{"steps": 42}' + b" " * 200_000

        def solve(source, buffer, capacity, length):
            count = ctypes.cast(length, ctypes.POINTER(ctypes.c_size_t))
            self.assertEqual(count[0], capacity)
            count[0] = len(payload) + 1
            if capacity < count[0]:
                return physis.PHYSIS_ERROR_BUFFER_TOO_SMALL
            buffer.value = payload
            return physis.PHYSIS_OK

        with patch.object(physis._lib, "physis_run_source", side_effect=solve) as run:
            self.assertEqual(physis.run_source(OSCILLATOR_SOURCE), {"steps": 42})
            self.assertEqual(run.call_count, 2)

    def test_result_export_writes_json_and_to_json_matches(self):
        result = physis.Plan(physis.Model(OSCILLATOR_SOURCE)).run()
        self.assertEqual(json.loads(result.to_json()), result.json)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            written = result.export(path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result.json)
            self.assertEqual(written, path)
            via_alias = Path(directory) / "alias.json"
            result.export_json(via_alias)
            self.assertEqual(json.loads(via_alias.read_text(encoding="utf-8")), result.json)

    def test_result_export_h5_raises_and_creates_nothing(self):
        result = physis.Result({"steps": 1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.h5"
            with self.assertRaises(ValueError) as raised:
                result.export(path)
            self.assertIn("unsupported", str(raised.exception).lower())
            self.assertFalse(path.exists())

    def test_result_conservation_and_validation_status_from_report(self):
        result = physis.Result({
            "backend": "cpu",
            "steps": 3,
            "mass_drift": 0.0,
            "mass_drift_relative": 0.0,
            "energy_drift": 1.5,
        })
        self.assertEqual(result.conservation, {
            "mass_drift": 0.0,
            "mass_drift_relative": 0.0,
            "energy_drift": 1.5,
        })
        self.assertEqual(result.validation_status, "ok")
        self.assertEqual(
            physis.Result({"validation_status": "error"}).validation_status, "error"
        )
        self.assertIsNone(physis.Result({"steps": 1}).conservation)

    def test_load_reads_an_existing_file_or_treats_the_argument_as_source(self):
        self.assertEqual(physis.load(OSCILLATOR_PATH).source, OSCILLATOR_SOURCE)
        self.assertEqual(physis.load(str(OSCILLATOR_PATH)).source, OSCILLATOR_SOURCE)
        self.assertEqual(physis.load(OSCILLATOR_SOURCE).source, OSCILLATOR_SOURCE)
        result = physis.Plan(physis.load(OSCILLATOR_PATH)).run()
        self.assertEqual(result.json["backend"], "cpu")


class CheckpointInfoTests(unittest.TestCase):
    def _write_checkpoint(self, text):
        handle = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".json", delete=False
        )
        with handle:
            handle.write(text)
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return handle.name

    def test_valid_checkpoint_reports_lengths_and_counts(self):
        path = self._write_checkpoint(json.dumps({
            "format_version": 1,
            "solver_id": "physis-equations",
            "step": 3,
            "time": 0.003,
            "fields": [["values", [1.0, 2.0]], ["displacement", [3.0]]],
            "rng_state": 0,
            "pending_events": [{"time": 1.0, "kind": "tick"}],
        }))
        self.assertEqual(physis.checkpoint_info(path), {
            "format_version": 1,
            "solver_id": "physis-equations",
            "step": 3,
            "time": 0.003,
            "rng_state": 0,
            "fields": {"values": 2, "displacement": 1},
            "pending_events": 1,
        })

    def test_garbage_raises_value_error(self):
        path = self._write_checkpoint("this is not a checkpoint")
        with self.assertRaises(ValueError):
            physis.checkpoint_info(path)

    def test_unsupported_version_raises_value_error(self):
        path = self._write_checkpoint(json.dumps({
            "format_version": 99,
            "solver_id": "physis-equations",
            "step": 0,
            "time": 0.0,
            "fields": [],
            "rng_state": 0,
            "pending_events": [],
        }))
        with self.assertRaisesRegex(ValueError, "unsupported checkpoint format version 99"):
            physis.checkpoint_info(path)

    def test_missing_key_raises_value_error(self):
        path = self._write_checkpoint(json.dumps({"format_version": 1}))
        with self.assertRaisesRegex(ValueError, "missing key"):
            physis.checkpoint_info(path)
