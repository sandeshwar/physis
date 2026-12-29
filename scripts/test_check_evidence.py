#!/usr/bin/env python3
"""Unit tests for pure logic in scripts/check-evidence.py (Wave 1).

Run: python3 scripts/test_check_evidence.py
Stdlib only; no repository files are read or written.
"""
import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parent / 'check-evidence.py'
_SPEC = importlib.util.spec_from_file_location('check_evidence', _PATH)
ce = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ce)


class NormalizeAreaTests(unittest.TestCase):
    def test_strips_markdown_and_case(self):
        self.assertEqual(ce.normalize_area('[Equation compiler](equations.md)'), 'equation compiler')
        self.assertEqual(ce.normalize_area('**Solid heat** transfer'), 'solid heat transfer')
        self.assertEqual(ce.normalize_area('`physis run`'), 'physis run')

    def test_collapses_whitespace_and_underscores(self):
        self.assertEqual(ce.normalize_area('  Grid   exchange '), 'grid exchange')
        self.assertEqual(ce.normalize_area('grid_exchange'), 'grid exchange')


class AreasMatchTests(unittest.TestCase):
    def test_exact_and_substring_both_ways(self):
        self.assertTrue(ce.areas_match('Weather', 'weather'))
        self.assertTrue(ce.areas_match('Weather profiles', 'Weather'))
        self.assertTrue(ce.areas_match('Weather', 'Weather profiles'))

    def test_unrelated_and_empty_do_not_match(self):
        self.assertFalse(ce.areas_match('Weather', 'Orbit'))
        self.assertFalse(ce.areas_match('', 'Weather'))
        self.assertFalse(ce.areas_match('Weather', ''))


class PathFromItemTests(unittest.TestCase):
    def test_string_passthrough_and_dict_keys(self):
        self.assertEqual(ce.path_from_item(' crates/physis-core/src/lib.rs '), 'crates/physis-core/src/lib.rs')
        self.assertEqual(ce.path_from_item({'path': 'a/b.rs'}), 'a/b.rs')
        self.assertEqual(ce.path_from_item({'file': 'c.rs'}), 'c.rs')

    def test_no_path_returns_none(self):
        self.assertIsNone(ce.path_from_item({'command': 'cargo test'}))
        self.assertIsNone(ce.path_from_item(42))


class RegistryTextTests(unittest.TestCase):
    def _checker(self, slices):
        checker = ce.Checker()
        checker.slices = slices
        return checker

    def test_deterministic_sorted_and_newline_terminated(self):
        slices = {'physical': {'slice': 'physical'}, 'constants': {'slice': 'constants'}}
        text = self._checker(slices).registry_text()
        self.assertEqual(text, self._checker(slices).registry_text())
        self.assertTrue(text.endswith(chr(10)))
        self.assertLess(text.index('constants'), text.index('physical'))

    def test_slice_edit_changes_text(self):
        before = self._checker({'constants': {'v': 1}}).registry_text()
        after = self._checker({'constants': {'v': 2}}).registry_text()
        self.assertNotEqual(before, after)


if __name__ == '__main__':
    unittest.main()
