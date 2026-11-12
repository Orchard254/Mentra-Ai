"""Tests for the pure-read-only source/artifact preflight and real native gradient smoke."""
import json
import tempfile
import unittest
from pathlib import Path

from mentra import devcheck


class DeveloperPreflightTests(unittest.TestCase):
    def test_missing_required_source_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = devcheck.run_preflight(Path(tmp), run_smoke=False)
            self.assertFalse(output["ready_for_new_scratch_training"])
            self.assertTrue(any("required source missing" in x for x in output["failures"]))

    def test_missing_historical_weights_do_not_block_scratch_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in devcheck.REQUIRED_FILES:
                p = root / item
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("", encoding="utf-8")
            output = devcheck.run_preflight(root, run_smoke=False)
            self.assertTrue(output["ready_for_new_scratch_training"])
            self.assertFalse(output["historical_checkpoint_reproduction_ready"])
            self.assertFalse(output["artifacts"]["historical_official_v03_present"])

    def test_validates_notebook_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in devcheck.REQUIRED_FILES:
                p = root / item
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("", encoding="utf-8")
            p = root / devcheck.OPTIONAL_FILES[0]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('{"nbformat":4, "cells": "invalid"}', encoding="utf-8")
            output = devcheck.run_preflight(root, run_smoke=False)
            self.assertFalse(output["ready_for_new_scratch_training"])
            self.assertTrue(any("notebook invalid" in x for x in output["failures"]))

    def test_source_hashes_are_content_based(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "input.bin"
            p.write_bytes(b"hello")
            self.assertEqual(devcheck.sha256_file(p), "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")

    def test_preflight_rejects_mismatched_imported_model_source(self):
        # A checkout probe must not silently smoke a different installed model.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in devcheck.REQUIRED_FILES:
                p = root / item
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("# placeholder for another checkout\n", encoding="utf-8")
            result = devcheck.run_preflight(root, run_smoke=True)
            self.assertFalse(result["ready_for_new_scratch_training"])
            self.assertIn("differs from --root", result["native_model_smoke"]["error"])

    def test_native_gradient_smoke_changes_actual_weights(self):
        output = devcheck.native_gradient_smoke()
        self.assertEqual(output["status"], "pass")
        self.assertGreater(output["parameters_with_nonzero_gradient"], 0)
        self.assertGreater(output["parameters_changed_by_optimizer"], 0)
        self.assertEqual(output["device"], "cpu")

    def test_checkpoint_inventory_does_not_unpickle_untrusted_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoints" / "mentra-v0.3.pt"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"NOT A REAL CHECKPOINT")
            inventory = devcheck.artifact_inventory(Path(tmp))
            self.assertTrue(inventory["historical_official_v03_present"])
            self.assertEqual(inventory["historical_official_v03_size_bytes"], 21)
            self.assertIn("NOT authenticated", inventory["historical_official_v03_note"])


if __name__ == "__main__":
    unittest.main()
