"""Lab 5 item 11, DroPE switch: the recalibration config read refuses missing or malformed values and has no defaults.

The values in TEST_VALUES are fixture values for these tests only. They are not a proposal for any run."""
import copy
import importlib.util
import sys
import unittest
from pathlib import Path

import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(TEAM / "tests"))
spec = importlib.util.spec_from_file_location("recalibration", TEAM / "lab5/long_context/recalibration.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

from test_week2_model import fixture
from week2.config import validate
from week2.model import LanguageModel

TEST_VALUES = dict(fraction=0.5, tokens=1000, seq_len=64, lr=0.001)  # test values, not a proposal


def config(**block):
    c, _, _ = fixture()
    c["model"]["rotary_fraction"] = 0
    c["recalibration"] = dict(TEST_VALUES, **block)
    return c


class ReadTests(unittest.TestCase):
    def test_valid_block_is_returned_unchanged(self):
        self.assertEqual(rc.read_recalibration(config()), TEST_VALUES)

    def test_missing_block_is_refused(self):
        c = config()
        del c["recalibration"]
        with self.assertRaisesRegex(rc.RecalibrationConfigError, "block is missing"):
            rc.read_recalibration(c)
        for bad in (None, [], "x"):
            c["recalibration"] = bad
            with self.assertRaises(rc.RecalibrationConfigError):
                rc.read_recalibration(c)

    def test_each_missing_or_none_key_is_refused_by_name(self):
        for key in rc.KEYS:
            for how in ("absent", "none"):
                c = config()
                if how == "absent":
                    del c["recalibration"][key]
                else:
                    c["recalibration"][key] = None
                with self.subTest(key=key, how=how), self.assertRaisesRegex(
                        rc.RecalibrationConfigError, f"recalibration.{key} is missing"):
                    rc.read_recalibration(c)

    def test_all_missing_keys_are_reported_together(self):
        c = config()
        c["recalibration"] = {}
        with self.assertRaises(rc.RecalibrationConfigError) as ctx:
            rc.read_recalibration(c)
        for key in rc.KEYS:
            self.assertIn(f"recalibration.{key} is missing", str(ctx.exception))

    def test_invalid_values_are_refused(self):
        bad = dict(fraction=[0, -0.1, 1.5, "0.5", True, float("nan")],
                   tokens=[0, -5, 1.5, "10", True, None],
                   seq_len=[0, -1, 64.0, "64", False],
                   lr=[0, -1e-3, "1e-3", True, float("inf")])
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(rc.RecalibrationConfigError):
                    rc.read_recalibration(config(**{key: value}))

    def test_boundary_values_are_accepted(self):
        self.assertEqual(rc.read_recalibration(config(fraction=1))["fraction"], 1)
        self.assertEqual(rc.read_recalibration(config(fraction=1e-9))["fraction"], 1e-9)

    def test_unknown_key_is_refused(self):
        with self.assertRaisesRegex(rc.RecalibrationConfigError, "not a known key"):
            rc.read_recalibration(config(learning_rate=1e-3))

    def test_no_defaults_in_the_module(self):
        self.assertEqual(rc.KEYS, ("fraction", "tokens", "seq_len", "lr"))
        c = config()
        original = copy.deepcopy(c)
        rc.read_recalibration(c)
        self.assertEqual(c, original)

    def test_position_free_model_is_required(self):
        for fraction in (1.0, 0.5, None):
            c = config()
            if fraction is None:
                del c["model"]["rotary_fraction"]
            else:
                c["model"]["rotary_fraction"] = fraction
            with self.subTest(rotary_fraction=fraction), self.assertRaisesRegex(
                    rc.RecalibrationConfigError, "position-free"):
                rc.read_recalibration(c)

    def test_qk_norm_is_not_required_and_not_forbidden(self):
        for qk in (False, True):
            c = config()
            c["model"]["qk_norm"] = qk
            self.assertEqual(rc.read_recalibration(c), TEST_VALUES)


class SwitchTests(unittest.TestCase):
    def test_position_free_config_is_a_valid_model_and_the_block_reads(self):
        c = config()
        block = c.pop("recalibration")
        self.assertEqual(validate(c), [])
        c["recalibration"] = block
        self.assertEqual(rc.read_recalibration(c), TEST_VALUES)
        c.pop("recalibration")
        c_, rows, lengths = fixture()
        c_["model"]["rotary_fraction"] = 0
        model = LanguageModel(c_["model"], rows, lengths)
        ids = torch.arange(8)[None] % c_["model"]["vocab_size"]
        self.assertTrue(torch.isfinite(model.hidden(ids, torch.ones_like(ids, dtype=torch.bool))).all())

    def test_data_seq_len_is_not_read_or_set(self):
        c = config()
        c.setdefault("data", {})
        before = copy.deepcopy(c["data"])
        rc.read_recalibration(c)
        self.assertEqual(c["data"], before)
        self.assertNotIn("seq_len", c["data"])


if __name__ == "__main__":
    unittest.main()
