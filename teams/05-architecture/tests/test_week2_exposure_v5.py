"""V5-PK-004: the architecture trainer spends from the one campaign exposure ledger, and a paid launch without the budget is refused."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_week2_model import TEAM, fixture
import train_week2


class Exposure(unittest.TestCase):
    def setup_run(self, root):
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        artifacts = SimpleNamespace(bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1], bos_id=0, pad_id=1,
                                    normalize_input=False, encode=lambda text: [ord(c) - ord("a") + 2 for c in text], identity=lambda: {})
        train, val = root / "train.jsonl", root / "val.jsonl"
        train.write_text('{"text":"aaaa"}\n', encoding="utf8")
        val.write_text('{"text":"bbbb"}\n', encoding="utf8")
        common = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
                  "--train-data", str(train), "--heldout-data", str(val), "--eval-batch-tokens", "64", "--smoke", "--smoke-steps", "2", "--smoke-batch-size", "1"]
        return cfg, artifacts, common

    def run_main(self, cfg, artifacts, common, out, *extra):
        with (patch.object(train_week2, "load_runtime", return_value=cfg), patch.object(train_week2, "Artifacts", return_value=artifacts),
              patch.object(sys, "argv", [*common, "--out", str(out), *extra])):
            train_week2.main()

    def test_a_paid_launch_without_the_budget_is_refused_before_any_step(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            with self.assertRaises(Exception) as cm:
                self.run_main(cfg, artifacts, common, root / "o1", "--paid-launch")
            self.assertIn("campaign exposure budget", str(cm.exception))
            self.assertFalse((root / "o1" / "manifest.json").exists())

    def test_every_step_is_recorded_in_the_campaign_ledger(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            sys.path.insert(0, str(TEAM.parent / "02-data-b" / "registry"))
            import exposure_ledger as el
            import campaign_authority as ca
            first = el.ExposureLedger(root / "ledger.jsonl", 10 ** 13, None, "axiom-10t-v1")      # the ledger holds a grant from the campaign authority
            ca.CampaignAuthority(root / "authority.db").grant(first.ledger_id, "pretrain", 10 ** 13)
            first.db.close()
            block = {"ledger_path": str(root / "ledger.jsonl"), "cap": 10 ** 13, "contract": "axiom-10t-v1", "stage": "pretrain", "source": "fixture", "language": "en",
                     "authority_path": str(root / "authority.db")}
            (root / "budget.json").write_text(json.dumps(block))
            self.run_main(cfg, artifacts, common, root / "o2", "--exposure-budget", str(root / "budget.json"), "--paid-launch")
            led = el.ExposureLedger(root / "ledger.jsonl", 10 ** 13, None, "axiom-10t-v1")
            tot = led.totals()
            self.assertGreater(tot["processed"], 0)
            self.assertEqual(tot["reserved"], 0)                      # no hold left open
            self.assertEqual(tot["events"], 2)                        # two smoke steps, two events
            self.assertEqual(tot["loaded"], tot["processed"] + tot["padding"])   # every loaded token is processed or padding
            self.assertGreater(tot["padding"], 0)                                 # the smoke batches hold padding; it is not in processed

    def test_v7_a_failure_after_the_reserve_charges_the_hold_and_frees_it(self):
        from unittest.mock import patch as _patch
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            sys.path.insert(0, str(TEAM.parent / "02-data-b" / "registry"))
            import exposure_ledger as el
            import campaign_authority as ca
            first = el.ExposureLedger(root / "ledger.jsonl", 10 ** 13, None, "axiom-10t-v1")
            ca.CampaignAuthority(root / "authority.db").grant(first.ledger_id, "pretrain", 10 ** 13)
            first.db.close()
            block = {"ledger_path": str(root / "ledger.jsonl"), "cap": 10 ** 13, "contract": "axiom-10t-v1", "stage": "pretrain", "source": "fixture",
                     "language": "en", "authority_path": str(root / "authority.db")}
            (root / "budget.json").write_text(json.dumps(block))
            sys.path.insert(0, str(TEAM.parent / "10-post-training" / "rl-loop"))
            import exposure_guard
            with _patch.object(exposure_guard.ExposureGuard, "record", side_effect=RuntimeError("injected failure after the step ran")):
                with self.assertRaises(RuntimeError):
                    self.run_main(cfg, artifacts, common, root / "o3", "--exposure-budget", str(root / "budget.json"), "--paid-launch")
            led = el.ExposureLedger(root / "ledger.jsonl", 10 ** 13, None, "axiom-10t-v1")
            tot = led.totals()
            self.assertEqual(tot["reserved"], 0)                      # the hold is freed
            self.assertGreater(tot["processed"], 0)                   # and charged: the work is unknown, so the whole hold is spent
            self.assertEqual(tot["accepted_lineage"], 0)              # nothing was checkpointed: the attempt is not in the accepted lineage

    def test_the_next_attempt_of_a_run_charges_the_hold_a_killed_attempt_left(self):
        """The guard's run id is --run-id when it is given, so every attempt of one run shares it, even in a fresh --out. A killed attempt
        left its hold open; the next attempt charges it as spent and frees it. Without --run-id the id is the --out folder name."""
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            block = {"ledger_path": str(root / "l4.jsonl"), "cap": 10 ** 13, "contract": "unit-v1", "stage": "pretrain", "source": "fixture", "language": "en"}
            (root / "b4.json").write_text(json.dumps(block))
            sys.path.insert(0, str(TEAM.parent / "10-post-training" / "rl-loop"))
            sys.path.insert(0, str(TEAM.parent / "02-data-b" / "registry"))
            import exposure_guard
            import exposure_ledger as el
            killed = exposure_guard.from_config(block, "run-a")        # the killed attempt reserved step 1 and never recorded it
            killed.reserve(1, 1000)
            killed.ledger.db.close()
            self.run_main(cfg, artifacts, common, root / "o4", "--exposure-budget", str(root / "b4.json"), "--run-id", "run-a")
            led = el.ExposureLedger(root / "l4.jsonl", 10 ** 13, None, "unit-v1")
            tot = led.totals()
            led.db.close()
            self.assertEqual(tot["reserved"], 0)                        # the killed attempt's hold is freed
            self.assertGreaterEqual(tot["processed"], 1000)             # and charged as spent
            self.assertEqual(tot["events"], 3)                          # the charged hold and the two smoke steps

    def test_a_cap_smaller_than_the_first_step_stops_the_run_before_it_trains(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            block = {"ledger_path": str(root / "l2.jsonl"), "cap": 1, "contract": "unit-v1", "stage": "pretrain", "source": "fixture", "language": "en"}
            (root / "b2.json").write_text(json.dumps(block))
            with self.assertRaises(Exception) as cm:
                self.run_main(cfg, artifacts, common, root / "o3", "--exposure-budget", str(root / "b2.json"))
            self.assertIn("cap", str(cm.exception).lower())


if __name__ == "__main__":
    unittest.main()
