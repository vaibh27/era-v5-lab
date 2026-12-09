"""G5 rollback branch identity through real G7 checkpoints and G8/G9 readers."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import test_week2_attempt as attempts

TEAM = attempts.TEAM


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class RollbackBranchIntegrationTests(unittest.TestCase):
    def test_real_checkpoint_branch_reaches_g9_eval_and_g8_ingestion(self):
        # G8 alarm filtering itself still needs its own follow-up; this checks
        # the actual identities produced and retained along the complete handoff.
        with patch.object(sys, "path", [str(TEAM.parent / "08-monitoring/metrics_logger"), *sys.path]):
            import g5_adapter
        watch = module_from_file("rollback_branch_watch_fixture", TEAM.parent / "08-monitoring/clickhouse/tests/test_watch_jsonl.py")
        scorer = module_from_file("rollback_branch_g9_reader", TEAM.parent / "09-evaluation/harness_lab/run_lab_ckpt.py")
        from load_jsonl import _parse_eval_mini_records
        hold_messages = {
            "Draft rollback keeps --logger-factory on hold pending G8/G9 attempt-history agreement",
            "Rollback lineage keeps --logger-factory on hold pending G8/G9 attempt-history agreement",
        }
        error = argparse.ArgumentParser.error
        bypassed = []
        def test_only_hold_bypass(parser, message):
            if message in hold_messages:
                bypassed.append(message)
                return
            return error(parser, message)
        factory = g5_adapter.make_writer
        def checked_factory(out):
            manifest = json.loads((Path(out) / "manifest.json").read_text())
            self.assertIsInstance(manifest["attempt"]["id"], str)
            return factory(out)
        helper = attempts.AttemptIntegrationTests()
        with TemporaryDirectory() as temp, helper.trainer(Path(temp)) as (run, committed), \
             patch.object(argparse.ArgumentParser, "error", test_only_hold_bypass), \
             patch.object(g5_adapter, "make_writer", side_effect=checked_factory):
            root = Path(temp)
            logger = ["--logger-factory", "g5_adapter:make_writer"]
            outputs = [
                ("first", run("first", *committed, "--checkpoint-at-start", "--stop-after", "1", *logger)),
                ("later", run("later", *committed, "--resume-committed", *logger)),
                ("rollback-one", run("rollback-one", *committed, "--resume-committed", "--from-step", "1", *logger)),
                ("rollback-two", run("rollback-two", *committed, "--resume-committed", "--from-step", "0", *logger)),
                ("resume", run("resume", *committed, "--resume-committed", *logger)),
            ]
            b1, b2 = ("rollback-" + outputs[i][1][0]["attempt"]["id"] for i in (2, 3))
            self.assertNotEqual(b1, b2)
            self.assertEqual(outputs[4][1][0]["team7_checkpoint"]["branch"], b2)
            ch = watch.FakeClickHouse()
            for name, (manifest, rows, _) in outputs:
                g8path = root / name / "g8/metrics.jsonl"
                emitted = [json.loads(line) for line in g8path.read_text().splitlines()]
                self.assertEqual([r["attempt_id"] for r in emitted], [r["attempt_id"] for r in rows])
                self.assertTrue(all(r["written_by"] == manifest["attempt"]["id"] for r in emitted))
                watch.load(g8path, ch)
            # G8's numeric monitoring branch is distinct from G7's string branch.
            # Both fresh rollback IDs must get their own monitoring branch even
            # when the restored rollback_events count repeats.
            self.assertEqual([a["new_rollback"] for a in ch.attempts], [0, 0, 1, 1, 0])
            self.assertEqual([a["rollback_count"] for a in ch.attempts], [0, 0, 1, 2, 2])
            self.assertEqual(b1, "rollback-" + ch.attempts[2]["attempt_id"])
            self.assertEqual(b2, "rollback-" + ch.attempts[3]["attempt_id"])
            store = root / "store/lineage"
            entries = [json.loads(line) for line in (store / "commits.jsonl").read_text().splitlines()]
            template = json.loads((TEAM.parent / "09-evaluation/results/eval_mini_v1.json").read_text())["records"][0]
            seen = set()
            for entry in entries:
                facts = scorer.checkpoint_facts(store, "lineage", entry, "lineage")
                record = copy.deepcopy(template)
                record.update(model=facts["model"], model_revision=facts["model_revision"], checkpoint=facts["checkpoint"])
                parsed = _parse_eval_mini_records([record], "lineage")["rows"][0]
                self.assertEqual(parsed["checkpoint_branch"], entry["branch"])
                if entry["step"] == 3:
                    seen.add(parsed["checkpoint_branch"])
            self.assertEqual(seen, {"main", b1, b2})
            self.assertGreaterEqual(len(bypassed), 2)


if __name__ == "__main__":
    unittest.main()
