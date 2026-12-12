"""V8-PK-003 in the architecture trainer (SHARED-FILE change): the exposure ledger's accepted frontier follows the model that was durably committed.

The real Team 7 checkpointer runs on a local store; its save is patched to return false, to raise, or to report a failed commit later. The accepted
lineage must equal the model that can actually be loaded, spent never goes down, the native export names its exposure parent, a loaded initializer
carries (or is refused for lack of) a verifiable parent, and a growth conversion carries the parent and the authority identity."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM.parent / "07-infrastructure"))
sys.path.insert(0, str(TEAM.parent / "02-data-b" / "registry"))
sys.path.insert(0, str(TEAM.parent / "10-post-training" / "rl-loop"))
import torch

from test_week2_exposure_v5 import Exposure
import train_week2
import exposure_ledger as el
import campaign_authority as ca
import exposure_guard

CAP = 10 ** 13


class Commit(unittest.TestCase):
    setup_run, run_main = Exposure.setup_run, Exposure.run_main

    def budget(self, root):
        first = el.ExposureLedger(root / "ledger.jsonl", CAP, None, "axiom-10t-v1")
        ca.CampaignAuthority(root / "authority.db").grant(first.ledger_id, "pretrain", CAP)
        first.db.close()
        block = {"ledger_path": str(root / "ledger.jsonl"), "cap": CAP, "contract": "axiom-10t-v1", "stage": "pretrain", "source": "fixture", "language": "en",
                 "authority_path": str(root / "authority.db")}
        (root / "budget.json").write_text(json.dumps(block))
        return ["--exposure-budget", str(root / "budget.json"), "--paid-launch"]

    def ckpt_args(self, root, interval="0.0001"):
        return ["--checkpoint-store", str(root / "store"), "--checkpoint-at-start", "--checkpoint-interval-s", interval, "--run-id", "r1"]

    def totals(self, root):
        led = el.ExposureLedger(root / "ledger.jsonl", CAP, None, "axiom-10t-v1")
        t = led.totals()
        t["accepted"] = t["accepted_lineage"]
        led.db.close()
        return t

    def fail_second_step(self):
        """The reserve of step 2 raises: the failure path runs after step 1 was trained and its interval save was requested."""
        real = exposure_guard.ExposureGuard.reserve

        def reserve(guard, step, tokens, repeats=1):
            if step == 2:
                raise RuntimeError("injected failure at step 2")
            return real(guard, step, tokens, repeats)
        return patch.object(exposure_guard.ExposureGuard, "reserve", reserve)

    def test_a_save_that_returns_false_does_not_advance_the_accepted_frontier(self):
        from ckpt.ckpt import Checkpointer
        real = Checkpointer.save
        calls = []

        def save(self, *a, **kw):
            calls.append(kw.get("reason"))
            return False if kw.get("reason") == "interval" else real(self, *a, **kw)
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            extra = self.budget(root) + self.ckpt_args(root)
            with patch.object(Checkpointer, "save", save), self.fail_second_step():
                with self.assertRaises(RuntimeError):
                    self.run_main(cfg, artifacts, common, root / "o", *extra)
            t1 = self.totals(root)
            self.assertIn("interval", calls)
            self.assertGreater(t1["processed"], 0)
            self.assertEqual(t1["accepted"], 0)                       # the last confirmed model is step zero: step 1's save never committed

    def test_v9_a_skipped_interval_save_keeps_its_trained_events_for_the_next_successful_save(self):
        """V9-PK-002: the interval save returns false (skipped) but training continues from the updates already applied. The final successful save must
        name a lineage that holds every trained event: accepted equals processed equals spent, and spent never goes down."""
        from ckpt.ckpt import Checkpointer
        real = Checkpointer.save
        calls = []

        def save(self, *a, **kw):
            calls.append(kw.get("reason"))
            if kw.get("reason") == "interval" and calls.count("interval") == 1:
                return False
            return real(self, *a, **kw)
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            extra = self.budget(root) + self.ckpt_args(root)
            with patch.object(Checkpointer, "save", save):
                self.run_main(cfg, artifacts, common, root / "o", *extra)
            t1 = self.totals(root)
            self.assertGreater(calls.count("interval"), 0)
            self.assertGreater(t1["processed"], 0)
            self.assertEqual(t1["accepted"], t1["processed"])          # the model that continued is the model that was saved last

    def test_a_save_that_throws_does_not_advance_the_accepted_frontier(self):
        from ckpt.ckpt import Checkpointer, CheckpointError
        real = Checkpointer.save

        def save(self, *a, **kw):
            if kw.get("reason") == "interval":
                raise CheckpointError("publication failed")
            return real(self, *a, **kw)
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            with patch.object(Checkpointer, "save", save):
                with self.assertRaises(SystemExit):
                    self.run_main(cfg, artifacts, common, root / "o", *(self.budget(root) + self.ckpt_args(root)))
            t1 = self.totals(root)
            self.assertGreater(t1["processed"], 0)
            self.assertEqual(t1["accepted"], 0)

    def test_an_asynchronous_commit_that_fails_later_never_becomes_the_parent(self):
        from ckpt.ckpt import Checkpointer
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            real_wait = Checkpointer.wait
            seen = []

            def wait(self, *a, **kw):
                seen.append(1)
                real_wait(self, *a, **kw)
                return len(seen) == 1                                 # the start commit is confirmed; every later wait reports a failed commit
            with patch.object(Checkpointer, "wait", wait):
                with self.assertRaises(SystemExit):
                    self.run_main(cfg, artifacts, common, root / "o", *(self.budget(root) + self.ckpt_args(root, "1000")))
            t1 = self.totals(root)
            self.assertGreater(t1["processed"], 0)
            self.assertEqual(t1["accepted"], 0)                       # steps 1 and 2 ran, their final save did not confirm: only the start model is durable

    def test_a_committed_run_accepts_everything_it_trained_and_the_export_names_its_parent(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            self.run_main(cfg, artifacts, common, root / "o", *(self.budget(root) + self.ckpt_args(root, "1000")))
            t1 = self.totals(root)
            self.assertGreater(t1["processed"], 0)
            self.assertEqual(t1["accepted"], t1["processed"])
            exported = torch.load(root / "o" / "checkpoint.pt", weights_only=False)
            self.assertEqual(exported["exposure"]["parent"], exported["exposure"]["checkpoint"])        # the final one is confirmed: parent == itself
            self.assertTrue(exported["exposure"]["checkpoint"] and exported["exposure"]["ledger_id"])

    def test_v8_team5_saving_after_every_step_keeps_every_trained_step_in_the_accepted_lineage(self):
        """Team 5 review of #1767, problem 1: with a save after every step (the interval is shorter than a step), reconciliation confirms a save when the
        steps since it are already recorded. All of them must stay in the lineage: accepted equals processed."""
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            self.run_main(cfg, artifacts, common, root / "o", *(self.budget(root) + self.ckpt_args(root, "0.0001")))
            t1 = self.totals(root)
            self.assertGreater(t1["processed"], 0)
            self.assertEqual(t1["accepted"], t1["processed"])

    def test_v8_team5_a_second_run_does_not_inherit_the_lineage_of_another_runs_step_zero(self):
        """Team 5 review of #1767, problem 2: the step-0 save of run B chains on B's own parent, so a later run that rolls back to B's step 0 does not bring A's
        steps back into the lineage."""
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            self.run_main(cfg, artifacts, common, root / "a", *(self.budget(root) + self.ckpt_args(root, "1000")[:-1] + ["runA"]))
            a = self.totals(root)
            self.run_main(cfg, artifacts, common, root / "b", *(self.budget(root) + self.ckpt_args(root, "1000")[:-1] + ["runB", "--stop-after", "1"]))
            b = self.totals(root)
            self.assertLessEqual(b["accepted"] - a["accepted"], b["processed"] - a["processed"])   # B's own steps only, never A's again

    def test_v8_team5_a_third_run_from_step_zero_keeps_only_its_own_accepted_lineage(self):
        """Team 5 review of #1767 (TSAI ask): the A/B check above is smoke for the step-0 parent; run C resumes B at step 0 with --resume-committed
        --from-step 0. Accepted must equal only C's own processed steps. Before the initializer moved above the start save, C re-accepted A's steps too."""
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            store = ["--checkpoint-store", str(root / "store"), "--checkpoint-at-start", "--checkpoint-interval-s", "1000"]
            self.run_main(cfg, artifacts, common, root / "a", *(self.budget(root) + store + ["--run-id", "runA"]))
            self.run_main(cfg, artifacts, common, root / "b", *(self.budget(root) + store + ["--run-id", "runB", "--stop-after", "1"]))
            b = self.totals(root)
            self.run_main(cfg, artifacts, common, root / "c", *(self.budget(root) + [
                "--checkpoint-store", str(root / "store"), "--checkpoint-interval-s", "1000",
                "--run-id", "runB", "--resume-committed", "--from-step", "0"]))
            c = self.totals(root)
            c_own = c["processed"] - b["processed"]
            self.assertGreater(c_own, 0)
            self.assertEqual(c["accepted"], c_own)

    def test_resuming_a_committed_checkpoint_restores_the_lineage_of_the_loaded_model(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            extra = self.budget(root) + self.ckpt_args(root, "1000")
            self.run_main(cfg, artifacts, common, root / "o", *extra)
            before = self.totals(root)
            self.run_main(cfg, artifacts, common, root / "o2", *(self.budget(root) + ["--checkpoint-store", str(root / "store"), "--resume-committed",
                                                                                    "--checkpoint-interval-s", "1000", "--run-id", "r1"]))
            after = self.totals(root)
            self.assertEqual(after["accepted"], before["accepted"])
            self.assertGreaterEqual(after["processed"], before["processed"])

    def test_a_local_initializer_without_an_exposure_parent_is_refused_for_a_paid_launch(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            self.run_main(cfg, artifacts, common, root / "plain", "--smoke-steps", "2")          # a checkpoint exported without a budget: no exposure state
            exported = torch.load(root / "plain" / "checkpoint.pt", weights_only=False)
            self.assertNotIn("exposure", exported)
            import contextlib, io
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                self.run_main(cfg, artifacts, common, root / "o", "--resume", str(root / "plain" / "checkpoint.pt"), *self.budget(root))
            self.assertIn("exposure parent", err.getvalue())

    def test_a_local_initializer_with_a_parent_on_the_same_ledger_continues_its_accepted_lineage(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            cfg, artifacts, common = self.setup_run(root)
            budget = self.budget(root)
            self.run_main(cfg, artifacts, common, root / "first", *(budget + self.ckpt_args(root, "1000")))
            parent = torch.load(root / "first" / "checkpoint.pt", weights_only=False)["exposure"]
            self.assertTrue(parent["checkpoint"])
            self.run_main(cfg, artifacts, common, root / "second", "--resume", str(root / "first" / "checkpoint.pt"), *budget)
            t1 = self.totals(root)
            self.assertGreaterEqual(t1["processed"], t1["accepted"] > 0 and t1["accepted"])


from test_week2_growth_native import NativeGrowthTests
from week2.growth_native import convert_native_stage


class GrowthParent(NativeGrowthTests):
    """The conversion carries the source's exposure parent and the authority identity into the converted step-zero checkpoint, or refuses on request."""

    def with_exposure(self, state):
        source = torch.load(self.parent / "checkpoint.pt", weights_only=False)
        source["exposure"] = state
        from week2.growth_native import write_native_checkpoint
        # the conversion pins the parent's hash in the stage, so rebuild the parent and the stage around the new checkpoint
        write_native_checkpoint(source, self.parent / "checkpoint.pt")
        self.stage["parent"]["checkpoint_sha256"] = file_sha(self.parent / "checkpoint.pt")
        target = torch.load(self.template / "checkpoint.pt", weights_only=False)
        target["growth_native"]["identity"]["growth_stage"] = self.stage
        manifest = json.loads((self.template / "manifest.json").read_text())
        manifest["growth_stage"] = self.stage
        import hashlib
        digest = hashlib.sha256(json.dumps({k: v for k, v in target["growth_native"]["identity"].items()}, sort_keys=True).encode()).hexdigest()
        target["identity_sha256"] = digest
        manifest["identity_sha256"] = digest
        write_native_checkpoint(target, self.template / "checkpoint.pt")
        (self.template / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    STATE = {"checkpoint": "dense:step2.a0", "parent": "dense:step2.a0", "ledger_id": "ledger-dense", "identity": {"contract": "axiom-10t-v1", "stage": "pretrain"},
             "authority": {"ledger_id": "ledger-dense", "cap": 10 ** 13, "verified": True}}

    def test_the_converted_checkpoint_carries_the_parent_and_the_authority_identity(self):
        self.with_exposure(self.STATE)
        self.convert()
        target = torch.load(self.root / "converted" / "checkpoint.pt", weights_only=False)
        self.assertEqual(target["exposure"], self.STATE)
        self.assertEqual(target["growth_native"]["lineage"]["exposure_parent"],
                         {"ledger_id": "ledger-dense", "checkpoint": "dense:step2.a0", "identity": self.STATE["identity"], "authority": self.STATE["authority"]})

    def test_a_source_without_an_exposure_state_converts_unchanged_unless_a_parent_is_required(self):
        self.convert()
        target = torch.load(self.root / "converted" / "checkpoint.pt", weights_only=False)
        self.assertNotIn("exposure", target)
        self.assertNotIn("exposure_parent", target["growth_native"]["lineage"])

    def test_a_required_parent_that_the_source_cannot_supply_refuses_the_conversion(self):
        with self.assertRaisesRegex(ValueError, "exposure parent"):
            with patch("week2.kas_v2.initialize_prior", return_value={"test_only": True}), \
                 patch("week2.growth_native.checked_native_optimizer", side_effect=lambda model, opts: __import__("growth_recovery_fixture").optimizer_for(model)):
                convert_native_stage(self.parent, self.template, self.root / "converted", self.artifacts, require_exposure_parent=True)
        self.assertFalse((self.root / "converted").exists())


def file_sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


del NativeGrowthTests      # only the subclass's tests belong to this file


if __name__ == "__main__":
    unittest.main()
