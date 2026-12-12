"""V10-PK-003: an earlier asynchronous save finishes while the next save joins it, and the next snapshot then raises.

The real Team 7 checkpointer runs on a local store. The first interval upload is held back until the final save starts, so the start-of-save
reconciliation cannot see it. The final save then joins that upload (it commits) and raises. The accepted lineage must name the earlier model that
is durably saved. Spent never goes down, and an accounting error never replaces the original one."""
from pathlib import Path
import threading
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import test_week2_exposure_commit as base
import test_week2_exposure_v5 as v5
import importlib


def guard_class():
    """The class the trainer will import now: other test modules may reload exposure_guard, so it is looked up when the test runs."""
    return importlib.import_module("exposure_guard").ExposureGuard


class AsyncFailure(unittest.TestCase):
    setup_run, run_main = v5.Exposure.setup_run, v5.Exposure.run_main
    budget, ckpt_args, totals = base.Commit.budget, base.Commit.ckpt_args, base.Commit.totals

    def run_failing_final(self, root, join_first=True):
        from ckpt.ckpt import Checkpointer
        real_save, real_upload = Checkpointer.save, Checkpointer._upload_and_commit
        gate, seen = threading.Event(), {}

        def upload(self, step, *a, **kw):
            if step == 1:
                gate.wait(30)
            return real_upload(self, step, *a, **kw)

        def save(self, step, *a, **kw):
            if kw.get("reason") == "final":
                if join_first:
                    gate.set()
                    self._thread.join()                        # what Checkpointer.save does first: the earlier upload completes here
                    seen["last_commit_step"] = self.last_commit_step
                    raise OSError("the later snapshot failed after the join")
                raise OSError("the later snapshot failed before any join")
            return real_save(self, step, *a, **kw)
        cfg, artifacts, common = self.setup_run(root)
        extra = self.budget(root) + self.ckpt_args(root)
        with patch.object(Checkpointer, "save", save), patch.object(Checkpointer, "_upload_and_commit", upload):
            try:
                self.run_main(cfg, artifacts, common, root / "o", *extra)
            except BaseException as error:  # noqa: BLE001
                return error, seen
            finally:
                gate.set()
                for thread in threading.enumerate():       # let a held upload finish before the folder is removed
                    if thread is not threading.current_thread() and "_upload_and_commit" in thread.name:
                        thread.join(30)
        return None, seen

    def events(self, root):
        import exposure_ledger as el
        led = el.ExposureLedger(root / "ledger.jsonl", 10 ** 13, None, "axiom-10t-v1")
        rows = led.db.execute("SELECT event_id, processed FROM events ORDER BY rowid").fetchall()
        led.db.close()
        return {k: v for k, v in rows}

    def step_tokens(self, root, step):
        return sum(v for k, v in self.events(root).items() if f":step{step}:" in k)

    def test_a_prior_commit_observed_during_the_join_is_accepted_when_the_next_snapshot_raises(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            error, seen = self.run_failing_final(root)
            self.assertIsInstance(error, OSError)
            self.assertEqual(seen["last_commit_step"], 1)                    # the earlier upload did commit during the join
            t1 = self.totals(root)
            first = self.step_tokens(root, 1)
            self.assertGreater(first, 0)
            self.assertGreater(t1["processed"], first)                       # step 2 ran and stays spent
            self.assertEqual(t1["accepted"], first)                          # the durable model of step 1 is the accepted ancestry
            self.assertEqual(t1["reserved"], 0)

    def test_a_failed_final_with_no_prior_commit_keeps_nothing_beyond_the_start_model(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            from ckpt.ckpt import Checkpointer
            real = Checkpointer.save

            def save(self, *a, **kw):
                if kw.get("reason") in ("interval", "final"):
                    raise OSError("snapshot failed")
                return real(self, *a, **kw)
            cfg, artifacts, common = self.setup_run(root)
            with patch.object(Checkpointer, "save", save):
                with self.assertRaises(OSError):
                    self.run_main(cfg, artifacts, common, root / "o", *(self.budget(root) + self.ckpt_args(root)))
            t1 = self.totals(root)
            self.assertGreater(t1["processed"], 0)
            self.assertEqual(t1["accepted"], 0)

    def test_an_accounting_error_is_attached_to_the_original_error(self):
        real = guard_class().confirm

        def confirm(guard, ck=None):
            if guard.prepared() and ck is not None and ":step1." in ck:
                raise RuntimeError("ledger confirm failed")
            return real(guard, ck)
        with TemporaryDirectory() as t:
            root = Path(t)
            with patch.object(guard_class(), "confirm", confirm):
                error, _ = self.run_failing_final(root)
            self.assertIsInstance(error, OSError)                            # the original error, not the accounting one
            self.assertIsInstance(error.exposure_reconcile_error, RuntimeError)
            self.assertTrue(any("ledger confirm failed" in n for n in getattr(error, "__notes__", [])))
            self.assertGreater(self.totals(root)["processed"], 0)            # spend is kept

    def test_a_pending_reference_is_kept_until_the_failure_path_runs(self):
        """The failing save raises before it joins the earlier upload, so that outcome is not known yet: its reference is still pending when the
        trainer's failure path runs, and the failure path then charges and rolls back as before."""
        seen = {}
        real = guard_class().fail_quietly

        def fail_quietly(guard, original):
            seen["prepared_at_failure"] = guard.prepared()
            return real(guard, original)
        with TemporaryDirectory() as t:
            root = Path(t)
            with patch.object(guard_class(), "fail_quietly", fail_quietly):
                error, _ = self.run_failing_final(root, join_first=False)
            self.assertIsInstance(error, OSError)
            self.assertTrue(any(":step1." in ck for ck in seen["prepared_at_failure"]))
            t1 = self.totals(root)
            self.assertEqual(t1["accepted"], 0)                              # nothing is confirmed, so only the start model is accepted
            self.assertGreater(t1["processed"], 0)


if __name__ == "__main__":
    unittest.main()
