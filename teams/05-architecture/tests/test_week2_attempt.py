"""Attempt lineage survives real G5 native and G7 checkpoint restores."""
import argparse
import copy
import importlib.util
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import UUID

import numpy as np
import torch

from test_week2_model import TEAM, fixture
import train_week2
from week2.attempt import attempt_record
from week2.team7_checkpoints import CheckpointProgress


class AttemptRecordTests(unittest.TestCase):
    def test_uuid_is_unique_and_does_not_advance_training_rng(self):
        torch.manual_seed(71)
        random.seed(71)
        np.random.seed(71)
        before = (torch.get_rng_state().clone(), random.getstate(), np.random.get_state())
        a = attempt_record([], 0, "fresh")
        b = attempt_record([], 0, "fresh")
        self.assertEqual(UUID(a["id"]).version, 4)
        self.assertNotEqual(a["id"], b["id"])
        self.assertIsNone(a["parent_id"])
        self.assertTrue(torch.equal(before[0], torch.get_rng_state()))
        self.assertEqual(before[1], random.getstate())
        self.assertTrue(np.array_equal(before[2][1], np.random.get_state()[1]))

    def test_preallocated_rollback_id_is_reused_without_second_uuid_or_broadcast(self):
        with patch("week2.attempt.new_attempt_id", side_effect=AssertionError("second ID")):
            record = attempt_record([{"step": 1, "attempt_id": "source"}], 1, "rollback", attempt_id="a" * 32)
        self.assertEqual(record["id"], "a" * 32)
        self.assertEqual(record["parent_id"], "source")
        self.assertEqual(record["reason"], "rollback")

    def test_parent_is_row_producer_not_no_update_checkpoint_writer(self):
        rows = [{"step": 1, "attempt_id": "producer"}]
        a = attempt_record(rows, 1, "resume", {"id": "checkpoint-writer"})
        self.assertEqual(a["parent_id"], "producer")
        self.assertEqual(rows, [{"step": 1, "attempt_id": "producer"}])
        self.assertEqual(attempt_record([], 0, "resume", {"id": "step-zero"})["parent_id"], "step-zero")
        self.assertIsNone(attempt_record([{"step": 1}], 1, "resume", {"id": "not-the-producer"})["parent_id"])

    def test_stage_initializer_retains_identity_and_parent_but_omits_reason(self):
        rows = [{"step": 0, "attempt_id": "source-stage"}]
        record = attempt_record(rows, 0, "resume", stage_initializer=True)
        self.assertEqual(UUID(record["id"]).version, 4)
        self.assertEqual(record["parent_id"], "source-stage")
        self.assertEqual(record["start_step"], 0)
        self.assertNotIn("reason", record)
        self.assertEqual(rows, [{"step": 0, "attempt_id": "source-stage"}])

    def test_nonzero_rank_uses_broadcast_id_without_generating_uuid(self):
        with patch("torch.distributed.is_available", return_value=True), \
             patch("torch.distributed.is_initialized", return_value=True), \
             patch("torch.distributed.get_rank", return_value=1), \
             patch("week2.attempt.uuid4") as uuid, \
             patch("torch.distributed.broadcast_object_list", side_effect=lambda box, src: box.__setitem__(0, "rank-zero-id")):
            record = attempt_record([], 0, "fresh")
        uuid.assert_not_called()
        self.assertEqual(record["id"], "rank-zero-id")


class AttemptIntegrationTests(unittest.TestCase):
    @contextmanager
    def trainer(self, root):
        cfg, byte_rows, _ = fixture()
        cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16),
            pos_dim=byte_rows.shape[1], bos_id=0, pad_id=1,
            encode=lambda text: [ord(c) - ord("a") + 2 for c in text],
            identity=lambda: {}, normalize_input=False,
        )
        train, val = root / "train.jsonl", root / "val.jsonl"
        train.write_text('{"text":"aaaa"}\n{"text":"aaa"}\n')
        val.write_text('{"text":"bbbb"}\n')
        common = ["trainer", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
                  "--byte-table", "fixture.npz", "--train-data", str(train), "--heldout-data", str(val), "--eval-batch-tokens", "64",
                  "--smoke", "--smoke-steps", "3", "--smoke-batch-size", "1"]
        committed = ["--checkpoint-store", str(root / "store"), "--run-id", "lineage", "--checkpoint-interval-s", "600"]
        def run(name, *flags):
            out = root / name
            with patch.object(sys, "argv", [*common, "--out", str(out), *flags]):
                train_week2.main()
            return (json.loads((out / "manifest.json").read_text()),
                    [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()],
                    torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False))
        with patch.object(train_week2, "load_runtime", return_value=cfg), \
             patch.object(train_week2, "Artifacts", return_value=artifacts), \
             patch.object(sys, "path", [str(TEAM.parent / "07-infrastructure"), *sys.path]), \
             patch.dict(os.environ, {"V5_RUNS_DIR": str(root / "notes")}):
            yield run, committed

    def test_fresh_resume_rollback_and_no_update_preserve_row_owners(self):
        with TemporaryDirectory() as temp, self.trainer(Path(temp)) as (run, committed):
            root = Path(temp)
            first, old_rows, first_ckpt = run("first", *committed, "--checkpoint-at-start", "--stop-after", "1")
            a = first["attempt"]
            self.assertEqual((a["parent_id"], a["reason"], a["start_step"]), (None, "fresh", 0))
            self.assertEqual({r["attempt_id"] for r in old_rows}, {a["id"]})
            self.assertEqual(first_ckpt["attempt"], a)
            resumed, resumed_rows, resumed_ckpt = run("resumed", *committed, "--resume-committed")
            b = resumed["attempt"]
            self.assertEqual((b["parent_id"], b["reason"], b["start_step"]), (a["id"], "resume", 1))
            self.assertEqual(resumed_rows[:len(old_rows)], old_rows)
            self.assertEqual({r["attempt_id"] for r in resumed_rows[len(old_rows):]}, {b["id"]})
            rolled, rolled_rows, rolled_ckpt = run("rolled", *committed, "--resume-committed", "--from-step", "1")
            c = rolled["attempt"]
            self.assertEqual((c["parent_id"], c["reason"], c["start_step"]), (a["id"], "rollback", 1))
            self.assertEqual(rolled_rows[:len(old_rows)], old_rows)
            self.assertEqual({r["attempt_id"] for r in rolled_rows[len(old_rows):]}, {c["id"]})
            self.assertEqual(resumed_ckpt["trace"], rolled_ckpt["trace"])
            for key in resumed_ckpt["model"]:
                self.assertTrue(torch.equal(resumed_ckpt["model"][key], rolled_ckpt["model"][key]))
            self.assertEqual(rolled["status"], "DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT")
            stopped, stopped_rows, stopped_ckpt = run("no-update", *committed, "--resume-committed")
            self.assertEqual(stopped["attempt"]["parent_id"], c["id"])
            self.assertEqual(stopped_rows, rolled_rows)
            native, native_rows, _ = run("native", "--resume", str(root / "no-update/checkpoint.pt"))
            self.assertEqual(native["attempt"]["parent_id"], c["id"])
            self.assertNotEqual(native["attempt"]["parent_id"], stopped_ckpt["attempt"]["id"])
            self.assertEqual(native_rows, rolled_rows)
            # IDs survive in the actual G7 loader payload, not just the native file.
            store = root / "store/lineage"
            latest = json.loads((store / "latest.json").read_text())
            extra = json.loads((store / latest["path"] / "extra_rank0.json").read_text())
            self.assertEqual(extra["loader"]["history"]["attempt"], c)
            self.assertEqual(extra["loader"]["history"]["rows"], rolled_rows)

    def test_repeated_rollbacks_get_unique_branches_and_resume_keeps_destination(self):
        with TemporaryDirectory() as temp, self.trainer(Path(temp)) as (run, committed):
            root = Path(temp)
            first, _, _ = run("first", *committed, "--checkpoint-at-start", "--stop-after", "1")
            later, _, later_state = run("later", *committed, "--resume-committed")
            store = root / "store/lineage"
            old = {str(p.relative_to(store)): p.read_bytes() for p in store.rglob("*") if p.is_file()
                   and p.parts[-1] not in ("latest.json", "commits.jsonl")}
            r1, _, state1 = run("rollback-one", *committed, "--resume-committed", "--from-step", "1")
            r2, _, state2 = run("rollback-two", *committed, "--resume-committed", "--from-step", "0")
            b1, b2 = ("rollback-" + m["attempt"]["id"] for m in (r1, r2))
            self.assertNotEqual(b1, b2)
            self.assertEqual(r1["team7_checkpoint"]["branch"], b1)
            self.assertEqual(r2["team7_checkpoint"]["branch"], b2)
            # Both restore original main checkpoints, so event counts repeat;
            # destination identity must not be derived from that count.
            self.assertEqual(len(r1["rollback_events"]), 1)
            self.assertEqual(len(r2["rollback_events"]), 1)
            for m, b in ((r1, b1), (r2, b2)):
                self.assertEqual(m["rollback_events"][-1]["branch"], b)
                self.assertTrue(m["rollback_events"][-1]["from_path"].startswith("main/"))
            for m, state in ((r1, state1), (r2, state2)):
                self.assertEqual(state["trace"], later_state["trace"])
                self.assertEqual(m["status"], "DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT")
                for key in state["model"]:
                    self.assertTrue(torch.equal(state["model"][key], later_state["model"][key]))
            entries = [json.loads(line) for line in (store / "commits.jsonl").read_text().splitlines()]
            self.assertEqual({e["branch"] for e in entries}, {"main", b1, b2})
            for e in entries:
                manifest = json.loads((store / e["path"] / "MANIFEST.json").read_text())
                self.assertEqual(manifest["branch"], e["branch"])
                self.assertTrue(e["path"].startswith(e["branch"] + "/"))
            for path, before in old.items():
                self.assertEqual((store / path).read_bytes(), before)
            resumed, _, _ = run("resumed", *committed, "--resume-committed")
            self.assertEqual(resumed["team7_checkpoint"]["branch"], b2)
            self.assertNotEqual(resumed["attempt"]["id"], r2["attempt"]["id"])
            self.assertEqual(resumed["attempt"]["reason"], "resume")
            self.assertEqual(resumed["rollback_events"], r2["rollback_events"])
            self.assertTrue(json.loads((store / "latest.json").read_text())["path"].startswith(b2 + "/"))

    def test_initializer_policy_keeps_manifest_rows_and_checkpoint_lineage(self):
        # Exercise the real trainer's initializer metadata policy. Scientific initializer
        # construction/validation is outside this monitoring-metadata fixture.
        def initializer_policy(*args, **kwargs):
            kwargs["stage_initializer"] = True
            return attempt_record(*args, **kwargs)
        with TemporaryDirectory() as temp, self.trainer(Path(temp)) as (run, committed):
            root = Path(temp)
            with patch.object(train_week2, "attempt_record", side_effect=initializer_policy):
                manifest, rows, checkpoint = run("stage", *committed, "--checkpoint-at-start")
            a = manifest["attempt"]
            self.assertNotIn("reason", a)
            self.assertEqual(checkpoint["attempt"], a)
            self.assertTrue(all(row["attempt_id"] == a["id"] for row in rows))
            store = root / "store/lineage"
            latest = json.loads((store / "latest.json").read_text())
            extra = json.loads((store / latest["path"] / "extra_rank0.json").read_text())
            self.assertEqual(extra["loader"]["history"]["attempt"], a)
            self.assertEqual(extra["loader"]["history"]["rows"], rows)
            resumed, replayed, _ = run("resumed-stage", *committed, "--resume-committed")
            self.assertEqual(resumed["attempt"]["reason"], "resume")
            self.assertEqual(resumed["attempt"]["parent_id"], a["id"])
            self.assertEqual(replayed, rows)

    def test_real_trainer_with_g8_lineage_adapter(self):
        # Optional joint contract test: standalone G5 keeps working with main's
        # adapter; combining #1480 makes this test execute rather than skip.
        with patch.object(sys, "path", [str(TEAM.parent / "08-monitoring/metrics_logger"), *sys.path]):
            import g5_adapter
        if not hasattr(g5_adapter, "lineage_tags"):
            self.skipTest("Requires G8 attempt-lineage adapter from #1480")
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
        opened = []
        def checked_factory(out):
            manifest = json.loads((Path(out) / "manifest.json").read_text())
            self.assertIsInstance(manifest.get("attempt"), dict)
            opened.append(Path(out).name)
            return factory(out)
        with TemporaryDirectory() as temp, self.trainer(Path(temp)) as (run, committed), \
             patch.object(argparse.ArgumentParser, "error", test_only_hold_bypass), \
             patch.object(g5_adapter, "make_writer", side_effect=checked_factory):
            root = Path(temp)
            logger = ["--logger-factory", "g5_adapter:make_writer"]
            outputs = [
                ("fresh", run("fresh", *committed, "--checkpoint-at-start", "--stop-after", "1", *logger)),
                ("resume", run("resume", *committed, "--resume-committed", *logger)),
                ("rollback", run("rollback", *committed, "--resume-committed", "--from-step", "1", *logger)),
                ("native", run("native", "--resume", str(root / "rollback/checkpoint.pt"), *logger)),
            ]
            for name, (manifest, rows, _) in outputs:
                emitted = [json.loads(line) for line in (root / name / "g8/metrics.jsonl").read_text().splitlines()]
                self.assertEqual([r["attempt_id"] for r in emitted], [r["attempt_id"] for r in rows])
                a = manifest["attempt"]
                for row in emitted:
                    self.assertEqual(row["written_by"], a["id"])
                    self.assertEqual(row.get("parent_id"), a["parent_id"])
                    self.assertEqual(row["reason"], a["reason"])
                    self.assertEqual(row["start_step"], a["start_step"])
        self.assertEqual(opened, ["fresh", "resume", "rollback", "native"])
        self.assertGreaterEqual(len(bypassed), 2)

    def test_initializer_with_g8_missing_reason_adapter_and_watcher(self):
        # Real trainer + G8 adapter/watcher. Only initializer metadata policy is
        # injected; scientific initializer construction is outside this fixture.
        with patch.object(sys, "path", [str(TEAM.parent / "08-monitoring/metrics_logger"), *sys.path]):
            import g5_adapter
        if not hasattr(g5_adapter, "lineage_tags"):
            self.skipTest("Requires G8 missing-reason contract from #1480 third commit")
        spec = importlib.util.spec_from_file_location(
            "g8_attempt_watch_fixture", TEAM.parent / "08-monitoring/clickhouse/tests/test_watch_jsonl.py",
        )
        watch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(watch)
        def initializer_policy(*args, **kwargs):
            kwargs["stage_initializer"] = True
            return attempt_record(*args, **kwargs)
        factory = g5_adapter.make_writer
        opened = []
        def checked_factory(out):
            a = json.loads((Path(out) / "manifest.json").read_text())["attempt"]
            if Path(out).name == "initializer":
                self.assertNotIn("reason", a)
            opened.append(Path(out).name)
            return factory(out)
        with TemporaryDirectory() as temp, self.trainer(Path(temp)) as (run, committed), \
             patch.object(g5_adapter, "make_writer", side_effect=checked_factory):
            root = Path(temp)
            logger = ["--logger-factory", "g5_adapter:make_writer"]
            first = run("source", *committed, "--checkpoint-at-start", "--stop-after", "1", *logger)
            with patch.object(train_week2, "attempt_record", side_effect=initializer_policy):
                stage = run("initializer", "--resume", str(root / "source/checkpoint.pt"), *logger)
            resumed = run("resume", "--resume", str(root / "initializer/checkpoint.pt"), *logger)
            a, b, c = (entry[0]["attempt"] for entry in (first, stage, resumed))
            self.assertNotIn("reason", b)
            self.assertEqual(b["parent_id"], a["id"])
            self.assertEqual(b["start_step"], 1)
            self.assertEqual(stage[2]["attempt"], b)
            self.assertEqual(stage[1][:len(first[1])], first[1])
            self.assertEqual({row["attempt_id"] for row in stage[1][len(first[1]):]}, {b["id"]})
            self.assertEqual(c["reason"], "resume")
            self.assertEqual(c["parent_id"], b["id"])
            self.assertEqual(resumed[1], stage[1])
            emitted = [json.loads(line) for line in (root / "initializer/g8/metrics.jsonl").read_text().splitlines()]
            self.assertTrue(all("reason" not in row for row in emitted))
            self.assertEqual([row["attempt_id"] for row in emitted], [row["attempt_id"] for row in stage[1]])
            for row in emitted:
                self.assertEqual(row["written_by"], b["id"])
                self.assertEqual(row["parent_id"], a["id"])
                self.assertEqual(row["start_step"], 1)
            ch = watch.FakeClickHouse()
            for name in ("source", "initializer", "resume"):
                watch.load(root / name / "g8/metrics.jsonl", ch)
            self.assertEqual(ch.attempts[1]["attempt_id"], b["id"])
            self.assertEqual(ch.attempts[1]["reason"], "")
            self.assertEqual(ch.attempts[1]["parent_id"], a["id"])
            self.assertEqual(ch.attempts[2]["reason"], "resume")
            self.assertTrue(all(row["attempt_id"] == (a["id"] if row["step"] <= 1 else b["id"]) for row in ch.metrics))
            self.assertEqual(opened, ["source", "initializer", "resume"])

    def test_legacy_native_and_committed_history_is_not_relabelled(self):
        with TemporaryDirectory() as temp, self.trainer(Path(temp)) as (run, committed):
            root = Path(temp)
            state_dict = CheckpointProgress.state_dict
            def legacy(progress):
                state = copy.deepcopy(state_dict(progress))
                state["history"].pop("attempt", None)
                for row in state["history"]["rows"]:
                    row.pop("attempt_id", None)
                return state
            with patch.object(CheckpointProgress, "state_dict", legacy):
                _, old_rows, checkpoint = run("old", *committed, "--stop-after", "1")
            checkpoint.pop("attempt")
            for row in checkpoint["rows"]:
                row.pop("attempt_id")
            torch.save(checkpoint, root / "legacy.pt")
            for name, flags in (("native", ["--resume", str(root / "legacy.pt")]),
                                ("committed", [*committed, "--resume-committed"])):
                manifest, rows, _ = run(name, *flags)
                self.assertIsNone(manifest["attempt"]["parent_id"])
                self.assertEqual(manifest["attempt"]["start_step"], 1)
                self.assertTrue(all("attempt_id" not in row for row in rows[:len(old_rows)]))
                self.assertEqual({r["attempt_id"] for r in rows[len(old_rows):]}, {manifest["attempt"]["id"]})

    def test_step_zero_without_rows_uses_checkpoint_attempt(self):
        with TemporaryDirectory() as temp, self.trainer(Path(temp)) as (run, committed):
            state_dict = CheckpointProgress.state_dict
            def no_initial_rows(progress):
                state = copy.deepcopy(state_dict(progress))
                if not state["history"]["trace"]:
                    state["history"]["rows"] = []
                return state
            with patch.object(CheckpointProgress, "state_dict", no_initial_rows):
                first, _, _ = run("first", *committed, "--checkpoint-at-start", "--stop-after", "1")
            restored, rows, _ = run("zero", *committed, "--resume-committed", "--from-step", "0")
            self.assertEqual(restored["attempt"]["parent_id"], first["attempt"]["id"])
            self.assertEqual(restored["attempt"]["start_step"], 0)
            self.assertEqual(restored["attempt"]["reason"], "rollback")
            self.assertEqual({r["attempt_id"] for r in rows}, {restored["attempt"]["id"]})


if __name__ == "__main__":
    unittest.main()
