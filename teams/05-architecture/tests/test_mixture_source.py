"""Team 6's mixture loader (#991) as the G5 trainer's batch source (week2/mixture_source.py, --mixture-config).

The trainer tests use a stand-in loader with the same interface as `dataio.mixture.MixtureLoader` (next,
state_dict, load_state_dict, next_batch_id, config_sha256) that writes #890's packed rows, so they run before #991
merges. `RealLoaderTests` runs the adapter on Team 6's real loader when it is importable and G6_MIXTURE_CONFIG
names a config.
"""

import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_week2_model import TEAM, fixture
import train_week2
from week2 import mixture_source
from week2.team7_checkpoints import CheckpointProgress

BOS, PAD, VOCAB = 0, 1, 31


SHARDS = {"en-a-train-000000": "1" * 64, "en-a-train-000001": "2" * 64}


def shard_list_sha256(shards):
    """Team 6's manifest and Data A's shard_list_sha256: sha256 of the sorted `<payload_sha256>  <shard_id>` lines."""
    return hashlib.sha256("".join(f"{sha}  {sid}\n" for sid, sha in sorted(shards.items())).encode()).hexdigest()


def leak_summary(train=SHARDS, passed=True, pairs=0, validation_shards=2, list_hash=True, heldout=None):
    """Data A's leak_summary.json, cut to the fields the trainer reads; `heldout`: the bytes of a held-out file the
    check covered (heldout_leak_check.py's heldout_sets)."""
    return {
        "heldout_sets": [] if heldout is None else [{"sha256": hashlib.sha256(heldout).hexdigest(), "docs": 1}],
        "passed": passed,
        "settings": {"code_sha256": "c" * 64},
        "sets": {"train": {"shard_list_sha256": shard_list_sha256(train) if list_hash else "x" * 64, "shards": len(train)},
                 "validation": {"shard_list_sha256": "v" * 64, "shards": validation_shards}},
        "leaks": {"pairs": pairs},
        "shards": {sid: {"set": "train", "payload_sha256": sha} for sid, sha in train.items()},
    }


class StandInLoader:
    """MixtureLoader's interface; batch n depends only on n, as Team 6's global ledger does."""

    config_sha256 = "stand-in"
    manifest = shard_list_sha256(SHARDS)
    tables = {"en-a": SimpleNamespace(shards=[SimpleNamespace(shard_id=s, payload_sha256=h) for s, h in SHARDS.items()])}

    def __init__(self, rows, seq_len):
        self.rows, self.seq_len, self.position = rows, seq_len, 0

    def global_batch(self, n):
        rng = np.random.default_rng(1000 + n)
        out = torch.zeros(self.rows, 5, self.seq_len, dtype=torch.long)
        out[:, 0], out[:, 1] = PAD, -100
        for r in range(self.rows):
            at, doc = 0, 1
            while at < self.seq_len - 1:
                n_tok = int(rng.integers(2, self.seq_len - at + 1))
                ids = rng.integers(2, VOCAB, n_tok + 1)
                out[r, 0, at : at + n_tok] = torch.tensor([BOS, *ids[: n_tok - 1]])
                out[r, 1, at : at + n_tok] = torch.tensor(ids[:n_tok])
                out[r, 2, at : at + n_tok] = 1
                out[r, 3, at : at + n_tok] = doc
                out[r, 4, at : at + n_tok] = torch.arange(n_tok)
                at, doc = at + n_tok, doc + 1
        return out

    skip = ()

    def next(self):
        while self.position in self.skip:
            self.position += 1
        batch = self.global_batch(self.position)
        self.position += 1
        return batch

    def add_skip(self, k):
        """As MixtureLoader.add_skip: skip the next k batch numbers."""
        self.skip = tuple(range(self.position, self.position + k))

    def state_dict(self):
        return {"position": self.position, "config_sha256": self.config_sha256}

    def load_state_dict(self, state):
        if state["config_sha256"] != self.config_sha256:
            raise ValueError("the saved run's config differs")
        self.position = state["position"]

    def next_batch_id(self):
        sha = hashlib.sha256(self.global_batch(self.position).numpy().tobytes()).hexdigest()
        return {"position": self.position, "sha256": sha}


class AdapterTests(unittest.TestCase):
    def test_batches_are_the_loaders_rows_in_the_trainers_tuple(self):
        loader = StandInLoader(2, 8)
        stream = mixture_source.MixtureStream(loader, 2, 8)
        for n in range(3):
            x, y, lengths, doc_ids, pos_ids = stream.next("cpu")
            expected = StandInLoader(2, 8).global_batch(n)
            for got, i in zip((x, y, lengths, doc_ids, pos_ids), range(5)):
                self.assertTrue(torch.equal(got.long(), expected[:, i]))
            self.assertEqual([t.dtype for t in (x, y, lengths, doc_ids, pos_ids)],
                             [torch.int64] * 3 + [torch.int32] * 2)

    def test_wrong_shape_is_refused(self):
        stream = mixture_source.MixtureStream(StandInLoader(2, 8), 4, 8)
        with self.assertRaisesRegex(ValueError, "run.batch_size=4"):
            stream.next("cpu")

    def test_state_round_trip_through_the_checkpoint_adapter(self):
        stream = mixture_source.MixtureStream(StandInLoader(2, 8), 2, 8)
        progress = CheckpointProgress(stream, "identity", "run")
        for _ in range(3):
            stream.next("cpu")
        saved = json.loads(json.dumps(progress.state_dict()))  # what Team 7 writes is JSON
        following = [stream.next("cpu") for _ in range(2)]
        other = mixture_source.MixtureStream(StandInLoader(2, 8), 2, 8)
        CheckpointProgress(other, "identity", "run").load_state_dict(saved)
        for a, b in zip(following, [other.next("cpu") for _ in range(2)]):
            self.assertTrue(all(torch.equal(u, v) for u, v in zip(a, b)))

    def test_next_batch_id_is_the_loaders(self):
        loader = StandInLoader(2, 8)
        progress = CheckpointProgress(mixture_source.MixtureStream(loader, 2, 8), "identity", "run")
        self.assertEqual(progress.next_batch_id(), loader.next_batch_id())
        self.assertEqual(loader.position, 0)  # asking for the id does not use a batch


class SkipTests(unittest.TestCase):
    """Team 7's Checkpointer calls loader.add_skip(k) on restore after a loss-spike rollback (#1006 review)."""

    def test_add_skip_reaches_the_loader_through_the_checkpoint_adapter(self):
        loader = StandInLoader(2, 8)
        progress = CheckpointProgress(mixture_source.MixtureStream(loader, 2, 8), "identity", "run")
        progress.add_skip(3)
        batch = progress.stream.next("cpu")
        self.assertTrue(torch.equal(batch[0].long(), StandInLoader(2, 8).global_batch(3)[:, 0]))

    def test_add_skip_without_the_mixture_loader_is_refused_clearly(self):
        class NoSkip:
            def state_dict(self):
                return {}
        # Team 7's CheckpointError, which the trainer's restore turns into exit 78 (not a traceback).
        with patch.object(sys, "path", [str(TEAM.parent / "07-infrastructure"), *sys.path]):
            from ckpt.ckpt import CheckpointError
            with self.assertRaisesRegex(CheckpointError, "add_skip"):
                CheckpointProgress(NoSkip(), "identity", "run").add_skip(1)


class TrainerTests(unittest.TestCase):
    """The trainer on --mixture-config: a straight run and a stopped-and-resumed run give the same losses."""

    def test_resume_continues_the_same_data_and_losses(self):
        cfg, byte_rows, _ = fixture()
        cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
        cfg["run"]["pack"] = True
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=BOS, pad_id=PAD, encode=lambda text: [ord(c) - ord("a") + 2 for c in text],
            identity=lambda: {}, normalize_input=False,
        )
        team7 = TEAM.parent / "07-infrastructure"
        with TemporaryDirectory() as temp:
            root = Path(temp)
            val = root / "val.jsonl"
            val.write_text('{"text":"bbbb"}\n', encoding="utf8")
            leak = root / "leak_summary.json"
            leak.write_text(json.dumps(leak_summary(heldout=val.read_bytes())), encoding="utf8")
            common = [
                "train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
                "--byte-table", "fixture.npz", "--mixture-config", "mixture.yaml", "--heldout-data", str(val), "--eval-batch-tokens", "64",
                "--leak-check", str(leak), "--smoke", "--smoke-steps", "6", "--smoke-batch-size", "2",
            ]
            committed = ["--checkpoint-store", str(root / "store"), "--run-id", "mix"]

            def run(name, *args):
                out = root / name
                clock = itertools.count(0, 300)
                with (
                    patch.object(sys, "argv", [*common, "--out", str(out), *args]),
                    patch.object(train_week2, "checkpoint_clock", side_effect=lambda: next(clock)),
                ):
                    train_week2.main()
                return out

            with (
                patch.object(train_week2, "load_runtime", return_value=cfg),
                patch.object(train_week2, "Artifacts", return_value=artifacts),
                patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: StandInLoader(2, 8)),
                patch.object(sys, "path", [str(team7), *sys.path]),
                patch.dict(os.environ, {"INTERVAL_S": "600", "V5_RUNS_DIR": str(root / "exit-notes")}),
            ):
                straight = run("straight")
                run("first", *committed, "--stop-after", "3")
                resumed = run("resumed", *committed, "--resume-committed")
            self.assertEqual((resumed / "losses.txt").read_bytes(), (straight / "losses.txt").read_bytes())
            manifest = json.loads((straight / "manifest.json").read_text())
            self.assertEqual(manifest["batch_source"]["config_sha256"], "stand-in")
            self.assertEqual(manifest["batch_source"]["shard_manifest_sha256"], StandInLoader.manifest)
            record = manifest["batch_source"]["leak_check"]
            self.assertEqual(record["sha256"], hashlib.sha256(leak.read_bytes()).hexdigest())
            self.assertEqual((record["pairs"], record["validation_shards"]), (0, 2))
            self.assertEqual((record["heldout_sha256"], record["heldout_docs"]),
                             (hashlib.sha256(val.read_bytes()).hexdigest(), 1))
            self.assertIsNone(manifest["train_documents"])

    def test_mixture_needs_packed_rows_and_one_data_source(self):
        cfg, byte_rows, _ = fixture()
        cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
        cfg["run"]["pack"] = False
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=BOS, pad_id=PAD, encode=lambda text: [2], identity=lambda: {}, normalize_input=False,
        )
        base = ["t", "--config", "c", "--tokenizer", "t", "--byte-table", "b", "--heldout-data", "h", "--eval-batch-tokens", "64", "--out", "o",
                "--smoke"]
        with (
            patch.object(sys, "argv", base + ["--mixture-config", "m"]),
            patch.object(train_week2, "load_runtime", return_value={**cfg, "run": {**cfg["run"], "pack": True}}),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: StandInLoader(1, 8)),
            patch.dict(os.environ, {"WORLD_SIZE": "2"}),
            patch("sys.stderr", new_callable=io.StringIO) as err,
            self.assertRaises(SystemExit) as failure,
        ):
            train_week2.main()  # one process only: refused before the loader is built
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("this trainer's step is one process (WORLD_SIZE 2)", err.getvalue())
        for extra in ([], ["--train-data", "a", "--mixture-config", "m"]):
            with patch.object(sys, "argv", base + extra), self.assertRaises(SystemExit) as failure:
                train_week2.main()
            self.assertEqual(failure.exception.code, 2)
        with (
            patch.object(sys, "argv", base + ["--mixture-config", "m"]),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: StandInLoader(1, 8)),
            self.assertRaises(SystemExit) as failure,
        ):
            train_week2.main()
        self.assertEqual(failure.exception.code, 2)


class LeakCheckTests(unittest.TestCase):
    """TSAI's review of #1006: with the loader, a leak check covering its shards is required (held-out guard)."""

    def test_a_check_covering_the_loaders_shards_passes(self):
        manifest = shard_list_sha256(SHARDS)
        self.assertEqual(mixture_source.check_leak_summary(leak_summary(), SHARDS, manifest), [])
        # a loader reading a subset: covered shard by shard, though the list hashes differ
        bigger = {**SHARDS, "en-b-train-000000": "3" * 64}
        self.assertEqual(mixture_source.check_leak_summary(leak_summary(train=bigger), SHARDS, manifest), [])

    def test_leaks_missing_shards_or_no_validation_are_refused(self):
        manifest = shard_list_sha256(SHARDS)
        cases = {
            "did not pass": leak_summary(passed=False, pairs=3),
            "no validation shards": leak_summary(validation_shards=0),
            "not in the leak check's train set": leak_summary(train={"en-a-train-000000": "1" * 64}, list_hash=False),
        }
        for words, summary in cases.items():
            problems = mixture_source.check_leak_summary(summary, SHARDS, manifest)
            self.assertTrue(any(words in p for p in problems), (words, problems))
        changed = leak_summary(train={**SHARDS, "en-a-train-000001": "9" * 64})   # same id, other bytes
        self.assertTrue(mixture_source.check_leak_summary(changed, SHARDS, manifest))
        self.assertTrue(mixture_source.check_leak_summary([], SHARDS, manifest))

    def test_the_scored_heldout_file_must_be_listed(self):
        """TSAI's review of #1006 (30 Nov): the check must cover the file the run scores, not only validation shards."""
        manifest, scored = shard_list_sha256(SHARDS), b'{"text":"held"}\n'
        sha = hashlib.sha256(scored).hexdigest()
        covering = leak_summary(heldout=scored, validation_shards=0)        # validation shards are then not needed
        self.assertEqual(mixture_source.check_leak_summary(covering, SHARDS, manifest, heldout_sha256=sha), [])
        for summary in (leak_summary(), leak_summary(heldout=b"another file\n")):
            problems = mixture_source.check_leak_summary(summary, SHARDS, manifest, heldout_sha256=sha)
            self.assertTrue(any("does not cover the held-out file" in p for p in problems), problems)
        leaking = leak_summary(heldout=scored, passed=False, pairs=1)
        self.assertTrue(mixture_source.check_leak_summary(leaking, SHARDS, manifest, heldout_sha256=sha))

    def test_the_trainer_refuses_to_start_without_it(self):
        cfg, byte_rows, _ = fixture()
        cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
        cfg["run"]["pack"] = True
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=BOS, pad_id=PAD, encode=lambda text: [2], identity=lambda: {}, normalize_input=False,
        )
        with TemporaryDirectory() as temp:
            held = Path(temp) / "heldout_v1.jsonl"
            held.write_text('{"text":"bbbb"}\n', encoding="utf8")
            bad = Path(temp) / "leaks.json"
            bad.write_text(json.dumps(leak_summary(passed=False, pairs=1, heldout=held.read_bytes())), encoding="utf8")
            shards_only = Path(temp) / "validation_shards_only.json"     # passes, but not on the file the run scores
            shards_only.write_text(json.dumps(leak_summary()), encoding="utf8")
            base = ["t", "--config", "c", "--tokenizer", "t", "--byte-table", "b", "--heldout-data", str(held), "--eval-batch-tokens", "64",
                    "--out", "o", "--smoke", "--mixture-config", "m"]
            for extra, words in (([], "needs --leak-check"), (["--leak-check", str(bad)], "did not pass"),
                                 (["--leak-check", str(shards_only)], "does not cover the held-out file this run")):
                with (
                    patch.object(sys, "argv", base + extra),
                    patch.object(train_week2, "load_runtime", return_value=cfg),
                    patch.object(train_week2, "Artifacts", return_value=artifacts),
                    patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: StandInLoader(1, 8)),
                    patch("sys.stderr", new_callable=io.StringIO) as err,
                    self.assertRaises(SystemExit) as failure,
                ):
                    train_week2.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertIn(words, err.getvalue())

    def test_v7_a_loader_pad_id_that_differs_from_the_trainers_is_refused_at_start(self):
        cfg, byte_rows, _ = fixture()
        cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
        cfg["run"]["pack"] = True
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=BOS, pad_id=PAD, encode=lambda text: [2], identity=lambda: {}, normalize_input=False,
        )

        class OtherPad(StandInLoader):
            pad = PAD + 1                    # the loader pads with another id than the trainer's artifacts
        with TemporaryDirectory() as temp:
            held = Path(temp) / "heldout_v1.jsonl"
            held.write_text('{"text":"bbbb"}\n', encoding="utf8")
            base = ["t", "--config", "c", "--tokenizer", "t", "--byte-table", "b", "--heldout-data", str(held), "--eval-batch-tokens", "64",
                    "--out", "o", "--smoke", "--mixture-config", "m"]
            with (
                patch.object(sys, "argv", base),
                patch.object(train_week2, "load_runtime", return_value=cfg),
                patch.object(train_week2, "Artifacts", return_value=artifacts),
                patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: OtherPad(1, 8)),
                patch("sys.stderr", new_callable=io.StringIO) as err,
                self.assertRaises(SystemExit) as failure,
            ):
                train_week2.main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("pads rows with id", err.getvalue())

    def test_v7_the_adapter_reports_the_loaders_pad_id(self):
        class WithPad(StandInLoader):
            pad = 7
        self.assertEqual(mixture_source.MixtureStream(WithPad(1, 8), 1, 8).pad_id(), 7)
        self.assertIsNone(mixture_source.MixtureStream(StandInLoader(1, 8), 1, 8).pad_id())


@unittest.skipUnless(os.environ.get("G6_MIXTURE_CONFIG"), "set G6_MIXTURE_CONFIG to run on Team 6's real loader")
class RealLoaderTests(unittest.TestCase):
    def setUp(self):
        # Before #991 merges, G6_TEAM6_DIR can point at a checkout of its teams/06-performance.
        if os.environ.get("G6_TEAM6_DIR"):
            patcher = patch.object(mixture_source, "TEAM6", Path(os.environ["G6_TEAM6_DIR"]))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_real_loader_rows_and_resume(self):
        path = os.environ["G6_MIXTURE_CONFIG"]
        first = mixture_source.load_loader(path)
        rows, seq_len = (int(v) for v in first.next().shape[::2])
        first = mixture_source.load_loader(path)
        stream = mixture_source.MixtureStream(first, rows, seq_len)
        reference = [first.global_batch(n) for n in range(4)]
        got = [stream.next("cpu") for _ in range(2)]
        for n in range(2):
            self.assertTrue(all(torch.equal(got[n][i].long(), reference[n][:, i]) for i in range(5)))
        saved = json.loads(json.dumps(CheckpointProgress(stream, "i", "r").state_dict()))
        other = mixture_source.MixtureStream(mixture_source.load_loader(path), rows, seq_len)
        CheckpointProgress(other, "i", "r").load_state_dict(saved)
        for n in (2, 3):
            batch = other.next("cpu")
            self.assertTrue(all(torch.equal(batch[i].long(), reference[n][:, i]) for i in range(5)))
        skipping = mixture_source.MixtureStream(mixture_source.load_loader(path), rows, seq_len)
        CheckpointProgress(skipping, "i", "r").add_skip(2)
        batch = skipping.next("cpu")
        self.assertTrue(all(torch.equal(batch[i].long(), reference[2][:, i]) for i in range(5)))


if __name__ == "__main__":
    unittest.main()
