"""Unit-list experiments (src/units): table, counts, the three unseen-unit methods, and one end-to-end smoke run.

Everything runs on a tiny ByteLevel BPE built here (p1536's special-token names, a handful of merged units on top),
on CPU, in well under a minute. No test needs the real p1536 or the 262k list, and none uses kronecker_embeddings, so
the tests are marked no_kronecker and run without it (see conftest.py).
"""

import importlib.util
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SRC = Path(__file__).resolve().parents[1] / "src"
TEAMS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TEAMS / "05-architecture" / "harness"))

from units import counts as counts_module  # noqa: E402
from units.methods import UnitSettings, install, make_artifacts_class, make_head_class, prior_values  # noqa: E402
from units.unitvocab import UnitVocab, table_content_sha256  # noqa: E402

WORDS = ["the", "cat", "sat", "on", "a", "mat", "and", "the", "dog", "ran", "to", "the", "park", "while", "birds",
         "sang", "in", "the", "tall", "green", "trees"]
NEW = [("the", "Ġcat"), ("Ġthe", "Ġcat"), ("Ġsat", "Ġon"), ("Ġthe", "Ġpark"), ("Ġtall", "Ġgreen"), (".", "Ġthe")]
pytestmark = pytest.mark.no_kronecker

SMOKE_ARM = TEAMS / "05-architecture/configs/arms/kas_v2_smoke.yaml"


def build_fixture(root):
    rng = random.Random(0)

    def doc(n):
        return " ".join(rng.choice(WORDS) for _ in range(n)) + "."

    train = [doc(rng.randint(20, 60)) for _ in range(200)]
    held = [doc(rng.randint(20, 60)) for _ in range(10)] + ["the cat sat. the dog ran. the park."]
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    special = ["<|begin_of_text|>", "<|pad|>", "<|endoftext|>", "<|unk|>"]
    tok.train_from_iterator(train, trainers.BpeTrainer(
        vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=special))
    tok.save(str(root / "base.json"))
    spec = json.loads((root / "base.json").read_text())
    vocab, merges = spec["model"]["vocab"], spec["model"]["merges"]
    n = max(max(vocab.values()), max(t["id"] for t in spec["added_tokens"])) + 1
    base_size = n
    for a, b in NEW:
        vocab[a + b] = n
        n += 1
        merges.append([a, b] if isinstance(merges[0], list) else f"{a} {b}")
    # Stage-2 units may cross spaces, so the unit list drops the word-splitting regex.
    spec["pre_tokenizer"] = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    (root / "units.json").write_text(json.dumps(spec))
    for name, docs in (("train", train), ("heldout", held)):
        (root / f"{name}.jsonl").write_text(
            "".join(json.dumps({"id": str(i), "text": t}) + "\n" for i, t in enumerate(docs)))
    for t in ("base", "units"):
        UnitVocab(root / f"{t}.json", root / "base.json").write_table(root / f"{t}.npz")
        art = counts_module.load_artifacts(root / f"{t}.json", root / f"{t}.npz")
        c, docs, raw = counts_module.count_file(art, root / "train.jsonl")
        spec_c = counts_module.counts_spec(art, c, docs, raw, root / "train.jsonl")
        (root / f"counts_{t}.json").write_text(json.dumps(spec_c) + "\n")
    return base_size


class UnitFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.base_size = build_fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def settings(self, method="plain", min_count=1, name="units"):
        r = self.root
        return UnitSettings(r / f"{name}.json", r / "base.json", r / f"counts_{name}.json", method, min_count)


class VocabTests(UnitFixture):
    def test_new_units_spell_back_to_their_bytes_in_base_ids(self):
        v = UnitVocab(self.root / "units.json", self.root / "base.json")
        self.assertEqual((v.base_size, v.vocab_size), (self.base_size, self.base_size + len(NEW)))
        for tid, spelling in v.spelling.items():
            self.assertTrue(all(i < v.base_size for i in spelling))
            self.assertEqual(b"".join(v.rows[i] for i in spelling), v.rows[tid])
            self.assertGreaterEqual(len(spelling), 2)

    def test_table_passes_team5_artifacts_with_the_unit_vocabulary(self):
        art = counts_module.load_artifacts(self.root / "units.json", self.root / "units.npz")
        self.assertEqual(len(art.lengths), self.base_size + len(NEW))
        with np.load(self.root / "units.npz") as z:
            self.assertEqual(str(z["table_sha256"]), table_content_sha256(z["bytes"], z["lengths"]))

    def test_a_list_that_changes_a_base_id_is_refused(self):
        spec = json.loads((self.root / "units.json").read_text())
        vocab = spec["model"]["vocab"]
        a, b = [p for p, i in vocab.items() if i in (40, 41)]
        vocab[a], vocab[b] = vocab[b], vocab[a]
        bad = self.root / "bad.json"
        bad.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "changes base id"):
            UnitVocab(bad, self.root / "base.json")


class CountTests(UnitFixture):
    def test_counts_cover_the_training_text_and_find_the_unseen_unit(self):
        s = self.settings()
        self.assertEqual(s.counts.counts[self.base_size + NEW.index((".", "Ġthe"))], 0)
        self.assertEqual(int(s.unseen.sum()), 1)
        self.assertFalse(s.unseen[: self.base_size].any())
        art = counts_module.load_artifacts(self.root / "units.json", self.root / "units.npz")
        texts = [json.loads(line)["text"] for line in (self.root / "train.jsonl").read_text().splitlines()]
        self.assertEqual(sum(s.counts.counts), sum(len(art.encode(t)) for t in texts))


class MethodTests(UnitFixture):
    def test_bytes_only_prior_is_the_spelling_log_prior(self):
        s = self.settings("bytes_only_rare", min_count=25)
        plain = prior_values(s.counts.counts, "plain", s.rare, s.vocab.spelling)
        bytes_only = prior_values(s.counts.counts, "bytes_only_rare", s.rare, s.vocab.spelling)
        w = np.asarray(s.counts.counts, dtype=np.float64) + 1
        logp = np.log(w) - np.log(w.sum())
        for tid in np.flatnonzero(s.rare):
            expected = sum(logp[i] for i in s.vocab.spelling[int(tid)])
            # Both vectors are centred, so compare differences against a seen id.
            self.assertAlmostEqual(bytes_only[tid] - bytes_only[0], expected - logp[0], places=9)
        seen = ~s.rare
        self.assertTrue(np.allclose(bytes_only[seen] - bytes_only[0], plain[seen] - plain[0]))

    def test_masked_rows_get_no_gradient_and_stay_zero(self):
        from week2.kas_v2 import KASCodec

        s = self.settings("bytes_only_rare", min_count=25)
        keep = (~s.rare).astype(np.float32)
        rows, lengths = s.vocab.table()
        head = make_head_class(keep)(torch.from_numpy(rows), torch.from_numpy(lengths.astype(np.int64)), 16,
                                     KASCodec())
        head.tok_dropout = 0.0
        logits = head(torch.randn(5, 16))
        logits.logsumexp(-1).sum().backward()
        masked = torch.from_numpy(s.rare)
        self.assertEqual(float(head.tok_u.detach()[masked].abs().sum()), 0.0)
        self.assertEqual(float(head.tok_u.grad[masked].abs().sum()), 0.0)
        self.assertGreater(float(head.tok_u.grad[~masked].abs().sum()), 0.0)

    def test_backoff_writes_rare_units_as_their_spelling_and_keeps_the_bytes(self):
        texts = [json.loads(line)["text"] for line in (self.root / "train.jsonl").read_text().splitlines()]
        plain = make_artifacts_class(self.settings("plain", 25))(self.root / "units.json", self.root / "units.npz")
        s = self.settings("backoff", 25)
        backoff = make_artifacts_class(s)(self.root / "units.json", self.root / "units.npz")
        rare = set(np.flatnonzero(s.rare).tolist())
        self.assertTrue(rare)
        for text in texts[:50]:
            a, b = plain.encode(text), backoff.encode(text)
            self.assertFalse(rare & set(b))
            self.assertEqual(b"".join(plain.bytes[i, : plain.lengths[i]].tobytes() for i in a),
                             b"".join(backoff.bytes[i, : backoff.lengths[i]].tobytes() for i in b))

    def test_install_sets_the_vocabulary_from_the_table(self):
        import train_week2

        install(self.settings(), train_module=train_week2)
        cfg = train_week2.load_runtime(SMOKE_ARM)
        self.assertEqual(cfg["model"]["vocab_size"], self.base_size + len(NEW))
        self.assertIn("units", train_week2.TOKENIZER_RELEASES)

    def test_installed_head_takes_the_model_dropout_key(self):
        # model.py passes model.kas_tok_dropout to whatever kas_v2.KASHead is at construction; after install() that is
        # KASHeadUnits, which must accept the argument and forward it (design task 4 key; the units runner crashed
        # at head construction when it did not).
        import train_week2
        from week2.model import LanguageModel

        s = self.settings()
        install(s, train_module=train_week2)
        cfg = train_week2.load_runtime(SMOKE_ARM)
        cfg["model"]["kas_tok_dropout"] = 0.1
        rows, lengths = s.vocab.table()
        model = LanguageModel(cfg["model"], torch.from_numpy(rows), torch.from_numpy(lengths.astype(np.int64)))
        self.assertEqual(type(model.head).__name__, "KASHeadUnits")
        self.assertEqual(model.head.tok_dropout, 0.1)


class EndToEnd(UnitFixture):
    def test_smoke_run_and_evaluation(self):
        r = self.root
        unit_args = ["--units-tokenizer", str(r / "units.json"), "--base-tokenizer", str(r / "base.json"),
                     "--counts", str(r / "counts_units.json"), "--method", "bytes_only_rare", "--min-count", "1"]
        out = r / "run"
        train = [sys.executable, str(SRC / "units/run_units.py"), *unit_args, "--", "--config", str(SMOKE_ARM),
                 "--tokenizer", str(r / "units.json"), "--byte-table", str(r / "units.npz"),
                 "--train-data", str(r / "train.jsonl"), "--heldout-data", str(r / "heldout.jsonl"),
                 "--eval-batch-tokens", "64",
                 "--device", "cpu", "--seed", "1234", "--smoke", "--smoke-steps", "2", "--out", str(out)]
        subprocess.run(train, check=True, capture_output=True, text=True)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(manifest["artifacts"]["units"]["method"], "bytes_only_rare")
        result_path = r / "eval.json"
        evaluate = [sys.executable, str(SRC / "units/eval_units.py"), *unit_args, "--table", str(r / "units.npz"),
                    "--config", str(SMOKE_ARM), "--run-dir", str(out), "--heldout-data", str(r / "heldout.jsonl"),
                    "--eval-batch-tokens", "64",
                    "--canonical-tokenizer", str(r / "units.json"), "--canonical-table", str(r / "units.npz"),
                    "--canonical-counts", str(r / "counts_units.json"), "--out", str(result_path)]
        subprocess.run(evaluate, check=True, capture_output=True, text=True)
        result = json.loads(result_path.read_text())
        self.assertGreater(result["val_bpb"], 0)
        unseen = result["unseen"]
        self.assertGreaterEqual(unseen["canonical_positions"], 1)
        self.assertEqual(unseen["matched_positions"], unseen["canonical_positions"])
        for key in ("exact_top10", "onpath_top10", "onpath_mass"):
            self.assertIsNotNone(result["unseen"][key])


def build_stage2(root, base_size):
    """A two-stage list in Team 3's #924 format on the fixture base: chr(0x10000 + id) alphabet, id merges."""
    from units.stage2 import BASE_CP

    spec = json.loads((root / "base.json").read_text())
    vocab = spec["model"]["vocab"]
    ids = [vocab[a] for a in ("Ġthe", "Ġcat", "Ġsat", "Ġon", "Ġpark", "Ġtall", "Ġgreen")]
    the, cat, sat, on, park, tall, green = (chr(BASE_CP + i) for i in ids)
    merges = [[the, cat], [sat, on], [the, park], [tall, green], [the + cat, sat + on]]
    s2_vocab = {chr(BASE_CP + i): i for i in range(base_size)}
    for a, b in merges:
        s2_vocab[a + b] = len(s2_vocab)
    s2 = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
          "pre_tokenizer": None, "post_processor": None, "decoder": None,
          "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                    "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                    "vocab": s2_vocab, "merges": merges}}
    (root / "s2.json").write_text(json.dumps(s2))
    UnitVocab(root / "s2.json", root / "base.json").write_table(root / "s2.npz")
    return len(s2_vocab)


class Stage2Tests(UnitFixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.s2_size = build_stage2(cls.root, cls.base_size)
        r = cls.root
        main = counts_module.main
        main(["--tokenizer", str(r / "s2.json"), "--table", str(r / "s2.npz"), "--base", str(r / "base.json"),
              "--train-data", str(r / "train.jsonl"), "--out", str(r / "counts_s2.json")])
        main(["--tokenizer", str(r / "s2.json"), "--table", str(r / "s2.npz"), "--base", str(r / "base.json"),
              "--train-data", str(r / "train.jsonl"), "--out", str(r / "counts_s2_hold.json"),
              "--holdout-frac", "0.5", "--holdout-seed", "3"])

    def test_stage2_units_spell_in_base_ids_and_encode_losslessly(self):
        from units.stage2 import Stage2Artifacts

        r = self.root
        v = UnitVocab(r / "s2.json", r / "base.json")
        self.assertTrue(v.stage2)
        self.assertEqual(v.vocab_size, self.s2_size)
        self.assertEqual(v.spelling[self.s2_size - 1], v.spelling[self.base_size] + v.spelling[self.base_size + 1])
        art = Stage2Artifacts(r / "s2.json", r / "base.json", r / "s2.npz")
        texts = [json.loads(line)["text"] for line in (r / "train.jsonl").read_text().splitlines()]
        units = 0
        for text in texts[:40]:
            ids = art.encode(text)  # raises unless the bytes give back the normalized text
            units += sum(i >= self.base_size for i in ids)
        self.assertGreater(units, 0)

    def test_held_out_units_never_occur_in_training_counts(self):
        r = self.root
        s = UnitSettings(r / "s2.json", r / "base.json", r / "counts_s2_hold.json", holdout_frac=0.5, holdout_seed=3)
        self.assertTrue(s.holdout.any())
        self.assertTrue((np.asarray(s.counts.counts)[s.holdout] == 0).all())
        self.assertTrue(s.unseen[s.holdout].all())
        plain = UnitSettings(r / "s2.json", r / "base.json", r / "counts_s2.json")
        self.assertGreater(np.asarray(plain.counts.counts)[s.holdout].sum(), 0)
        with self.assertRaisesRegex(ValueError, "held-out unit has a training count"):
            UnitSettings(r / "s2.json", r / "base.json", r / "counts_s2.json", holdout_frac=0.5, holdout_seed=3)

    def test_stage2_smoke_run_with_held_out_units(self):
        r = self.root
        unit_args = ["--units-tokenizer", str(r / "s2.json"), "--base-tokenizer", str(r / "base.json"),
                     "--counts", str(r / "counts_s2_hold.json"), "--method", "bytes_only_rare", "--min-count", "1",
                     "--holdout-frac", "0.5", "--holdout-seed", "3"]
        out = r / "run_s2"
        train = [sys.executable, str(SRC / "units/run_units.py"), *unit_args, "--", "--config", str(SMOKE_ARM),
                 "--tokenizer", str(r / "s2.json"), "--byte-table", str(r / "s2.npz"),
                 "--train-data", str(r / "train.jsonl"), "--heldout-data", str(r / "heldout.jsonl"),
                 "--eval-batch-tokens", "64",
                 "--device", "cpu", "--seed", "1234", "--smoke", "--smoke-steps", "2", "--out", str(out)]
        subprocess.run(train, check=True, capture_output=True, text=True)
        result_path = r / "eval_s2.json"
        evaluate = [sys.executable, str(SRC / "units/eval_units.py"), *unit_args, "--table", str(r / "s2.npz"),
                    "--config", str(SMOKE_ARM), "--run-dir", str(out), "--heldout-data", str(r / "heldout.jsonl"),
                    "--eval-batch-tokens", "64",
                    "--canonical-tokenizer", str(r / "s2.json"), "--canonical-table", str(r / "s2.npz"),
                    "--canonical-counts", str(r / "counts_s2_hold.json"), "--out", str(result_path)]
        subprocess.run(evaluate, check=True, capture_output=True, text=True)
        result = json.loads(result_path.read_text())
        self.assertEqual(result["arm"]["holdout_units"], result["canonical"]["holdout_units"])
        held = result["held_out_by_design"]
        self.assertGreater(held["canonical_positions"], 0)
        self.assertEqual(held["matched_positions"], held["canonical_positions"])


class HeadParityTests(unittest.TestCase):
    """methods.make_head_class copies Team 5's KASHead.forward. With keep all ones and the same weights the copy
    must give identical logits and identical gradients (torch.equal, CPU), in eval and in training (dropout on,
    same seed), so the unit arms train the baseline's head and a later change to Team 5's head is caught here."""

    def heads(self, vocab=300, width=16, seed=0):
        from units.methods import _KAS_HEAD as KASHead  # Team 5's class as shipped (install() replaces the global)
        from week2.kas_v2 import KASCodec

        self.assertEqual(KASHead.__module__, "week2.kas_v2")
        g = torch.Generator().manual_seed(seed)
        lengths = torch.randint(1, 33, (vocab,), generator=g)
        rows = torch.randint(0, 256, (vocab, 32), generator=g, dtype=torch.int64).to(torch.uint8)
        rows[torch.arange(32)[None, :] >= lengths[:, None]] = 0
        codec = KASCodec()
        torch.manual_seed(seed)
        ref = KASHead(rows, lengths, width, codec)
        copy = make_head_class(np.ones(vocab, dtype=np.float32))(rows, lengths, width, codec)
        copy.load_state_dict(ref.state_dict(), strict=False)
        with torch.no_grad():
            for name, value in ref.named_parameters():
                ref_value = dict(copy.named_parameters())[name]
                self.assertTrue(torch.equal(ref_value, value), name)
        return ref, copy

    def run_both(self, ref, copy, training):
        ref.train(training)
        copy.train(training)
        hidden = torch.randn(7, ref.in_features, generator=torch.Generator().manual_seed(1))
        out = []
        for head in (ref, copy):
            head.zero_grad(set_to_none=True)
            h = hidden.clone().requires_grad_(True)
            torch.manual_seed(1234)
            logits = head(h)
            (logits * torch.linspace(-1, 1, logits.shape[-1])).sum().backward()
            grads = {n: p.grad.clone() for n, p in head.named_parameters()}
            out.append((logits.detach(), h.grad.clone(), grads))
        return out

    def assert_identical(self, a, b):
        self.assertTrue(torch.equal(a[0], b[0]), "logits differ")
        self.assertTrue(torch.equal(a[1], b[1]), "hidden-state gradient differs")
        self.assertEqual(set(a[2]), set(b[2]))
        for name in a[2]:
            self.assertTrue(torch.equal(a[2][name], b[2][name]), f"gradient of {name} differs")

    def test_identical_to_team5_head_in_eval(self):
        ref, copy = self.heads()
        self.assert_identical(*self.run_both(ref, copy, training=False))

    def test_identical_to_team5_head_in_training_with_dropout(self):
        ref, copy = self.heads()
        self.assertGreater(ref.tok_dropout, 0)
        self.assert_identical(*self.run_both(ref, copy, training=True))

    def test_tok_dropout_passes_through_the_unit_head(self):
        # model.py passes model.kas_tok_dropout (design task 4) to the head class; the unit-arm subclass must accept
        # it and keep Team 5's default when it is absent.
        from week2.kas_v2 import KASCodec

        g = torch.Generator().manual_seed(0)
        lengths = torch.randint(1, 33, (40,), generator=g)
        rows = torch.randint(0, 256, (40, 32), generator=g, dtype=torch.int64).to(torch.uint8)
        rows[torch.arange(32)[None, :] >= lengths[:, None]] = 0
        head_class = make_head_class(np.ones(40, dtype=np.float32))
        self.assertEqual(head_class(rows, lengths, 16, KASCodec(), tok_dropout=0.1).tok_dropout, 0.1)
        self.assertEqual(head_class(rows, lengths, 16, KASCodec()).tok_dropout, 0.05)


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "public_text.py reads parquet; needs pyarrow")
class PublicTextTests(unittest.TestCase):
    """public_text.convert: the builder's train/ parquet becomes the trainer's JSONL, held-out documents removed."""

    def test_convert_drops_heldout_documents_and_keeps_order(self):
        import hashlib
        import unicodedata

        import pyarrow as pa
        import pyarrow.parquet as pq
        from units import public_text

        cafe = unicodedata.normalize("NFC", "caf\u00e9 au lait")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            heldout = root / "heldout.jsonl"
            heldout.write_text(
                "".join(json.dumps({"id": f"h{i}", "text": t}) + "\n" for i, t in enumerate([cafe, "held twice"])),
                encoding="utf8",
            )
            packs = {
                "en-x": [("a" * 64, "first doc"), ("b" * 64, "held twice"), ("c" * 64, "second doc")],
                "ind-hi-fw2": [("d" * 64, unicodedata.normalize("NFD", cafe)), ("e" * 64, "\u0928\u092e\u0938\u094d\u0924\u0947")],
            }
            for pack, rows in packs.items():
                path = root / "work" / "train" / pack / "part-00000.parquet"
                path.parent.mkdir(parents=True)
                pq.write_table(pa.table({"doc_id": [d for d, _ in rows], "text": [t for _, t in rows]}), path)
            out = root / "train.jsonl"
            record = public_text.convert(root / "work", out, heldout)
            docs = [json.loads(line) for line in out.read_text(encoding="utf8").splitlines()]

        self.assertEqual([d["text"] for d in docs], ["first doc", "second doc", "\u0928\u092e\u0938\u094d\u0924\u0947"])
        self.assertEqual([d["id"] for d in docs], ["en-x-" + "a" * 16, "en-x-" + "c" * 16, "ind-hi-fw2-" + "e" * 16])
        self.assertEqual(record["dropped_heldout_v1_matches"], 2)  # the exact copy and the NFD spelling of the NFC doc
        self.assertEqual(record["docs"], 3)
        self.assertEqual(record["text_bytes"], sum(len(d["text"].encode("utf8")) for d in docs))
        self.assertEqual(record["packs"]["en-x"], {"docs": 2, "bytes": len("first doc") + len("second doc")})
        expected = hashlib.sha256(
            "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs).encode("utf8")
        ).hexdigest()
        self.assertEqual(record["sha256"], expected)


class ScreenSlicesTests(unittest.TestCase):
    """screen_slices.table: per-slice A1 - A0 at each evaluation point, from two metrics.jsonl files."""

    @staticmethod
    def write(path, points, size=1000):
        rows = [{"step": 0, "val/bpb": 9.0, "val/encoded_utf8_bytes": size}]
        for step, (total, hi, toks) in points:
            rows.append({"step": step, "perf/step_ms": 1.0})
            rows.append({
                "step": step, "val/bpb": total, "val/encoded_utf8_bytes": size, "val/scored_tokens": toks,
                "val/slices/hi/bpb": hi, "val/slices/hi/utf8_bytes": size, "val/slices/hi/scored_tokens": toks,
            })
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    def test_table(self):
        from units import screen_slices

        with tempfile.TemporaryDirectory() as tmp:
            a0, a1 = Path(tmp) / "a0.jsonl", Path(tmp) / "a1.jsonl"
            self.write(a0, [(10, (1.50, 1.00, 300)), (20, (1.40, 0.90, 300))])
            self.write(a1, [(8, (1.51, 0.98, 200)), (16, (1.45, 0.92, 200))])
            lines = screen_slices.table(a0, a1).splitlines()
            self.write(a1, [(8, (1.51, 0.98, 200))], size=999)
            with self.assertRaises(SystemExit):
                screen_slices.table(a0, a1)
        self.assertIn("A1-A0 20M", lines[0])
        self.assertEqual(lines[2], "| all | 1,000 | 1.5000 | 1.5100 | +0.0100 | 1.4000 | 1.4500 | +0.0500 | 1.50 |")
        self.assertEqual(lines[3], "| hi | 1,000 | 1.0000 | 0.9800 | -0.0200 | 0.9000 | 0.9200 | +0.0200 | 1.50 |")


if __name__ == "__main__":
    unittest.main()
