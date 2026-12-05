#!/usr/bin/env python3
"""test_count_sidecar_v1.py - tests of count_sidecar_v1.py and cap_shards.py --sidecar-dir on tiny shards.

Standard library unittest; numpy and pyarrow. The tokenizer is a byte-level one with no merges (one id per byte,
EOS 256), written as tokenizer.json by hand. Run from this folder:
    python3 test_count_sidecar_v1.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_sidecar_v1 as cs  # noqa: E402

CS, LID = cs.cap_shards, cs.lang_id
THRESHOLDS = cs.HERE.parent / "romanised" / "codemix_thresholds_v1.json"
NATIVE = "यह एक छोटा वाक्य है और इसमें कुछ शब्द हैं। "
HI = [NATIVE * 5,
      NATIVE * 3 + "Indian Railways Special Train Monthly Ticket",
      "aap kaise ho? sab theek hai. kya haal hai bhai?",
      NATIVE + "aap kaise ho sab theek hai",
      NATIVE + "The minister said that the meeting was useful and that talks with them go on from Monday",
      "ॐ ꣲ १२३ — ṛṣi ṭīkā\n\nनमस्ते"]
BN = ["এটি একটি ছোট বাক্য এবং এতে কিছু শব্দ আছে। " * 3, "তামিল 𑿀 ಕನ್ನಡ x"]


def write_tokenizer(path):
    """Byte-level tokenizer.json: id b is byte b, id 256 the special EOS. Returns its sha256."""
    vocab = {c: b for c, b in CS.byte_map().items()}
    vocab["<eos>"] = 256
    tok = {"model": {"vocab": vocab}, "added_tokens": [{"id": 256, "content": "<eos>", "special": True}]}
    path.write_text(json.dumps(tok), encoding="utf-8")
    return CS.sha256(path)


def write_shard(folder, name, pack, lang, texts, tok_sha):
    docs = [list(t.encode("utf-8")) + [256] for t in texts]
    tokens = np.array([t for d in docs for t in d], dtype="<u4")
    header = np.zeros(CS.HEADER_INTS, dtype="<i4")
    header[:3] = (CS.MAGIC, 2, len(tokens))
    (folder / f"{name}.bin").write_bytes(header.tobytes() + tokens.tobytes())
    np.save(folder / f"{name}.idx.npy", np.cumsum([0] + [len(d) for d in docs]).astype(np.int64))
    pq.write_table(pa.table({"doc_id": [f"{pack}_{i:08d}" for i in range(len(docs))]}), folder / f"{name}.docs.parquet")
    m = {"payload_uri": f"{name}.bin", "index_uri": f"{name}.idx.npy", "sample_metadata_uri": f"{name}.docs.parquet",
         "payload_sha256": CS.sha256(folder / f"{name}.bin"), "index_sha256": CS.sha256(folder / f"{name}.idx.npy"),
         "sample_metadata_sha256": CS.sha256(folder / f"{name}.docs.parquet"), "tokenizer_sha256": tok_sha,
         "token_count": len(tokens), "doc_count": len(docs), "eos_token_id": 256, "pack_id": pack,
         "language": lang, "split": "train", "shard_id": name, "dataset_version": "test"}
    (folder / f"{name}.json").write_text(json.dumps(m), encoding="utf-8")


TOK_DIR = tempfile.TemporaryDirectory()
TOK = Path(TOK_DIR.name) / "tokenizer.json"
write_tokenizer(TOK)


class Letters(unittest.TestCase):
    """letter_columns gives lang_id.py's counts, for every script at once."""

    def test_same_as_lang_id(self):
        cache = {}
        for text in HI + BN + ["", "123 !!", "Ünïcode café"]:
            got = cs.letter_columns(text, cache)
            for script in cs.SCRIPTS:
                own, total = LID.letter_counts(text, script)
                self.assertEqual((got[script], got["letters"]), (own, total), (script, text))
            want_latin = LID.latin_share(text)
            self.assertEqual(round(got["latin_letters"] / got["letters"], 4) if got["letters"] else 0.0, want_latin)

    def test_scripts_do_not_overlap(self):
        cache = {}
        for text in HI + BN:
            got = cs.letter_columns(text, cache)
            self.assertLessEqual(sum(got[s] for s in cs.SCRIPTS) + got["latin_letters"], got["letters"])


class Decode(unittest.TestCase):
    def test_same_text_as_per_document_join(self):
        table = CS.load_vocab(TOK)
        blob, off, lens = cs.byte_blob(table)
        docs = [list(x.encode("utf-8")) + [256] for x in HI + BN + [""]]
        tokens = np.array([t for d in docs for t in d], dtype="<u4")
        starts = np.cumsum([0] + [len(d) for d in docs])
        want = [b"".join(table[i] for i in tokens[a:b - 1].tolist()).decode("utf-8") for a, b in zip(starts, starts[1:])]
        self.assertEqual(cs.decode_shard(tokens, starts, blob, off, lens), want)
        for chunk in (1, 7, 100, 10**9):  # chunks smaller than one document, a few documents, everything
            self.assertEqual(cs.decode_shard(tokens, starts, blob, off, lens, chunk), want, chunk)
        self.assertEqual(want, HI + BN + [""])


class Sidecar(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.tmp.name)
        (d / "shards").mkdir()
        self.tok_sha = write_tokenizer(d / "tokenizer.json")
        write_shard(d / "shards", "ind-hi-x-train-000000", "ind-hi-x", "hi", HI, self.tok_sha)
        write_shard(d / "shards", "ind-bn-y-train-000000", "ind-bn-y", "bn", BN, self.tok_sha)
        write_shard(d / "shards", "en-z-train-000000", "en-z", "en", ["not an Indic pack"], self.tok_sha)
        cs.build(d / "shards", d / "tokenizer.json", self.tok_sha, THRESHOLDS, d / "side")

    def tearDown(self):
        self.tmp.cleanup()

    def cap(self, out, *extra):
        CS.main(["--shards-dir", str(self.d / "shards"), "--tokenizer", str(self.d / "tokenizer.json"),
                 "--tokenizer-sha256", self.tok_sha, "--thresholds", str(THRESHOLDS),
                 "--out-dir", str(self.d / out), *extra])
        return {p.name: p.read_bytes() for p in sorted((self.d / out).iterdir())}

    def test_one_sidecar_per_indic_train_shard_no_text(self):
        names = sorted(p.name for p in (self.d / "side").iterdir())
        self.assertEqual(names, ["ind-bn-y-train-000000.count.parquet", "ind-hi-x-train-000000.count.parquet"])
        t = pq.read_table(self.d / "side" / names[1])
        self.assertEqual(t.num_rows, len(HI))
        self.assertNotIn("text", t.column_names)
        self.assertEqual(t.column("doc_id").to_pylist(), [f"ind-hi-x_{i:08d}" for i in range(len(HI))])
        self.assertEqual(t.column("n_tokens").to_pylist(), [len(x.encode("utf-8")) + 1 for x in HI])

    def test_sidecar_counts_match_cap_shards(self):
        t = pq.read_table(self.d / "side" / "ind-hi-x-train-000000.count.parquet").to_pylist()
        th = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
        th["function_words"] = set(th["english_function_words"].split())
        for r, text in zip(t, HI):
            self.assertEqual(r["script_mix"], CS.classify(text, th)[0])
        self.assertIn("romanised", {r["script_mix"] for r in t})

    def test_cap_outputs_byte_equal_with_sidecar(self):
        before = self.cap("out_text")
        after = self.cap("out_side", "--sidecar-dir", str(self.d / "side"))
        self.assertEqual(sorted(before), ["codemix_share_v1.csv", "romanised_token_share_v3.csv",
                                          "script_mix_labels.csv"])
        self.assertEqual(before, after)

    def test_refuses_stale_or_missing_sidecar(self):
        other = self.d / "th.json"
        th = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
        th["cap"] = th["cap"] + 0.001
        other.write_text(json.dumps(th), encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            CS.main(["--shards-dir", str(self.d / "shards"), "--sidecar-dir", str(self.d / "side"),
                     "--tokenizer-sha256", self.tok_sha, "--thresholds", str(other), "--out-dir", str(self.d / "o")])
        self.assertIn("thresholds_sha256", str(cm.exception))
        (self.d / "side" / "ind-bn-y-train-000000.count.parquet").unlink()
        with self.assertRaises(SystemExit) as cm:
            self.cap("o2", "--sidecar-dir", str(self.d / "side"))
        self.assertIn("no sidecar", str(cm.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
