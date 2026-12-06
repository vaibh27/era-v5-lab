#!/usr/bin/env python3
"""test_hub_to_part_v1.py - CPU tests of hub_to_part_v1.py on a tiny Hub-shaped file (no network). Run from this folder:
    python3 test_hub_to_part_v1.py
"""
import hashlib
import io
import json
import contextlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hub_to_part_v1 as hp  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

PART = "ind-sa-fw2--data__san_Deva__train__000_00000.parquet"
ZWJ, ZWNJ = chr(0x200D), chr(0x200C)
TEXTS = ["रामः वनं गच्छति", f"क्{ZWJ}ष and क्{ZWNJ}ष", "रामः वनं गच्छति"]  # a ZWJ, a ZWNJ, a repeated text


class HubToPart(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "raw").mkdir()
        pq.write_table(pa.table({"text": TEXTS, "id": ["a", "b", "c"], "url": ["u1", None, "u3"],
                                 "language_score": [0.9, 0.8, 0.7]}), self.tmp / "raw" / "000_00000.parquet")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_the_part_has_the_week1_columns_and_the_text_byte_for_byte(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(hp.main(["--part", PART, "--hub-id", "HuggingFaceFW/fineweb-2", "--in", str(self.tmp / "raw"),
                                      "--out", str(self.tmp / "out")]), 0)
        claim = json.loads((self.tmp / "out" / "claim.json").read_text())
        part = self.tmp / "out" / "train" / "ind-sa-fw2" / "part-000_00000.parquet"
        self.assertEqual(claim, {"schema": "part-claim-v1", "part": "train/ind-sa-fw2/part-000_00000.parquet",
                                 "sha256": hashlib.sha256(part.read_bytes()).hexdigest(), "bytes": part.stat().st_size,
                                 "rows": 3})
        t = pq.read_table(part)
        self.assertEqual(t.column_names, hp.COLUMNS)
        rows = t.to_pylist()
        self.assertEqual([r["text"] for r in rows], TEXTS)  # same order, joiners kept, nothing dropped
        self.assertEqual(rows[0]["doc_id"], hashlib.sha256(TEXTS[0].encode()).hexdigest()[:16])
        self.assertEqual(rows[0]["doc_id"], rows[2]["doc_id"])  # the same text: dedup's job, not this stage's
        self.assertEqual({(r["pack_id"], r["source"], r["lang_label"]) for r in rows},
                         {("ind-sa-fw2", "HuggingFaceFW/fineweb-2 | san_Deva", "san_Deva")})
        self.assertEqual([r["url"] for r in rows], ["u1", None, "u3"])
        self.assertEqual(json.loads(rows[1]["meta"]), {"id": "b", "url": None, "language_score": 0.8,
                                                       "_part": "data/san_Deva/train/000_00000.parquet"})

    def test_a_test_folder_is_heldout_and_a_bad_part_id_or_a_row_without_text_stops_it(self):
        shutil.copy(self.tmp / "raw" / "000_00000.parquet", self.tmp / "raw" / "000_00001.parquet")
        c = hp.convert("p--data__x_Latn__test__000_00001.parquet", "h", self.tmp / "raw", self.tmp / "o1")
        self.assertEqual(c["part"], "heldout/p/part-000_00001.parquet")
        for bad in ("ind-sa-fw2", "p--san_Deva__train__000_00000.parquet", "p--data__x__dev__000_00000.parquet"):
            with self.assertRaisesRegex(ValueError, "expected <pack>--data__", msg=bad):
                hp.convert(bad, "h", self.tmp / "raw", self.tmp / "o2")
        pq.write_table(pa.table({"text": ["a", None], "url": ["u", "v"]}), self.tmp / "raw" / "000_00000.parquet")
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(hp, "BATCH_ROWS", 1):  # row 0 written, row 1 stops
            self.assertEqual(hp.main(["--part", PART, "--hub-id", "h", "--in", str(self.tmp / "raw"),
                                      "--out", str(self.tmp / "o3")]), 1)
        self.assertIn("row 1 has no text", err.getvalue())
        self.assertFalse((self.tmp / "o3" / "claim.json").exists())
        self.assertEqual(list((self.tmp / "o3").rglob("*.parquet")), [])  # no half-written part

    def test_batches_give_the_rows_of_a_whole_file_read(self):
        # 23 rows with Indic text, ZWJ and ZWNJ; batches of 4 rows; row groups of 9 (larger than a batch, as a 400k-row
        # group is larger than 10k) and of 3 (smaller)
        words = [f"క్{ZWNJ}ష", f"क्{ZWJ}ष", "తెలుగు", "संस्कृतम्", "plain"]
        texts = [f"{words[i % 5]} {i}" for i in range(23)]
        src = pa.table({"text": texts, "id": [f"id{i}" for i in range(23)],
                        "url": [None if i % 5 == 0 else f"https://x/{i}" for i in range(23)],
                        "language_score": [i / 23 for i in range(23)], "minhash_cluster_size": list(range(23))})
        for group in (9, 3):
            with self.subTest(row_group=group), mock.patch.object(hp, "BATCH_ROWS", 4):
                pq.write_table(src, self.tmp / "raw" / "000_00000.parquet", row_group_size=group)
                self.assertEqual(pq.ParquetFile(self.tmp / "raw" / "000_00000.parquet").num_row_groups, -(-23 // group))
                out = self.tmp / f"out{group}"
                claim = hp.convert(PART, "HuggingFaceFW/fineweb-2", self.tmp / "raw", out)
                layout = pq.ParquetFile(out / claim["part"]).metadata
                self.assertLessEqual(max(layout.row_group(g).num_rows for g in range(layout.num_row_groups)), 4)
                got = pq.read_table(out / claim["part"])
                self.assertEqual(got.schema, pa.schema([(c, pa.string()) for c in hp.COLUMNS]))
                whole = pq.read_table(self.tmp / "raw" / "000_00000.parquet").to_pylist()
                self.assertEqual(claim["rows"], len(whole))
                self.assertEqual(got.column("text").to_pylist(), [r["text"] for r in whole])  # byte for byte, in order
                self.assertEqual(got.column("doc_id").to_pylist(),
                                 [hashlib.sha256(r["text"].encode()).hexdigest()[:16] for r in whole])
                self.assertEqual(got.column("url").to_pylist(), [r["url"] for r in whole])
                hub_path = "data/san_Deva/train/000_00000.parquet"
                self.assertEqual([json.loads(m) for m in got.column("meta").to_pylist()],
                                 [dict({k: v for k, v in r.items() if k != "text"}, _part=hub_path) for r in whole])
                self.assertEqual(set(zip(*(got.column(c).to_pylist() for c in ("pack_id", "source", "lang_label")))),
                                 {("ind-sa-fw2", "HuggingFaceFW/fineweb-2 | san_Deva", "san_Deva")})


if __name__ == "__main__":
    unittest.main()
