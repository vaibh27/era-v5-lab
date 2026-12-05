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
        with contextlib.redirect_stderr(err):
            self.assertEqual(hp.main(["--part", PART, "--hub-id", "h", "--in", str(self.tmp / "raw"),
                                      "--out", str(self.tmp / "o3")]), 1)
        self.assertIn("row 1 has no text", err.getvalue())
        self.assertFalse((self.tmp / "o3" / "claim.json").exists())


if __name__ == "__main__":
    unittest.main()
