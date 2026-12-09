#!/usr/bin/env python3
"""test_hub_to_part_v1.py - CPU tests of hub_to_part_v1.py on a tiny Hub-shaped file (no network). Run from this folder:
    python3 test_hub_to_part_v1.py
"""
import hashlib
import io
import json
import contextlib
import shutil
import subprocess
import sys
import tempfile
import time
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
                                 "rows": 3, "hub_id": "HuggingFaceFW/fineweb-2", "revision": None, "source_rows": 3,
                                 "filtered_rows": 0, "repeated_rows": 0,
                                 "settings": {"converter": "hub_to_part_v1", "hub_path": "data/san_Deva/train/000_00000.parquet", "row_groups": None}})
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
                                                       "_row": 1, "_part": "data/san_Deva/train/000_00000.parquet"})

    def test_a_sub_part_reads_its_own_file_and_names_the_part_without_a_dot_before_rg(self):
        shutil.copy(self.tmp / "raw" / "000_00000.parquet", self.tmp / "raw" / "000_00000__rg0003-0007.parquet")
        c = hp.convert(PART + "--rg0003-0007", "HuggingFaceFW/fineweb-2", self.tmp / "raw", self.tmp / "o4")
        self.assertEqual(c["part"], "train/ind-sa-fw2/part-000_00000__rg0003-0007.parquet")   # one dot only: the signature files are named by the file name up to the first dot
        self.assertEqual(c["rows"], 3)
        meta = json.loads(pq.read_table(self.tmp / "o4" / c["part"]).to_pylist()[0]["meta"])
        self.assertEqual((meta["_part"], meta["_row_groups"]), ("data/san_Deva/train/000_00000.parquet", [3, 7]))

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
                                 [dict({k: v for k, v in r.items() if k != "text"}, _row=i, _part=hub_path) for i, r in enumerate(whole)])
                self.assertEqual(set(zip(*(got.column(c).to_pylist() for c in ("pack_id", "source", "lang_label")))),
                                 {("ind-sa-fw2", "HuggingFaceFW/fineweb-2 | san_Deva", "san_Deva")})


    def test_long_rows_get_fewer_rows_per_batch_and_the_same_rows(self):
        # 40 rows of about 20 KB (ZWNJ inside) in one row group, and a cap of 100 KB per batch: far fewer than the
        # 1000-row limit and than the file's 40 rows
        texts = [f"{i:04d} " + f"క్{ZWNJ}ష " * 5000 for i in range(40)]
        src = pa.table({"text": texts, "id": [f"id{i}" for i in range(40)], "url": [f"https://x/{i}" for i in range(40)]})
        raw = self.tmp / "raw" / "000_00000.parquet"
        pq.write_table(src, raw, row_group_size=40)
        meta = pq.ParquetFile(raw).metadata
        with mock.patch.object(hp, "BATCH_ROWS", 1000), mock.patch.object(hp, "BATCH_BYTES", 100_000):
            n = hp.batch_rows_for(meta)
            per_row = meta.row_group(0).total_byte_size / 40
            self.assertEqual(n, int(100_000 // per_row))
            self.assertTrue(1 <= n < 40)
            claim = hp.convert(PART, "HuggingFaceFW/fineweb-2", self.tmp / "raw", self.tmp / "long")
        layout = pq.ParquetFile(self.tmp / "long" / claim["part"]).metadata
        self.assertEqual(layout.num_row_groups, -(-40 // n))  # a row group per batch of n rows
        self.assertLessEqual(max(layout.row_group(g).num_rows for g in range(layout.num_row_groups)), n)
        got = pq.read_table(self.tmp / "long" / claim["part"])
        whole = pq.read_table(raw).to_pylist()
        self.assertEqual(claim["rows"], 40)
        self.assertEqual(got.column("text").to_pylist(), [r["text"] for r in whole])  # byte for byte, in order
        self.assertEqual(got.column("doc_id").to_pylist(),
                         [hashlib.sha256(r["text"].encode()).hexdigest()[:16] for r in whole])
        hub_path = "data/san_Deva/train/000_00000.parquet"
        self.assertEqual([json.loads(m) for m in got.column("meta").to_pylist()],
                         [dict({k: v for k, v in r.items() if k != "text"}, _row=i, _part=hub_path) for i, r in enumerate(whole)])

    def test_short_rows_keep_the_row_limit_and_a_row_is_never_split_below_one(self):
        meta = pq.ParquetFile(self.tmp / "raw" / "000_00000.parquet").metadata  # 3 tiny rows
        self.assertEqual(hp.batch_rows_for(meta), hp.BATCH_ROWS)  # a short-row file is read as before
        with mock.patch.object(hp, "BATCH_BYTES", 1):
            self.assertEqual(hp.batch_rows_for(meta), 1)  # never 0 rows
        empty = self.tmp / "raw" / "empty.parquet"
        pq.write_table(pa.table({"text": pa.array([], pa.string())}), empty)
        self.assertEqual(hp.batch_rows_for(pq.ParquetFile(empty).metadata), hp.BATCH_ROWS)  # no rows, no division

    def test_the_part_is_written_whole_or_not_at_all(self):
        raw = self.tmp / "raw"

        def files(folder):
            return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())

        hp.convert(PART, "h", raw, self.tmp / "ok")
        self.assertEqual(files(self.tmp / "ok"), ["claim.json", "train/ind-sa-fw2/part-000_00000.parquet"])  # no .tmp left
        with mock.patch.object(hp.os, "replace", side_effect=OSError("disk full")):  # fails at the rename
            with self.assertRaises(OSError):
                hp.convert(PART, "h", raw, self.tmp / "rename")
        self.assertEqual(files(self.tmp / "rename"), [])
        real = pq.ParquetWriter.write_table
        calls = []

        def interrupted(writer, *a, **k):  # the second batch is interrupted
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(writer, *a, **k)

        with mock.patch.object(pq.ParquetWriter, "write_table", interrupted), mock.patch.object(hp, "BATCH_ROWS", 1):
            with self.assertRaises(KeyboardInterrupt):
                hp.convert(PART, "h", raw, self.tmp / "intr")
        self.assertEqual(files(self.tmp / "intr"), [])

    @unittest.skipIf(sys.platform == "win32", "SIGKILL")
    def test_a_kill_mid_write_leaves_no_part_under_its_name_and_the_next_run_is_whole(self):
        raw, out, marker = self.tmp / "raw", self.tmp / "killed", self.tmp / "first-batch-written"
        code = (
            "import sys, time\n"
            f"sys.path.insert(0, {str(HERE)!r})\n"
            "import hub_to_part_v1 as hp\n"
            "import pyarrow.parquet as pq\n"
            "real = pq.ParquetWriter.write_table\n"
            "def slow(writer, *a, **k):\n"
            "    real(writer, *a, **k)\n"
            f"    open({str(marker)!r}, 'w').close()\n"
            "    time.sleep(60)\n"
            "pq.ParquetWriter.write_table = slow\n"
            "hp.BATCH_ROWS = 1\n"
            f"hp.convert({PART!r}, 'h', {str(raw)!r}, {str(out)!r})\n")
        proc = subprocess.Popen([sys.executable, "-I", "-c", code])
        try:
            for _ in range(200):
                if marker.exists():
                    break
                time.sleep(0.1)
            self.assertTrue(marker.exists(), "the child never wrote its first batch")
        finally:
            proc.kill()
            proc.wait()
        dest = out / "train" / "ind-sa-fw2" / "part-000_00000.parquet"
        self.assertFalse(dest.exists())  # a part with no footer is never under its own name
        self.assertTrue(dest.with_name(dest.name + ".tmp").exists())
        claim = hp.convert(PART, "h", raw, out)  # the next run overwrites the .tmp
        self.assertEqual(sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()),
                         ["claim.json", "train/ind-sa-fw2/part-000_00000.parquet"])
        self.assertEqual(pq.read_table(out / claim["part"]).column("text").to_pylist(), TEXTS)


if __name__ == "__main__":
    unittest.main()
