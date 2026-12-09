#!/usr/bin/env python3
"""test_general_to_part_v1.py - CPU tests of general_to_part_v1.py, one small file of each format, shaped like the real rows
(FineWeb-Edu, FineMath, a Kaggle notebook, StackExchange, stack-v3, peS2o). No network. Run from this folder:
    python3 test_general_to_part_v1.py
"""
import contextlib
import gzip
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import general_to_part_v1 as gp  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

EDU = [  # fineweb-edu rows (columns as on the Hub, text shortened)
    {"text": "The Sun is a star.", "id": "<urn:uuid:1>", "dump": "CC-MAIN-2013-20", "url": "http://a.org/1", "language": "en", "score": 3.1},
    {"text": "Fractions: 1/2 + 1/3 = 5/6.", "id": "<urn:uuid:2>", "dump": "CC-MAIN-2013-20", "url": "http://a.org/2", "language": "en", "score": 4.0},
    {"text": "Le soleil est une étoile.", "id": "<urn:uuid:3>", "dump": "CC-MAIN-2013-20", "url": "http://a.org/3", "language": "fr", "score": 3.5},
    {"text": "The Sun is a star.", "id": "<urn:uuid:4>", "dump": "CC-MAIN-2013-20", "url": "http://a.org/4", "language": "en", "score": 3.0},
]
STACK = [  # stack-v3: a repository holds a list of files
    {"repo_id": 7, "repo_path": "o/r", "files": [{"content_id": "c1", "content": "print(1)\n", "file_path": "a.py", "size_bytes": 9},
                                                   {"content_id": "c2", "content": "x = 2\n", "file_path": "b.py", "size_bytes": 6}]},
    {"repo_id": 8, "repo_path": "o/s", "files": [{"content_id": "c3", "content": "x = 2\n", "file_path": "c.py", "size_bytes": 6}]},
]
PES2O = [{"id": "p1", "text": "Abstract. We study X.", "source": "s2orc", "added": "2022"}, {"id": "p2", "text": "Another paper.", "source": "s2ag"}]
KAGGLE = [{"file_id": "k1", "text": "import numpy as np\n"}, {"file_id": "k2", "text": "df.head()\n"}]

COMMIT = {"commit": "1dbeb18b49407a0bcc466390f0c54ec44b80a1a2", "old_file": "release/SuperTMXMerge.bat", "new_file": "release/SuperTMXMerge.bat",
          "old_contents": "@echo off\n\nstart /min java -jar %~dp0SuperTMXMerge.jar %*\n",
          "new_contents": "@echo off\n\nstart /b /wait java -jar %~dp0SuperTMXMerge.jar %*\n",
          "subject": "Improve Windows .bat launcher: waits for close, no console",
          "message": "Improve Windows .bat launcher: waits for close, no console\n", "lang": "Batchfile", "license": "lgpl-2.1",
          "repos": "amake/SuperTMXMerge"}  # a real row of bigcode/commitpackft data/batchfile/data.jsonl


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = gp.main(argv)
    return code, out.getvalue()


class General(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.raw = self.tmp / "raw"
        self.raw.mkdir()
        self.out = self.tmp / "out"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def go(self, part, hub, *extra, split="train", text="text", ident="id", lang="en"):
        code, out = run(["--part", part, "--hub-id", hub, "--split", split, "--text-column", text, "--id-column", ident,
                         "--lang-label", lang, "--in", str(self.raw), "--out", str(self.out), *extra])
        self.assertEqual(code, 0)
        claim = json.loads((self.out / "claim.json").read_text())
        self.assertEqual(json.loads(out), claim)
        part = self.out / claim["part"]
        self.assertEqual(claim["sha256"], hashlib.sha256(part.read_bytes()).hexdigest())
        self.assertEqual(claim["bytes"], part.stat().st_size)
        t = pq.read_table(part)
        self.assertEqual(t.column_names, gp.COLUMNS)
        self.assertEqual(t.num_rows, claim["rows"])
        return claim, t.to_pylist()

    def test_parquet_with_a_filter_and_a_repeated_text(self):
        pq.write_table(pa.Table.from_pylist(EDU), self.raw / "000_00000.parquet")
        claim, rows = self.go("en-fineweb-edu--data__CC-MAIN-2013-20__000_00000.parquet", "HuggingFaceFW/fineweb-edu",
                              "--url-column", "url", "--filter", "language=en")
        self.assertEqual(claim["part"], "train/en-fineweb-edu/part-data__CC-MAIN-2013-20__000_00000.parquet")
        self.assertEqual((claim["source_rows"], claim["filtered_rows"], claim["repeated_rows"], claim["rows"]), (4, 1, 1, 2))
        self.assertEqual([r["text"] for r in rows], [EDU[0]["text"], EDU[1]["text"]])  # the French row out, the later copy out
        self.assertEqual(rows[0]["doc_id"], hashlib.sha256(EDU[0]["text"].encode()).hexdigest()[:16])
        self.assertEqual([r["url"] for r in rows], ["http://a.org/1", "http://a.org/2"])
        self.assertEqual({(r["pack_id"], r["source"], r["lang_label"]) for r in rows},
                         {("en-fineweb-edu", "HuggingFaceFW/fineweb-edu | data/CC-MAIN-2013-20/000_00000.parquet", "en")})
        meta = json.loads(rows[1]["meta"])
        self.assertEqual((meta["_id"], meta["_row"], meta["score"], "text" in meta), ("<urn:uuid:2>", 1, 4.0, False))

    def test_not_equal_filter_and_no_filter(self):
        pq.write_table(pa.Table.from_pylist(EDU), self.raw / "f.parquet")
        claim, rows = self.go("p--d__f.parquet", "h", "--filter", "language!=en")
        self.assertEqual([r["text"] for r in rows], [EDU[2]["text"]])
        self.assertEqual(claim["filtered_rows"], 3)
        claim, rows = self.go("p--d__f.parquet", "h")
        self.assertEqual((claim["filtered_rows"], claim["rows"]), (0, 3))
        self.assertEqual([r["url"] for r in rows], [None, None, None])

    def test_jsonl_and_the_no_id_value(self):
        (self.raw / "k.jsonl").write_bytes(jsonl(KAGGLE) + b"\n")  # a blank line is skipped
        claim, rows = self.go("cadj-notebooks--data__k.jsonl", "o/kaggle", ident="file_id", lang="python")
        self.assertEqual([json.loads(r["meta"])["_id"] for r in rows], ["k1", "k2"])
        claim, rows = self.go("cadj-notebooks--data__k.jsonl", "o/kaggle", ident="-", lang="python")
        self.assertEqual([json.loads(r["meta"])["_id"] for r in rows], [None, None])

    def test_jsonl_zst(self):
        import zstandard
        (self.raw / "hin.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(jsonl([{"text": "नमस्ते", "id": "h1", "u": "http://h/1"}])))
        claim, rows = self.go("ind-hi-hplt--sorted__hin.jsonl.zst", "HPLT/v3", "--url-column", "u", lang="hin_Deva")
        self.assertEqual((rows[0]["text"], rows[0]["url"], rows[0]["lang_label"]), ("नमस्ते", "http://h/1", "hin_Deva"))
        self.assertEqual(claim["part"], "train/ind-hi-hplt/part-sorted__hin.parquet")

    def test_jsonl_gz_and_json_gz(self):
        (self.raw / "a.jsonl.gz").write_bytes(gzip.compress(jsonl(PES2O)))
        (self.raw / "b.json.gz").write_bytes(gzip.compress(jsonl(PES2O)))
        for name in ("a.jsonl.gz", "b.json.gz"):
            claim, rows = self.go(f"sci-pes2o--v2__{name}", "allenai/peS2o", split="heldout", lang="en")
            self.assertEqual([r["text"] for r in rows], [p["text"] for p in PES2O])
            self.assertTrue(claim["part"].startswith("heldout/sci-pes2o/"))
            self.assertEqual(json.loads(rows[0]["meta"])["source"], "s2orc")

    def test_a_list_in_the_text_path_makes_a_document_per_element(self):
        pq.write_table(pa.Table.from_pylist(STACK), self.raw / "s.parquet")
        claim, rows = self.go("code-stack-v3--data__s.parquet", "HuggingFaceCode/stack-v3-train", text="files[].content",
                              ident="files[].content_id", lang="python")
        self.assertEqual((claim["source_rows"], claim["rows"], claim["repeated_rows"]), (2, 2, 1))  # "x = 2" once
        self.assertEqual([r["text"] for r in rows], ["print(1)\n", "x = 2\n"])
        m = json.loads(rows[1]["meta"])
        self.assertEqual((m["_id"], m["repo_id"], m["_element"]["file_path"], "content" in m["_element"]), ("c2", 7, "b.py", False))

    def test_nothing_is_normalised(self):
        text = "a\r\nb‍‌  \ttrailing  \n\n"
        (self.raw / "n.jsonl").write_bytes(jsonl([{"text": text, "id": "1"}]))
        _, rows = self.go("p--d__n.jsonl", "h")
        self.assertEqual(rows[0]["text"], text)

    def test_meta_drop_leaves_a_large_column_out_of_meta(self):
        (self.raw / "h.jsonl").write_bytes(jsonl([{"text": "t1", "id": "1", "xml": "<doc>t1</doc>", "keep": 7}]))
        claim, rows = self.go("p--d__h.jsonl", "h", "--meta-drop", "xml")
        meta = json.loads(rows[0]["meta"])
        self.assertEqual((meta["keep"], "xml" in meta, "text" in meta), (7, False, False))
        self.assertEqual(claim["settings"]["meta_drop"], ["xml"])

    def test_a_file_name_can_send_the_part_to_heldout(self):
        (self.raw / "validation-00000-of-00002.json.gz").write_bytes(gzip.compress(jsonl(PES2O)))
        (self.raw / "train-00000-of-00020.json.gz").write_bytes(gzip.compress(jsonl(PES2O)))
        for name, folder in (("validation-00000-of-00002.json.gz", "heldout"), ("train-00000-of-00020.json.gz", "train")):
            claim, _ = self.go(f"sci-pes2o--data__v2__{name}", "allenai/peS2o", "--heldout-name", "validation")
            self.assertTrue(claim["part"].startswith(f"{folder}/sci-pes2o/"), claim["part"])

    def test_commit_mode_makes_one_document_per_commit_row_and_a_cap_drops_the_long_ones(self):
        long_row = dict(COMMIT, commit="f" * 40, new_contents="x = 1\n" * 20000, subject="Long one", message="Long one\n")
        (self.raw / "data.jsonl").write_bytes(jsonl([COMMIT, long_row, dict(COMMIT, subject="Other", message="Other\n\nBody here.\n", commit="e" * 40)]))
        claim, rows = self.go("cadj-commits--data__batchfile__data.jsonl", "bigcode/commitpackft", "--meta-drop", "old_contents",
                              "--meta-drop", "new_contents", "--max-text-bytes", "65536", text="@commit", ident="commit", lang="code")
        self.assertEqual((claim["source_rows"], claim["rows"], claim["too_long_rows"]), (3, 2, 1))
        self.assertEqual(rows[0]["text"], "Improve Windows .bat launcher: waits for close, no console\n\n"
                         "--- release/SuperTMXMerge.bat -> release/SuperTMXMerge.bat\n@@ -1,3 +1,3 @@\n @echo off\n \n"
                         "-start /min java -jar %~dp0SuperTMXMerge.jar %*\n+start /b /wait java -jar %~dp0SuperTMXMerge.jar %*\n")
        self.assertTrue(rows[1]["text"].startswith("Other\n\nBody here.\n\n--- "))  # the message already starts with the subject
        meta = json.loads(rows[0]["meta"])
        self.assertEqual((meta["_id"], meta["subject"], "old_contents" in meta, "new_contents" in meta), (COMMIT["commit"], COMMIT["subject"], False, False))

    def test_stops_leave_no_part(self):
        pq.write_table(pa.Table.from_pylist(EDU), self.raw / "f.parquet")
        (self.raw / "bad.jsonl").write_bytes(b'{"text": "ok"}\n{"text": 5}\n')
        (self.raw / "arr.jsonl").write_bytes(b'[1, 2]\n')
        (self.raw / "junk.jsonl").write_bytes(b'{"text": "ok"}\nnot json\n')
        (self.raw / "x.csv").write_bytes(b"a")
        base = ["--hub-id", "h", "--split", "train", "--id-column", "-", "--lang-label", "en", "--in", str(self.raw), "--out", str(self.out)]
        for part, text, extra in [("p--d__f.parquet", "nope", []), ("p--d__bad.jsonl", "text", []), ("p--d__arr.jsonl", "text", []),
                                  ("p--d__junk.jsonl", "text", []), ("p--d__x.csv", "text", []), ("p--d__missing.jsonl", "text", []),
                                  ("p--d__f.parquet", "text", ["--filter", "language"]), ("nopackid.parquet", "text", []),
                                  ("p--d__f.parquet", "files[].a[].b", [])]:
            code, _ = run(["--part", part, "--text-column", text, *extra, *base])
            self.assertEqual(code, 1, (part, text))
        self.assertEqual(list(self.out.rglob("*.parquet")), [])  # no half-written part
        self.assertFalse((self.out / "claim.json").exists())

    def test_every_variable_is_required(self):
        for drop in ("--part", "--hub-id", "--split", "--text-column", "--id-column", "--lang-label", "--in", "--out"):
            argv = ["--part", "p--d__f.parquet", "--hub-id", "h", "--split", "train", "--text-column", "text", "--id-column", "id",
                    "--lang-label", "en", "--in", "x", "--out", "y"]
            i = argv.index(drop)
            del argv[i:i + 2]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                gp.main(argv)

    def test_batches_cross_the_batch_size(self):
        old = gp.BATCH_ROWS
        gp.BATCH_ROWS = 3
        try:
            (self.raw / "m.jsonl").write_bytes(jsonl([{"text": f"doc {i}", "id": i} for i in range(8)]))
            claim, rows = self.go("p--d__m.jsonl", "h")
        finally:
            gp.BATCH_ROWS = old
        self.assertEqual([r["text"] for r in rows], [f"doc {i}" for i in range(8)])

    def test_row_group_sub_parts_and_byte_pieces_of_a_big_file(self):
        """LD-003: stream_v1 make-queue --split-bytes / --piece-bytes part ids (--rg<first>-<last>, --pc<NNNNNN>) read the raw files stream_v1 names, with unique doc ids."""
        DIST = [dict(EDU[i], text=f"{EDU[i]['text']} #{i}") for i in range(4)]   # distinct texts: a doc id follows the text
        for k, rows in enumerate((DIST[:2], DIST[2:])):   # one parquet source split into two row-group parts
            pq.write_table(pa.Table.from_pylist(rows), self.raw / f"edu__rg{k:04d}-{k:04d}.parquet")
        c0, r0 = self.go("en-x--d__edu.parquet--rg0000-0000", "h")
        c1, r1 = self.go("en-x--d__edu.parquet--rg0001-0001", "h")
        self.assertEqual([r["text"] for r in r0 + r1], [r["text"] for r in DIST])
        self.assertEqual(len({r["doc_id"] for r in r0 + r1}), 4)
        self.assertNotEqual(c0["part"], c1["part"])
        for k in range(2):   # one jsonl source split into two byte pieces
            (self.raw / f"j__pc{k:06d}.jsonl").write_bytes(jsonl([{"text": f"doc {k}{i}", "id": f"{k}{i}"} for i in range(2)]))
        a, ra = self.go("en-x--d__j.jsonl--pc000000", "h")
        b, rb = self.go("en-x--d__j.jsonl--pc000001", "h")
        self.assertEqual([r["text"] for r in ra + rb], ["doc 00", "doc 01", "doc 10", "doc 11"])
        self.assertEqual(len({r["doc_id"] for r in ra + rb}), 4)
        self.assertNotEqual(a["part"], b["part"])
        (self.raw / "e__pc000000.parquet").write_bytes(b"")
        with self.assertRaises(gp.Stop):   # a byte piece of a parquet file does not exist
            gp.convert("en-x--d__e.parquet--pc000000", "h", self.raw, self.out, split="train", text_column="text", id_column="id", lang_label="en")


if __name__ == "__main__":
    unittest.main()
