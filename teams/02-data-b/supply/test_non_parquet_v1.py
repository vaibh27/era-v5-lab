"""Tests for non_parquet_v1.py (no network: the Hub and the index are stubs)."""
import csv
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import non_parquet_v1 as np1  # noqa: E402
import source_list_v1 as sl  # noqa: E402


def src(pack, hub="o/d", paths="data", **kw):
    return dict(dict(lane="code", pack_id=pack, status="s", hub_id=hub, worker="shared", paths=paths, select="",
                     files=""), **kw)


def frow(pack, path, n):
    return dict(lane="code", pack_id=pack, hub_id="o/d", revision="r", path=path, bytes=str(n), sha256="", url="")


class Ending(unittest.TestCase):
    def test_endings(self):
        self.assertEqual(np1.ending("a/b/train-0.parquet"), ".parquet")
        self.assertEqual(np1.ending("hin_Deva/8_1.jsonl.zst"), ".jsonl.zst")
        self.assertEqual(np1.ending("data/v2/train-00017-of-00020.json.gz"), ".json.gz")
        self.assertEqual(np1.ending("data/hi-1.txt"), ".txt")
        self.assertEqual(np1.ending("x/shard.tar"), ".tar")
        self.assertEqual(np1.ending("x/README"), "(none)")


class Build(unittest.TestCase):
    def test_parquet_only_is_left_out_and_others_kept_with_largest(self):
        rows = np1.build([src("p"), src("j")],
                         [frow("p", "a.parquet", 5), frow("j", "a.jsonl", 7), frow("j", "b.jsonl", 9)])
        self.assertEqual([r["pack_id"] for r in rows], ["j"])
        r = rows[0]
        self.assertEqual((r["formats"], r["files"], r["bytes"], r["largest_bytes"], r["largest_path"]),
                         (".jsonl 2", 2, 16, 9, "b.jsonl"))

    def test_mixed_formats_are_counted(self):
        rows = np1.build([src("m")], [frow("m", "a.parquet", 1), frow("m", "b.jsonl.zst", 3)])
        self.assertEqual(rows[0]["formats"], ".jsonl.zst 1; .parquet 1")

    def test_left_out_files_make_a_parquet_source_a_row(self):
        rows = np1.build([src("p")], [frow("p", "a.parquet", 5)], skipped={"p": [("x/s.tar", 50)]})
        self.assertEqual(len(rows), 1)
        self.assertIn("1 files the source list leaves out", rows[0]["note"])
        self.assertIn("x/s.tar (50 bytes)", rows[0]["note"])

    def test_index_source_takes_formats_from_its_index_and_select(self):
        idx = gzip.compress(b"k/kind=actual/a.jsonl.zstd\nk/kind=actual/b.jsonl.zstd\nk/kind=synthetic/c.jsonl.zstd\n")
        rows = np1.build([src("cc", hub="data.example.org/x", paths="i.paths.gz", select="/kind=actual/")], [],
                         index={"cc": idx})
        self.assertEqual((rows[0]["formats"], rows[0]["files"], rows[0]["largest_gb"]), (".jsonl.zstd 2", 2, ""))
        self.assertIn("largest file not read", rows[0]["note"])

    def test_no_rows_and_no_index_is_said(self):
        rows = np1.build([src("z")], [])
        self.assertEqual(rows[0]["formats"], "unknown")


class Skipped(unittest.TestCase):
    def test_lists_non_data_files_without_repo_files(self):
        tree = [{"type": "file", "path": "data/a.parquet", "size": 1},
                {"type": "file", "path": "data/b.tar", "size": 2},
                {"type": "file", "path": "data/README.md", "size": 3},
                {"type": "directory", "path": "data/sub", "size": 0}]
        self.assertEqual(np1.skipped_files("o/d", "r", "data", get=lambda u: (tree, "")), [("data/b.tar", 2)])

    def test_one_file_path_has_nothing_left_out(self):
        self.assertEqual(np1.skipped_files("o/d", "r", "data/hi-1.txt", get=None), [])


class Main(unittest.TestCase):
    def test_main_writes_the_csv(self):
        with tempfile.TemporaryDirectory() as d:
            sl.write_csv(Path(d) / "source_list_v1.csv", [src("j"), src("p")], list(src("j")))
            sl.write_csv(Path(d) / "source_list_v1_files_code.csv", [frow("j", "a.jsonl", 7), frow("p", "a.parquet", 1)],
                         sl.FILE_FIELDS)
            out = Path(d) / "out.csv"
            np1.main(["--supply", d, "--out", str(out)])
            with open(out, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["pack_id"] for r in rows], ["j"])
            self.assertEqual(rows[0]["largest_bytes"], "7")


if __name__ == "__main__":
    unittest.main()
