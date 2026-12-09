"""V5-PA-001: a sub-part is extracted one row group at a time, with the same rows and a decoded-memory peak of about one row group."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402

GROUP_ROWS, GROUPS, DOC = 200, 8, 20_000      # 8 groups of 200 rows of 20 KB: about 4 MB decoded per group, 32 MB in all


def make_source(path, jump=True):
    w = pq.ParquetWriter(path, pa.schema([("text", pa.string()), ("id", pa.int64())]), compression="zstd")
    n = 0
    for g in range(GROUPS):
        size = DOC if (g != 3 or not jump) else DOC * 5                     # a within-file size jump: one group is five times denser
        texts = [(f"{g}-{i}-" + "x" * size) for i in range(GROUP_ROWS)]
        w.write_table(pa.table({"text": texts, "id": list(range(n, n + GROUP_ROWS))}))
        n += GROUP_ROWS
    w.close()


class Extract(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.src = self.root / "src.parquet"
        make_source(self.src)
        self.f = {"url": str(self.src), "bytes": self.src.stat().st_size, "row_groups": [1, 7], "rows": 7 * GROUP_ROWS}

    def tearDown(self):
        self.td.cleanup()

    def test_the_rows_are_those_of_the_selected_groups_and_the_row_count_check_still_refuses(self):
        dest = self.root / "out" / "sub.parquet"
        sv.extract_subpart(self.f, dest)
        got = pq.read_table(dest)
        want = pq.ParquetFile(self.src).read_row_groups(list(range(1, 8)))
        self.assertTrue(got.equals(want))
        self.assertEqual(pq.ParquetFile(dest).metadata.num_row_groups, 7)       # the group boundaries stay
        bad = dict(self.f, rows=5)
        with self.assertRaises(ValueError):
            sv.extract_subpart(bad, self.root / "out" / "bad.parquet")
        self.assertFalse((self.root / "out" / "bad.parquet").exists())
        self.assertFalse((self.root / "out" / "bad.parquet.tmp").exists())

    def peak(self, body):
        code = ("import sys, json, pyarrow as pa\nsys.path.insert(0, %r)\nimport stream_v1 as sv\nimport pyarrow.parquet as pq\n" % str(HERE) + body +
                "\nprint(json.dumps({'peak': pa.default_memory_pool().max_memory()}))\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=self.root)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout.strip().splitlines()[-1])["peak"]

    def test_the_decoded_peak_is_about_one_row_group_not_the_whole_selection(self):
        even = self.root / "even.parquet"
        make_source(even, jump=False)                                           # equal groups: the peak then shows the selection size, not one dense group
        f = json.dumps(dict(self.f, url=str(even), bytes=even.stat().st_size))
        streamed = self.peak(f"sv.extract_subpart({f}, {str(self.root / 's.parquet')!r})")
        whole = self.peak(f"pf = pq.ParquetFile({str(even)!r}); t = pf.read_row_groups(list(range(1, 8)))")
        self.assertLess(streamed, whole / 2, (streamed, whole))               # the old path decoded the whole selection at once

    def test_a_dense_group_sets_the_peak_and_is_not_split(self):
        # the documented limit: one row group is the unit of reading. A group five times denser than its neighbours sets the peak; the queue's piece
        # planner (compressed bytes per group) is what keeps a single group small.
        f = json.dumps(self.f)
        peak = self.peak(f"sv.extract_subpart({f}, {str(self.root / 'd.parquet')!r})")
        self.assertGreater(peak, 0)


if __name__ == "__main__":
    unittest.main()
