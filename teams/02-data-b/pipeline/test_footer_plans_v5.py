"""V5-PF-001: one footer read per distinct source, shared by canonical and selected planning, kept across processes, and invalidated by a changed source or policy."""
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402

FIELDS = ["pack_id", "path", "bytes", "sha256", "url", "worker_class"]


class Plans(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.csv = self.root / "source_list_v1_files.csv"
        self.write_rows([("pk", f"d/f{i}.parquet", 1000, f"sha{i}", f"https://example.test/f{i}.parquet", "shared") for i in range(4)])
        self.calls = []
        self.old_env = os.environ.get("FOOTER_PLAN_CACHE")
        sv._SHARED_PLANS.clear()
        sv._DISK.clear()

    def tearDown(self):
        if self.old_env is None:
            os.environ.pop("FOOTER_PLAN_CACHE", None)
        else:
            os.environ["FOOTER_PLAN_CACHE"] = self.old_env
        sv._SHARED_PLANS.clear()
        sv._DISK.clear()
        self.td.cleanup()

    def write_rows(self, rows):
        with open(self.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(rows)

    def footers(self, url, size):
        self.calls.append(url)
        return [(100, 10)] * 10                  # ten row groups of 100 compressed bytes

    def test_canonical_and_selected_planning_read_each_footer_once(self):
        places = sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        (self.root / "source_list_v1.csv").write_text("pack_id,worker\npk,shared\n")
        sv.queue_from_source_list(self.csv, {"pk"}, sources=self.root / "source_list_v1.csv", split_bytes=300, footers=self.footers, places=places)
        self.assertEqual(len(self.calls), 4, self.calls)               # one lookup per distinct required footer, not 4 + 4 (+ repeats)

    def test_a_second_process_reuses_the_plan_from_the_disk_cache_with_no_footer_call(self):
        os.environ["FOOTER_PLAN_CACHE"] = str(self.root / "plans.json")
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        first = len(self.calls)
        self.assertEqual(first, 4)
        self.assertTrue((self.root / "plans.json").exists())
        sv._SHARED_PLANS.clear()                                          # a new process
        a = sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        self.assertEqual(len(self.calls), first, "no remote calls when a valid plan exists")
        sv._SHARED_PLANS.clear()
        sv._DISK.clear()
        os.environ.pop("FOOTER_PLAN_CACHE")
        b = sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        self.assertEqual(a, b)                                            # the cached plan numbers the parts exactly as a fresh read does

    def test_a_changed_source_hash_or_split_policy_is_read_again(self):
        os.environ["FOOTER_PLAN_CACHE"] = str(self.root / "plans.json")
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        n = len(self.calls)
        sv._SHARED_PLANS.clear()
        sv._DISK.clear()
        sv.canonical_places(self.root, {"pk"}, split_bytes=500, footers=self.footers)      # another policy
        self.assertEqual(len(self.calls), n + 4)
        sv._SHARED_PLANS.clear()
        sv._DISK.clear()
        self.write_rows([("pk", f"d/f{i}.parquet", 1000, f"CHANGED{i}", f"https://example.test/f{i}.parquet", "shared") for i in range(4)])
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)      # another source hash
        self.assertEqual(len(self.calls), n + 8)

    def test_a_corrupt_cache_file_is_ignored(self):
        (self.root / "plans.json").write_text("{not json")
        os.environ["FOOTER_PLAN_CACHE"] = str(self.root / "plans.json")
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        self.assertEqual(len(self.calls), 4)


if __name__ == "__main__":
    unittest.main()


class OneWrite(Plans):
    def test_the_disk_cache_is_written_once_per_planning_call_not_once_per_file(self):
        os.environ["FOOTER_PLAN_CACHE"] = str(self.root / "plans.json")
        writes = []
        real = os.replace
        sv.os.replace = lambda a, b: (writes.append(str(b)), real(a, b))[1]
        try:
            sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        finally:
            sv.os.replace = real
        self.assertEqual(writes.count(str(self.root / "plans.json")), 1, writes)
