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

    def test_v7_a_changed_source_hash_is_read_again_in_the_same_process_without_clearing_any_cache(self):
        os.environ["FOOTER_PLAN_CACHE"] = str(self.root / "plans.json")
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        n = len(self.calls)
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)      # same sources: no call
        self.assertEqual(len(self.calls), n)
        self.write_rows([("pk", f"d/f{i}.parquet", 1000, f"CHANGED{i}", f"https://example.test/f{i}.parquet", "shared") for i in range(4)])
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)      # same url, bytes and policy; only the hash changed
        self.assertEqual(len(self.calls), n + 4)

    def test_v7_a_malformed_cached_plan_is_not_used(self):
        os.environ["FOOTER_PLAN_CACHE"] = str(self.root / "plans.json")
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        data = json.loads((self.root / "plans.json").read_text())
        for k in data:
            data[k] = [[5, 2, 100, 10]]                                  # last before first
        (self.root / "plans.json").write_text(json.dumps(data))
        sv._SHARED_PLANS.clear()
        sv._DISK.clear()
        n = len(self.calls)
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        self.assertEqual(len(self.calls), n + 4)

    def _prime(self):
        os.environ["FOOTER_PLAN_CACHE"] = str(self.root / "plans.json")
        good = sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        return good, len(self.calls)

    def _mutate_cache(self, fn, redigest=True):
        data = json.loads((self.root / "plans.json").read_text())
        for k, env in data.items():
            fn(env)
            if redigest:
                body = {x: env[x] for x in ("v", "ranges", "groups", "rows", "bytes")}
                env["digest"] = sv.hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        (self.root / "plans.json").write_text(json.dumps(data))
        sv._SHARED_PLANS.clear()
        sv._DISK.clear()

    def test_v8_pf001_every_incomplete_or_malformed_cached_plan_is_read_again_and_the_queue_is_complete(self):
        good, n = self._prime()
        cases = {
            "first range shifted to group 2": lambda e: e["ranges"].__setitem__(0, [2, 2, 100, 10]),
            "tail truncated": lambda e: e["ranges"].pop(),
            "a gap": lambda e: e["ranges"][1].__setitem__(0, 4),
            "an overlap": lambda e: e["ranges"][1].__setitem__(0, 2),
            "a fractional field": lambda e: e["ranges"][0].__setitem__(2, 300.5),
            "a string field": lambda e: e["ranges"][0].__setitem__(3, "30"),
            "a bool field": lambda e: e["ranges"][0].__setitem__(1, True),
            "rows no longer add up": lambda e: e.__setitem__("rows", e["rows"] + 1),
        }
        for name, fn in cases.items():
            for redigest in (True, False):
                os.environ["FOOTER_PLAN_CACHE"] = str(self.root / "plans.json")
                (self.root / "plans.json").unlink(missing_ok=True)
                sv._SHARED_PLANS.clear()
                sv._DISK.clear()
                sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
                self._mutate_cache(fn, redigest)
                before = len(self.calls)
                again = sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
                self.assertEqual(len(self.calls), before + 4, f"{name} (redigest={redigest}) was used from the cache")
                self.assertEqual(again, good, f"{name}: the numbering differs from an uncached read")

    def test_v8_pf001_a_legacy_list_entry_is_read_once_and_rewritten_as_an_envelope(self):
        os.environ["FOOTER_PLAN_CACHE"] = str(self.root / "plans.json")
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        data = json.loads((self.root / "plans.json").read_text())
        (self.root / "plans.json").write_text(json.dumps({k: v["ranges"] for k, v in data.items()}))      # the old list form
        sv._SHARED_PLANS.clear()
        sv._DISK.clear()
        before = len(self.calls)
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        self.assertEqual(len(self.calls), before + 4)
        sv._SHARED_PLANS.clear()
        sv._DISK.clear()
        sv.canonical_places(self.root, {"pk"}, split_bytes=300, footers=self.footers)
        self.assertEqual(len(self.calls), before + 4, "the rewritten envelope was not reused")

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
