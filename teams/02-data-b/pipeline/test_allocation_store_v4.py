"""V4-PK-009: a pack's allocation identity is bound to the output store before any claim or stage."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "registry"))
import stream_v1 as sv  # noqa: E402
import test_queue_admission_v3 as qt  # noqa: E402

SCRIPT = ("from pathlib import Path; import sys,json; p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True); "
          "(p/'fixture.json').write_text(json.dumps({'fixture':sys.argv[2]})); f=open(sys.argv[3],'a'); f.write(sys.argv[2]+'\\n'); f.close()")


class AllocationStore(qt.Fixture):
    N = 3

    def run_queue(self, q, store, staged, work, legacy=False):
        adm = sv.load_admission(str(q) + ".admission.json")
        if legacy:   # an older admission-v2 record: every older field, no per_pack map
            adm = dict(adm, allocation={k: v for k, v in adm["allocation"].items() if k != "per_pack"})
        stages = [{"name": "fixture", "cmd": [sys.executable, "-B", "-c", SCRIPT, "{out}", "{part}", str(staged)]}]
        return sv.run(q, sv.LocalStore(store), stages, work, worker_class="shared", upload=["*.json"],
                      record=lambda out: {"pins": {}, "counts": {"tokens": 1}}, admission=adm, pilot_ledger=self.ledger,
                      idle_shutdown=0, poll=0, log=lambda m: None)

    def test_a_second_split_policy_on_the_same_store_is_refused_before_any_stage(self):
        store = self.tmp / "s" / "corpus" / "shared"
        staged = self.tmp / "staged.txt"
        q1, q2 = self.tmp / "a" / "q.jsonl", self.tmp / "b" / "q.jsonl"
        self.assertEqual(self.make(q1, packs=("ind-hi-fw2",))[0], 0)
        self.assertEqual(self.make(q2, packs=("ind-hi-fw2",), extra=["--piece-bytes", "20"])[0], 0)
        self.assertGreater(len(sv.read_queue(q2)), len(sv.read_queue(q1)))       # the pieces are other part ids
        self.run_queue(q1, store, staged, self.tmp / "w1")
        before = len(staged.read_text().splitlines())
        self.assertEqual(before, self.N)
        with self.assertRaises(sv.StoreAllocationRefused) as cm:
            self.run_queue(q2, store, staged, self.tmp / "w2")
        self.assertIn("piece_bytes", str(cm.exception))
        self.assertEqual(len(staged.read_text().splitlines()), before)           # no stage started, no claim written
        self.assertFalse((store / "claims").exists() and any((store / "claims").glob("*--pc*")))

    def test_v5_pk002_a_legacy_queue_without_the_per_pack_map_is_refused_before_any_claim_or_stage(self):
        staged = self.tmp / "staged.txt"
        q1, q2 = self.tmp / "a" / "q.jsonl", self.tmp / "b" / "q.jsonl"
        self.assertEqual(self.make(q1, packs=("ind-hi-fw2",))[0], 0)
        self.assertEqual(self.make(q2, packs=("ind-hi-fw2",), extra=["--piece-bytes", "20"])[0], 0)
        empty = self.tmp / "e" / "corpus" / "shared"
        with self.assertRaises(sv.StoreAllocationRefused) as cm:       # an empty store
            self.run_queue(q1, empty, staged, self.tmp / "w1", legacy=True)
        self.assertIn("per-pack allocation", str(cm.exception))
        self.assertFalse(staged.exists())
        self.assertFalse((empty / "claims").exists() and any((empty / "claims").iterdir()))
        fenced = self.tmp / "f" / "corpus" / "shared"                  # a store already fenced to another policy
        self.run_queue(q2, fenced, staged, self.tmp / "w2")
        before = len(staged.read_text().splitlines())
        with self.assertRaises(sv.StoreAllocationRefused):
            self.run_queue(q1, fenced, staged, self.tmp / "w3", legacy=True)
        self.assertEqual(len(staged.read_text().splitlines()), before)

    def test_a_different_policy_in_a_new_store_is_fine(self):
        staged = self.tmp / "staged.txt"
        q2 = self.tmp / "b" / "q.jsonl"
        self.assertEqual(self.make(q2, packs=("ind-hi-fw2",), extra=["--piece-bytes", "20"])[0], 0)
        self.run_queue(q2, self.tmp / "new" / "corpus" / "shared", staged, self.tmp / "w3")
        self.assertGreater(len(staged.read_text().splitlines()), self.N)

    def test_disjoint_queues_of_the_same_policy_share_the_store_and_the_ranges(self):
        store = self.tmp / "s" / "corpus" / "shared"
        staged = self.tmp / "staged.txt"
        q1, q2 = self.tmp / "a" / "q.jsonl", self.tmp / "b" / "q.jsonl"
        rows = [r for r in self.rows if r["pack_id"] == "ind-hi-fw2"]
        self.assertEqual(self.make(q1, rows=rows[:2], packs=("ind-hi-fw2",))[0], 0)
        self.assertEqual(self.make(q2, rows=rows[2:], packs=("ind-hi-fw2",))[0], 0)
        self.run_queue(q1, store, staged, self.tmp / "w1")
        self.run_queue(q2, store, staged, self.tmp / "w2")                         # the same allocation record: accepted
        self.assertEqual(len(staged.read_text().splitlines()), 3)
        a, b = sv.read_queue(q1), sv.read_queue(q2)
        self.assertEqual(len({p["first_shard"] for p in a + b}), 3)                # three distinct canonical ranges

    def test_a_store_from_before_the_fence_with_finished_parts_and_no_record_is_refused_unless_adopted(self):
        store = self.tmp / "s" / "corpus" / "shared"
        staged = self.tmp / "staged.txt"
        q1 = self.tmp / "a" / "q.jsonl"
        self.assertEqual(self.make(q1, packs=("ind-hi-fw2",))[0], 0)
        (store / "done").mkdir(parents=True)
        (store / "done" / "ind-hi-fw2--ind-hi-fw2__f0.txt.json").write_text("{}")          # a part finished before the record existed
        with self.assertRaises(sv.StoreAllocationRefused) as cm:
            self.run_queue(q1, store, staged, self.tmp / "w1")
        self.assertIn("--adopt-allocation", str(cm.exception))
        self.assertFalse(staged.exists())                                                  # no stage started
        self.assertFalse((store / "allocation").exists())                                  # and no record was written by the refused run
        adm = sv.load_admission(str(q1) + ".admission.json")
        sv.bind_allocation_namespace(sv.LocalStore(store), adm, adopt=True)                # explicit adoption writes the record
        self.assertTrue((store / "allocation" / "ind-hi-fw2.json").exists())
        sv.bind_allocation_namespace(sv.LocalStore(store), adm)                            # and then the same identity passes

    def test_an_empty_store_gets_its_record_without_the_flag(self):
        store = self.tmp / "s2" / "corpus" / "shared"
        q1 = self.tmp / "a" / "q.jsonl"
        self.assertEqual(self.make(q1, packs=("ind-hi-fw2",))[0], 0)
        sv.bind_allocation_namespace(sv.LocalStore(store), sv.load_admission(str(q1) + ".admission.json"))
        self.assertTrue((store / "allocation" / "ind-hi-fw2.json").exists())

    def test_the_identity_is_per_pack_and_independent_of_the_other_packs(self):
        a = sv.allocation_identity({"x--f0.txt": (0, 2), "x--f1.txt": (1, 2), "y--f0.txt": (0, 1)}, ["x", "y"], 0, 0)
        b = sv.allocation_identity({"x--f0.txt": (0, 2), "x--f1.txt": (1, 2)}, ["x"], 0, 0)
        self.assertEqual(a["per_pack"]["x"], b["per_pack"]["x"])
        self.assertNotEqual(a["catalog_sha256"], b["catalog_sha256"])


if __name__ == "__main__":
    unittest.main()
