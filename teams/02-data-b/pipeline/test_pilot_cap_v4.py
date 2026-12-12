"""V4-PK-001 and V4-PK-002: the pilot token cap is compiled into admission (CORE too) and a cap rejection stops the dataset for good."""
import csv
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "registry"))
import admission  # noqa: E402
import pilot_ledger as pl  # noqa: E402
import stream_v1 as sv  # noqa: E402
import test_queue_admission_v3 as qt  # noqa: E402

SUPPLY = HERE.parent / "supply"
REGISTRY = HERE.parent / "registry" / "source_registry_v1.csv"
CAPS = SUPPLY / "source_list_v1_caps_1t.csv"


class CommittedMetadata(unittest.TestCase):
    """V4-PK-001: the three 50M Nemotron pilots resolve to a 50,000,000-token ceiling, whatever the registry says."""
    def rows(self, pack):
        out = []
        for name in ("source_list_v1_files_code.csv", "source_list_v1_files_math.csv"):
            with open(SUPPLY / name, newline="", encoding="utf-8") as f:
                out += [r for r in csv.DictReader(f) if r["pack_id"] == pack]
        self.assertTrue(out, pack)
        return out

    def test_the_three_nemotron_packs_have_a_50m_ceiling(self):
        for pack in ("code-nemotron-code-v2", "code-nemotron-cc-code", "math-nemotron-cc-math"):
            m = admission.build(str(REGISTRY), str(CAPS), self.rows(pack), pilot_ledger_id="x")
            self.assertEqual(m["packs"][pack]["ceiling_tokens"], 50_000_000, pack)
            self.assertEqual(m["packs"][pack]["pilot_cap_tokens"], 50_000_000, pack)


class _Putting(sv.LocalStore):
    """A LocalStore that records the files put to it (the uploads), to count transfers."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.files = []

    def put_file(self, key, *a, **k):
        self.files.append(key)
        return super().put_file(key, *a, **k)


class _Counter:
    """How often each part's stage ran: one file per part in a folder (a folder, not a file the stage appends to, because a file named on the stage's command line is part of the stage identity)."""
    def __init__(self, d):
        self.d = Path(d)

    def parts(self):
        return sorted(p.name[:-4] for p in self.d.glob("*.ran"))

    def count(self):
        return sum(len(p.read_text().splitlines()) for p in self.d.glob("*.ran"))


class Cap(qt.Fixture):
    N = 5

    def set_caps(self, **pilot_cap):
        with open(self.caps, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "lane_cap_b", "pack_id", "queued", "cap_tokens_b", "pilot_cap_tokens"])
            w.writeheader()
            for p in ("ind-hi-fw2", "ind-gu-fw2"):
                w.writerow(dict(lane=f"l-{p}", lane_cap_b="", pack_id=p, queued="yes", cap_tokens_b="1", pilot_cap_tokens=pilot_cap.get(p, "")))

    def test_core_with_a_pilot_cap_gets_a_ceiling_and_pilot_with_a_smaller_cap_takes_it(self):
        self.set_caps(**{"ind-hi-fw2": "10", "ind-gu-fw2": "10"})   # registry: CORE none, PILOT 1000
        m = admission.build(str(self.reg), str(self.caps), self.rows, pilot_ledger_id="x")
        self.assertEqual(m["packs"]["ind-hi-fw2"]["ceiling_tokens"], 10)       # CORE sampled as a pilot
        self.assertEqual(m["packs"]["ind-gu-fw2"]["ceiling_tokens"], 10)       # the smaller of 1000 and 10
        self.set_caps(**{"ind-gu-fw2": "5000"})
        m = admission.build(str(self.reg), str(self.caps), self.rows, pilot_ledger_id="x")
        self.assertIsNone(m["packs"]["ind-hi-fw2"]["ceiling_tokens"])          # no cap: nothing changes
        self.assertEqual(m["packs"]["ind-gu-fw2"]["ceiling_tokens"], 1000)     # the registry ceiling is the smaller one
        self.set_caps(**{"ind-gu-fw2": "-3"})
        with self.assertRaises(admission.AdmissionRefused):
            admission.build(str(self.reg), str(self.caps), self.rows, pilot_ledger_id="x")

    def test_a_core_pack_with_a_pilot_cap_needs_the_ledger(self):
        self.set_caps(**{"ind-hi-fw2": "10"})
        with self.assertRaises(admission.AdmissionRefused):
            admission.build(str(self.reg), str(self.caps), [r for r in self.rows if r["pack_id"] == "ind-hi-fw2"])

    def run_loop(self, pack, workdir, staged, store="first"):
        q = self.tmp / "run" / "queue.jsonl"
        if not q.exists():
            rc, so, se = self.make(q, packs=(pack,))
            self.assertEqual(rc, 0, so + se)
        adm = sv.load_admission(str(q) + ".admission.json")
        script = ("from pathlib import Path; import sys,json; p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True); "
                  "(p/'fixture.json').write_text(json.dumps({'fixture':sys.argv[2]})); f=open(sys.argv[3],'a'); f.write(sys.argv[2]+'\\n'); f.close()")
        stages = [{"name": "fixture", "cmd": [sys.executable, "-B", "-c", script, "{out}", "{part}", str(staged)]}]
        logs = []
        counts = sv.run(q, sv.LocalStore(self.tmp / store / "corpus" / "shared"), stages, workdir, worker_class="shared", upload=["*.json"],
                        record=lambda out: {"pins": {}, "counts": {"tokens": 6}}, admission=adm, pilot_ledger=self.ledger,
                        idle_shutdown=0, poll=0, log=logs.append)
        return adm, counts, logs

    def check_stops(self, pack):
        staged = self.tmp / "staged.txt"
        adm, counts, logs = self.run_loop(pack, self.tmp / "work", staged)
        ds = adm["packs"][pack]["dataset_id"]
        executed = len(staged.read_text().splitlines())
        # five parts of 6 tokens, cap 10: the first is kept, the second is refused after its encoding, and then NOTHING else starts
        self.assertEqual(executed, 2, (executed, counts, logs))
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)
        self.assertTrue(pl.exhausted(self.ledger, ds, 10))
        self.assertEqual(pl.stop_reason(self.ledger, ds)["tokens"], 6)
        # a restart (a new worker, the same ledger) starts no encoder at all, and the rejection does not reopen the budget
        adm, counts, logs = self.run_loop(pack, self.tmp / "work2", staged, store="restart")   # a new worker on a new store, the same ledger
        # V5-PK-001: only the part that already owns the charge (f0) may run again, to publish into the new store; no other part starts
        self.assertEqual(len(staged.read_text().splitlines()), 3)
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)
        self.assertTrue(pl.exhausted(self.ledger, ds, 10))
        # only an explicit clear reopens it
        pl.clear_stop(self.ledger, ds)
        self.assertIsNone(pl.stop_reason(self.ledger, ds))

    def test_five_parts_cap_ten_stops_after_the_first_rejection_pilot_pack(self):
        self.set_caps(**{"ind-gu-fw2": "10"})
        self.check_stops("ind-gu-fw2")

    def test_five_parts_cap_ten_stops_after_the_first_rejection_core_pack(self):
        self.set_caps(**{"ind-hi-fw2": "10"})
        self.check_stops("ind-hi-fw2")

    def test_the_ledger_records_the_stop_before_it_raises_and_never_charges_the_rejected_part(self):
        led = self.tmp / "l.json"
        pl.charge_tokens(led, "d", "p0", 6, 10)
        with self.assertRaises(pl.PilotExhausted):
            pl.charge_tokens(led, "d", "p1", 6, 10)
        self.assertEqual(pl.charged_total(led, "d"), 6)
        self.assertTrue(pl.exhausted(led, "d", 10))
        with self.assertRaises(pl.PilotExhausted):                       # a retry of the same rejection stays rejected
            pl.charge_tokens(led, "d", "p1", 6, 10)
        self.assertEqual(pl.charged_total(led, "d"), 6)
        self.assertFalse(pl.exhausted(led, "d", None))                   # no ceiling, no stop


    def test_v5_pk001_a_charged_part_finishes_publication_after_a_failed_upload_without_a_second_charge_or_encoding(self):
        self.set_caps(**{"ind-gu-fw2": "6"})                       # one part of 6 tokens fills the cap exactly
        pack, staged_dir = "ind-gu-fw2", self.tmp / "staged"
        staged_dir.mkdir()
        staged = _Counter(staged_dir)
        q = self.tmp / "run" / "queue.jsonl"
        self.assertEqual(self.make(q, packs=(pack,))[0], 0)
        adm = sv.load_admission(str(q) + ".admission.json")
        ds = adm["packs"][pack]["dataset_id"]
        script = ("from pathlib import Path; import sys,json; p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True); "
                  "(p/'fixture.json').write_text(json.dumps({'fixture':sys.argv[2]})); f=open(sys.argv[3]+'/'+sys.argv[2]+'.ran','a'); f.write('x\\n'); f.close()")
        stages = [{"name": "fixture", "cmd": [sys.executable, "-B", "-c", script, "{out}", "{part}", str(staged_dir)]}]
        store_dir = self.tmp / "s" / "corpus" / "shared"
        fail = {"on": True}

        class Flaky(sv.LocalStore):
            def put_file(self, *a, **k):
                if fail["on"]:
                    raise OSError("injected storage failure")
                return super().put_file(*a, **k)

        def go(store):
            return sv.run(q, store, stages, self.tmp / "work", worker_class="shared", upload=["*.json"],
                          record=lambda out: {"pins": {}, "counts": {"tokens": 6}}, admission=adm, pilot_ledger=self.ledger,
                          idle_shutdown=0, poll=0, log=lambda m: None)
        c1 = go(Flaky(store_dir))
        self.assertEqual(c1["done"], 0)
        first_part = staged.parts()[0]
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)
        self.assertTrue(pl.owns_charge(self.ledger, ds, first_part))
        fail["on"] = False                                          # the storage is healthy again: a restart of the actual worker
        executed_before = staged.count()
        go(sv.LocalStore(store_dir))
        self.assertTrue((store_dir / "done" / f"{first_part}.json").exists(), "the charged part commits")
        self.assertEqual(staged.count(), executed_before, "no second encoding, no other part starts")
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)    # the charge is unchanged
        self.assertTrue(pl.exhausted(self.ledger, ds, 6))        # later parts stay stopped
        self.assertFalse(pl.owns_charge(self.ledger, ds, "another-part"))

    def _failed_publication_then(self, second_script, tamper=False):
        """Run stage script A until the upload fails, then restart with `second_script` (None: the same stage). Returns (counter, ledger dataset, part, store_dir)."""
        self.set_caps(**{"ind-gu-fw2": "6"})
        pack, staged_dir = "ind-gu-fw2", self.tmp / "staged"
        staged_dir.mkdir()
        staged = _Counter(staged_dir)
        q = self.tmp / "run" / "queue.jsonl"
        self.assertEqual(self.make(q, packs=(pack,))[0], 0)
        adm = sv.load_admission(str(q) + ".admission.json")
        ds = adm["packs"][pack]["dataset_id"]

        def script(tag):
            return ("from pathlib import Path; import sys,json; p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True); "
                    f"(p/'fixture.json').write_text(json.dumps({{'fixture':sys.argv[2],'made_by':'{tag}'}})); "
                    "f=open(sys.argv[3]+'/'+sys.argv[2]+'.ran','a'); f.write('x\\n'); f.close()")

        def stages(tag):
            return [{"name": "fixture", "cmd": [sys.executable, "-B", "-c", script(tag), "{out}", "{part}", str(staged_dir)]}]
        store_dir = self.tmp / "s" / "corpus" / "shared"
        fail = {"on": True}

        class Flaky(sv.LocalStore):
            def put_file(self, *a, **k):
                if fail["on"]:
                    raise OSError("injected storage failure")
                return super().put_file(*a, **k)

        def go(store, tag):
            return sv.run(q, store, stages(tag), self.tmp / "work", worker_class="shared", upload=["*.json"],
                          record=lambda out: {"pins": {}, "counts": {"tokens": 6}}, admission=adm, pilot_ledger=self.ledger,
                          idle_shutdown=0, poll=0, log=lambda m: None)
        go(Flaky(store_dir), "A")
        part = staged.parts()[0]
        before = staged.count()
        fail["on"] = False
        if tamper:
            for f in (self.tmp / "work" / part).rglob("fixture.json"):
                f.write_text('{"tampered": true}')
        go(sv.LocalStore(store_dir), second_script or "A")
        return staged, ds, part, store_dir, before

    def _publication_fault(self, pack, cap=None):
        """V8-PK-005: one stage execution per part, a failed publication, a restart. Returns (counts of run 1, counts of run 2, executions, store_dir, part, puts after restart)."""
        self.set_caps(**({pack: cap} if cap else {}))
        staged_dir = self.tmp / "staged"
        staged_dir.mkdir()
        staged = _Counter(staged_dir)
        q = self.tmp / "run" / "queue.jsonl"
        self.assertEqual(self.make(q, packs=(pack,))[0], 0)
        adm = sv.load_admission(str(q) + ".admission.json")
        script = ("from pathlib import Path; import sys,json; p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True); "
                  "(p/'fixture.json').write_text('{}'); f=open(sys.argv[3]+'/'+sys.argv[2]+'.ran','a'); f.write('x\\n'); f.close()")
        stages = [{"name": "fixture", "cmd": [sys.executable, "-B", "-c", script, "{out}", "{part}", str(staged_dir)]}]
        store_dir = self.tmp / "s" / "corpus" / "shared"
        fail = {"on": True}

        class Flaky(_Putting):
            def put_file(self, *a, **k):
                if fail["on"]:
                    raise OSError("injected storage failure")
                return super().put_file(*a, **k)

        def go(store):
            return sv.run(q, store, stages, self.tmp / "work", worker_class="shared", upload=["*.json"],
                          record=lambda out: {"pins": {}, "counts": {"tokens": 6}}, admission=adm, pilot_ledger=self.ledger,
                          idle_shutdown=0, poll=0, log=lambda m: None)
        c1 = go(Flaky(store_dir))
        part = staged.parts()[0]
        self.executions_after_fault = staged.count()
        fail["on"] = False
        second = _Putting(store_dir)
        c2 = go(second)
        return c1, c2, staged, store_dir, part, second.files

    def test_v8_pk005_core_without_a_pilot_ceiling_reuses_its_completed_output_after_a_failed_publication(self):
        core = "ind-hi-fw2"   # CORE, no pilot ceiling
        c1, c2, staged, store_dir, part, puts = self._publication_fault(core)
        self.assertEqual(staged.count(), self.executions_after_fault, "the restart ran no stage again: one execution per part, not one per attempt")
        self.assertEqual(c1.get("stage_executions"), self.executions_after_fault)
        self.assertEqual(c2.get("stage_executions", 0), 0)
        self.assertEqual(c2.get("completed_outputs_reused"), self.executions_after_fault)
        self.assertTrue((store_dir / "done" / f"{part}.json").exists())

    def test_v8_pk005_a_capped_pilot_behaves_the_same(self):
        c1, c2, staged, store_dir, part, puts = self._publication_fault("ind-gu-fw2", cap="6")
        self.assertEqual(staged.count(), self.executions_after_fault)
        self.assertGreaterEqual(c2.get("completed_outputs_reused", 0), 1)

    def test_v8_pk005_a_completed_output_over_the_disk_bound_is_not_retained(self):
        tmp = self.tmp / "big"
        tmp.mkdir()
        (tmp / "x.bin").write_bytes(b"x" * 100)
        self.assertTrue(sv._retain_ok(tmp, limit=100))
        self.assertFalse(sv._retain_ok(tmp, limit=99))

    def test_v6_pk001_the_same_computation_reuses_the_charged_output(self):
        staged, ds, part, store_dir, before = self._failed_publication_then(None)
        self.assertEqual(staged.count(), before)                                        # no second encoding
        self.assertTrue((store_dir / "done" / f"{part}.json").exists())
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)

    def test_v6_pk001_a_changed_stage_never_stamps_its_identity_on_the_old_output(self):
        staged, ds, part, store_dir, before = self._failed_publication_then("B")
        self.assertEqual(staged.count(), before + 1, "stage B must run, not reuse stage A's bytes")
        marker = json.loads((store_dir / "done" / f"{part}.json").read_text())
        key = next(o["key"] for o in marker["outputs"] if o["key"].endswith("fixture.json"))
        self.assertEqual(json.loads((store_dir / key).read_text())["made_by"], "B")      # the published bytes are those of the stage in the receipt
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)                          # the one charge is unchanged

    def test_v6_pk001_output_bytes_that_changed_since_the_charge_are_not_reused(self):
        staged, ds, part, store_dir, before = self._failed_publication_then(None, tamper=True)
        self.assertEqual(staged.count(), before + 1)                                    # the stage ran again
        marker = json.loads((store_dir / "done" / f"{part}.json").read_text())
        key = next(o["key"] for o in marker["outputs"] if o["key"].endswith("fixture.json"))
        self.assertNotIn("tampered", (store_dir / key).read_text())

    def test_v6_pk002_a_failed_completion_publication_keeps_the_verified_output_for_the_retry(self):
        self.set_caps(**{"ind-gu-fw2": "6"})
        pack, staged_dir = "ind-gu-fw2", self.tmp / "staged"
        staged_dir.mkdir()
        staged = _Counter(staged_dir)
        q = self.tmp / "run" / "queue.jsonl"
        self.assertEqual(self.make(q, packs=(pack,))[0], 0)
        adm = sv.load_admission(str(q) + ".admission.json")
        ds = adm["packs"][pack]["dataset_id"]
        script = ("from pathlib import Path; import sys,json; p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True); "
                  "(p/'fixture.json').write_text('{}'); f=open(sys.argv[3]+'/'+sys.argv[2]+'.ran','a'); f.write('x\\n'); f.close()")
        stages = [{"name": "fixture", "cmd": [sys.executable, "-B", "-c", script, "{out}", "{part}", str(staged_dir)]}]
        store_dir = self.tmp / "s" / "corpus" / "shared"
        fail = {"on": True}

        class Flaky(sv.LocalStore):
            def put_json_if_absent(self, key, *a, **k):          # the final metadata write fails: files are uploaded and verified, the done marker is not
                if fail["on"] and key.startswith("done/"):
                    raise OSError("injected metadata failure")
                return super().put_json_if_absent(key, *a, **k)

        def go(store):
            return sv.run(q, store, stages, self.tmp / "work", worker_class="shared", upload=["*.json"],
                          record=lambda out: {"pins": {}, "counts": {"tokens": 6}}, admission=adm, pilot_ledger=self.ledger,
                          idle_shutdown=0, poll=0, log=lambda m: None)
        go(Flaky(store_dir))
        part = staged.parts()[0]
        before = staged.count()
        self.assertTrue(any((self.tmp / "work" / part).rglob("fixture.json")), "the verified output was deleted before the completion was published")
        fail["on"] = False
        counting = _Putting(store_dir)
        go(counting)
        self.assertTrue((store_dir / "done" / f"{part}.json").exists())
        self.assertEqual(staged.count(), before, "the part was encoded again")
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)
        self.assertEqual(counting.files, [], "V7-PK-002: the verified objects were uploaded again")      # the publish-pending record is reused
        marker = json.loads((store_dir / "done" / f"{part}.json").read_text())
        self.assertTrue(all((store_dir / o["key"]).exists() for o in marker["outputs"]))

    def test_v7_pk002_a_pending_record_is_reused_only_for_the_same_identity_and_bytes(self):
        store_dir = self.tmp / "u" / "store"
        store = sv.LocalStore(store_dir)
        out = self.tmp / "u" / "out"
        out.mkdir(parents=True)
        (out / "a.json").write_text('{"a": 1}')
        data = (out / "a.json").read_bytes()
        digest = sv.sha256_file(out / "a.json")
        store.put_file("out/p/att-000/a.json", out / "a.json", digest)
        rec = {"outputs": [{"key": "out/p/att-000/a.json", "bytes": len(data), "sha256": digest}], "attempt_prefix": "att-000",
               "fingerprint": "F", "identity": {"c": 1}}
        got = sv._reuse_published(store, rec, "F", {"c": 1}, out, ["*.json"], [])
        self.assertEqual(got[2], "att-000")
        self.assertIsNone(sv._reuse_published(store, rec, "OTHER", {"c": 1}, out, ["*.json"], []))        # another computation
        self.assertIsNone(sv._reuse_published(store, rec, "F", {"c": 2}, out, ["*.json"], []))
        (out / "a.json").write_text('{"a": 2}')                                                            # local bytes changed
        self.assertIsNone(sv._reuse_published(store, rec, "F", {"c": 1}, out, ["*.json"], []))
        (out / "a.json").write_bytes(data)
        (store_dir / "out/p/att-000/a.json").write_text("damaged")                                         # stored object changed
        self.assertIsNone(sv._reuse_published(store, rec, "F", {"c": 1}, out, ["*.json"], []))


if __name__ == "__main__":
    unittest.main()
