"""test_queue_limits.py - make-queue --registry (PK-009, V2-PK-005, V2-PK-006): admission and pilot ceilings enforced at queue time
and again by the worker. CPU only, no network."""
import contextlib
import csv
import hashlib
import io
import json
import shutil
import sys
import tempfile
import threading
import unittest.mock
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "registry"))
import admission  # noqa: E402
import limits  # noqa: E402
import pilot_ledger as pl  # noqa: E402
import stream_v1 as sv  # noqa: E402

REG_HEAD = ["dataset_id", "decision", "active", "recommended_stage", "packs", "adapter", "status", "blockers",
            "pilot_ceiling_bytes", "pilot_ceiling_tokens", "revision_pin", "licence_note"]


REV = "a" * 40
CAPS_HEAD = ["lane", "lane_cap_b", "pack_id", "queued", "cap_tokens_b"]


class QueueLimits(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        rows = [("a/pilot", "PILOT", "pk-pilot", "READY", "100", "", "yes"), ("a/core", "CORE", "pk-core", "READY", "", "", "yes"),
                ("a/held", "PILOT", "pk-held", "HELD_NO_ROUTE", "100", "no route", "no"),
                ("a/off", "RESERVE", "pk-off", "INACTIVE", "", "", "no"),
                ("a/quiet", "CORE", "pk-quiet", "READY", "", "", "yes"), ("a/zero", "CORE", "pk-zero", "READY", "", "", "yes"),
                ("a/noyes", "CORE", "pk-noactive", "READY", "", "", "no")]
        self.reg = self.tmp / "reg.csv"
        with open(self.reg, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=REG_HEAD)
            w.writeheader()
            for ds, dec, pack, st, ceil, bl, act in rows:
                w.writerow({k: "" for k in REG_HEAD} | dict(dataset_id=ds, decision=dec, packs=pack, status=st, active=act,
                                                            pilot_ceiling_bytes=ceil, pilot_ceiling_tokens="1000" if ceil else "",
                                                            blockers=bl, recommended_stage="D1", licence_note="terms receipt",
                                                            revision_pin="REQUIRED_BEFORE_INGESTION"))
        packs = ("pk-pilot", "pk-core", "pk-held", "pk-off", "pk-quiet", "pk-zero", "pk-noactive")
        with open(self.tmp / "source_list_v1.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "worker"])
            w.writeheader()
            for p in packs:
                w.writerow(dict(lane="x", pack_id=p, worker="shared"))
        self.caps = self.tmp / "caps.csv"
        with open(self.caps, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CAPS_HEAD)
            w.writeheader()
            for p in packs:
                w.writerow(dict(lane=f"l-{p}", lane_cap_b="", pack_id=p, queued="no" if p == "pk-quiet" else "yes",
                                cap_tokens_b="0" if p == "pk-zero" else "1"))
        self.ledger = self.tmp / "pilot.json"
        self.files = self.tmp / "files.csv"
        with open(self.files, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256", "url"])
            w.writeheader()
            for p in packs:
                for i in range(4):          # four files of 40 bytes per pack
                    d = bytes([65 + i]) * 40
                    src = self.tmp / f"{p}-{i}.txt"
                    src.write_bytes(d)
                    w.writerow(dict(lane="x", pack_id=p, hub_id="h/x", revision=REV, path=f"{p}/f{i}.txt", bytes=40,
                                    sha256=hashlib.sha256(d).hexdigest(), url=str(src)))

    def queue(self, packs, registry=True, caps=True, out="q.jsonl", ledger=True, extra=()):
        out = self.tmp / out
        args = ["make-queue", "--source-list", str(self.files), "--out", str(out)]
        for p in packs:
            args += ["--pack", p]
        if registry:
            args += ["--registry", str(self.reg)]
        if caps:
            args += ["--lanes", str(self.caps)]
        if ledger:
            args += ["--pilot-ledger", str(self.ledger)]
        if registry:
            args += ["--allocation-catalog", str(self.files)]
        o, e = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
            rc = sv.main(args + list(extra))
        return rc, o.getvalue(), e.getvalue(), out

    def test_registry_limits(self):
        self.assertEqual(limits.registry_limits(self.reg, ["pk-pilot", "pk-core"]), {"pk-pilot": 100, "pk-core": None})
        for bad in ("pk-held", "pk-off", "pk-none", "pk-noactive"):
            with self.assertRaises(limits.PackRefused):
                limits.registry_limits(self.reg, [bad])

    def test_a_pilot_pack_above_its_ceiling_is_cut(self):
        rc, out, _, q = self.queue(["pk-pilot"])
        self.assertEqual(rc, 0)
        parts = sv.read_queue(q)
        self.assertEqual(len(parts), 2)                          # 40 + 40 fits in 100, a third file would not
        self.assertEqual(sum(f["bytes"] for p in parts for f in p["files"]), 80)
        self.assertIn("pack pk-pilot: kept 2 file(s), 80 bytes, ceiling 100 bytes", out)

    def test_a_core_pack_is_not_cut(self):
        rc, out, _, q = self.queue(["pk-core"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(sv.read_queue(q)), 4)
        self.assertIn("pack pk-core: kept 4 file(s), 160 bytes, ceiling none (CORE)", out)

    def test_a_held_pack_is_refused(self):
        for pack, status in (("pk-held", "active='no'"), ("pk-off", "active='no'")):
            rc, _, err, q = self.queue([pack])
            self.assertEqual(rc, 2)
            self.assertIn(f"pack {pack}", err)
            self.assertIn(status, err)
            self.assertFalse(q.exists())
            q.with_name("q.jsonl.cut.csv").unlink(missing_ok=True)

    # ---- V2-PK-005: admission -------------------------------------------------------------------------------------------
    def test_no_registry_or_no_caps_file_is_a_refusal_by_default(self):
        for kw in ({"registry": False}, {"caps": False}, {"registry": False, "caps": False}):
            rc, _, err, q = self.queue(["pk-core"], **kw)
            self.assertEqual(rc, 2, kw)
            self.assertIn("needs --registry and --lanes", err)
            self.assertFalse(q.exists())

    def test_the_zero_cap_and_not_queued_packs_are_refused_with_nothing_queued(self):
        # the audit's French fixture: a pack with queued=no and cap 0 in the caps file
        for pack, why in (("pk-zero", "cap_tokens_b is '0'"), ("pk-quiet", "queued='no'")):
            rc, _, err, q = self.queue([pack])
            self.assertEqual(rc, 2)
            self.assertIn(why, err)
            self.assertFalse(q.exists())

    def test_active_no_is_refused_even_when_the_status_is_ready(self):
        rc, _, err, q = self.queue(["pk-noactive"])
        self.assertEqual(rc, 2)
        self.assertIn("active='no'", err)
        self.assertFalse(q.exists())

    def test_a_file_with_no_revision_or_a_wrong_registry_pin_is_refused(self):
        text = self.files.read_text().replace(REV, "main")
        self.files.write_text(text)
        rc, _, err, _ = self.queue(["pk-core"])
        self.assertEqual((rc, "revision is not 40 hex" in err), (2, True))
        self.files.write_text(text.replace("main", REV))
        reg = self.reg.read_text().replace("REQUIRED_BEFORE_INGESTION", "b" * 40)
        self.reg.write_text(reg)
        rc, _, err, _ = self.queue(["pk-core"])
        self.assertEqual(rc, 2)
        self.assertIn("is not the registry pin", err)

    def test_every_queue_entry_carries_the_manifest_digest_and_the_worker_checks_it(self):
        rc, _, _, q = self.queue(["pk-core"])
        self.assertEqual(rc, 0)
        man = admission.load(str(q) + ".admission.json")
        parts = sv.read_queue(q)
        self.assertTrue(all(p["admission"] == man["digest"] for p in parts))
        sv.check_admission(parts, man)
        for bad in ({"admission": "0" * 64}, {"admission": None}):
            with self.assertRaises(sv.QueueRefused):
                sv.check_admission([dict(parts[0], **bad)], man)
        with self.assertRaises(sv.QueueRefused):                       # a pack the manifest does not admit
            sv.check_admission([dict(parts[0], part="pk-zero--f0.txt")], man)
        forged = json.loads(Path(str(q) + ".admission.json").read_text())
        forged["packs"]["pk-zero"] = forged["packs"]["pk-core"]
        Path(str(q) + ".admission.json").write_text(json.dumps(forged))
        with self.assertRaises(sv.QueueRefused):                       # digest no longer matches the table
            sv.load_admission(str(q) + ".admission.json")

    def test_run_refuses_a_queue_without_a_digest_and_a_missing_manifest(self):
        rc, _, _, q = self.queue(["pk-core"], extra=())
        stages = self.tmp / "st.json"
        stages.write_text(json.dumps({"stages": [], "upload": ["*.json"]}))
        base = ["run", "--queue", str(q), "--stages", str(stages), "--store", str(self.tmp / "corpus" / "shared"), "--worker-class", "shared",
                "--work", str(self.tmp / "w"), "--dry-run", "--script-commit", "f" * 40]
        e = io.StringIO()
        with contextlib.redirect_stderr(e), contextlib.redirect_stdout(io.StringIO()), \
                unittest.mock.patch.object(sv, "known_workers", lambda: {"pk-core": "shared"}):
            parts = sv.read_queue(q)
            for p in parts:
                p.pop("admission")
            q.write_text("".join(json.dumps(p) + "\n" for p in parts))
            self.assertEqual(sv.main(base), 2)
            self.assertIn("admission digest", e.getvalue())
            Path(str(q) + ".admission.json").unlink()
            self.assertEqual(sv.main(base), 2)
            self.assertIn("admission manifest", e.getvalue())

    # ---- V2-PK-006: the durable pilot ledger -----------------------------------------------------------------------------
    def test_a_pilot_pack_needs_the_ledger(self):
        rc, _, err, _ = self.queue(["pk-pilot"], ledger=False)
        self.assertEqual(rc, 2)
        self.assertIn("--pilot-ledger", err)

    def test_two_queue_builds_share_one_pilot_ceiling(self):
        self.assertEqual(self.queue(["pk-pilot"], out="a.jsonl")[0], 0)                      # takes files 0 and 1 (80 of 100 bytes)
        rc, out, _, b = self.queue(["pk-pilot"], out="b.jsonl")                              # same files again: already reserved, no new charge
        self.assertEqual(rc, 0)
        self.assertEqual(len(sv.read_queue(b)), 2)
        self.assertEqual(sum(pl_total for pl_total in json.loads(self.ledger.read_text())["a/pilot"]["reserved"].values()), 80)

    def test_disjoint_files_cannot_take_a_second_ceiling(self):
        pl.reserve(self.ledger, "a/pilot", 100, [dict(revision=REV, path="x", sha256="1" * 64, bytes=60)])
        rc, out, _, q = self.queue(["pk-pilot"])                                             # 60 used: one 40-byte file fits, not two
        self.assertEqual(rc, 0)
        self.assertEqual(len(sv.read_queue(q)), 1)
        self.assertEqual(sum(json.loads(self.ledger.read_text())["a/pilot"]["reserved"].values()), 100)

    def test_concurrent_reservations_never_pass_the_ceiling(self):
        rows = [dict(revision=REV, path=f"p{i}", sha256=f"{i:064x}", bytes=7) for i in range(30)]
        got = []
        ts = [threading.Thread(target=lambda: got.append(len(pl.reserve(self.ledger, "d", 50, rows)))) for _ in range(6)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(set(got), {7})                                                      # every build sees the same 7 files (49 bytes)
        self.assertEqual(sum(json.loads(self.ledger.read_text())["d"]["reserved"].values()), 49)

    def test_a_first_file_above_the_ceiling_is_a_clear_refusal_not_an_empty_queue(self):
        reg = self.reg.read_text().replace("100,1000", "30,1000")
        self.reg.write_text(reg)
        rc, _, err, q = self.queue(["pk-pilot"])
        self.assertEqual(rc, 2)
        self.assertIn("does not fit", err)
        self.assertFalse(q.exists())

    def test_the_token_ceiling_stops_a_part_after_encoding_and_a_retry_is_not_new_supply(self):
        self.assertEqual(pl.charge_tokens(self.ledger, "d", "part-1", 600, 1000), 600)
        self.assertEqual(pl.charge_tokens(self.ledger, "d", "part-1", 600, 1000), 600)      # the same part again: charged once
        with self.assertRaises(pl.PilotExhausted):
            pl.charge_tokens(self.ledger, "d", "part-2", 500, 1000)
        self.assertEqual(pl.attempt(self.ledger, "d", "k"), 1)
        self.assertEqual(pl.attempt(self.ledger, "d", "k"), 2)                               # attempts are counted, supply is not
        data = json.loads(self.ledger.read_text())["d"]
        self.assertEqual((sum(v["tokens"] for v in data["tokens"].values()), data["attempts"]["k"], data["reserved"]), (600, 2, {}))

    def test_sv_charges_a_pilot_part_against_its_token_ceiling(self):
        man = {"packs": {"pk-pilot": {"dataset_id": "a/pilot", "decision": "PILOT", "ceiling_tokens": 1000}}}
        sv._charge_pilot(man, str(self.ledger), {"part": "pk-pilot--f0.txt", "files": [{"sha256": "x"}]}, {"counts": {"tokens": 900}})
        with self.assertRaises(pl.PilotExhausted):
            sv._charge_pilot(man, str(self.ledger), {"part": "pk-pilot--f1.txt", "files": [{"sha256": "x"}]}, {"counts": {"tokens": 200}})
        with self.assertRaises(sv.QueueRefused):                                             # a PILOT part with no ledger
            sv._charge_pilot(man, None, {"part": "pk-pilot--f2.txt", "files": [{"sha256": "x"}]}, {"counts": {"tokens": 1}})

    def test_v3_an_exhausted_pilot_ceiling_stops_the_next_part_before_any_work(self):
        man = {"packs": {"pk-pilot": {"dataset_id": "a/pilot", "decision": "PILOT", "ceiling_tokens": 1000}, "pk-core": {"dataset_id": "a/core", "decision": "CORE"}}}
        part = {"part": "pk-pilot--f0.txt", "files": [{"sha256": "x"}]}
        self.assertFalse(sv._pilot_exhausted(man, str(self.ledger), "pk-pilot--f0.txt"))
        sv._charge_pilot(man, str(self.ledger), part, {"counts": {"tokens": 1000}})
        self.assertTrue(sv._pilot_exhausted(man, str(self.ledger), "pk-pilot--f1.txt"))      # the scheduler skips it: no download, no encoding
        self.assertFalse(sv._pilot_exhausted(man, str(self.ledger), "pk-core--f0.txt"))      # a CORE pack has no pilot ceiling
        with self.assertRaises(pl.PilotChargeConflict):                                       # the same part under another identity or count
            sv._charge_pilot(man, str(self.ledger), part, {"counts": {"tokens": 999}})

    def test_without_the_flag_nothing_changes(self):
        rc, out, _, q = self.queue(["pk-pilot", "pk-held"], registry=False, caps=False, ledger=False, extra=["--allow-unadmitted"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(sv.read_queue(q)), 8)
        self.assertNotIn("registry:", out)
        self.assertFalse(Path(str(q) + ".cut.csv").exists())
        self.assertFalse(Path(str(q) + ".admission.json").exists())
        self.assertNotIn("admission", sv.read_queue(q)[0])


class AuditFrenchFixture(unittest.TestCase):
    """The reviewer's repro (V2-PK-005): the committed French pack, the committed registry and caps file. Its caps row says
    queued=no and cap 0, and the plan must queue nothing."""
    def test_fr_fw2_with_the_committed_registry_and_caps_queues_nothing(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        supply = HERE.parent / "supply"
        out = tmp / "fr.jsonl"
        e = io.StringIO()
        with contextlib.redirect_stderr(e), contextlib.redirect_stdout(io.StringIO()):
            rc = sv.main(["make-queue", "--source-list", str(supply / "source_list_v1_files_fw2_fr_de_es.csv"), "--pack", "fr-fw2",
                          "--registry", str(HERE.parent / "registry" / "source_registry_v1.csv"),
                          "--lanes", str(supply / "source_list_v1_caps_1t.csv"), "--pilot-ledger", str(tmp / "pl.json"), "--out", str(out)])
        self.assertEqual(rc, 2)
        self.assertIn("queued='no'", e.getvalue())
        self.assertIn("cap_tokens_b is '0.000'", e.getvalue())
        self.assertEqual(list(tmp.glob("fr.jsonl*")), [])                # no queue, no cut list, no manifest: nothing to download


if __name__ == "__main__":
    unittest.main()
