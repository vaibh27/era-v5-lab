#!/usr/bin/env python3
"""test_stream_publication.py - the audit's negative controls for publication and restart (LD-001, LD-002). CPU only, a
temporary local store, no network, no AWS. Run from this folder:
    python3 test_stream_publication.py

LD-001: a worker that is paused after its claim ran out must not change anything a committed completion refers to, and
only one completion record is ever committed. The pause is a store that blocks inside a put (as a frozen process would),
the clocks are per worker, and the claim heartbeat is off (a frozen process has no heartbeat either).
LD-002: a completion is reused only when the part, its stages, the stage scripts and configs, the pins and the output
objects are the same as when it was written.
"""
import hashlib
import json
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402
import test_stream_v1 as T  # noqa: E402

setUpModule, tearDownModule = T.setUpModule, T.tearDownModule

WRITE = ("import pathlib, sys; pathlib.Path(sys.argv[2], 'x.rev').write_bytes(sys.argv[3].encode())")


def stage(text, column="text"):
    """One stage that writes `text` as its output file; `column` stands for a converter setting such as the text column."""
    return [{"name": "w", "cmd": ["{python}", "-I", "-c", WRITE, "{in}", "{out}", text, column]}]


def stage_by_path():
    """A stage whose output differs between workers although its command is the same: it writes its own {out} path."""
    return [{"name": "w", "cmd": ["{python}", "-I", "-c", "import pathlib, sys; pathlib.Path(sys.argv[2], 'x.rev').write_bytes(sys.argv[2].encode())", "{in}", "{out}"]}]


class NoBeat:
    """A frozen process has no heartbeat: renewals happen only between the phases of a part."""
    def __init__(self, claims, interval, log=print):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class PausingStore(sv.LocalStore):
    """A local store that blocks inside the first put whose key ends with `pause_on`, until `release` is set."""
    def __init__(self, root, pause_on):
        super().__init__(root)
        self.pause_on, self.entered, self.release, self.paused = pause_on, threading.Event(), threading.Event(), False

    def _maybe_pause(self, key):
        if not self.paused and key.endswith(self.pause_on):
            self.paused = True
            self.entered.set()
            assert self.release.wait(30), "the test never released the paused worker"

    def put_file(self, key, path, sha256):
        self._maybe_pause(key)
        return super().put_file(key, path, sha256)

    def put_json(self, key, obj):
        self._maybe_pause(key)
        return super().put_json(key, obj)

    def put_json_if_absent(self, key, obj):
        self._maybe_pause(key)
        return super().put_json_if_absent(key, obj)


class Publication(T.Base):
    def setUp(self):
        super().setUp()
        self.write_queue(self.parts[:1])
        self.pid = self.parts[0]["part"]
        self.wall = {"a": 1000.0, "b": 1000.0}
        orig = sv.Claims
        self._patch = [(sv, "Claims", orig), (sv, "Heartbeat", sv.Heartbeat)]
        sv.Claims = lambda store, worker, ttl, wall=None, log=None, run=None: orig(store, worker, ttl, wall=lambda: self.wall[worker], log=log, run=run)
        sv.Heartbeat = NoBeat

    def tearDown(self):
        for mod, name, val in self._patch:
            setattr(mod, name, val)
        super().tearDown()

    def run_worker(self, worker, store, work, **kw):
        """The same stages for every worker (so the same fingerprint); the output bytes are the worker's own work path."""
        kw.setdefault("claim_ttl", 100)
        return T.RUN(self.queue, store, stage_by_path(), self.tmp / work, poll=0, idle_shutdown=0, log=self.log,
                     worker_id=worker, **kw)

    def out_path(self, work):
        return str(self.tmp / work / self.pid / "00-w")

    def objects(self, marker):
        """{key: sha256 of the stored bytes} of every object a done marker refers to, read from the store."""
        return {o["key"]: sv.sha256_file(self.store._p(o["key"])) for o in marker["outputs"]}

    def check_committed(self, expect_text):
        done = sorted((self.tmp / "corpus" / "shared" / "done").glob("*.json"))
        self.assertEqual([p.name for p in done], [f"{self.pid}.json"])      # exactly one completion record
        marker = self.store.get_json(f"done/{self.pid}.json")
        self.assertTrue(marker["outputs"])
        for o in marker["outputs"]:                                          # every referenced object matches its hash
            self.assertEqual(self.store.stat(o["key"]), (o["bytes"], o["sha256"]), o["key"])
        rev = [o for o in marker["outputs"] if o["key"].endswith("x.rev")][0]
        self.assertEqual(rev["sha256"], hashlib.sha256(expect_text.encode()).hexdigest())
        return marker

    def takeover_scenario(self, pause_on):
        """A is paused inside a put (after its last renewal); its claim expires; B takes the part over and finishes; A is released."""
        store_a = PausingStore(self.tmp / "corpus" / "shared", pause_on)
        result = {}
        ta = threading.Thread(target=lambda: result.update(a=self.run_worker("a", store_a, "work_a")), daemon=True)
        ta.start()
        self.assertTrue(store_a.entered.wait(30), "worker A never reached its put")
        self.wall["b"] = 1200.0                                              # A's claim (ttl 100 from t=1000) is long expired
        cb = self.run_worker("b", sv.LocalStore(self.tmp / "corpus" / "shared"), "work_b")
        self.assertEqual(cb["done"], 1)
        marker_before = self.check_committed(self.out_path("work_b"))
        before = self.objects(marker_before)
        store_a.release.set()                                                # A resumes after the takeover
        ta.join(30)
        self.assertFalse(ta.is_alive())
        return result["a"], marker_before, before

    def test_a_paused_worker_resuming_inside_an_upload_cannot_change_the_winners_objects(self):
        a, marker_before, before = self.takeover_scenario("x.rev")
        marker_after = self.check_committed(self.out_path("work_b"))                          # the winner's objects still match the winner's hashes
        self.assertEqual(marker_after, marker_before)                        # the completion record did not change
        self.assertEqual(self.objects(marker_after), before)                 # and neither did any byte it refers to
        self.assertEqual(a["done"], 0)

    def test_a_paused_worker_at_its_final_done_put_cannot_replace_the_committed_marker(self):
        a, marker_before, before = self.takeover_scenario(f"done/{self.pid}.json")
        marker_after = self.check_committed(self.out_path("work_b"))
        self.assertEqual(marker_after, marker_before)
        self.assertEqual(self.objects(marker_after), before)
        self.assertEqual(a["done"], 0)

    def test_the_committed_marker_names_its_attempt_and_two_attempts_never_share_a_key(self):
        a, marker, _ = self.takeover_scenario("x.rev")
        self.assertIn("attempt", marker)
        prefixes = {p.parent.name for p in (self.tmp / "corpus" / "shared" / "out" / self.pid).rglob("x.rev")}
        self.assertEqual(len(prefixes), 2)                                   # A's and B's objects sit side by side, neither overwritten

    def test_a_second_live_run_on_the_same_work_folder_is_refused(self):
        store_a = PausingStore(self.tmp / "corpus" / "shared", "x.rev")
        result = {}
        ta = threading.Thread(target=lambda: result.update(a=self.run_worker("a", store_a, "work_same")), daemon=True)
        ta.start()
        self.assertTrue(store_a.entered.wait(30))
        try:
            with self.assertRaises(getattr(sv, "WorkerBusy", Exception)):
                self.run_worker("a", sv.LocalStore(self.tmp / "corpus" / "shared"), "work_same")
        finally:
            store_a.release.set()
            ta.join(30)
        self.assertEqual(result["a"]["done"], 1)                             # the first run was not disturbed

    def test_a_dead_runs_lock_does_not_block_a_restart(self):
        work = self.tmp / "work_dead"
        work.mkdir()
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        (work / ".worker.lock").write_text(json.dumps({"pid": dead.pid, "host": sv.HOST if hasattr(sv, "HOST") else "", "run": "gone"}), encoding="utf-8")
        c = self.run_worker("a", self.store, "work_dead")
        self.assertEqual(c["done"], 1)

    def test_a_live_claim_with_the_same_worker_id_in_another_work_folder_is_not_taken_over(self):
        store_a = PausingStore(self.tmp / "corpus" / "shared", "x.rev")
        ta = threading.Thread(target=lambda: self.run_worker("a", store_a, "work_one"), daemon=True)
        ta.start()
        self.assertTrue(store_a.entered.wait(30))
        try:
            c = self.run_worker("a", sv.LocalStore(self.tmp / "corpus" / "shared"), "work_two")
        finally:
            store_a.release.set()
            ta.join(30)
        self.assertEqual(c["done"], 0)                                       # a second live process with the same id does not shorten the ttl
        self.assertTrue(any("not taken over" in m for _, m in self.events))
        self.assertEqual(sorted(p.name for p in (self.tmp / "corpus" / "shared" / "done").glob("*.json")), [f"{self.pid}.json"])  # A finished


class Identity(T.Base):
    """LD-002: a completion is reused only for the same source, converter settings, stage code, pins and output objects."""
    def setUp(self):
        super().setUp()
        self.write_queue(self.parts[:1])
        self.pid = self.parts[0]["part"]

    def go(self, text="v1", column="text", parts=None, **kw):
        if parts is not None:
            self.write_queue(parts)
        return T.RUN(self.queue, self.store, stage(text, column), self.work, poll=0, idle_shutdown=0, log=self.log,
                     expected=kw.pop("expected", None), **kw)

    def refused(self):
        return getattr(sv, "StoreIdentityRefused", Exception)

    def test_an_equivalent_restart_reuses_the_completion(self):
        self.assertEqual(self.go()["done"], 1)
        marker = self.store.get_json(f"done/{self.pid}.json")
        self.assertRegex(marker["fingerprint"], r"^[0-9a-f]{64}$")
        self.assertEqual(self.go()["skipped"], 1)

    def test_a_changed_source_revision_refuses_reuse(self):
        self.go()
        moved = [json.loads(json.dumps(self.parts[0]))]
        moved[0]["files"][0]["url"] = moved[0]["files"][0]["url"] + "?revision=other"
        with self.assertRaises(self.refused()) as cm:
            self.go(parts=moved)
        self.assertIn("part", str(cm.exception))

    def test_a_changed_source_content_hash_refuses_reuse(self):
        self.go()
        moved = [json.loads(json.dumps(self.parts[0]))]
        moved[0]["files"][0]["sha256"] = "0" * 64
        with self.assertRaises(self.refused()):
            self.go(parts=moved)

    def test_a_changed_text_column_refuses_reuse(self):
        self.go(column="text")
        with self.assertRaises(self.refused()) as cm:
            self.go(column="content")
        self.assertIn("stages", str(cm.exception))

    def test_a_changed_pin_refuses_reuse(self):
        self.go(expected={"cleaner_sha256": "b" * 64})
        with self.assertRaises((sv.StorePinsRefused, self.refused())):    # the pins check (#1502) and the identity both cover it
            self.go(expected={"cleaner_sha256": "a" * 64})

    def test_a_changed_stage_script_refuses_reuse(self):
        script = self.tmp / "convert.py"
        script.write_text("print('v1')\n", encoding="utf-8")
        st = lambda: [{"name": "w", "cmd": ["{python}", "-I", "-c", WRITE, "{in}", "{out}", "x", str(script)]}]
        T.RUN(self.queue, self.store, st(), self.work, poll=0, idle_shutdown=0, log=self.log)
        script.write_text("print('v2')\n", encoding="utf-8")
        with self.assertRaises(self.refused()):
            T.RUN(self.queue, self.store, st(), self.work, poll=0, idle_shutdown=0, log=self.log)

    def test_a_relative_script_path_is_hashed_from_the_run_folder_and_refused_from_another(self):
        d = self.tmp / "repo_root"
        d.mkdir()
        (d / "convert.py").write_text("print('v1')\n", encoding="utf-8")
        st = [{"name": "w", "cmd": ["{python}", "-I", "-c", WRITE, "{in}", "{out}", "x", "convert.py"]}]
        here = Path.cwd()
        try:
            os.chdir(d)
            self.assertEqual(T.RUN(self.queue, self.store, st, self.work, poll=0, idle_shutdown=0, log=self.log)["done"], 1)
            (d / "convert.py").write_text("print('v2')\n", encoding="utf-8")                # the script changes
            with self.assertRaises(self.refused()):                                          # from the repository root: the change is seen
                T.RUN(self.queue, self.store, st, self.work, poll=0, idle_shutdown=0, log=self.log)
            elsewhere = self.tmp / "elsewhere"
            elsewhere.mkdir()
            os.chdir(elsewhere)
            with self.assertRaises(getattr(sv, "StageFileMissing", Exception)) as cm:        # from another folder: refused, not silently unhashed
                T.RUN(self.queue, self.store, st, self.work, poll=0, idle_shutdown=0, log=self.log)
            self.assertIn("convert.py", str(cm.exception))
        finally:
            os.chdir(here)

    def test_a_stage_argument_naming_a_missing_script_or_config_is_refused(self):
        for name in ("missing.py", "cfg/missing.json", "run.sh"):
            st = [{"name": "w", "cmd": ["{python}", "-I", "-c", WRITE, "{in}", "{out}", "x", str(self.tmp / name)]}]
            with self.assertRaises(getattr(sv, "StageFileMissing", Exception), msg=name):
                T.RUN(self.queue, self.store, st, self.work, poll=0, idle_shutdown=0, log=self.log)

    def test_an_output_file_name_that_does_not_exist_yet_is_not_an_input(self):
        """--out/--report/--log style flags name files the stage writes: they are not hashed and cannot raise StageFileMissing."""
        d = self.tmp / "o"
        d.mkdir()
        for cmd in (["--report", str(d / "report.json")], [f"--summary={d / 'summary.json'}"], ["--json-out", str(d / "o.json")],
                    ["--log", str(d / "run.sh")], ["--output", str(d / "result.py")]):
            st = [{"name": "w", "cmd": ["{python}", "-I", "-c", WRITE, "{in}", "{out}", "x", "y"] + cmd}]
            ident = sv._stage_identity(st[0], {})
            self.assertEqual(ident["cmd"][-len(cmd):], cmd, cmd)          # kept as written, no file hash, no refusal

    def test_the_same_name_in_an_input_flag_is_still_refused(self):
        d = self.tmp / "o2"
        d.mkdir()
        st = {"name": "w", "cmd": ["{python}", "-I", "x", "--config", str(d / "missing.json")]}
        with self.assertRaises(sv.StageFileMissing):
            sv._stage_identity(st, {})

    def test_every_shipped_stage_file_has_only_existing_inputs_and_no_checked_output(self):
        """All stages_*.json shipped under teams/: with <TEMPLATE> values filled in, every token that is checked as an input
        exists (a repo script from the repository root, a run-folder file created here), and no token in output position
        is checked."""
        root = HERE.parents[2]
        run = self.tmp / "shipped_run"
        files = sorted({p for pat in ("teams/02-data-b/pipeline/stages_*.json", "teams/02-data-b/pipeline/stages_packs/*.json",
                                       "teams/04-ke2/txt_pieces/stages_*.json") for p in root.glob(pat)})
        self.assertGreater(len(files), 30)
        checked = 0
        here = Path.cwd()
        try:
            os.chdir(root)
            for f in files:
                d = json.loads(f.read_text(encoding="utf-8"))
                stages = d if isinstance(d, list) else d.get("stages")
                if not isinstance(stages, list):
                    continue
                for st in stages:
                    cmd = []
                    for a in st["cmd"]:
                        a = sv.re.sub(r"<[A-Z_ a-z.]+>", str(run), a) if a.startswith(("<", "--")) or "<" in a else a
                        cmd.append(a)
                    for i, a in enumerate(cmd):                       # run-folder inputs exist in a real run: create them here
                        v = a.split("=", 1)[-1]
                        if v.startswith(str(run)) and v.endswith(sv.FILE_SUFFIXES) and not sv.is_output_arg(cmd, i):
                            Path(v).parent.mkdir(parents=True, exist_ok=True)
                            Path(v).write_text("{}", encoding="utf-8")
                    ident = sv._stage_identity({"name": st["name"], "cmd": cmd}, {})
                    for i, a in enumerate(cmd):
                        if sv.is_output_arg(cmd, i):
                            self.assertEqual(ident["cmd"][i], a, (f.name, a))
                        elif a.split("=", 1)[-1].endswith(sv.FILE_SUFFIXES) and "{" not in a:
                            checked += 1
                            self.assertNotEqual(ident["cmd"][i], a, (f.name, a))     # replaced by its content hash
        finally:
            os.chdir(here)
        self.assertGreater(checked, 300)

    def test_a_changed_thread_count_is_not_a_semantic_change(self):
        st = lambda n: [{"name": "w", "cmd": ["{python}", "-I", "-c", WRITE, "{in}", "{out}", "x", "--threads", str(n)]}]
        self.assertEqual(T.RUN(self.queue, self.store, st(4), self.work, poll=0, idle_shutdown=0, log=self.log)["done"], 1)
        self.assertEqual(T.RUN(self.queue, self.store, st(20), self.work, poll=0, idle_shutdown=0, log=self.log)["skipped"], 1)

    def test_a_done_marker_whose_output_object_is_gone_or_changed_is_refused(self):
        self.go()
        marker = self.store.get_json(f"done/{self.pid}.json")
        victim = self.store._p(marker["outputs"][0]["key"])
        victim.write_bytes(b"changed")
        with self.assertRaises(self.refused()):
            self.go()
        victim.unlink()
        with self.assertRaises(self.refused()):
            self.go()

    def test_a_marker_without_a_fingerprint_is_refused_unless_accepted(self):
        self.go()
        marker = self.store.get_json(f"done/{self.pid}.json")
        for k in ("fingerprint", "identity", "attempt"):
            marker.pop(k, None)
        self.store.put_json(f"done/{self.pid}.json", marker)
        with self.assertRaises(self.refused()) as cm:
            self.go(accept_unfingerprinted_done=False)
        self.assertIn("fingerprint", str(cm.exception))
        self.assertEqual(self.go(accept_unfingerprinted_done=True)["skipped"], 1)


if __name__ == "__main__":
    unittest.main()
