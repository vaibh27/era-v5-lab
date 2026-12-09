#!/usr/bin/env python3
"""test_stream_closure.py - V2-LD-001 (the code that ran is part of a completion's identity) and V2-LD-010 (completed outputs are
verified once per node, not once per worker). CPU only, a temporary local store. Run from this folder:
    python3 test_stream_closure.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402
import test_stream_v1 as T  # noqa: E402
from test_stream_publication import stage  # noqa: E402

setUpModule, tearDownModule = T.setUpModule, T.tearDownModule


class CountingStore(sv.LocalStore):
    def __init__(self, root):
        super().__init__(root)
        self.stat_calls = 0
        self.bytes_hashed = 0
        self.lock = threading.Lock()

    def stat(self, key):
        with self.lock:
            self.stat_calls += 1
            self.bytes_hashed += self._p(key).stat().st_size
        return super().stat(key)


class CodeIdentity(T.Base):
    """V2-LD-001."""
    def setUp(self):
        super().setUp()
        self.write_queue(self.parts[:1])

    def go(self, code, st=None, **kw):
        return T.RUN(self.queue, self.store, st or stage("v1"), self.work, poll=0, idle_shutdown=0, log=self.log, code=code, **kw)

    def test_the_same_code_reuses_the_completion(self):
        self.assertEqual(self.go({"commit": "a" * 40, "bundle": "b" * 64})["done"], 1)
        self.assertEqual(self.go({"commit": "a" * 40, "bundle": "b" * 64})["skipped"], 1)

    def test_a_changed_commit_refuses_reuse_and_names_the_code(self):
        self.go({"commit": "a" * 40, "bundle": "b" * 64})
        with self.assertRaises(sv.StoreIdentityRefused) as cm:
            self.go({"commit": "c" * 40, "bundle": "b" * 64})
        self.assertIn("code", str(cm.exception))

    def test_a_changed_bundle_digest_refuses_reuse(self):
        self.go({"commit": "a" * 40, "bundle": "b" * 64})
        with self.assertRaises(sv.StoreIdentityRefused):
            self.go({"commit": "a" * 40, "bundle": "d" * 64})

    def test_a_speed_only_thread_change_still_reuses(self):
        code = {"commit": "a" * 40, "bundle": "b" * 64}
        mk = lambda n: [{"name": "w", "cmd": ["{python}", "-I", "-c", "import pathlib,sys; pathlib.Path(sys.argv[2],'x.rev').write_bytes(b'v')", "{in}", "{out}", "--threads", str(n)]}]
        self.assertEqual(self.go(code, mk(2))["done"], 1)
        self.assertEqual(self.go(code, mk(16))["skipped"], 1)

    def test_a_changed_imported_helper_changes_the_bundle_digest_and_refuses_reuse(self):
        """The reviewer's case: entry.py is unchanged and imports helper.py, which changes. The run's bundle digest covers both files."""
        a = self.tmp / "pipe"
        a.mkdir()
        (a / "entry.py").write_text("from helper import value\nprint(value)\n")
        (a / "helper.py").write_text("value = 1\n")
        d1 = sv.code_bundle_digest(a)
        self.go({"commit": "a" * 40, "bundle": d1})
        (a / "helper.py").write_text("value = 2\n")
        d2 = sv.code_bundle_digest(a)
        self.assertNotEqual(d1, d2)
        with self.assertRaises(sv.StoreIdentityRefused):
            self.go({"commit": "a" * 40, "bundle": d2})

    def test_the_same_bundle_at_another_path_and_test_files_do_not_change_the_digest(self):
        a, b = self.tmp / "one", self.tmp / "two" / "deep"
        for d in (a, b):
            (d / "tests").mkdir(parents=True)
            (d / "m.py").write_text("x = 1\n")
        (a / "test_m.py").write_text("changed\n")
        (a / "tests" / "t.py").write_text("changed\n")
        (a / "stages_x.json").write_text("{}")
        (a / "__pycache__").mkdir()
        (a / "__pycache__" / "m.py").write_text("junk")
        self.assertEqual(sv.code_bundle_digest(a), sv.code_bundle_digest(b))

    def test_the_bundle_digest_of_this_folder_is_computed_once_per_worker_not_per_part(self):
        self.write_queue(self.parts)
        calls = []
        orig = sv.sha256_file
        sv.sha256_file = lambda p: (calls.append(str(p)), orig(p))[1]
        try:
            code = {"commit": "a" * 40, "bundle": "b" * 64}
            self.assertEqual(self.go(code)["done"], len(self.parts))
        finally:
            sv.sha256_file = orig
        self.assertFalse([c for c in calls if c.endswith("stream_v1.py")])

    def test_main_binds_the_commit_and_the_bundle_into_the_identity(self):
        st = self.tmp / "stages.json"
        st.write_text(json.dumps({"stages": stage("v1"), "upload": T.UP, "skip": T.SKIP}), encoding="utf-8")

        def cli(commit):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = sv.main(["run", "--queue", str(self.queue), "--stages", str(st), "--store", str(self.store.root), "--work", str(self.work),
                              "--worker-class", "shared", "--idle-shutdown", "0", "--poll", "0", "--script-commit", commit, "--allow-unadmitted"])
            return rc, err.getvalue()
        self.assertEqual(cli("a" * 40)[0], 0)
        rc, err = cli("b" * 40)
        self.assertEqual(rc, 2)
        self.assertIn("code", err)


class RestartVerification(T.Base):
    """V2-LD-010."""
    def setUp(self):
        super().setUp()
        self.write_queue(self.parts[:2])
        self.verify = self.tmp / "verified"
        self.cstore = CountingStore(self.tmp / "corpus" / "shared")
        T.RUN(self.queue, self.cstore, stage("v1"), self.tmp / "w0", poll=0, idle_shutdown=0, log=self.log, verify_dir=self.verify, verify_ttl=0)
        self.cstore.stat_calls = self.cstore.bytes_hashed = 0

    def restart(self, rank, **kw):
        kw.setdefault("verify_dir", self.verify)
        return T.RUN(self.queue, self.cstore, stage("v1"), self.tmp / f"w{rank}", poll=0, idle_shutdown=0, log=self.log, **kw)

    def test_three_worker_restarts_verify_each_object_once(self):
        """The reviewer's probe: 3 workers and 2 completed parts gave six stat calls and the bytes hashed three times."""
        objects = sum(len(self.store.get_json(f"done/{p['part']}.json")["outputs"]) for p in self.parts[:2])
        for rank in (1, 2, 3):
            self.assertEqual(self.restart(rank)["skipped"], 2)
        self.assertEqual(self.cstore.stat_calls, objects)

    def test_a_warm_restart_makes_no_stat_call(self):
        self.restart(1)
        self.cstore.stat_calls = 0
        self.restart(2)
        self.assertEqual(self.cstore.stat_calls, 0)

    def test_concurrent_workers_wait_for_the_one_verifier(self):
        marker = self.store.get_json(f"done/{self.parts[0]['part']}.json")
        rc = sv.VerifiedReceipts(self.verify, self.cstore)
        results = []
        ts = [threading.Thread(target=lambda: results.append(sv.done_problems(self.cstore, marker, marker["fingerprint"], marker["identity"], False, rc))) for _ in range(5)]
        [t.start() for t in ts]
        [t.join(30) for t in ts]
        self.assertEqual(results, [[]] * 5)
        self.assertEqual(self.cstore.stat_calls, len(marker["outputs"]))

    def test_a_changed_object_invalidates_the_receipt_and_the_run_refuses(self):
        self.restart(1)
        key = self.store.get_json(f"done/{self.parts[0]['part']}.json")["outputs"][0]["key"]
        p = self.cstore._p(key)
        data = p.read_bytes()
        p.write_bytes(bytes([data[0] ^ 1]) + data[1:])        # same size, other bytes (mtime and ctime move)
        with self.assertRaises(sv.StoreIdentityRefused):
            self.restart(2)

    def test_a_missing_object_invalidates_the_receipt_and_the_run_refuses(self):
        self.restart(1)
        key = self.store.get_json(f"done/{self.parts[0]['part']}.json")["outputs"][0]["key"]
        self.cstore._p(key).unlink()
        with self.assertRaises(sv.StoreIdentityRefused):
            self.restart(2)

    def test_an_expired_receipt_is_verified_again(self):
        self.restart(1, verify_ttl=1000)
        n = self.cstore.stat_calls
        self.assertGreater(n, 0)
        for f in (self.verify).rglob("*.json"):
            r = json.loads(f.read_text())
            r["at"] -= 5000
            f.write_text(json.dumps(r))
        self.restart(2, verify_ttl=1000)
        self.assertEqual(self.cstore.stat_calls, 2 * n)

    def test_reverify_ignores_the_receipts(self):
        self.restart(1)
        n = self.cstore.stat_calls
        self.restart(2, verify_ttl=0)
        self.assertEqual(self.cstore.stat_calls, 2 * n)

    def test_a_receipt_for_another_fingerprint_is_not_used(self):
        marker = self.store.get_json(f"done/{self.parts[0]['part']}.json")
        rc = sv.VerifiedReceipts(self.verify, self.cstore)
        self.assertEqual(sv.done_problems(self.cstore, marker, marker["fingerprint"], marker["identity"], False, rc), [])
        self.assertFalse(rc.valid(marker["part"], marker, "0" * 64))


if __name__ == "__main__":
    unittest.main()
