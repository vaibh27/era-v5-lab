"""V10-LD-002: a request record that second_pack_queue.sh cannot parse is never sealed, never handed off and never adopted on a resume."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_verify_committed_v5 as tv

REPO = tv.REPO
TOOL = REPO / "teams" / "02-data-b" / "pipeline" / "upload" / "transfer_tools.py"
NAMES = ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json")
GOOD = json.loads(tv.VALID_REQUEST)


def check(path):
    return subprocess.run([sys.executable, "-I", str(TOOL), "check-request", "--file", str(path)], capture_output=True, text=True)


class RequestRecord(unittest.TestCase):
    def prep(self, td, text):
        store, base = tv.Verify.make_store(self, Path(td))
        for n in NAMES:
            (base / n).write_text(text if n.endswith("request.json") else f"{n} v1")
        return store, base

    def test_a_valid_request_is_accepted_everywhere(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.json"
            p.write_text(tv.VALID_REQUEST)
            self.assertEqual(check(p).returncode, 0)

    def test_malformed_wrong_type_missing_key_and_bad_value_cases_are_refused(self):
        bad = {"not json": "{not json", "a list": "[]", "a string": '"x"', "empty": "",
               "a missing key": json.dumps({k: v for k, v in GOOD.items() if k != "lanes"}),
               "an extra key": json.dumps(dict(GOOD, extra="x")),
               "a number value": json.dumps(dict(GOOD, max_parts=3)),
               "an empty pack": json.dumps(dict(GOOD, pack="")),
               "a short digest": json.dumps(dict(GOOD, registry="abc"))}
        with tempfile.TemporaryDirectory() as td:
            for why, text in bad.items():
                p = Path(td) / "r.json"
                p.write_text(text)
                r = check(p)
                self.assertNotEqual(r.returncode, 0, why)
                self.assertTrue(r.stderr.strip(), why)

    def test_the_verifier_does_not_seal_a_malformed_request_and_no_success_is_left(self):
        for text in ("{not json", "[]", json.dumps({k: v for k, v in GOOD.items() if k != "pack"})):
            with tempfile.TemporaryDirectory() as td:
                store, base = self.prep(td, text)
                r = self.run_verify(store, base)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                res = json.loads((base / "RESULT.json").read_text())
                self.assertEqual(res["state"], "verification_failed")
                self.assertTrue(any("request" in p for p in res["problems"]), res["problems"])

    def run_verify(self, store, base):
        return tv.Verify.run_verify(self, store, base)

    def test_the_transfer_refuses_a_request_that_changed_into_a_malformed_one_with_a_matching_digest(self):
        with tempfile.TemporaryDirectory() as td:
            store, base = self.prep(td, tv.VALID_REQUEST)
            self.assertEqual(self.run_verify(store, base).returncode, 0)
            (base / "STATE").write_text("done 5 0\n")
            ok = subprocess.run([sys.executable, "-I", str(TOOL), "records", "--root", str(base), "--run", "r"], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            (base / "queue.jsonl.request.json").write_text("[]")
            res = json.loads((base / "RESULT.json").read_text())
            res["records"]["queue.jsonl.request.json"] = tv.sha(b"[]")           # a sealed digest of the bad bytes: the digest check alone would pass
            (base / "RESULT.json").write_text(json.dumps(res))
            r = subprocess.run([sys.executable, "-I", str(TOOL), "records", "--root", str(base), "--run", "r"], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("request", r.stderr)

    def test_the_real_queue_script_refuses_to_resume_from_an_invalid_request_and_adopts_a_valid_one(self):
        import real_records as rr
        qt = rr.qt
        fixture = qt.Fixture()
        fixture.N = 1
        fixture.setUp()
        try:
            out = fixture.tmp / "runmeta"
            out.mkdir()
            import os
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PACK="ind-hi-fw2", QUEUE=str(out / "queue.jsonl"), VERIFY_SAMPLE=str(out / "verify_sample.json"),
                       SOURCE_LIST=str(fixture.catalog_csv), REGISTRY=str(fixture.reg), LANES=str(fixture.caps), SOURCES=str(fixture.tmp / "source_list_v1.csv"),
                       ALLOCATION_CATALOG=str(fixture.cat), FREE_KB="10000000", HEADROOM_GB="0", MAX_PARTS="1", SPLIT_BYTES="0", PIECE_BYTES="0")
            run = lambda: subprocess.run(["bash", str(rr.PIPE / "second_pack_queue.sh")], cwd=rr.REPO, env=env, capture_output=True, text=True, timeout=60)
            first = run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertEqual(run().returncode, 0)                                      # a valid request resumes with the same settings
            req = out / "queue.jsonl.request.json"
            good = req.read_text()
            for bad in ("{not json", "[]", "{}"):
                req.write_text(bad)
                for frozen in ({}, {"RESUME_FROZEN": "1"}):
                    r = subprocess.run(["bash", str(rr.PIPE / "second_pack_queue.sh")], cwd=rr.REPO, env=dict(env, **frozen), capture_output=True, text=True, timeout=60)
                    self.assertEqual(r.returncode, 2, bad + r.stdout + r.stderr)
                    self.assertIn("not a valid request", r.stderr)
            req.write_text(good)
            self.assertEqual(run().returncode, 0)                                      # repaired: resumes again
        finally:
            fixture.doCleanups()


if __name__ == "__main__":
    unittest.main()
