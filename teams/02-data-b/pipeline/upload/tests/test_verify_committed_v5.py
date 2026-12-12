"""V5-LD-003, V6-LD-003: the wrapper verifies the committed object set only, checks each shard in place from its committed manifest, and counts no orphan."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[5]
VERIFY = REPO / "teams" / "02-data-b" / "pipeline" / "upload" / "verify_second_pack.py"
PINS = json.load(open(REPO / "teams/02-data-b/pipeline/pins_v1.json"))["pins"]
EOS = 3


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write_shard(d, sid, docs=3, doc_len=4):
    """A real shard-v1 triple (manifest, payload, index) in folder d."""
    toks = []
    idx = [0]
    for i in range(docs):
        toks += [7 + i] * (doc_len - 1) + [EOS]
        idx.append(len(toks))
    n = len(toks)
    header = np.zeros(256, dtype="<i4")
    header[:3] = [20261025, 2, n]
    payload = header.tobytes() + np.asarray(toks, dtype="<u4").tobytes()
    idx_path = d / f"{sid}.idx.npy"
    np.save(idx_path, np.asarray(idx, dtype=np.int64))
    (d / f"{sid}.bin").write_bytes(payload)
    man = {"shard_id": sid, "pack_id": "pk", "split": "train", "token_count": n, "doc_count": docs, "eos_token_id": EOS,
           "payload_uri": f"{sid}.bin", "payload_sha256": sha(payload), "index_uri": f"{sid}.idx.npy", "index_sha256": sha(idx_path.read_bytes())}
    (d / f"{sid}.json").write_text(json.dumps(man))
    return [f"{sid}{e}" for e in (".json", ".bin", ".idx.npy")]


VALID_REQUEST = '{"pack":"p0","source_list":null,"registry":null,"lanes":null,"max_parts":"","min_bytes":"","pick_smallest":"","piece_bytes":"","split_bytes":"","sources":null,"allocation_catalog":""}'   # V10-LD-002: the request record is a checked object


class Verify(unittest.TestCase):
    def make_store(self, root, list_payload=True):
        store = root / "corpus" / "shared"
        listed = []
        for attempt, committed in (("a-000", True), ("b-000", False)):
            d = store / "out" / "p0" / attempt
            d.mkdir(parents=True)
            names = write_shard(d, "pk-train-000000")
            if committed:
                for n in names:
                    if n.endswith(".bin") and not list_payload:
                        continue
                    data = (d / n).read_bytes()
                    listed.append({"key": f"out/p0/{attempt}/{n}", "bytes": len(data), "sha256": sha(data)})
        (store / "done").mkdir(parents=True)
        pins = {k: "x" for k in ("dictionary_sha256", "encoder_sha256", "tokenizer_sha256")}
        pins["cleaner_sha256"] = PINS["cleaner_sha256"]
        (store / "done" / "p0.json").write_text(json.dumps({"part": "p0", "outputs": listed, "pins": pins, "counts": {"tokens": 1}}))
        return store, root

    def run_verify(self, store, base):
        return subprocess.run([sys.executable, str(VERIFY), str(store), str(base), "r", "pk", "c", "1"], cwd=REPO, capture_output=True, text=True)

    def test_v7_a_committed_manifest_with_an_omitted_index_fails_even_when_another_shard_is_valid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root)
            d = store / "out" / "p0" / "a-000"
            names = write_shard(d, "pk-train-000001")                          # a second committed shard whose index the marker does not list
            marker = store / "done" / "p0.json"
            m = json.loads(marker.read_text())
            for n in names:
                if n.endswith(".idx.npy"):
                    continue
                data = (d / n).read_bytes()
                m["outputs"].append({"key": f"out/p0/a-000/{n}", "bytes": len(data), "sha256": sha(data)})
            marker.write_text(json.dumps(m))
            r = self.run_verify(store, base)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertNotEqual(r.returncode, 0)
            self.assertTrue(any("index" in p for p in res["problems"]), res["problems"])     # the valid first shard does not hide it

    def bind(self, base, run="r"):
        tool = REPO / "teams" / "02-data-b" / "pipeline" / "upload" / "transfer_tools.py"
        return subprocess.run([sys.executable, "-I", str(tool), "bind", "--root", str(base), "--run", run, "--lab-repo", str(REPO)], capture_output=True, text=True)

    def test_v8_ld002_a_verification_that_fails_leaves_no_current_success_for_the_transfer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root)
            self.assertEqual(self.run_verify(store, base).returncode, 0)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertEqual(res["state"], "verified")
            self.assertEqual(self.bind(base).returncode, 0)                                   # the real caller accepts the good result
            (store / "done" / "p0.json").write_text("{ not json")                              # a malformed marker, then verify again
            r = self.run_verify(store, base)
            self.assertNotEqual(r.returncode, 0)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertNotEqual(res["state"], "verified")                                       # the old success is gone
            b = self.bind(base)
            self.assertNotEqual(b.returncode, 0)
            self.assertIn("not a successful verification", b.stderr + b.stdout)

    def test_v9_ld002_the_result_seals_the_digests_of_the_operational_records_and_the_transfer_checks_them(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root)
            names = ("queue.jsonl", "queue.jsonl.admission.json", "queue.jsonl.request.json", "verify_sample.json")
            for n in names:
                (base / n).write_text(VALID_REQUEST if n.endswith("request.json") else f"{n} v1")
            self.assertEqual(self.run_verify(store, base).returncode, 0)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertEqual(sorted(res["records"]), sorted(names))
            tool = REPO / "teams" / "02-data-b" / "pipeline" / "upload" / "transfer_tools.py"
            def records():
                return subprocess.run([sys.executable, "-I", str(tool), "records", "--root", str(base), "--run", "r"], capture_output=True, text=True)
            (base / "STATE").write_text("done 5 0\n")
            self.assertEqual(records().returncode, 0)
            (base / "verify_sample.json").write_text("changed")
            self.assertIn("verify_sample.json", records().stderr)
            (base / "verify_sample.json").write_text("verify_sample.json v1")
            (base / "STATE").write_text("failed 5 4\n")
            self.assertNotEqual(records().returncode, 0)

    def test_v8_ld002_an_interrupted_verification_does_not_keep_the_old_success(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root)
            self.assertEqual(self.run_verify(store, base).returncode, 0)
            for f in (store / "out" / "p0" / "a-000").glob("*.idx.npy"):
                f.unlink()                                                                       # a listed object is missing
            self.run_verify(store, base)
            self.assertNotEqual(json.loads((base / "RESULT.json").read_text())["state"], "verified")

    def test_v8_ld002_bind_refuses_a_changed_run_a_changed_marker_and_a_changed_object_listing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root)
            self.assertEqual(self.run_verify(store, base).returncode, 0)
            self.assertNotEqual(self.bind(base, run="other").returncode, 0)                    # another run id
            marker = store / "done" / "p0.json"
            original = marker.read_text()
            m = json.loads(original)
            m["counts"] = {"tokens": 2}
            marker.write_text(json.dumps(m))                                                   # a changed done marker: its digest differs
            b = self.bind(base)
            self.assertNotEqual(b.returncode, 0)
            self.assertIn("done markers", b.stderr + b.stdout)
            marker.write_text(original)
            self.assertEqual(self.bind(base).returncode, 0)

    def test_an_orphan_attempt_is_not_hashed_or_counted_and_the_shard_is_checked_in_place(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root)
            r = self.run_verify(store, base)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertEqual(res["problems"], [], r.stdout + r.stderr)
            self.assertEqual(res["shards"], 1)                                  # the orphan attempt's shard is not a second shard
            paths = [f["path"] for f in res["files"]]
            self.assertEqual(len(paths), 3)
            self.assertTrue(all("a-000" in p for p in paths), paths)           # only committed objects are listed
            self.assertEqual(len(res["shard_checks"]), 1)
            self.assertFalse(list(base.glob("tmp*")), "a copy or link folder was left behind")

    def test_no_payload_is_copied_or_linked_to_check_a_shard(self):
        import importlib
        sys.path.insert(0, str(REPO / "teams/02-data-b/pipeline"))
        csv1 = importlib.import_module("check_shard_v1")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_shard(d, "s1")
            with mock.patch("shutil.copyfile") as cp, mock.patch("shutil.copy") as cp2, mock.patch("os.symlink") as ln:
                _, rep = csv1.check_manifest(d / "s1.json")
            self.assertEqual(rep["problems"], [])
            self.assertFalse(cp.called or cp2.called or ln.called)

    def test_a_committed_object_that_differs_from_its_marker_is_a_problem(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root)
            (store / "out" / "p0" / "a-000" / "pk-train-000000.bin").write_bytes(b"tampered!")
            self.run_verify(store, base)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertTrue(any("differs from the done marker" in p for p in res["problems"]), res["problems"])

    def test_a_manifest_whose_payload_is_not_a_committed_object_fails_with_a_useful_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root, list_payload=False)       # the payload sits on disk but no marker lists it
            self.run_verify(store, base)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertTrue(any("does not list" in p or "not a committed object" in p for p in res["problems"]), res["problems"])
            self.assertEqual(res["shards"], 0)


if __name__ == "__main__":
    unittest.main()


class SharedPredicate(unittest.TestCase):
    def test_the_verifier_and_the_loader_use_the_same_manifest_name_rule(self):
        sys.path.insert(0, str(REPO / "teams" / "01-data-a" / "pipeline"))
        import store_layout
        text = (REPO / "teams" / "06-performance" / "dataio" / "mixture" / "shards.py").read_text(encoding="utf-8")
        self.assertIn(store_layout.SHARD_MANIFEST_NAME.pattern, text.replace('r"', '"'), "the loader's SHARD_NAME differs from the shared rule")
        self.assertTrue(store_layout.is_shard_manifest("en-validation-000003.json"))
        self.assertFalse(store_layout.is_shard_manifest("en-validation-000003.quality.json"))
