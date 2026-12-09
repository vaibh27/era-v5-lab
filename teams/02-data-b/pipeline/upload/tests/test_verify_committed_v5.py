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


class Verify(unittest.TestCase):
    def make_store(self, root, list_payload=True):
        store = root / "corpus" / "shared"
        listed = []
        for attempt, committed in (("a-000", True), ("b-000", False)):
            d = store / "out" / "p0" / attempt
            d.mkdir(parents=True)
            names = write_shard(d, "s0")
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
            (store / "out" / "p0" / "a-000" / "s0.bin").write_bytes(b"tampered!")
            self.run_verify(store, base)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertTrue(any("differs from the done marker" in p for p in res["problems"]), res["problems"])

    def test_a_manifest_whose_payload_is_not_a_committed_object_fails_with_a_useful_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root, list_payload=False)       # the payload sits on disk but no marker lists it
            self.run_verify(store, base)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertTrue(any("not a committed object" in p for p in res["problems"]), res["problems"])
            self.assertEqual(res["shards"], 0)


if __name__ == "__main__":
    unittest.main()
