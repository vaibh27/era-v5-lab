"""piece_check.py reads G1 shards written before and after Data A's R5 (tokenizer sha256 in header slots 3-10).

CPU only, tiny fake shards: a .bin (256-slot int32 header + uint32 tokens), its .json manifest and .idx.npy offsets.
"""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab5" / "packed_rows"))
import piece_check  # noqa: E402

EOS = piece_check.EOS
SHA = hashlib.sha256(b"a stand-in tokenizer.json").hexdigest()
DOCS = [[11, 12, EOS], [13, EOS], [14, 15, 16, EOS]]


def write_shard(folder, sha_in_header=None, manifest_sha=None, slot=None):
    """A two-file shard of DOCS; sha_in_header goes into slots 3-10, slot=(i, v) sets one more header slot."""
    tokens = np.array([t for d in DOCS for t in d], dtype="<u4")
    header = np.zeros(256, dtype="<i4")
    header[:3] = [20261025, 2, len(tokens)]
    if sha_in_header is not None:
        header[3:11] = np.frombuffer(bytes.fromhex(sha_in_header), dtype="<i4")
    if slot is not None:
        header[slot[0]] = slot[1]
    path = Path(folder) / "xx-test-train-000000.bin"
    path.write_bytes(header.tobytes() + tokens.tobytes())
    meta = {"token_count": len(tokens), "eos_token_id": EOS}
    if manifest_sha is not None:
        meta["tokenizer_sha256"] = manifest_sha
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")
    np.save(path.with_name(path.name[:-4] + ".idx.npy"), np.cumsum([0] + [len(d) for d in DOCS]).astype(np.int64))
    return path


class HeaderAcrossR5(unittest.TestCase):
    def read(self, **kw):
        with TemporaryDirectory() as d:
            tokens, offsets = piece_check.shard_documents(write_shard(d, **kw))
            docs = [tokens[int(offsets[i]):int(offsets[i + 1])].tolist() for i in range(len(offsets) - 1)]
            del tokens          # a memmap: release the file before the folder is removed (Windows)
            return docs

    def refused(self, **kw):
        with TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as caught:
                piece_check.shard_documents(write_shard(d, **kw))
            return str(caught.exception)

    def test_pre_r5_zeros_pass(self):
        """corpus-v1 / sample-1pct: slots 3-10 zero, no sha in the manifest."""
        self.assertEqual(self.read(), DOCS)

    def test_zeros_pass_with_a_manifest_sha(self):
        """An older shard whose manifest gained tokenizer_sha256 still reads (zeros are accepted)."""
        self.assertEqual(self.read(manifest_sha=SHA), DOCS)

    def test_r5_sha_matching_the_manifest_passes(self):
        self.assertEqual(self.read(sha_in_header=SHA, manifest_sha=SHA), DOCS)

    def test_sha_byte_layout(self):
        """Slots 3-10 are the 32 raw sha256 bytes, read back as Aneesha's header[3:11].astype('<i4').tobytes().hex()."""
        with TemporaryDirectory() as d:
            raw = write_shard(d, sha_in_header=SHA, manifest_sha=SHA).read_bytes()
        self.assertEqual(raw[12:44].hex(), SHA)

    def test_wrong_sha_fails(self):
        other = hashlib.sha256(b"another tokenizer").hexdigest()
        self.assertIn("slots 3-10", self.refused(sha_in_header=other, manifest_sha=SHA))

    def test_sha_in_header_without_one_in_the_manifest_fails(self):
        self.assertIn("slots 3-10", self.refused(sha_in_header=SHA))

    def test_nonzero_slot_11_fails(self):
        self.assertIn("slot 11", self.refused(sha_in_header=SHA, manifest_sha=SHA, slot=(11, 1)))

    def test_nonzero_last_slot_fails(self):
        self.assertIn("slot 255", self.refused(slot=(255, 7)))

    def test_slots_0_to_2_still_checked(self):
        self.assertIn("slots 0-2", self.refused(slot=(1, 3)))   # version 3
        self.assertIn("slots 0-2", self.refused(slot=(2, 99)))  # token count not the manifest's


if __name__ == "__main__":
    unittest.main()
