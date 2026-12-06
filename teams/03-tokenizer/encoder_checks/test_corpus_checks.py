"""T03 closure item 1, corpus scale: CPU test without data. A synthetic brahmic_u32_v2 shard is written from the fixture
cases, then corpus_checks reads it back. Run: python -m pytest -q teams/03-tokenizer/encoder_checks/test_corpus_checks.py"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tokenizers")
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t03_corpus_checks", HERE / "corpus_checks.py")
cc = importlib.util.module_from_spec(_spec)
sys.modules["t03_corpus_checks"] = cc
_spec.loader.exec_module(cc)
ec = cc.ec


def write_shard(folder, docs, eos=ec.EOS):
    """docs: lists of ids; each gets one eos appended, as Data A's writer does."""
    (folder / "shards").mkdir(parents=True)
    flat = [i for d in docs for i in d + [eos]]
    head = np.zeros(cc.HEADER, dtype=np.uint32)
    head[:3] = (cc.MAGIC, 2, len(flat))
    np.concatenate([head, np.array(flat, dtype=np.uint32)]).tofile(folder / "shards" / "t-000000.bin")
    np.save(folder / "shards" / "t-000000.idx.npy", np.cumsum([0] + [len(d) + 1 for d in docs]).astype(np.int64))
    (folder / "shards" / "t-000000.json").write_text(json.dumps({
        "shard_id": "t-000000", "payload_uri": "t-000000.bin", "index_uri": "t-000000.idx.npy", "doc_count": len(docs),
        "token_count": len(flat), "tokenizer_sha256": ec.sha_file(ec.RELEASE / "tokenizer.json")}))


@pytest.fixture(scope="module")
def enc():
    return ec.Encoder(ec.RELEASE / "tokenizer.json")


def ordinary(enc):
    return [enc.encode(t) for n, t in ec.FIXTURE if n != "specials_in_text"]


def test_shards_written_by_the_encoder_pass(tmp_path, enc):
    write_shard(tmp_path, ordinary(enc))
    res, info = cc.run(argparse.Namespace(sample_1pct=tmp_path, heldout=None))
    assert info["sample_1pct"]["docs"] == len(ec.FIXTURE) - 1
    assert all(ok for ok, _ in res.values()), res


def _byte_chars():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def test_a_wrong_id_or_an_interior_special_fails(tmp_path, enc):
    docs = ordinary(enc)
    docs[0] = docs[0][:2] + [ec.EOS] + docs[0][2:]                        # eos inside a document
    first = next(i for i in docs[1] if len(enc.table[i]) > 1)            # spell one multi-byte token as its single bytes:
    byte_id = {b: enc.json["model"]["vocab"][c] for b, c in _byte_chars().items()}   # same text, but not what the encoder writes
    k = docs[1].index(first)
    docs[1] = docs[1][:k] + [byte_id[b] for b in enc.table[first]] + docs[1][k + 1:]
    write_shard(tmp_path, docs)
    res, _ = cc.run(argparse.Namespace(sample_1pct=tmp_path, heldout=None))
    by = {k[:3]: ok for k, (ok, _) in res.items()}
    assert by["C1a"] is False and by["C1b"] is False


def test_a_shard_without_the_header_is_refused(tmp_path, enc):
    write_shard(tmp_path, ordinary(enc))
    b = tmp_path / "shards" / "t-000000.bin"
    b.write_bytes(b.read_bytes()[cc.HEADER * 4:])                         # ids only, as the sample-1pct README describes
    with pytest.raises(SystemExit, match="not a p1536 brahmic_u32_v2 shard"):
        list(cc.shard_docs(tmp_path))
