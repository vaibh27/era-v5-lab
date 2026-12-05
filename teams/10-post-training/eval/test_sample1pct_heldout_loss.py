"""Tests for sample1pct_heldout_loss.py on tiny synthetic shards in the sample-1pct layout. CPU. Run:
python -m pytest -q teams/10-post-training/eval/test_sample1pct_heldout_loss.py"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sample1pct_heldout_loss as h  # noqa: E402

V = 1000


def make_sample(root: Path, packs: dict):
    """packs: {pack_id: [doc token lists without EOS]} -> validation shards with header, index and metadata."""
    (root / "shards").mkdir(parents=True)
    refs = []
    for pack, docs in packs.items():
        sid = f"{pack}-validation-000000"
        toks, idx = [], [0]
        for d in docs:
            toks += list(d) + [h.EOS]
            idx.append(len(toks))
        header = np.zeros(h.HEADER_WORDS, dtype=np.uint32)
        header[:3] = [20261025, 2, len(toks)]
        np.concatenate([header, np.array(toks, dtype=np.uint32)]).tofile(root / "shards" / f"{sid}.bin")
        np.save(root / "shards" / f"{sid}.idx.npy", np.array(idx, dtype=np.int64))
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        meta = {"shard_id": sid, "pack_id": pack, "split": "validation", "language": "en", "domain": "web",
                "capability_lane": "general", "license": "test", "doc_count": len(docs), "token_count": len(toks),
                "payload_uri": f"{sid}.bin", "payload_sha256": sha(root / "shards" / f"{sid}.bin"),
                "index_uri": f"{sid}.idx.npy", "index_sha256": sha(root / "shards" / f"{sid}.idx.npy")}
        (root / "shards" / f"{sid}.json").write_text(json.dumps(meta))
        refs.append({"shard_id": sid})
    (root / "shards_manifest.json").write_text(json.dumps({"eos_token_id": h.EOS, "format": "brahmic_u32_v2+doc_index",
                                                           "shards": refs}))
    return root


def uniform(ids, valid):
    n = int((valid[:, 1:] & valid[:, :-1]).sum())
    return torch.tensor(n * math.log(V)), n


def test_uniform_model_gives_log_vocab_and_counts_every_token_but_the_first(tmp_path):
    root = make_sample(tmp_path / "s", {"a": [[1, 2, 3], [4, 5]], "b": [[7] * 10]})
    r = h.run(root, uniform, block_size=8)
    pa = {p["pack"]: p for p in r["packs"]}
    assert pa["a"]["docs"] == 2 and pa["a"]["tokens"] == 7 and pa["a"]["scored_tokens"] == 5  # 7 tokens - 2 firsts
    assert pa["b"]["scored_tokens"] == 10
    assert pa["a"]["mean_nll"] == pytest.approx(math.log(V)) and r["summary"]["scored_tokens"] == 15


def test_windows_overlap_by_one_so_every_target_is_scored_once():
    doc = list(range(20))
    w = list(h.windows(doc, 8))
    assert all(len(x) <= 8 for x in w) and w[0][-1] == w[1][0]
    assert sum(len(x) - 1 for x in w) == len(doc) - 1
    assert list(h.windows([5], 8)) == []  # a one-token document has no target


def test_the_value_depends_on_the_tokens_not_only_the_count(tmp_path):
    root = make_sample(tmp_path / "s", {"a": [[1, 2, 3, 4]]})

    def by_token(ids, valid):  # NLL of a target is its id / 10, so the sum is checkable by hand
        m = valid[:, 1:] & valid[:, :-1]
        return (ids[:, 1:].float() / 10 * m).sum(), int(m.sum())
    r = h.run(root, by_token, block_size=3)  # windows [1,2,3] and [3,4,EOS-window]: targets 2,3,4,EOS
    expect = (2 + 3 + 4 + h.EOS) / 10
    assert r["packs"][0]["sum_nll"] == pytest.approx(expect) and r["packs"][0]["scored_tokens"] == 4


def test_a_changed_shard_is_refused_before_any_token_is_read(tmp_path):
    root = make_sample(tmp_path / "s", {"a": [[1, 2, 3]]})
    p = root / "shards" / "a-validation-000000.bin"
    raw = bytearray(p.read_bytes())
    raw[-8] ^= 1
    p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="recorded sha256"):
        h.run(root, uniform, block_size=8)


def test_small_packs_are_flagged_and_the_report_lists_every_pack(tmp_path):
    root = make_sample(tmp_path / "s", {"a": [[1, 2, 3]], "b": [[1] * 2000]})
    r = h.run(root, uniform, block_size=512)
    flags = {p["pack"]: p["small_sample"] for p in r["packs"]}
    assert flags == {"a": True, "b": False}
    md = h.to_markdown(r, {"model_label": "toy"})
    assert "`a`" in md and "`b`" in md and "small sample" in md and "—" not in md


def test_a_manifest_with_another_eos_or_format_is_refused(tmp_path):
    root = make_sample(tmp_path / "s", {"a": [[1, 2]]})
    m = json.loads((root / "shards_manifest.json").read_text())
    m["eos_token_id"] = 1
    (root / "shards_manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        h.validation_shards(root)
