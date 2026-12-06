"""Fixtures: tiny synthetic shard-v1 sets (written with Team 6's `write_shard` for the .bin), a synthetic tokenizer.json."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROXY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROXY))
from common import P1536_SHA256, TEAMS  # noqa: E402

sys.path.insert(0, str(TEAMS / "06-performance"))
from dataio.prepare_fineweb import write_shard  # noqa: E402

BOS, EOS, VOCAB = 130725, 130822, 131072


def write_synthetic_shards(root, packs, split="train", seed=0, shard_docs=40, text_vocab=900):
    """packs: {pack_id: (lane, n_docs, mean_len)}. Documents are random ids in [1, text_vocab) + EOS, with distinct lengths.
    Returns {pack_id: [doc token arrays]} (EOS included), in shard order."""
    import pandas as pd
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    docs_by_pack = {}
    for pack, (lane, n_docs, mean_len) in packs.items():
        docs = [np.concatenate([rng.integers(1, text_vocab, size=max(1, int(rng.integers(mean_len // 2, mean_len * 3 // 2 + 1)))), [EOS]])
                for _ in range(n_docs)]
        docs_by_pack[pack] = docs
        for k, lo in enumerate(range(0, n_docs, shard_docs)):
            chunk = docs[lo:lo + shard_docs]
            sid = f"{pack}-{split}-{k:06d}"
            flat = np.concatenate(chunk)
            write_shard(root / f"{sid}.bin", flat)
            idx = np.concatenate([[0], np.cumsum([len(d) for d in chunk])]).astype(np.int64)
            np.save(root / f"{sid}.idx.npy", idx)
            lens = [len(d) for d in chunk]
            pd.DataFrame({"doc_id": [f"{pack}-{lo + i}" for i in range(len(chunk))], "input_part": 0, "input_row": range(len(chunk)),
                          "n_tokens": lens, "n_chars": [5 * n for n in lens], "n_bytes": [5 * n for n in lens],
                          "n_raw_bytes": [7 * (n - 1) + 3 for n in lens], "lang_label": "x"}).to_parquet(root / f"{sid}.docs.parquet")
            m = {"schema_version": "shard-v1", "dataset_version": "synthetic", "shard_id": sid, "format": "brahmic_u32_v2+doc_index",
                 "token_dtype": "uint32", "payload_bytes": 1024 + 4 * len(flat), "doc_count": len(chunk), "token_count": int(len(flat)),
                 "eos_token_id": EOS, "tokenizer_sha256": P1536_SHA256, "pack_id": pack, "capability_lane": lane, "split": split}
            (root / f"{sid}.json").write_text(json.dumps(m))
    return docs_by_pack


@pytest.fixture
def synth_tokenizer(tmp_path):
    p = tmp_path / "tokenizer_synth.json"
    p.write_text(json.dumps({"model": {"vocab": {"a": 0}}, "added_tokens": [
        {"id": BOS, "content": "<|begin_of_text|>"}, {"id": EOS, "content": "<|endoftext|>"}, {"id": VOCAB - 1, "content": "<|last|>"}]}))
    return p


LANE_PACKS = {  # two packs in english (3:1 tokens), one pack in each other lane, two in indic
    "en-a": ("english", 300, 60), "en-b": ("english", 100, 60), "code-a": ("code", 200, 60), "cadj-a": ("code-adjacent", 150, 60),
    "math-a": ("math", 200, 60), "sci-a": ("science", 200, 60), "ind-hi": ("indic", 200, 60), "ind-bn": ("indic", 100, 60),
}


@pytest.fixture(scope="session")
def synth_train(tmp_path_factory):
    root = tmp_path_factory.mktemp("shards_train")
    docs = write_synthetic_shards(root, LANE_PACKS, "train", seed=1)
    return root, docs


LANE_ID_BASE = {"code": 1000, "code-adjacent": 2000, "english": 3000, "indic": 4000, "math": 5000, "science": 6000}  # token ids per lane


def write_lane_shards(root, doc_lengths, seed=0):
    """One pack per lane, document lengths (tokens, EOS included) given per lane; the text ids of a lane lie in
    [LANE_ID_BASE, LANE_ID_BASE + 900), so the lane of a target token is its id // 1000 - 1. Train split only, no docs.parquet."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for lane, lens in doc_lengths.items():
        pack = f"{lane}-x"
        docs = [np.concatenate([rng.integers(LANE_ID_BASE[lane], LANE_ID_BASE[lane] + 900, int(n) - 1), [EOS]]) for n in lens]
        flat = np.concatenate(docs)
        sid = f"{pack}-train-000000"
        write_shard(root / f"{sid}.bin", flat)
        np.save(root / f"{sid}.idx.npy", np.concatenate([[0], np.cumsum([len(d) for d in docs])]).astype(np.int64))
        (root / f"{sid}.json").write_text(json.dumps({
            "schema_version": "shard-v1", "shard_id": sid, "pack_id": pack, "capability_lane": lane, "split": "train",
            "tokenizer_sha256": P1536_SHA256, "token_count": int(len(flat)), "doc_count": len(docs), "eos_token_id": EOS}))
