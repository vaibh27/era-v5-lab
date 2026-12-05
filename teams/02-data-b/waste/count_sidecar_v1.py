#!/usr/bin/env python3
"""count_sidecar_v1.py - count the Indic text once: one pass over the shards, one sidecar per shard.

Design 3, item 3 (#1157): Data B counts the same text in three scripts (#1041 cap_shards.py, #1061
lang_label_check.py, #1126 indic_quality.py). This pass decodes each Indic train shard once, counts everything those
scripts count, and writes <out-dir>/<shard_id>.count.parquet, one row per document, ids and counts only (no text):

  doc_id         the shard's .docs.parquet doc_id, same order
  n_tokens       tokens with EOS, as the manifest's token_count
  latin_tokens   tokens with an ASCII letter (cap_shards.py)
  script_mix     cap_shards.classify: native, code_mixed, english_heavy, latin_other or romanised
  contains       a romanised segment with Latin words (doc_detector.decide)
  seg_tokens     tokens overlapping such segments (cap_shards.segment_tokens); 0 when contains is false
  letters        Unicode L and M characters (lang_id.letter_counts' total)
  latin_letters  of those, Latin letters (lang_id.LATIN_LETTER, as latin_share counts them)
  <Script>       of those, letters in each script of lang_id.SCRIPT_RANGES (Devanagari, Bengali, ... Malayalam)

Letters are counted on the decoded text as it is (lang_id.py's way). The schema metadata pins what the counts came
from: the shard's payload and doc-list sha256, the tokenizer, the thresholds file and cap_shards.code_sha256().
cap_shards.py --sidecar-dir refuses a sidecar when any of them differs.

Seconds are this process's CPU seconds (time.process_time), so tokens per CPU second is tokens per second per core.
Stages per shard: read (check against the manifest, decode), mix (script_mix and segment tokens), letters, write.

Usage (python3 with numpy and pyarrow), from teams/02-data-b/waste:
  python3 -I count_sidecar_v1.py --shards-dir <shards> --tokenizer <p1536 tokenizer.json> \\
      --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \\
      --thresholds ../romanised/codemix_thresholds_v1.json --out-dir sidecars
"""
import argparse
import json
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "romanised"))
sys.path.insert(0, str(HERE.parent / "audit"))
import cap_shards  # noqa: E402
import lang_id  # noqa: E402

SCRIPTS = list(lang_id.SCRIPT_RANGES)
STAGES = ["read", "mix", "letters", "write"]


def bucket(ch):
    """Column of one character: None (not a letter), 'other', 'latin' or a script name."""
    if unicodedata.category(ch)[0] not in "LM":
        return None
    if lang_id.LATIN_LETTER.match(ch):
        return "latin"
    return next((s for s in SCRIPTS if lang_id.in_script(ch, s)), "other")


def letter_columns(text, cache):
    """{letters, latin_letters, <Script>...} of one text; cache: character -> bucket, shared across documents."""
    out = dict.fromkeys(["letters", "latin_letters"] + SCRIPTS, 0)
    for ch, n in Counter(text).items():
        b = cache.get(ch, 0)
        if b == 0:
            b = cache[ch] = bucket(ch)
        if b is None:
            continue
        out["letters"] += n
        if b == "latin":
            out["latin_letters"] += n
        elif b != "other":
            out[b] += n
    return out


def byte_blob(table):
    """(all token bytes in one array, each id's offset in it, each id's length); specials have length 0."""
    lens = np.array([len(b or b"") for b in table], dtype=np.int64)
    blob = np.frombuffer(b"".join(b or b"" for b in table), dtype=np.uint8)
    return blob, np.concatenate([[0], np.cumsum(lens)[:-1]]), lens


CHUNK_TOKENS = 4_000_000  # bounds the byte-index array of one gather (8 bytes per text byte) to a few hundred MB


def decode_shard(tokens, starts, blob, off, lens, chunk=CHUNK_TOKENS):
    """The UTF-8 text of every document of a shard, EOS left out: one gather over the token bytes per chunk of whole
    documents of about `chunk` tokens (no Python loop over tokens). Same text as cap_shards.shard_docs' join."""
    texts, starts = [], starts.tolist()
    a = 0
    while a < len(starts) - 1:
        b = a + 1
        while b < len(starts) - 1 and starts[b + 1] - starts[a] <= chunk:
            b += 1
        tok = tokens[starts[a]:starts[b]]
        n = lens[tok]
        pos = np.repeat(off[tok] - (np.cumsum(n) - n), n) + np.arange(int(n.sum()))
        data = blob[pos].tobytes()
        bound = np.concatenate([[0], np.cumsum(n)])  # byte offset of each token in this chunk
        s0 = starts[a]
        texts += [data[bound[x - s0]:bound[y - 1 - s0]].decode("utf-8") for x, y in zip(starts[a:b], starts[a + 1:b + 1])]
        a = b
    return texts


def build(shards_dir, tokenizer, tok_sha, thresholds, out_dir):
    """Write one sidecar per Indic train shard. Returns {stage: {lang: [CPU seconds, docs, tokens]}}."""
    th = json.loads(Path(thresholds).read_text(encoding="utf-8"))
    th["function_words"] = set(th["english_function_words"].split())
    if cap_shards.sha256(tokenizer) != tok_sha:
        raise SystemExit(f"{tokenizer}: sha256 is not {tok_sha}")
    table = cap_shards.load_vocab(tokenizer)
    is_special = np.array([b is None for b in table])
    blob, off, lens = byte_blob(table)
    latin = np.array([any(65 <= c <= 90 or 97 <= c <= 122 for c in b or b"") for b in table])
    base = {"tokenizer_sha256": tok_sha, "thresholds_sha256": cap_shards.sha256(thresholds),
            "code_sha256": cap_shards.code_sha256(), "scripts": json.dumps(SCRIPTS),
            "made_by": "teams/02-data-b/waste/count_sidecar_v1.py"}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(lambda: defaultdict(lambda: [0.0, 0, 0]))
    cache = {}
    for mpath, _ in cap_shards.ind_train_manifests(shards_dir):
        t0 = time.process_time()
        m, tokens, starts, doc_ids = cap_shards.read_shard(mpath, tok_sha, len(table), is_special)
        texts = decode_shard(tokens, starts, blob, off, lens)
        docs = [(text, tokens[starts[j]:starts[j + 1] - 1]) for j, text in enumerate(texts)]
        t1 = time.process_time()
        rows = []
        for doc_id, (text, ids) in zip(doc_ids, docs):
            label, contains, seg = cap_shards.count_doc(text, lens[ids], th, f"{m['shard_id']} {doc_id}")
            rows.append({"doc_id": doc_id, "n_tokens": len(ids) + 1, "latin_tokens": int(latin[ids].sum()),
                         "script_mix": label, "contains": contains, "seg_tokens": seg or 0})
        t2 = time.process_time()
        for r, (text, _) in zip(rows, docs):
            r.update(letter_columns(text, cache))
        t3 = time.process_time()
        meta = {**base, "shard_id": m["shard_id"], "payload_sha256": m["payload_sha256"],
                "sample_metadata_sha256": m["sample_metadata_sha256"]}
        tab = pa.Table.from_pylist(rows).replace_schema_metadata(meta)
        pq.write_table(tab, out_dir / f"{m['shard_id']}{cap_shards.SIDECAR}")
        t4 = time.process_time()
        for stage, secs in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            s = stats[stage][m["language"]]
            s[0] += secs
            s[1] += len(doc_ids)
            s[2] += int(len(tokens))
        print(f"{m['shard_id']}: {len(doc_ids)} docs, {len(tokens)} tokens, "
              f"{t4 - t0:.2f} CPU s", flush=True)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--tokenizer-sha256", required=True)
    ap.add_argument("--thresholds", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    start = time.time()
    stats = build(a.shards_dir, a.tokenizer, a.tokenizer_sha256, a.thresholds, a.out_dir)
    print("stage | docs | tokens | CPU s | tokens/s/core")
    for stage in STAGES:
        secs = sum(v[0] for v in stats[stage].values())
        docs = sum(v[1] for v in stats[stage].values())
        toks = sum(v[2] for v in stats[stage].values())
        print(f"{stage} | {docs} | {toks} | {secs:.2f} | {toks / secs if secs else 0:,.0f}")
    print(f"wall time {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
