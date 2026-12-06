"""Step 3b: exact check, heldout_v1 docs against the decoded train docs of the proxy shard set.
Key = sha256 of " ".join(NFC(text).split()) (NFC only, whitespace-normalised). Outputs counts and ids only, never text.
  python -I h1_exact_check.py <heldout_v1.jsonl> <work/text dir> <out.json>
"""
import sys, json, hashlib, unicodedata, glob
import pyarrow.parquet as pq

def key(t):
    return hashlib.sha256(" ".join(unicodedata.normalize("NFC", t).split()).encode("utf-8")).hexdigest()

held_path, text_dir, out = sys.argv[1:4]
held = {}
n_held = 0
for line in open(held_path, encoding="utf-8"):
    if line.strip():
        r = json.loads(line); n_held += 1
        held.setdefault(key(r["text"]), []).append(r["id"])
res = {"heldout_docs": n_held, "heldout_distinct_keys": len(held), "sets": {}}
hits = []
counts = {"train": [0, 0], "validation": [0, 0]}  # docs, shards
empty = 0
for f in sorted(glob.glob(f"{text_dir}/*.text.parquet")):
    t = pq.read_table(f, columns=["doc_id", "text", "split", "shard_id"])
    ids, texts, splits = t.column("doc_id").to_pylist(), t.column("text").to_pylist(), t.column("split").to_pylist()
    sid = t.column("shard_id")[0].as_py()
    sp = splits[0]
    counts[sp][1] += 1
    for d, x in zip(ids, texts):
        counts[sp][0] += 1
        k = key(x)
        if k in held:
            hits.append({"split": sp, "shard_id": sid, "doc_id": d, "heldout_ids": held[k]})
res["docs_hashed"] = {k: {"docs": v[0], "shards": v[1]} for k, v in counts.items()}
res["matches"] = {s: sum(1 for h in hits if h["split"] == s) for s in ("train", "validation")}
res["hits"] = hits
json.dump(res, open(out, "w"), indent=1, sort_keys=True)
print(json.dumps({k: v for k, v in res.items() if k != "hits"}))
