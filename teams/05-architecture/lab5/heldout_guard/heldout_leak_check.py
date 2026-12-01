"""Check the loader's train shards against the held-out file a run scores on (TSAI's review of #1006, 30 Nov).

Data A's leak check (teams/01-data-a/shards/leak_check.py) compares train shards with Data A's *validation shards*.
A G5 run scores on `--heldout-data` (heldout_v1.jsonl), a different set. This runs the same check against that file:

  python -I teams/05-architecture/lab5/heldout_guard/heldout_leak_check.py --train <shard dir> [<dir> ...] \
      --heldout teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --tokenizer <tokenizer.json> --out <dir>

The train shards are keyed by Data A's own code (`leak_check.key_shard`: the manifest's file hashes, header, index and
EOS checks, then the keys). Each held-out document is encoded with the same tokenizer (no special tokens) and keyed the
same way:
  tokens  blake2b-128 of its token ids (uint32 little-endian); every match is confirmed on the two token arrays
  h1      blake2b-128 of dedup's H1 key of the decoded tokens (dedup/h1_sha256.py)
The doc_id level does not apply: the held-out file has no shard doc_id.

Writes in --out (IDs, counts and hashes only, never text):
  leaks.csv          one row per leaking (held-out doc, train doc) pair: levels, held-out line, train shard_id, doc index
  leak_summary.json  Data A's layout (passed, settings, sets.train with its shard_list_sha256, leaks, shards) plus
                     `heldout_sets`: [{path, sha256, docs, tokens, empty_h1}]. The trainer's guard (#1006) needs the
                     sha256 of the file the run scores to appear there, with zero leaks.
Exit code 0: no leak; 1: a leak; 2: refused (no train shard; the tokenizer is not the shards').
"""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

TEAM = Path(__file__).resolve().parents[2]
DATA_A = TEAM.parent / "01-data-a" / "shards"
sys.path.insert(0, str(DATA_A))
import leak_check as L  # noqa: E402  (Data A's code; also puts dedup/ on the path)
from h1_sha256 import NORMALIZE_ID, h1_key  # noqa: E402

LEVELS = ("tokens", "h1")


def train_shards(dirs):
    """{shard_id: (folder, manifest)} of every train shard manifest under the folders."""
    out = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*.json")):
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if not isinstance(m, dict) or not all(k in m for k in L.REQUIRED) or m.get("split") != "train":
                continue
            if m["shard_id"] in out:
                raise L.Refused(f"shard {m['shard_id']} appears twice")
            out[m["shard_id"]] = (f.parent, m)
    if not out:
        raise L.Refused("no train shard under " + ", ".join(map(str, dirs)))
    return out


def heldout_keys(path, tok):
    """Per held-out document: (token ids, {level: key or None})."""
    docs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ids = np.array(tok.encode(json.loads(line)["text"], add_special_tokens=False).ids, dtype="<u4")
        h = h1_key(tok.decode(ids.tolist(), skip_special_tokens=False))
        docs.append((ids, {"tokens": L.key_of(ids.tobytes()), "h1": L.key_of(h.encode("utf-8")) if h else None}))
    return docs


def check(train_dirs, heldout, tokenizer_path, out):
    out = Path(out)
    for name in (L.SUMMARY_OUT, L.LEAKS_OUT):
        (out / name).unlink(missing_ok=True)
    shards = train_shards(train_dirs)
    shas = sorted({m.get("tokenizer_sha256") for _, m in shards.values()}, key=str)
    tok_sha = L.sha256(tokenizer_path)
    if len(shas) != 1 or tok_sha != shas[0]:
        raise L.Refused(f"{tokenizer_path}: sha256 {tok_sha}; the shards' tokenizer_sha256 is {', '.join(map(str, shas))}")
    tok = L.tokenizer(str(Path(tokenizer_path).resolve()))
    docs = heldout_keys(heldout, tok)
    hmap = {level: {} for level in LEVELS}
    for n, (_, keys) in enumerate(docs):
        for level in LEVELS:
            if keys[level] is not None:
                hmap[level].setdefault(keys[level], []).append(n)
    pairs = {}
    for sid in sorted(shards):
        folder, m = shards[sid]
        got, problem, keys = L.key_shard((str(folder), m, str(Path(tokenizer_path).resolve())))
        if problem:
            raise L.Refused(f"{sid}: {problem}")
        for level in LEVELS:
            for k, key in enumerate(keys[level]):
                for h in hmap[level].get(key, ()) if key is not None else ():
                    pairs.setdefault((h, sid, k), set()).add(level)
    collisions = 0
    for (h, sid, k), levels in list(pairs.items()):
        if "tokens" in levels and not np.array_equal(docs[h][0], L.doc_tokens(shards[sid][0], shards[sid][1], k)):
            collisions += 1
            levels.discard("tokens")
            if not levels:
                del pairs[(h, sid, k)]
    entries = {sid: {"set": "train", "payload_sha256": m["payload_sha256"], "dataset_version": m.get("dataset_version"),
                     "docs": m["doc_count"], "tokens": m["token_count"]} for sid, (_, m) in sorted(shards.items())}
    summary = {
        "passed": not pairs,
        "kind": "train shards against the held-out file a run scores (#1006 follow-up)",
        "settings": {"levels": list(LEVELS), "key": f"blake2b, {L.KEY_BYTES} bytes", "h1_normalize_id": NORMALIZE_ID,
                     "tokenizer_sha256": tok_sha, "code_sha256": L.sha256(Path(__file__).resolve()),
                     "data_a_leak_check_sha256": L.sha256(DATA_A / "leak_check.py")},
        "sets": {"train": {"shard_list_sha256": L.shard_list_sha256(entries), "shards": len(entries),
                           "docs": sum(e["docs"] for e in entries.values()), "tokens": sum(e["tokens"] for e in entries.values()),
                           "dataset_versions": sorted({str(e["dataset_version"]) for e in entries.values()})}},
        "heldout_sets": [{"path": str(heldout), "sha256": L.sha256(heldout), "docs": len(docs),
                          "tokens": int(sum(len(ids) for ids, _ in docs)),
                          "empty_h1": sum(keys["h1"] is None for _, keys in docs)}],
        "leaks": {"pairs": len(pairs), "heldout_docs": len({h for h, _, _ in pairs}),
                  "train_docs": len({(s, k) for _, s, k in pairs}),
                  "by_level": {level: {"pairs": sum(level in ls for ls in pairs.values())} for level in LEVELS}},
        "hash_collisions": collisions,
        "shards": entries,
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / L.LEAKS_OUT).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["levels", "heldout_line", "train_shard_id", "train_doc_index"])
        w.writerows(sorted(["+".join(x for x in LEVELS if x in ls), h + 1, s, k] for (h, s, k), ls in pairs.items()))
    tmp = out / (L.SUMMARY_OUT + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out / L.SUMMARY_OUT)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", nargs="+", required=True, help="folders of the loader's train shards")
    ap.add_argument("--heldout", required=True, help="the held-out JSONL file the run scores (--heldout-data)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        s = check(a.train, a.heldout, a.tokenizer, a.out)
    except L.Refused as e:
        print("refused:", e)
        return 2
    print(f"{'passed' if s['passed'] else 'LEAK'}: {s['leaks']['pairs']} pairs; {s['heldout_sets'][0]['docs']} held-out "
          f"docs against {s['sets']['train']['shards']} train shards ({s['sets']['train']['docs']} docs)")
    return 0 if s["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
