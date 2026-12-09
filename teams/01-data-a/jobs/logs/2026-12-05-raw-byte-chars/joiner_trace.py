"""Read-only: which cleaner v1.3 rules remove ZWNJ (U+200C) or ZWJ (U+200D) in Team 1's packs (English, code, math,
science), and whether each removal is a strip or goes with a span of text.

The script replays clean()'s loop (_run(): the pack's family rules, the shared F1, the shared cards, each only on the
packs SCOPE gives it) one rule at a time, on every sample-v0 document of those families that holds a joiner, and checks
that the end result equals clean(). Where a rule's output holds fewer joiners than its input, the two texts are aligned
with difflib, and each joiner that is not kept is:
  strip  the nearest non-joiner characters on both sides are kept (or it is at a document edge): removed on its own
  span   it leaves together with text next to it
Whole-document drops are counted apart, with the joiners of the dropped document. Each strip is listed by doc_id, rule,
offset in the text that rule receives, and the code points on either side. Counts, ids and code points only; no document
text is printed or written.

  python3 -I -B joiner_trace.py <clean.py> <sample v0 dir> <out.json>
"""
import difflib
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

FAMILIES = ("english", "code", "math", "sci")
JOINERS = {0x200C: "zwnj", 0x200D: "zwj"}
SELECT = r"[\x{200C}\x{200D}]"


def codepoints(s):
    return np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32)


def joiner_counts(s):
    return {"zwnj": s.count("‌"), "zwj": s.count("‍")}


def removed_joiners(a, b):
    """Joiners of a that are not kept in b, as (offset, kind, strip, left code point, right code point)."""
    cp = codepoints(a)
    kept = np.zeros(len(a), bool)
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            kept[i1:i2] = True
    is_j = (cp == 0x200C) | (cp == 0x200D)
    gone = np.flatnonzero(is_j & ~kept)
    other = np.flatnonzero(~is_j)  # nearest non-joiner neighbours, so a run of joiners counts as one place
    at = np.searchsorted(other, gone)
    left = np.where(at > 0, other[np.maximum(at - 1, 0)], -1) if len(other) else np.full(len(gone), -1)
    right = np.where(at < len(other), other[np.minimum(at, len(other) - 1)], len(a)) if len(other) else np.full(len(gone), len(a))
    left_kept = (left < 0) | kept[np.maximum(left, 0)]
    right_kept = (right >= len(a)) | kept[np.minimum(right, len(a) - 1)]
    strip = left_kept & right_kept
    lcp = np.where(left >= 0, cp[np.maximum(left, 0)], 0)
    rcp = np.where(right < len(a), cp[np.minimum(right, len(a) - 1)], 0)
    return [(int(g), JOINERS[int(cp[g])], bool(s), int(lc), int(rc)) for g, s, lc, rc in zip(gone, strip, lcp, rcp)]


def trace(clean, doc, out, strips):
    pack = doc["pack_id"]
    factories = (*clean._PIPELINES[clean._FAMILY[pack]], clean._shared_f1_rule, *clean._SHARED)
    d, final = dict(doc), None
    for make in factories:  # the same loop as clean._run()
        rid = clean._ID[make]
        if pack not in clean.SCOPE[rid]:
            continue
        action, text = make()(d)
        if action == "drop":
            r = out["rules"].setdefault(rid, {})
            for k, v in joiner_counts(doc["text"]).items():
                r[f"dropped_doc_{k}"] = r.get(f"dropped_doc_{k}", 0) + v
            r["dropped_docs"] = r.get("dropped_docs", 0) + 1
            final = ("drop", doc["text"])
            break
        before, after = joiner_counts(d["text"]), joiner_counts(text)
        if before != after:  # the rule changed the number of joiners
            r = out["rules"].setdefault(rid, {})
            r["docs_changed"] = r.get("docs_changed", 0) + 1
            for k in before:
                if after[k] > before[k]:
                    r[f"added_{k}"] = r.get(f"added_{k}", 0) + after[k] - before[k]
            for offset, kind, strip, lc, rc in removed_joiners(d["text"], text):
                key = f"{'strip' if strip else 'span'}_{kind}"
                r[key] = r.get(key, 0) + 1
                if strip:
                    strips.append({"pack": pack, "doc_id": doc["doc_id"], "rule": rid, "joiner": kind, "offset": offset,
                                   "left": f"U+{lc:04X}" if lc else "edge", "right": f"U+{rc:04X}" if rc else "edge"})
        d["text"] = text
    if final is None:
        final = ("fix" if d["text"] != doc["text"] else "keep", d["text"])
    out["match_clean"] += final == clean.clean(doc)
    out["docs"] += 1
    if final[0] != "drop":
        for k, v in joiner_counts(doc["text"]).items():
            out[f"kept_before_{k}"] += v
        for k, v in joiner_counts(final[1]).items():
            out[f"kept_after_{k}"] += v


def main(clean_path, root, out_path):
    spec = importlib.util.spec_from_file_location("clean_v13_copy", clean_path)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    t0, result, strips = time.monotonic(), {}, []
    for pack in sorted(os.listdir(root)):
        if clean._FAMILY.get(pack) not in FAMILIES:
            continue
        out = {"docs": 0, "match_clean": 0, "kept_before_zwnj": 0, "kept_before_zwj": 0, "kept_after_zwnj": 0,
               "kept_after_zwj": 0, "rules": {}}
        for f in sorted(glob.glob(os.path.join(root, pack, "*", "*.parquet"))):
            for b in pq.ParquetFile(f).iter_batches(batch_size=50_000):
                sub = b.filter(pc.match_substring_regex(b.column("text"), SELECT))
                for doc in sub.to_pylist():  # the cleaner is per document by design; only these documents are run
                    trace(clean, doc, out, strips)
        if out["docs"]:
            result[pack] = out
            print(pack, json.dumps({k: v for k, v in out.items() if k != "rules"}), json.dumps(out["rules"]), flush=True)
    meta = {"clean_py": clean_path.rsplit("/", 1)[-1], "families": FAMILIES, "seconds": round(time.monotonic() - t0, 1),
            "docs": sum(v["docs"] for v in result.values()), "match_clean": sum(v["match_clean"] for v in result.values()),
            "strips": len(strips)}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "packs": result, "strips": strips}, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
