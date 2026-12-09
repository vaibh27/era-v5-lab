"""Read-only: run cleaner v1.3's clean() (spec_v1_3/clean.py, sha256 5136c82d...) on the sample-v0 documents that contain
U+200B, U+202F, a C1 control, ZWNJ (U+200C) or ZWJ (U+200D), and count those characters before and after. The joiners
are counted to show that the cleaner leaves them alone. Nothing is written but the output JSON; no document text is
printed or written.

  python3 -I -B count_after_clean.py <clean.py> <sample v0 dir> <out.json>
"""
import glob
import importlib.util
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

SELECT = r"[\x{200B}-\x{200D}\x{202F}\x{80}-\x{9F}]"
PATTERNS = {
    "zwsp": r"\x{200B}",
    "zwsp_between_letters": r"[\pL\pM]\x{200B}[\pL\pM]",
    "zwsp_next_to_space": r"\s\x{200B}|\x{200B}\s",
    "nnbsp": r"\x{202F}",
    "c1": r"[\x{80}-\x{9F}]",
    "c1_cp1252_punct": r"[\x{91}-\x{97}]",
    "zwnj": r"\x{200C}",
    "zwj": r"\x{200D}",
}


def counts(arr):
    out = {}
    for name, pat in PATTERNS.items():
        n = pc.count_substring_regex(arr, pat)
        out[name] = int(pc.sum(n).as_py() or 0)
        out[name + "_docs"] = int(pc.sum(pc.greater(n, 0)).as_py() or 0)
    return out


def main(clean_path, root, out):
    spec = importlib.util.spec_from_file_location("clean_v13_copy", clean_path)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    t0, result = time.monotonic(), {}
    for pack in sorted(os.listdir(root)):
        files = sorted(glob.glob(os.path.join(root, pack, "*", "*.parquet")))
        if not files:
            continue
        rows = []
        for f in files:
            t = pq.read_table(f)
            mask = pc.match_substring_regex(t.column("text"), SELECT)
            sub = t.filter(mask)
            if sub.num_rows:
                rows.extend(sub.to_pylist())
        if not rows:
            continue
        before = counts(pa.array([r["text"] for r in rows], pa.large_string()))
        actions, kept, kept_before = {"keep": 0, "fix": 0, "drop": 0}, [], []
        for doc in rows:  # the cleaner is per document by design; only the selected documents are run
            action, text = clean.clean(doc)
            actions[action] = actions.get(action, 0) + 1
            if action != "drop":
                kept.append(text)
                kept_before.append(doc["text"])
        after = counts(pa.array(kept, pa.large_string()))
        before_kept = counts(pa.array(kept_before, pa.large_string()))  # the same documents as "after", before clean()
        result[pack] = {"selected_docs": len(rows), "actions": actions, "before": before, "before_kept": before_kept,
                        "after": after}
        print(f"{pack}: {len(rows)} docs; zwsp {before['zwsp']}->{after['zwsp']}, nnbsp {before['nnbsp']}->{after['nnbsp']}, "
              f"c1 {before['c1']}->{after['c1']} (cp1252 punct {before['c1_cp1252_punct']}->{after['c1_cp1252_punct']}), "
              f"kept docs: zwnj {before_kept['zwnj']}->{after['zwnj']}, zwj {before_kept['zwj']}->{after['zwj']}; {actions}",
              flush=True)
    meta = {"clean_py": clean_path.rsplit("/", 1)[-1], "seconds": round(time.monotonic() - t0, 1), "packs": len(result)}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "packs": result}, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
