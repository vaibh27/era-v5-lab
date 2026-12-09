"""Read-only follow-up to #1463: (a) which C1 code points each pack holds, raw and after cleaner v1.3; (b) Vedic signs per
pack; (c) how many gold-set documents hold U+200B, U+202F or a C1 control, raw and after v1.3 (the documents a new rule
could touch in a harm test). pyarrow counts; clean() only on the selected documents. No document text is printed or written.

  python3 -I -B c1_vedic_gold.py <clean.py> <sample v0 dir> <repo root> <out.json>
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
import pyarrow.csv as pcsv  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

SELECT = r"[\x{200B}\x{202F}\x{80}-\x{9F}]"
VEDIC = {"vedic_ext_1CD0_1CFF": r"[\x{1CD0}-\x{1CFF}]", "devanagari_ext_A8E0_A8FF": r"[\x{A8E0}-\x{A8FF}]"}
CHARS = {"zwsp": r"\x{200B}", "nnbsp": r"\x{202F}", "c1": r"[\x{80}-\x{9F}]"}


def per_codepoint(arr):
    """{"U+0080": n, ...} for the 32 C1 code points, counted over an array of texts."""
    out = {}
    for cp in range(0x80, 0xA0):
        n = int(pc.sum(pc.count_substring(arr, chr(cp))).as_py() or 0)
        if n:
            out[f"U+{cp:04X}"] = n
    return out


def docs_with(arr):
    return {k: int(pc.sum(pc.greater(pc.count_substring_regex(arr, p), 0)).as_py() or 0) for k, p in CHARS.items()}


def gold_ids(repo):
    ids = {}
    for d in ("teams/01-data-a/gold", "teams/02-data-b/gold"):
        for f in glob.glob(os.path.join(repo, d, "*_gold.csv")):
            pack = os.path.basename(f)[: -len("_gold.csv")]
            t = pcsv.read_csv(f)
            if "doc_id" in t.column_names:
                ids.setdefault(pack, set()).update(t.column("doc_id").to_pylist())
    return ids


def main(clean_path, root, repo, out):
    spec = importlib.util.spec_from_file_location("clean_v13_copy", clean_path)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    golds = gold_ids(repo)
    t0, result = time.monotonic(), {}
    for pack in sorted(os.listdir(root)):
        files = sorted(glob.glob(os.path.join(root, pack, "*", "*.parquet")))
        if not files:
            continue
        vedic = {k: 0 for k in VEDIC}
        sel_rows, gold_rows, n_gold_found = [], [], 0
        gset = golds.get(pack, set())
        for f in files:
            t = pq.read_table(f)
            text = t.column("text")
            for k, p in VEDIC.items():
                vedic[k] += int(pc.sum(pc.count_substring_regex(text, p)).as_py() or 0)
            mask = pc.match_substring_regex(text, SELECT)
            if pc.any(mask).as_py():
                sel_rows.extend(t.filter(mask).to_pylist())
            if gset:
                gmask = pc.is_in(t.column("doc_id"), value_set=pa.array(sorted(gset)))
                gsub = t.filter(gmask)
                n_gold_found += gsub.num_rows
                gold_rows.extend(gsub.filter(pc.match_substring_regex(gsub.column("text"), SELECT)).to_pylist())
        entry = {"vedic": vedic}
        if sel_rows:
            raw = pa.array([r["text"] for r in sel_rows], pa.large_string())
            cleaned = [clean.clean(r) for r in sel_rows]  # the cleaner works one document at a time
            after = pa.array([txt for act, txt in cleaned if act != "drop"], pa.large_string())
            entry["c1_codepoints_raw"] = per_codepoint(raw)
            entry["c1_codepoints_after_v13"] = per_codepoint(after)
        if gset:
            g_after = [clean.clean(r) for r in gold_rows]
            entry["gold"] = {"ids": len(gset), "found_in_sample_v0": n_gold_found,
                             "docs_with_raw": docs_with(pa.array([r["text"] for r in gold_rows], pa.large_string())),
                             "docs_with_after_v13": docs_with(pa.array([x for a, x in g_after if a != "drop"], pa.large_string()))}
        if sel_rows or gset or any(vedic.values()):
            result[pack] = entry
    meta = {"seconds": round(time.monotonic() - t0, 1), "packs": len(result)}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "packs": result}, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main(*sys.argv[1:5])
