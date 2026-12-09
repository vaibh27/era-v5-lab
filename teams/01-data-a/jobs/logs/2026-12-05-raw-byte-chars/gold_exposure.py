"""Read-only: per pack, how many gold-set documents (teams/01-data-a/gold, teams/02-data-b/gold) hold U+200B, U+202F or a C1
control in the week-1 pack files the harm tests read, raw and after cleaner v1.3. No document text is printed or written.

  python3 -I -B gold_exposure.py <clean.py> <dir of <pack>.parquet> <repo root> <out.json>
"""
import glob
import importlib.util
import json
import os
import sys

sys.dont_write_bytecode = True
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.csv as pcsv  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

CHARS = {"zwsp": r"\x{200B}", "nnbsp": r"\x{202F}", "c1": r"[\x{80}-\x{9F}]"}
SELECT = r"[\x{200B}\x{202F}\x{80}-\x{9F}]"


def docs_with(texts):
    arr = pa.array(texts, pa.large_string())
    return {k: int(pc.sum(pc.greater(pc.count_substring_regex(arr, p), 0)).as_py() or 0) for k, p in CHARS.items()}


def main(clean_path, packs, repo, out):
    spec = importlib.util.spec_from_file_location("clean_v13_copy", clean_path)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    result = {}
    for d in ("teams/01-data-a/gold", "teams/02-data-b/gold"):
        for g in sorted(glob.glob(os.path.join(repo, d, "*_gold.csv"))):
            pack = os.path.basename(g)[: -len("_gold.csv")]
            path = os.path.join(packs, f"{pack}.parquet")
            gt = pcsv.read_csv(g)
            if not os.path.exists(path) or "doc_id" not in gt.column_names:
                continue
            t = pq.read_table(path)
            sub = t.filter(pc.is_in(t.column("doc_id"), value_set=gt.column("doc_id")))
            hit = sub.filter(pc.match_substring_regex(sub.column("text"), SELECT)).to_pylist()
            after = [clean.clean(r) for r in hit]  # the cleaner works one document at a time
            result[pack] = {"gold_ids": gt.num_rows, "found": sub.num_rows,
                            "raw": docs_with([r["text"] for r in hit]),
                            "after_v13": docs_with([x for a, x in after if a != "drop"])}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    for p, v in result.items():
        if any(v["raw"].values()):
            print(p, v)
    print("packs", len(result))


if __name__ == "__main__":
    main(*sys.argv[1:5])
