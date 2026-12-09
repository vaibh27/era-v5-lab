"""Cleaner v1.4 with its cards against cleaner v1.3 on every document of tokenizer sample v0: the two clean-job outputs.

  python3 -I compare_u202f.py <v1.3 clean output> <v1.4 clean output> --out <compare_u202f.json>

Both outputs are clean_job.py's, on the same input manifest with the same settings apart from the cleaner. The checks:
- the same output files; each run's cleaned parts match the sha256 in its cleaned_manifest.json;
- each cleaned part has the same rows in the same order, and every column but text is the same;
- on a part of an English, math or science pack, v1.4's text is v1.3's with U+202F mapped to U+0020, and no U+202F is
  left; on every other part the text is v1.3's;
- ZWNJ and ZWJ counts are the same in each pack;
- every other file is byte-identical, or is a record of the run (RUN_RECORDS), or belongs to a part whose text differs,
  or is a part's report or MinHash JSON that differs only in its seconds, or is the report of a part of an English, math
  or science pack that differs only in its seconds and the cards' rule counts, where no card fixed or dropped a document;
- the same Python and packages.
Parts are compared with pyarrow on whole columns; there is no loop over documents. Exits 1 if a check fails.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

NNBSP, ZWNJ, ZWJ = chr(0x202F), chr(0x200C), chr(0x200D)
COUNTED = {"nnbsp": NNBSP, "zwnj": ZWNJ, "zwj": ZWJ}
# the packs of the v1.4 cards DA-A1-007, DA-A1-008 and DA-A1-009 (test_compare_u202f.py checks them against clean.py)
CARD_PACKS = frozenset({"en-dclm", "en-fineweb-edu", "en-nemotroncc", "en-nemotroncc-synth", "math-finemath", "math-megamath",
                        "sci-finepdfs"})
CARD_IDS = ("DA-A1-007", "DA-A1-008", "DA-A1-009")
RUN_RECORDS = ("job_state.json", "job_summary.json", "cleaned_manifest.json", "rule_counts.csv", "rule_examples.csv")


def files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def part_of(name):
    """The cleaned part (<split>/<pack>/<file>.parquet) an output file belongs to; None for a record of the run."""
    first, _, rest = name.partition("/")
    if first in ("reports", "audit") and rest.endswith(".parquet.json"):
        return rest[:-len(".json")]
    if first == "minhash":
        folder, _, file = rest.rpartition("/")
        return f"{folder}/{file.split('.', 1)[0]}.parquet"
    return name if name.endswith(".parquet") else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fields(a, b, path=""):
    """The paths of the JSON fields where a and b differ; a list index is written [i]."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key in a and key in b:
                yield from fields(a[key], b[key], f"{path}.{key}")
            else:
                yield f"{path}.{key}"
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b):
            yield from fields(x, y, f"{path}[i]")
    elif a != b:
        yield path or "."


def count(texts, char):
    return int(pc.sum(pc.count_substring(texts, char)).as_py() or 0)


def compare_part(old, new, mapped):
    """One cleaned part of each run: its problems, and its rows, changed texts and character counts."""
    a, b = pq.read_table(old), pq.read_table(new)
    if a.schema != b.schema or a.num_rows != b.num_rows:
        return {"rows": a.num_rows, "rows_v14": b.num_rows, "problems": ["the schema or the number of rows differs"]}
    problems = []
    rest = [name for name in a.column_names if name != "text"]
    if not a.select(rest).equals(b.select(rest)):
        problems.append("a column other than text differs")
    old_text, new_text = a["text"], b["text"]
    want = pc.replace_substring(old_text, NNBSP, " ") if mapped else old_text
    if not want.equals(new_text):
        problems.append("the text is not v1.3's" + (" with U+202F mapped to U+0020" if mapped else ""))
    out = {"rows": a.num_rows, "text_differs": int(pc.sum(pc.cast(pc.not_equal(old_text, new_text), pa.int64())).as_py() or 0)}
    for key, char in COUNTED.items():
        out[f"{key}_v13"], out[f"{key}_v14"] = count(old_text, char), count(new_text, char)
    return {**out, "problems": problems}


def cards_kept_all(changed, report):
    """A v1.4 report of a part whose text is v1.3's, on a card's pack: it differs only in its seconds and the cards' rule
    counts, and no card fixed, dropped or failed a document."""
    allowed = {".seconds"} | {f".rule_counts.{rid}" for rid in CARD_IDS}
    counts = json.loads(report.read_text(encoding="utf-8")).get("rule_counts", {})
    return set(changed) <= allowed and all(counts.get(rid, {}).get(k, 0) == 0 for rid in CARD_IDS for k in ("fix", "drop", "error"))


def manifest_parts(root):
    """The parts of a run's cleaned_manifest.json, part -> (pack_id, output_sha256)."""
    parts = json.loads((root / "cleaned_manifest.json").read_text(encoding="utf-8"))["parts"]
    return {p["part"]: (p["pack_id"], p["output_sha256"]) for p in parts}


def compare(old, new):
    report = {"checks": {}, "packs": {}, "parts": {}, "files": {}, "json_fields": {}, "rule_counts": {}, "runs": {}}
    checks = report["checks"]
    listed_old, listed_new = files(old), files(new)
    checks["the same output files"] = listed_old == listed_new
    parts_old, parts_new = manifest_parts(old), manifest_parts(new)
    checks["the same cleaned parts in both manifests"] = (
        {k: v[0] for k, v in parts_old.items()} == {k: v[0] for k, v in parts_new.items()})
    checks["v1.3's parts match its manifest"] = all(sha256(old / k) == v[1] for k, v in parts_old.items())
    checks["v1.4's parts match its manifest"] = all(sha256(new / k) == v[1] for k, v in parts_new.items() if (new / k).is_file())

    problems, text_changed = {}, set()
    for part, (pack, _) in sorted(parts_old.items()):
        if not (new / part).is_file():
            problems[part] = ["missing in v1.4's output"]
            continue
        got = compare_part(old / part, new / part, pack in CARD_PACKS)
        report["parts"][part] = got
        if got["problems"]:
            problems[part] = got["problems"]
        if got.get("text_differs"):
            text_changed.add(part)
        totals = report["packs"].setdefault(pack, Counter(parts=0))
        totals["parts"] += 1
        totals.update({k: v for k, v in got.items() if isinstance(v, int)})
    report["part_problems"] = problems
    checks["each part: the same rows, order and columns but text; the text as the cards make it"] = not problems
    packs = report["packs"]
    checks["no U+202F left on the English, math and science packs"] = all(
        packs[p]["nnbsp_v14"] == 0 for p in packs if p in CARD_PACKS)
    checks["ZWNJ and ZWJ counts unchanged in every pack"] = all(
        t["zwnj_v13"] == t["zwnj_v14"] and t["zwj_v13"] == t["zwj_v14"] for t in packs.values())
    checks["text changes only on the English, math and science packs"] = all(
        parts_old[p][0] in CARD_PACKS for p in text_changed)

    kinds, unexplained, field_counts = Counter(), [], Counter()
    for name in sorted(set(listed_old) & set(listed_new)):
        if name in parts_old:
            kinds["cleaned part, " + ("text differs" if name in text_changed else "identical")] += 1
            continue
        a, b = old / name, new / name
        if a.read_bytes() == b.read_bytes():
            kinds["identical"] += 1
            continue
        part = part_of(name)
        changed = []
        if name.endswith(".json"):
            changed = sorted(set(fields(json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8")))))
            key = name if part is None else f"{name.split('/', 1)[0]}/<part>"
            field_counts.update(f"{key}  {f}" for f in changed)
        if part is None and name in RUN_RECORDS:
            kinds["record of the run"] += 1
        elif part in text_changed:
            kinds["of a part whose text differs"] += 1
        elif name.startswith(("reports/", "minhash/")) and name.endswith(".json") and changed == [".seconds"]:
            kinds["part JSON, seconds only"] += 1
        elif name.startswith("reports/") and parts_old.get(part, ("",))[0] in CARD_PACKS and cards_kept_all(changed, b):
            kinds["part report, seconds and the cards' counts (no fix or drop)"] += 1
        else:
            kinds["unexplained"] += 1
            unexplained.append(name)
    report["files"] = {"total": len(listed_old), "kinds": dict(kinds), "unexplained": unexplained}
    report["json_fields"] = dict(sorted(field_counts.items()))
    checks["every other file identical or explained"] = not unexplained

    rows = {}
    for tag, root in (("v13", old), ("v14", new)):
        rows[tag] = (root / "rule_counts.csv").read_text(encoding="utf-8").splitlines()[1:]
    report["rule_counts"] = {"only_v13": sorted(set(rows["v13"]) - set(rows["v14"])),
                             "only_v14": sorted(set(rows["v14"]) - set(rows["v13"]))}
    runs = {tag: json.loads((root / "job_summary.json").read_text(encoding="utf-8")) for tag, root in (("v13", old), ("v14", new))}
    for tag, s in runs.items():
        report["runs"][tag] = {k: s.get(k) for k in ("clean_path", "clean_sha256", "manifest_sha256", "config_sha256", "input_rows",
                                                     "output_rows", "actions", "wall_seconds", "peak_rss_mib")}
    checks["the same input manifest"] = runs["v13"]["manifest_sha256"] == runs["v14"]["manifest_sha256"]
    checks["the same Python and packages"] = all(
        (runs["v13"]["packages"], runs["v13"]["attempts"][-1]["python"]) == (runs["v14"]["packages"], a["python"])
        for a in runs["v14"]["attempts"])
    report["packs"] = {p: dict(t) for p, t in sorted(packs.items())}
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path, help="v1.3's clean-job output")
    ap.add_argument("new", type=Path, help="v1.4's clean-job output")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    report = compare(args.old, args.new)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    for name, ok in report["checks"].items():
        print(("PASS " if ok else "FAIL ") + name)
    for pack, t in report["packs"].items():
        t = Counter(t)
        if t["text_differs"] or t["nnbsp_v13"]:
            print(f"{pack}: {t['text_differs']} documents differ; U+202F {t['nnbsp_v13']} -> {t['nnbsp_v14']}; "
                  f"ZWNJ {t['zwnj_v13']} -> {t['zwnj_v14']}; ZWJ {t['zwj_v13']} -> {t['zwj_v14']}")
    print("files:", report["files"]["total"], report["files"]["kinds"])
    print("rule_counts.csv rows only in v1.3:", len(report["rule_counts"]["only_v13"]), "only in v1.4:",
          len(report["rule_counts"]["only_v14"]))
    for tag, run in report["runs"].items():
        print(tag, run["clean_sha256"][:8], "in", run["input_rows"], "out", run["output_rows"], run["actions"])
    print(f"seconds {report['seconds']}")
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
