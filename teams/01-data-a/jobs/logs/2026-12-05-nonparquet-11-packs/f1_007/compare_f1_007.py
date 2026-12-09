"""Cleaner v1.4 with DA-F1-007 narrowed (TSAI's option A, #1449) against cleaner v1.4 before it, on every document of
tokenizer sample v0: the two clean-job outputs.

  python3 -I compare_f1_007.py <v1.4 before: clean output> <v1.4 narrowed: clean output> --out <compare_f1_007.json>

Both outputs are clean_job.py's, on the same input manifest with the same settings apart from the cleaner. DA-F1-007 runs
last, so the two cleaners give each document the same text up to the e-mail card, and the narrowed card differs only by
keeping an address at a reserved example name. The checks:
- the same output files; each run's cleaned parts match the sha256 in its cleaned_manifest.json;
- each cleaned part has the same rows in the same order, and every column but text is the same;
- where the text differs, masking again the kept addresses (the card's own EMAIL, FILE_END and KEEP, read from
  spec_v1_4/clean.py) gives the earlier text exactly; per pack, the earlier output's `<EMAIL>` count is the narrowed
  output's plus the addresses kept;
- U+202F, ZWNJ and ZWJ counts are the same in each pack;
- every other file is byte-identical, or is a record of the run (RUN_RECORDS), or belongs to a part whose text differs, or
  is a part's report or MinHash JSON that differs only in its seconds;
- rule_counts.csv differs only in DA-F1-007's row;
- the same input manifest, Python and packages, and the narrowed run's cleaner is spec_v1_4/clean.py.
Whole columns are compared with pyarrow. The loop over documents covers only the documents whose text differs (Arrow's RE2
has no lookbehind, which the card's pattern uses). Exits 1 if a check fails.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
CLEAN = HERE.parents[3] / "spec_v1_4" / "clean.py"
CARD = "DA-F1-007"
TAG = "<EMAIL>"
COUNTED = {"nnbsp": chr(0x202F), "zwnj": chr(0x200C), "zwj": chr(0x200D)}
FINEWEB = ("email" + "@" + "example.com", "firstname.lastname" + "@" + "example.org")  # FineWeb's placeholders
RUN_RECORDS = ("job_state.json", "job_summary.json", "cleaned_manifest.json", "rule_counts.csv", "rule_examples.csv")


def card_patterns(path=CLEAN):
    """The narrowed card's EMAIL, FILE_END and KEEP, read from its closures in clean.py."""
    spec = importlib.util.spec_from_file_location("clean_v14_card", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    outer = inspect.getclosurevars(module._shared_f1_007()).nonlocals
    inner = inspect.getclosurevars(outer["medicine_f1"]).nonlocals
    mask = inspect.getclosurevars(inner["_mask"]).nonlocals
    return inner["EMAIL"], mask["FILE_END"], mask["KEEP"]


EMAIL, FILE_END, KEEP = card_patterns()


def kind(address):
    """fineweb, example (example.com/.org/.net and the .example TLD), reserved (.test, .invalid, .localhost) or noreply."""
    domain = address.rpartition("@")[2].lower()
    if address in FINEWEB:
        return "fineweb"
    if domain.endswith("users.noreply.github.com"):
        return "noreply"
    if domain.endswith((".test", ".invalid", ".localhost")):
        return "reserved"
    return "example"


def remask(text):
    """The text with each address the narrowed card keeps at an example name masked again, and those addresses."""
    kept = []

    def again(match):
        domain = match.group(2)
        if KEEP.search(domain) and not FILE_END.search(domain):
            kept.append(match.group())
            return TAG
        return match.group()
    return EMAIL.sub(again, text), kept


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


def count(texts, needle):
    return int(pc.sum(pc.count_substring(texts, needle)).as_py() or 0)


def compare_part(old, new):
    """One cleaned part of each run: its problems, and its rows, changed texts, kept addresses and character counts."""
    a, b = pq.read_table(old), pq.read_table(new)
    if a.schema != b.schema or a.num_rows != b.num_rows:
        return {"rows": a.num_rows, "rows_new": b.num_rows, "problems": ["the schema or the number of rows differs"]}
    problems = []
    rest = [name for name in a.column_names if name != "text"]
    if not a.select(rest).equals(b.select(rest)):
        problems.append("a column other than text differs")
    old_text, new_text = a["text"], b["text"]
    differs = pc.not_equal(old_text, new_text)
    out = {"rows": a.num_rows, "text_differs": int(pc.sum(pc.cast(differs, pa.int64())).as_py() or 0)}
    kept = Counter()
    for before, after in zip(pc.filter(old_text, differs).to_pylist(), pc.filter(new_text, differs).to_pylist()):
        again, addresses = remask(after)
        if again != before or not addresses:
            problems.append("a text differs by more than kept example addresses")
            break
        kept.update(kind(x) for x in addresses)
    out.update({f"kept_{k}": n for k, n in kept.items()})
    out["kept"] = sum(kept.values())
    out["tag_before"], out["tag_after"] = count(old_text, TAG), count(new_text, TAG)
    for key, char in COUNTED.items():
        out[f"{key}_before"], out[f"{key}_after"] = count(old_text, char), count(new_text, char)
    return {**out, "problems": problems}


def manifest_parts(root):
    """The parts of a run's cleaned_manifest.json, part -> (pack_id, output_sha256)."""
    parts = json.loads((root / "cleaned_manifest.json").read_text(encoding="utf-8"))["parts"]
    return {p["part"]: (p["pack_id"], p["output_sha256"]) for p in parts}


def compare(old, new, clean=None):
    report = {"checks": {}, "packs": {}, "parts": {}, "files": {}, "json_fields": {}, "rule_counts": {}, "runs": {}}
    checks = report["checks"]
    listed_old, listed_new = files(old), files(new)
    checks["the same output files"] = listed_old == listed_new
    parts_old, parts_new = manifest_parts(old), manifest_parts(new)
    checks["the same cleaned parts in both manifests"] = (
        {k: v[0] for k, v in parts_old.items()} == {k: v[0] for k, v in parts_new.items()})
    checks["the earlier v1.4's parts match its manifest"] = all(sha256(old / k) == v[1] for k, v in parts_old.items())
    checks["the narrowed v1.4's parts match its manifest"] = all(
        sha256(new / k) == v[1] for k, v in parts_new.items() if (new / k).is_file())

    problems, text_changed = {}, set()
    for part, (pack, _) in sorted(parts_old.items()):
        if not (new / part).is_file():
            problems[part] = ["missing in the narrowed v1.4's output"]
            continue
        got = compare_part(old / part, new / part)
        report["parts"][part] = got
        if got["problems"]:
            problems[part] = got["problems"]
        if got.get("text_differs"):
            text_changed.add(part)
        totals = report["packs"].setdefault(pack, Counter(parts=0))
        totals["parts"] += 1
        totals.update({k: v for k, v in got.items() if isinstance(v, int)})
    report["part_problems"] = problems
    checks["each part: the same rows, order and columns but text; the text differs only by kept example addresses"] = not problems
    packs = report["packs"]
    checks["in every pack, the earlier <EMAIL> count is the narrowed one plus the addresses kept"] = all(
        t["tag_before"] == t["tag_after"] + t["kept"] for t in packs.values())
    checks["U+202F, ZWNJ and ZWJ counts unchanged in every pack"] = all(
        t[f"{k}_before"] == t[f"{k}_after"] for t in packs.values() for k in COUNTED)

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
        else:
            kinds["unexplained"] += 1
            unexplained.append(name)
    report["files"] = {"total": len(listed_old), "kinds": dict(kinds), "unexplained": unexplained}
    report["json_fields"] = dict(sorted(field_counts.items()))
    checks["every other file identical or explained"] = not unexplained

    rows = {}
    for tag, root in (("before", old), ("after", new)):
        rows[tag] = (root / "rule_counts.csv").read_text(encoding="utf-8").splitlines()[1:]
    only = {"only_before": sorted(set(rows["before"]) - set(rows["after"])), "only_after": sorted(set(rows["after"]) - set(rows["before"]))}
    report["rule_counts"] = only
    checks[f"rule_counts.csv differs only in {CARD}'s row"] = all(r.startswith(f"{CARD},") for r in only["only_before"] + only["only_after"])
    runs = {tag: json.loads((root / "job_summary.json").read_text(encoding="utf-8")) for tag, root in (("before", old), ("after", new))}
    for tag, s in runs.items():
        report["runs"][tag] = {k: s.get(k) for k in ("clean_path", "clean_sha256", "manifest_sha256", "config_sha256", "input_rows",
                                                     "output_rows", "actions", "wall_seconds", "peak_rss_mib")}
    checks["the same input manifest"] = runs["before"]["manifest_sha256"] == runs["after"]["manifest_sha256"]
    checks["the narrowed run's cleaner is spec_v1_4/clean.py"] = runs["after"]["clean_sha256"] == sha256(clean or CLEAN)
    checks["the same Python and packages"] = all(
        (runs["before"]["packages"], runs["before"]["attempts"][-1]["python"]) == (runs["after"]["packages"], a["python"])
        for a in runs["after"]["attempts"])
    report["packs"] = {p: dict(t) for p, t in sorted(packs.items())}
    report["totals"] = dict(sum((Counter(t) for t in report["packs"].values()), Counter()))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path, help="the clean-job output of v1.4 before the narrowing")
    ap.add_argument("new", type=Path, help="the clean-job output of v1.4 with DA-F1-007 narrowed")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    report = compare(args.old, args.new)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    for name, ok in report["checks"].items():
        print(("PASS " if ok else "FAIL ") + name)
    for pack, t in report["packs"].items():
        if t.get("text_differs"):
            kept = {k[5:]: v for k, v in sorted(t.items()) if k.startswith("kept_")}
            print(f"{pack}: {t['text_differs']} documents differ; addresses kept {t['kept']} {kept}; "
                  f"<EMAIL> {t['tag_before']} -> {t['tag_after']}")
    tot = report["totals"]
    print("all packs:", tot.get("text_differs", 0), "documents differ; addresses kept", tot.get("kept", 0),
          {k[5:]: v for k, v in sorted(tot.items()) if k.startswith("kept_")})
    print("files:", report["files"]["total"], report["files"]["kinds"])
    print("rule_counts.csv rows only before:", report["rule_counts"]["only_before"], "only after:", report["rule_counts"]["only_after"])
    for tag, run in report["runs"].items():
        print(tag, run["clean_sha256"][:8], "in", run["input_rows"], "out", run["output_rows"], run["actions"])
    print(f"seconds {report['seconds']}")
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
