"""Cleaner v1.4 with the C1 repair cards (DA-A3-003, DA-A3-004) against cleaner v1.4 before them, on every document of tokenizer
sample v0: the two clean-job outputs, the input, and #1463's C1RP.

  python3 -I compare_c1.py <earlier output> <new output> --input <input root> --before-clean <earlier clean.py> \
      --c1rp <#1463's c1_repair_option1.py> --out <compare_c1.json>

Both outputs are clean_job.py's, on the same input manifest with the same settings apart from the cleaner. The cards run
first on the English and math packs, so on a document of those packs the new cleaner is the earlier one run on C1RP's
output. The checks:
- the same output files; each run's cleaned parts match the sha256 in its cleaned_manifest.json;
- each cleaned part: the rows of documents without a C1 control are the earlier run's, in the same order with the same
  columns; a document with a C1 control is where the input has it, and is the earlier cleaner's output on C1RP's output
  (absent if that drops it); the earlier cleaner on the document itself gives the earlier run's row (a check of the method);
- on the English and math packs, the cards' output is C1RP's on every document with a C1 control, and a second run of the
  cards changes none of them; on every other pack the text is the earlier run's;
- ZWNJ counts the same in every pack, and ZWJ counts differ only by the joiners in documents with a C1 control;
- every other file is byte-identical, or is a record of the run (RUN_RECORDS), or belongs to a part whose rows differ, or
  is a part's report or MinHash JSON that differs only in its seconds, or is the report of an English or math part that
  differs only in its seconds and the cards' rule counts, where no card fixed or dropped a document;
- the same Python and packages.
Parts are read with pyarrow and compared on whole columns; only the documents with a C1 control (517 in sample v0) are
taken one at a time, as the cleaner takes them. Counts, IDs and code points only; no text is printed or written. Exits 1 if
a check fails.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
C1_RE = r"[\x{80}-\x{9F}]"  # RE2: a C1 control
ZWNJ, ZWJ = chr(0x200C), chr(0x200D)
# the packs of the cards DA-A3-003 and DA-A3-004 (test_compare_c1.py checks them against clean.py)
CARD_PACKS = {"en-dclm": "DA-A3-003", "en-fineweb-edu": "DA-A3-003", "en-nemotroncc": "DA-A3-003", "en-nemotroncc-synth": "DA-A3-003",
              "math-finemath": "DA-A3-004", "math-megamath": "DA-A3-004"}
CARD_IDS = ("DA-A3-003", "DA-A3-004")
RUN_RECORDS = ("job_state.json", "job_summary.json", "cleaned_manifest.json", "rule_counts.csv", "rule_examples.csv")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


class Rules:
    """The earlier cleaner, the new cleaner's cards and #1463's C1RP."""

    def __init__(self, before_clean, new_clean, c1rp):
        self.before = load(before_clean, "clean_before")
        new = load(new_clean, "clean_new")
        self.cards = {rid: new._RULE[rid]() for rid in CARD_IDS}
        self.card_scope = {rid: new.SCOPE[rid] for rid in CARD_IDS}
        self.c1rp = load(c1rp, "c1_repair_option1")

    def document(self, row):
        """One input document with a C1 control: (its counts, problems, the earlier cleaner's result on it, the expected new
        output text or None when it is dropped)."""
        text, pack = row["text"], row["pack_id"]
        parts, failed = self.c1rp.c1_repair_protected_parts(text)
        repaired = "".join(piece for piece, _ in parts)
        card = self.cards[CARD_PACKS[pack]]
        action, out = card(row)
        problems = []
        if out != repaired:
            problems.append("the card's output is not C1RP's")
        if card(dict(row, text=out)) != ("keep", out):
            problems.append("a second run of the card changes the document")
        before = self.before.clean(row)
        after = self.before.clean(dict(row, text=repaired))
        counts = Counter(documents=1, repaired_documents=int(repaired != text), not_repaired=len(failed),
                         zwj_restored=repaired.count(ZWJ) - text.count(ZWJ), zwnj_restored=repaired.count(ZWNJ) - text.count(ZWNJ))
        counts.update(f"repairs_{done[0]}" for _, done in parts if done is not None)
        now = "drop" if after[0] == "drop" else "fix" if after[1] != text else "keep"  # the new cleaner's action
        counts[f"action {before[0]} -> {now}"] += 1
        return counts, problems, before, None if after[0] == "drop" else after[1]


def compare_part(inp, old, new, rules, pack):
    """One part: the input, each run's cleaned part. Its counts, problems and per-document C1 records."""
    a, b = pq.read_table(old), pq.read_table(new)
    out = {"rows": a.num_rows, "rows_new": b.num_rows}
    if a.schema != b.schema:
        return {**out, "problems": ["the schema differs"]}
    i = pq.read_table(inp)
    problems = []
    for name, t in (("input", i), ("earlier", a), ("new", b)):
        if pc.count_distinct(t["doc_id"]).as_py() != t.num_rows:
            problems.append(f"doc_id repeats in the {name} part")
    has_c1 = pc.match_substring_regex(i["text"], C1_RE)
    c1_ids = i.filter(has_c1)["doc_id"].combine_chunks()
    out["c1_documents"] = len(c1_ids)
    if len(c1_ids) and pack not in CARD_PACKS:
        out["c1_off_card_packs"] = len(c1_ids)
    rest_a = a.filter(pc.invert(pc.is_in(a["doc_id"], value_set=c1_ids)))
    rest_b = b.filter(pc.invert(pc.is_in(b["doc_id"], value_set=c1_ids)))
    if not rest_a.equals(rest_b):
        problems.append("a document without a C1 control differs")
    counts, kept_ids, want_text = Counter(), [], {}
    if pack in CARD_PACKS and len(c1_ids):
        earlier = {r["doc_id"]: r for r in a.filter(pc.is_in(a["doc_id"], value_set=c1_ids)).to_pylist()}
        for row in i.filter(has_c1).to_pylist():  # the documents with a C1 control only
            got, bad, before, text = rules.document(row)
            counts.update(got)
            problems.extend(f"{row['doc_id']}: {p}" for p in bad)
            had = earlier.get(row["doc_id"])
            if (before[0] == "drop") != (had is None) or (had is not None and had["text"] != before[1]):
                problems.append(f"{row['doc_id']}: the earlier cleaner does not give the earlier run's row")
            if text is not None:
                kept_ids.append(row["doc_id"])
                want_text[row["doc_id"]] = (row, text)
            counts["documents_differ"] += (had is None) != (text is None) or (had is not None and had["text"] != text)
    elif len(c1_ids):  # another pack: its documents with a C1 control are as the earlier run has them
        kept_ids = a.filter(pc.is_in(a["doc_id"], value_set=c1_ids))["doc_id"].to_pylist()
    present = pc.or_(pc.and_(pc.invert(has_c1), pc.is_in(i["doc_id"], value_set=a["doc_id"].combine_chunks())),
                     pc.is_in(i["doc_id"], value_set=pa.array(kept_ids, i["doc_id"].type)))
    if not i.filter(present)["doc_id"].equals(b["doc_id"]):
        problems.append("the new part's documents are not the input's, in order, that each cleaner keeps")
    elif want_text:
        got = b.filter(pc.is_in(b["doc_id"], value_set=pa.array(list(want_text), b["doc_id"].type))).to_pylist()
        cols = [c for c in b.column_names if c != "text"]
        for row in got:
            source, text = want_text[row["doc_id"]]
            if row["text"] != text or any(row[c] != source.get(c) for c in cols):
                problems.append(f"{row['doc_id']}: not the earlier cleaner's output on C1RP's output")
    elif pack not in CARD_PACKS and not a.equals(b):
        problems.append("a part outside the cards' packs differs")
    for key, char in (("zwnj", ZWNJ), ("zwj", ZWJ)):
        out[f"{key}_earlier"], out[f"{key}_new"] = count(a["text"], char), count(b["text"], char)
    return {**out, **counts, "problems": problems}


def cards_kept_all(changed, report):
    """A new report of a part whose rows are the earlier run's, on a card's pack: it differs only in its seconds and the
    cards' rule counts, and no card fixed, dropped or failed a document."""
    allowed = {".seconds"} | {f".rule_counts.{rid}" for rid in CARD_IDS}
    counts = json.loads(report.read_text(encoding="utf-8")).get("rule_counts", {})
    return set(changed) <= allowed and all(counts.get(rid, {}).get(k, 0) == 0 for rid in CARD_IDS for k in ("fix", "drop", "error"))


def manifest_parts(root):
    """The parts of a run's cleaned_manifest.json, part -> (pack_id, output_sha256)."""
    parts = json.loads((root / "cleaned_manifest.json").read_text(encoding="utf-8"))["parts"]
    return {p["part"]: (p["pack_id"], p["output_sha256"]) for p in parts}


def compare(old, new, inp, rules):
    report = {"checks": {}, "packs": {}, "parts": {}, "files": {}, "json_fields": {}, "rule_counts": {}, "runs": {}}
    checks = report["checks"]
    checks["the cards' packs are the cleaner's SCOPE for them"] = all(
        rules.card_scope[rid] == frozenset(p for p, r in CARD_PACKS.items() if r == rid) for rid in CARD_IDS)
    listed_old, listed_new = files(old), files(new)
    checks["the same output files"] = listed_old == listed_new
    parts_old, parts_new = manifest_parts(old), manifest_parts(new)
    checks["the same cleaned parts in both manifests"] = (
        {k: v[0] for k, v in parts_old.items()} == {k: v[0] for k, v in parts_new.items()})
    checks["the earlier run's parts match its manifest"] = all(sha256(old / k) == v[1] for k, v in parts_old.items())
    checks["the new run's parts match its manifest"] = all(sha256(new / k) == v[1] for k, v in parts_new.items() if (new / k).is_file())

    problems, rows_changed = {}, set()
    for part, (pack, _) in sorted(parts_old.items()):
        if not (new / part).is_file() or not (inp / part).is_file():
            problems[part] = ["missing in the new output or the input"]
            continue
        got = compare_part(inp / part, old / part, new / part, rules, pack)
        report["parts"][part] = {k: v for k, v in got.items() if v}
        if got["problems"]:
            problems[part] = got["problems"]
        if got.get("documents_differ") or got["rows"] != got["rows_new"]:
            rows_changed.add(part)
        totals = report["packs"].setdefault(pack, Counter(parts=0))
        totals["parts"] += 1
        totals.update({k: v for k, v in got.items() if isinstance(v, int)})
    report["part_problems"] = problems
    checks["each part: the earlier run's rows, and each document with a C1 control as the earlier cleaner makes C1RP's output"] = (
        not problems)
    packs = report["packs"]
    checks["documents with a C1 control change only on the English and math packs"] = all(
        parts_old[p][0] in CARD_PACKS for p in rows_changed)
    checks["ZWNJ unchanged in every pack; ZWJ changes only by joiners the repair restores"] = all(
        t["zwnj_earlier"] == t["zwnj_new"] and 0 <= t["zwj_new"] - t["zwj_earlier"] <= t["zwj_restored"] for t in packs.values())

    kinds, unexplained, field_counts = Counter(), [], Counter()
    for name in sorted(set(listed_old) & set(listed_new)):
        if name in parts_old:
            kinds["cleaned part, " + ("rows differ" if name in rows_changed else "identical" if (old / name).read_bytes() ==
                                      (new / name).read_bytes() else "same rows, other bytes")] += 1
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
        elif part in rows_changed:
            kinds["of a part whose rows differ"] += 1
        elif name.startswith(("reports/", "minhash/")) and name.endswith(".json") and changed == [".seconds"]:
            kinds["part JSON, seconds only"] += 1
        elif name.startswith("reports/") and parts_old.get(part, ("",))[0] in CARD_PACKS and cards_kept_all(changed, b):
            kinds["part report, seconds and the cards' counts (no fix or drop)"] += 1
        else:
            kinds["unexplained"] += 1
            unexplained.append(name)
    report["files"] = {"total": len(listed_old), "kinds": dict(kinds), "unexplained": unexplained}
    report["json_fields"] = dict(sorted(field_counts.items()))
    checks["every other file identical or explained"] = not unexplained and not kinds["cleaned part, same rows, other bytes"]

    rows = {tag: (root / "rule_counts.csv").read_text(encoding="utf-8").splitlines()[1:] for tag, root in (("earlier", old), ("new", new))}
    report["rule_counts"] = {"only_earlier": sorted(set(rows["earlier"]) - set(rows["new"])),
                             "only_new": sorted(set(rows["new"]) - set(rows["earlier"]))}
    runs = {tag: json.loads((root / "job_summary.json").read_text(encoding="utf-8")) for tag, root in (("earlier", old), ("new", new))}
    for tag, s in runs.items():
        report["runs"][tag] = {k: s.get(k) for k in ("clean_path", "clean_sha256", "manifest_sha256", "config_sha256", "input_rows",
                                                     "output_rows", "actions", "wall_seconds", "peak_rss_mib")}
    checks["the same input manifest"] = runs["earlier"]["manifest_sha256"] == runs["new"]["manifest_sha256"]
    checks["the earlier cleaner is the earlier run's"] = rules.before_sha256 == runs["earlier"]["clean_sha256"]
    checks["the same Python and packages"] = all(
        (runs["earlier"]["packages"], runs["earlier"]["attempts"][-1]["python"]) == (runs["new"]["packages"], a["python"])
        for a in runs["new"]["attempts"])
    report["packs"] = {p: dict(t) for p, t in sorted(packs.items())}
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path, help="the earlier clean-job output (v1.4 before the C1 cards)")
    ap.add_argument("new", type=Path, help="the new clean-job output (v1.4 with them)")
    ap.add_argument("--input", type=Path, required=True, help="the input root both runs read")
    ap.add_argument("--before-clean", type=Path, required=True, help="the earlier run's clean.py")
    ap.add_argument("--new-clean", type=Path, default=Path(__file__).resolve().parents[4] / "spec_v1_4/clean.py")
    ap.add_argument("--c1rp", type=Path, required=True, help="#1463's c1_repair_option1.py (it loads candidate_rules.py)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    rules = Rules(args.before_clean, args.new_clean, args.c1rp)
    rules.before_sha256 = sha256(args.before_clean)
    report = compare(args.old, args.new, args.input, rules)
    report["inputs"] = {"before_clean_sha256": rules.before_sha256, "new_clean_sha256": sha256(args.new_clean),
                        "c1rp_sha256": sha256(args.c1rp), "candidate_rules_sha256": sha256(args.c1rp.parent / "candidate_rules.py")}
    report["seconds"] = round(time.perf_counter() - t0, 1)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    for name, ok in report["checks"].items():
        print(("PASS " if ok else "FAIL ") + name)
    keys = ("documents", "repaired_documents", "documents_differ", "zwj_restored")
    for pack, t in report["packs"].items():
        t = Counter(t)
        if t["c1_documents"]:
            repairs = {k[len("repairs_"):]: v for k, v in sorted(t.items()) if k.startswith("repairs_")}
            actions = {k: v for k, v in sorted(t.items()) if k.startswith("action ")}
            print(f"{pack}: C1 documents {t['c1_documents']}", {k: t[k] for k in keys}, "repairs", repairs,
                  "left", t["not_repaired"], actions, f"ZWJ {t['zwj_earlier']} -> {t['zwj_new']}")
    print("files:", report["files"]["total"], report["files"]["kinds"])
    print("rule_counts.csv rows only in the earlier run:", len(report["rule_counts"]["only_earlier"]), "only in the new:",
          len(report["rule_counts"]["only_new"]))
    for tag, run in report["runs"].items():
        print(tag, run["clean_sha256"][:8], "in", run["input_rows"], "out", run["output_rows"], run["actions"])
    print(f"seconds {report['seconds']}")
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
