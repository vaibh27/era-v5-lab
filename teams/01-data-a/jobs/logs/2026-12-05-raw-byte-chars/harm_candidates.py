"""Targeted harm tests for the candidate rules of #1463 on Team 1's packs (candidate_rules.py: C1R for question 2, NNBSP
for question 3), before TSAI rules on them. IDs, counts and code points only; no document text is printed or written.

1. Gold harm test. Each rule alone on the gold set (teams/01-data-a/gold) of each pack it would run on, through
   harm_test.py's own functions (read_gold, read_pack_docs, run_rule, harm_percent, allowed_documents). harm_test.py is
   imported, not changed. A gold document the rule changes or drops is a harm; PASS allows max(1, floor(1% of n)).
   `gold_docs_with_char` says how many gold documents hold the character the rule acts on: where it is 0, the gold
   test cannot fail, which is why part 2 exists.
2. Targeted check on sample v0, on every document of those packs that holds the character. Each rule is run alone, and
   first, before cleaner v1.3's clean(), and compared with clean() as it is:
   NNBSP  documents changed; that the rule alone changes U+202F into U+0020 and nothing else; documents where
          clean(rule(text)) is not clean(text) with U+202F mapped to U+0020 (another rule acting differently), with the
          first offset that differs; U+202F by the characters around it.
   C1R    sequences with a C1 control repaired and not decoded, by reading (cp1252, Greek, Thai); C1 code points
          before and after the rule alone; the characters the repairs give, by Unicode category and the most frequent
          code points; U+FFFD the rule makes and documents where it adds a C1 control (both must be 0); C1 controls
          and sequences with a C1 control left after clean() with and without the rule; documents whose clean()
          action or text changes, and the straight and curly quotes in those documents' clean() output with and
          without the rule (DA-A3-002's ftfy step makes every quote straight in a document it runs on).
   clean() runs one document at a time, as the cleaner works, and only on the selected documents.

  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/harm_candidates.py teams/01-data-a/spec_v1_3/clean.py \
      <week-1 packs> <sample v0> harm_candidates.json [--pack PACK=PATH ...]

<week-1 packs> holds <pack>.parquet, the files the harm tests read; --pack gives another file for one pack.
"""
import argparse
import collections
import glob
import hashlib
import importlib.util
import json
import os
import sys
import time
import unicodedata
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "teams" / "01-data-a" / "harmtest"))
import candidate_rules as cr  # noqa: E402
import harm_test as ht  # noqa: E402

ENGLISH = ["en-dclm", "en-fineweb-edu", "en-nemotroncc", "en-nemotroncc-synth"]
MATH = ["math-finemath", "math-megamath"]
PACKS = {"C1R": ENGLISH + MATH, "NNBSP": ENGLISH + MATH + ["sci-finepdfs"]}
TRIGGER = {"C1R": r"[\x{80}-\x{9F}]", "NNBSP": r"\x{202F}"}
NNBSP_CONTEXT = {
    "between_digits": r"\d\x{202F}\d",
    "before_punct": r"\x{202F}\pP",
    "after_punct": r"\pP\x{202F}",
    "between_letters": r"[\pL\pM]\x{202F}[\pL\pM]",
    "next_to_space": r"\s\x{202F}|\x{202F}\s",
}
LIMIT = Fraction(1)
QUOTES = {f"U+{cp:04X}": chr(cp) for cp in (0x27, 0x22, 0x2018, 0x2019, 0x201C, 0x201D)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def total(arr, pattern):
    return int(pc.sum(pc.count_substring_regex(arr, pattern)).as_py() or 0)


def docs_with(arr, pattern):
    return int(pc.sum(pc.match_substring_regex(arr, pattern)).as_py() or 0)


def c1_codepoints(arr):
    """{"U+0080": n, ...} for the 32 C1 code points."""
    out = {}
    for cp in range(0x80, 0xA0):
        n = int(pc.sum(pc.count_substring(arr, chr(cp))).as_py() or 0)
        if n:
            out[f"U+{cp:04X}"] = n
    return out


def quotes(texts):
    """{"U+2019": n, ...}: the straight and curly quotes in the texts."""
    arr = pa.array(texts, pa.large_string())
    return {k: int(pc.sum(pc.count_substring(arr, q)).as_py() or 0) for k, q in QUOTES.items()}


def first_difference(a, b):
    return len(os.path.commonprefix([a, b]))


def gold_part(packs_dir, overrides, packs_of=PACKS, trigger=TRIGGER):
    out = []
    for name, packs in packs_of.items():
        for pack in packs:
            gold = ROOT / "teams" / "01-data-a" / "gold" / f"{pack}_gold.csv"
            parquet = Path(overrides.get(pack) or Path(packs_dir) / f"{pack}.parquet")
            rec = {"rule": name, "pack": pack, "gold": gold.relative_to(ROOT).as_posix()}
            try:
                ids = ht.read_gold(gold)
                if not parquet.exists():
                    raise ht.NotTestable(f"no pack file {parquet.name}")
                docs = ht.read_pack_docs(parquet, ids)
                changed, dropped, errors = ht.run_rule(cr.RULES[name], docs, 5.0)
                percent, ok = ht.harm_percent(len(changed), len(dropped), len(ids), LIMIT)
                texts = pa.array([d["text"] for d in docs.values()], pa.large_string())
                rec.update(pack_sha256=sha256(parquet), gold_sha256=sha256(gold), n=len(ids),
                           gold_docs_with_char=docs_with(texts, trigger[name]), changed=len(changed),
                           dropped=len(dropped), errors=len(errors), allowed=ht.allowed_documents(len(ids), LIMIT),
                           harm_percent=float(percent), result="PASS" if ok and not errors else "FAIL",
                           changed_ids=sorted(changed), dropped_ids=sorted(dropped))
            except ht.Fatal as e:
                rec.update(result="NOT TESTABLE", reason=str(e))
            out.append(rec)
    return out


def sample_docs(root, pack, pattern):
    """The sample-v0 documents of a pack that hold the pattern, as dicts (the columns clean() reads)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(root, pack, "*", "*.parquet"))):
        t = pq.read_table(f)
        rows.extend(t.filter(pc.match_substring_regex(t.column("text"), pattern)).to_pylist())
    return rows


def nnbsp_part(clean, rows):
    texts = pa.array([r["text"] for r in rows], pa.large_string())
    alone = [cr.nnbsp_to_space(r["text"]) for r in rows]
    mapped = pc.replace_substring(texts, "\u202f", " ")
    new = pa.array([t for _, t in alone], pa.large_string())
    other = []
    for r, (_, t) in zip(rows, alone):         # the cleaner is per document by design
        a0, t0 = clean.clean(r)
        a1, t1 = clean.clean(dict(r, text=t))
        if a0 != a1 or t1 != t0.replace("\u202f", " "):
            other.append({"doc_id": r["doc_id"], "action": [a0, a1],
                          "first_difference": first_difference(t0.replace("\u202f", " "), t1)})
    return {"docs": len(rows), "nnbsp": total(texts, r"\x{202F}"),
            "changed_alone": sum(a == "fix" for a, _ in alone),
            "alone_only_nnbsp_to_space": bool(pc.all(pc.equal(new, mapped)).as_py()) and total(new, r"\x{202F}") == 0,
            "context": {k: total(texts, p) for k, p in NNBSP_CONTEXT.items()},
            "clean_differs_beyond_the_mapping": other, "doc_ids": sorted(r["doc_id"] for r in rows)}


def c1_sequences(text):
    """Sequences that hold a C1 control, in any reading of candidate_rules (repaired or not)."""
    return sum(1 for s in cr.SEQUENCES.values() for m in s.finditer(text) if cr.C1.search(m.group()))


def c1_part(clean, rows):
    texts = pa.array([r["text"] for r in rows], pa.large_string())
    alone, made, cats = [], collections.Counter(), collections.Counter()
    per = {reading: {"repaired": 0, "not_decoded": 0} for reading in cr.READINGS}
    for r in rows:                              # per document, as the rule runs
        new_text, met = cr.c1_repair_steps(r["text"])
        for reading, _, out in met:
            per[reading]["not_decoded" if out is None else "repaired"] += 1
            if out is not None:
                made.update(f"U+{ord(c):04X}" for c in out)
                cats.update(unicodedata.category(c) for c in out)
        alone.append(new_text)
    new = pa.array(alone, pa.large_string())
    changes, c1_left, outs = [], {"v13": 0, "rule_then_v13": 0}, ([], [])
    seq_left = {"v13": 0, "rule_then_v13": 0}
    for r, t in zip(rows, alone):               # the cleaner is per document by design
        a0, t0 = clean.clean(r)
        a1, t1 = clean.clean(dict(r, text=t))
        for key, (a, x) in (("v13", (a0, t0)), ("rule_then_v13", (a1, t1))):
            if a != "drop":
                c1_left[key] += len(cr.C1.findall(x))
                seq_left[key] += c1_sequences(x)
        if (a0, t0) != (a1, t1):
            changes.append({"doc_id": r["doc_id"], "action": [a0, a1], "first_difference": first_difference(t0, t1)})
            outs[0].append("" if a0 == "drop" else t0)
            outs[1].append("" if a1 == "drop" else t1)
    return {"docs": len(rows), "c1_before": total(texts, r"[\x{80}-\x{9F}]"),
            "sequences_with_c1_by_reading": per,
            "sequences_with_c1_repaired": sum(p["repaired"] for p in per.values()),
            "changed_alone": sum(a != b for a, b in zip(alone, (r["text"] for r in rows))),
            "c1_codepoints_before": c1_codepoints(texts), "c1_codepoints_after_rule_alone": c1_codepoints(new),
            "fffd_made": total(new, r"\x{FFFD}") - total(texts, r"\x{FFFD}"),
            "c1_after_rule_alone": total(new, r"[\x{80}-\x{9F}]"),
            "c1_made": sum(len(cr.C1.findall(b)) > len(cr.C1.findall(a)) for a, b in zip((r["text"] for r in rows), alone)),
            "repairs_give_by_category": dict(cats.most_common()), "repairs_give_top": dict(made.most_common(15)),
            "after_clean": {"c1_left": c1_left, "sequences_with_c1_left": seq_left,
                            "docs_whose_clean_output_changes": len(changes),
                            "action_changes": collections.Counter(f"{a}->{b}" for a, b in
                                                                  (c["action"] for c in changes) if a != b),
                            "quotes_in_changed_docs": {"v13": quotes(outs[0]), "rule_then_v13": quotes(outs[1])}},
            "changes": changes}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("clean_py")
    ap.add_argument("week1_packs")
    ap.add_argument("sample_v0")
    ap.add_argument("out")
    ap.add_argument("--pack", action="append", default=[], metavar="PACK=PATH")
    a = ap.parse_args(argv)
    overrides = dict(p.split("=", 1) for p in a.pack)
    spec = importlib.util.spec_from_file_location("clean_v13_copy", a.clean_py)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    t0 = time.monotonic()
    gold = gold_part(a.week1_packs, overrides)
    t1 = time.monotonic()
    sample = {"NNBSP": {}, "C1R": {}}
    for name, part in (("NNBSP", nnbsp_part), ("C1R", c1_part)):
        for pack in PACKS[name]:
            rows = sample_docs(a.sample_v0, pack, TRIGGER[name])
            if rows:
                sample[name][pack] = part(clean, rows)
    meta = {"clean_py_sha256": sha256(a.clean_py), "candidate_rules_sha256": sha256(HERE / "candidate_rules.py"),
            "harm_test_sha256": sha256(ROOT / "teams" / "01-data-a" / "harmtest" / "harm_test.py"),
            "limit_percent": float(LIMIT), "seconds_gold": round(t1 - t0, 1),
            "seconds_sample": round(time.monotonic() - t1, 1)}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "gold": gold, "sample_v0": sample}, fh, indent=1)
    for g in gold:
        print(f"gold {g['rule']} {g['pack']}: {g['result']}"
              + (f" ({g['changed']} changed, {g['dropped']} dropped of {g['n']}; allowed {g['allowed']}; "
                 f"gold docs with the character {g['gold_docs_with_char']})" if "n" in g else f" ({g['reason']})"))
    for pack, s in sample["NNBSP"].items():
        print(f"sample NNBSP {pack}: {s['docs']} docs, {s['nnbsp']} U+202F; only the mapping alone: "
              f"{s['alone_only_nnbsp_to_space']}; clean() differs beyond the mapping in "
              f"{len(s['clean_differs_beyond_the_mapping'])}; {s['context']}")
    for pack, s in sample["C1R"].items():
        print(f"sample C1R {pack}: {s['docs']} docs, C1 {s['c1_before']} -> {s['c1_after_rule_alone']} by the rule alone; "
              f"sequences {s['sequences_with_c1_by_reading']}; FFFD made {s['fffd_made']}, C1 made {s['c1_made']}; "
              f"after clean() C1 {s['after_clean']['c1_left']}, sequences with C1 "
              f"{s['after_clean']['sequences_with_c1_left']}; {s['after_clean']['docs_whose_clean_output_changes']} "
              f"docs change {dict(s['after_clean']['action_changes'])}; quotes in them "
              f"{s['after_clean']['quotes_in_changed_docs']}")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
