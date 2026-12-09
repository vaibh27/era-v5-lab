"""What option 2 of question 2 (C1R2 in candidate_rules.py) gains and risks against C1R, on the packs C1R would run on.
IDs, counts and code points only in the output; no document text is written to it.

1. Gold: C1R2 alone on each pack's gold set, through harm_test.py's own functions (harm_candidates.gold_part).
2. Sample v0, every document that holds a C1 control (the only documents C1R2 can change). Each rule runs alone:
   gain   documents C1R2 changes beyond C1R; sequences without a C1 control repaired and not decoded, by reading; what
          those repairs give, by class and the most frequent code points; in the documents C1R found broken under a
          reading, the letters that reading's mojibake is made of (cp1252: Latin-1 letters, iso8859_7: Greek,
          cp874: Thai) before, after C1R and after C1R2. Also that C1R2's repairs with a C1 control are C1R's.
   risk   runs of 4 or more Thai (Greek) letters, the sign of real Thai (Greek) text: documents that hold one after
          C1R, and runs C1R leaves that C1R2 changes (a run of C1R's text no longer found in C1R2's); documents C1R2
          changes beyond C1R that still hold such a run; repairs without a C1 control next to a letter of that
          reading's script that C1R2 left as it is; U+FFFD and C1 controls C1R2 adds (C1R adds none).
   clean  for documents where C1R2 and C1R differ: cleaner v1.3's clean() after each, the actions that change, the
          letters above left after clean(), and the straight and curly quotes in the output (DA-A3-002's ftfy step
          makes every quote straight in a document it runs on).
   The rules and clean() run one document at a time, as they work; counts over many texts use pyarrow.

  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1r_option2_count.py \
      teams/01-data-a/spec_v1_3/clean.py <week-1 packs> <sample v0> c1r_option2_count.json \
      [--pack PACK=PATH ...] [--examples PATH]

--examples writes, for a first-pass reading by hand, a JSON line per flagged repair or run with 40 characters each side
(C1 controls as <0089>). Keep that file out of the repo: it holds document text.
"""
import argparse
import collections
import importlib.util
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.dont_write_bytecode = True
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import candidate_rules as cr  # noqa: E402
import harm_candidates as hc  # noqa: E402


def char_class(*ranges):
    return "[" + "".join(re.escape(chr(a)) + ("-" + re.escape(chr(b)) if b != a else "") for a, b in ranges) + "]"


SCRIPT = {   # the letters each reading's mojibake is made of
    "cp1252": char_class((0xC0, 0xD6), (0xD8, 0xF6), (0xF8, 0xFF)),
    "iso8859_7": char_class((0x386, 0x386), (0x388, 0x38A), (0x38C, 0x38C), (0x38E, 0x3A1), (0x3A3, 0x3CE)),
    "cp874": char_class((0xE01, 0xE3A), (0xE40, 0xE4E)),
}
SCRIPT_RE = {r: re.compile(p) for r, p in SCRIPT.items()}
RUN_RE = {r: re.compile(SCRIPT[r] + "{4,}") for r in ("iso8859_7", "cp874")}
CONTEXT = 40
C1_RE = r"[\x{80}-\x{9F}]"


def kind(c):
    """A class for what a repair gives (always one code point)."""
    cp = ord(c)
    if 0x1D400 <= cp <= 0x1D7FF:
        return "math letter or digit"
    cat = unicodedata.category(c)
    if cat[0] in "LM":
        word = unicodedata.name(c, "?").split()[0]
        if word == "LATIN":
            return "Latin-1 letter" if cp <= 0xFF else "Latin Extended letter" if cp <= 0x24F else "IPA or other Latin"
        if word in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL"):
            return "CJK, kana or hangul"
        return f"{word.capitalize()} letter or mark"
    return {"Z": "space", "P": "punctuation", "S": "symbol", "N": "digit or number"}.get(cat[0], cat)


def label(c):
    return f"U+{ord(c):04X} {unicodedata.name(c, '?')}"


def shown(s):
    return "".join(f"<{ord(c):04X}>" if 0x80 <= ord(c) <= 0x9F else c for c in s)


def letters(texts, reading):
    return hc.total(pa.array(texts, pa.large_string()), SCRIPT[reading]) if texts else 0


def option2_part(clean, pack, rows, examples):
    readings = cr.READINGS
    extra = {r: {"repaired": 0, "not_decoded": 0, "docs": 0} for r in readings}
    gives = {r: collections.Counter() for r in readings}
    top = {r: collections.Counter() for r in readings}
    broken = {r: [] for r in readings}           # (raw, after C1R, after C1R2) of documents C1R found broken under r
    near = {r: 0 for r in readings}
    near_docs = {r: set() for r in readings}
    runs = {r: [] for r in RUN_RE}
    run_docs = {r: 0 for r in RUN_RE}
    runs_changed = {r: 0 for r in RUN_RE}
    runs_changed_docs = {r: set() for r in RUN_RE}
    c1_differs, beyond, changed1, changed2, texts2 = [], [], 0, 0, []
    after1, after2 = [], []
    for row in rows:                             # per document, as the rules run
        text = row["text"]
        t1, met = cr.c1_repair_steps(text)
        parts, failed = cr.c1_repair_document_parts(text)
        t2 = "".join(piece for piece, _ in parts)
        texts2.append(t2)
        changed1 += t1 != text
        changed2 += t2 != text
        if [(r, s, o) for r, s, o in met if o is not None] != \
                [(d[0], d[1], piece) for piece, d in parts if d is not None and d[2]]:
            c1_differs.append(row["doc_id"])
        for r in {r for r, _, o in met if o is not None}:
            broken[r].append((text, t1, t2))
        for r, _, has_c1 in failed:
            if not has_c1:
                extra[r]["not_decoded"] += 1
        offset, acted = 0, set()
        for i, (piece, d) in enumerate(parts):
            if d is not None and not d[2]:
                r = d[0]
                acted.add(r)
                extra[r]["repaired"] += 1
                gives[r][kind(piece)] += 1
                top[r][label(piece)] += 1
                ends = [parts[j][0][k] for j, k in ((i - 1, -1), (i + 1, 0))
                        if 0 <= j < len(parts) and parts[j][1] is None]
                if any(SCRIPT_RE[r].fullmatch(c) for c in ends):
                    near[r] += 1
                    near_docs[r].add(row["doc_id"])
                    if examples is not None:
                        examples.append({"pack": pack, "doc_id": row["doc_id"], "flag": "next_to_letter",
                                         "reading": r, "sequence": shown(d[1]), "gives": label(piece),
                                         "context": shown(t2[max(0, offset - CONTEXT):offset]) + "[" + piece + "]"
                                         + shown(t2[offset + len(piece):offset + len(piece) + CONTEXT])})
            offset += len(piece)
        for r in acted:
            extra[r]["docs"] += 1
        for r, rx in RUN_RE.items():
            found = list(rx.finditer(t1))
            run_docs[r] += bool(found)
            for m in found if t2 != t1 else []:
                if m.group() not in t2:
                    runs_changed[r] += 1
                    runs_changed_docs[r].add(row["doc_id"])
                    if examples is not None:
                        examples.append({"pack": pack, "doc_id": row["doc_id"], "flag": "run_changed", "reading": r,
                                         "run": m.group(),
                                         "context_after_c1r": shown(t1[max(0, m.start() - CONTEXT):m.end() + CONTEXT])})
        if t2 != t1:
            beyond.append((row, t1, t2))
            for r in acted & set(RUN_RE):
                found = list(RUN_RE[r].finditer(t2))
                if found:
                    runs[r].append(row["doc_id"])
                    if examples is not None:
                        for m in found:
                            examples.append({"pack": pack, "doc_id": row["doc_id"], "flag": "run_left",
                                             "reading": r, "run": m.group(),
                                             "context": shown(t2[max(0, m.start() - CONTEXT):m.end() + CONTEXT])})
    raw = pa.array([row["text"] for row in rows], pa.large_string())
    new2 = pa.array(texts2, pa.large_string())
    actions = collections.Counter()
    clean_differs = 0
    for row, t1, t2 in beyond:                   # the cleaner is per document by design
        a1, x1 = clean.clean(dict(row, text=t1))
        a2, x2 = clean.clean(dict(row, text=t2))
        clean_differs += (a1, x1) != (a2, x2)
        if a1 != a2:
            actions[f"{a1}->{a2}"] += 1
        after1.append("" if a1 == "drop" else x1)
        after2.append("" if a2 == "drop" else x2)
    return {
        "docs": len(rows), "changed_by_c1r": changed1, "changed_by_c1r2": changed2,
        "changed_beyond_c1r": len(beyond), "c1_repairs_differ_from_c1r": c1_differs,
        "gain": {
            "sequences_without_c1_by_reading": extra,
            "repairs_give_by_class": {r: dict(gives[r].most_common()) for r in readings if gives[r]},
            "repairs_give_top": {r: dict(top[r].most_common(15)) for r in readings if top[r]},
            "letters_in_docs_c1r_found_broken": {
                r: {"docs": len(b), "raw": letters([x[0] for x in b], r), "after_c1r": letters([x[1] for x in b], r),
                    "after_c1r2": letters([x[2] for x in b], r)} for r, b in broken.items() if b},
        },
        "risk": {
            "docs_with_a_run_of_4_letters_after_c1r": run_docs,
            "runs_c1r2_changes": runs_changed,
            "docs_where_c1r2_changes_a_run": {r: sorted(v) for r, v in runs_changed_docs.items()},
            "docs_changed_beyond_c1r_with_a_run_of_4_letters_left": {r: sorted(v) for r, v in runs.items()},
            "repairs_without_c1_next_to_a_letter_left": near,
            "docs_with_such_repairs": {r: sorted(v) for r, v in near_docs.items()},
            "fffd_made": hc.total(new2, r"\x{FFFD}") - hc.total(raw, r"\x{FFFD}"),
            "docs_where_c1_controls_are_added": int(pc.sum(pc.greater(pc.count_substring_regex(new2, C1_RE),
                                                                      pc.count_substring_regex(raw, C1_RE))).as_py() or 0),
        },
        "after_clean": {
            "docs_whose_clean_output_differs": clean_differs, "action_changes": dict(actions),
            "letters_left": {r: {"c1r_then_v13": letters(after1, r), "c1r2_then_v13": letters(after2, r)}
                             for r in readings},
            "quotes": {"c1r_then_v13": hc.quotes(after1), "c1r2_then_v13": hc.quotes(after2)},
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("clean_py")
    ap.add_argument("week1_packs")
    ap.add_argument("sample_v0")
    ap.add_argument("out")
    ap.add_argument("--pack", action="append", default=[], metavar="PACK=PATH")
    ap.add_argument("--examples", metavar="PATH")
    a = ap.parse_args(argv)
    overrides = dict(p.split("=", 1) for p in a.pack)
    spec = importlib.util.spec_from_file_location("clean_v13_copy", a.clean_py)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    t0 = time.monotonic()
    gold = hc.gold_part(a.week1_packs, overrides, {"C1R2": hc.PACKS["C1R"]}, {"C1R2": hc.TRIGGER["C1R"]})
    t1 = time.monotonic()
    examples = [] if a.examples else None
    sample = {}
    for pack in hc.PACKS["C1R"]:
        rows = hc.sample_docs(a.sample_v0, pack, hc.TRIGGER["C1R"])
        if rows:
            sample[pack] = option2_part(clean, pack, rows, examples)
    meta = {"clean_py_sha256": hc.sha256(a.clean_py), "candidate_rules_sha256": hc.sha256(HERE / "candidate_rules.py"),
            "harm_test_sha256": hc.sha256(hc.ROOT / "teams" / "01-data-a" / "harmtest" / "harm_test.py"),
            "seconds_gold": round(t1 - t0, 1), "seconds_sample": round(time.monotonic() - t1, 1)}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "gold": gold, "sample_v0": sample}, fh, indent=1)
    if examples is not None:
        with open(a.examples, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
    for g in gold:
        print(f"gold {g['rule']} {g['pack']}: {g['result']}"
              + (f" ({g['changed']} changed, {g['dropped']} dropped of {g['n']}; allowed {g['allowed']}; "
                 f"gold docs with a C1 control {g['gold_docs_with_char']})" if "n" in g else f" ({g['reason']})"))
    for pack, s in sample.items():
        print(f"sample {pack}: {s['docs']} docs with C1; changed by C1R {s['changed_by_c1r']}, by C1R2 "
              f"{s['changed_by_c1r2']}, beyond C1R {s['changed_beyond_c1r']}; C1 repairs differ from C1R in "
              f"{len(s['c1_repairs_differ_from_c1r'])}")
        print(f"  gain: {s['gain']['sequences_without_c1_by_reading']}; letters {s['gain']['letters_in_docs_c1r_found_broken']}")
        k = s["risk"]
        print(f"  risk: docs with a run after C1R {k['docs_with_a_run_of_4_letters_after_c1r']}, runs C1R2 changes "
              f"{k['runs_c1r2_changes']}; runs left {({r: len(v) for r, v in k['docs_changed_beyond_c1r_with_a_run_of_4_letters_left'].items()})}; "
              f"next to a letter {k['repairs_without_c1_next_to_a_letter_left']}; FFFD made {k['fffd_made']}, "
              f"docs with C1 added {k['docs_where_c1_controls_are_added']}")
        print(f"  after clean(): {s['after_clean']['docs_whose_clean_output_differs']} docs differ, actions "
              f"{s['after_clean']['action_changes']}, letters left {s['after_clean']['letters_left']}, "
              f"quotes {s['after_clean']['quotes']}")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
