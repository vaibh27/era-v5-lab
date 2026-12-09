"""Kept-text joiner check for the candidate rules of #1463 (candidate_rules.py: C1R, C1R2, NNBSP) on Team 1's packs. A
new rule must strip no ZWNJ (U+200C) or ZWJ (U+200D): a joiner may leave only with text a rule removes (a span) or with a
dropped document. Joiners a rule adds (a broken ZWNJ or ZWJ, such as E2 80 8D read as cp1252, repaired into one) are
reported too.

On every sample-v0 document, of the packs a rule would run on, that holds the character the rule acts on (the only
documents it can change):
  rule alone   in the documents the rule changes that hold a joiner before or after, the rule's input and output are
               aligned with difflib (joiner_trace.removed_joiners): each joiner of the input not kept is a strip (the
               nearest characters on both sides kept) or a span; each joiner of the output not in the input is added.
  after clean  cleaner v1.3's clean() on the rule's output, against clean() on the document as it is: actions that
               change; joiners in the output of the documents both keep, and the documents where they differ; and, in
               the changed documents that hold a joiner after the rule, joiner_trace.trace's rule-by-rule replay of
               clean() on the rule's output (strips and spans by v1.3 rule, checked against clean()).
Strips are listed by doc_id, step, offset and the code points on either side; added joiners by doc_id and offset. IDs,
counts and code points only; no document text is printed or written. The rules and clean() run one document at a time,
as they work, and only on the selected documents (selected with pyarrow).

  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/joiner_check_candidates.py \
      teams/01-data-a/spec_v1_3/clean.py <sample v0> joiner_check_candidates.json
"""
import collections
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import candidate_rules as cr  # noqa: E402
import harm_candidates as hc  # noqa: E402
import joiner_trace as jt  # noqa: E402

PACKS = {"C1R": hc.PACKS["C1R"], "C1R2": hc.PACKS["C1R"], "NNBSP": hc.PACKS["NNBSP"]}
TRIGGER = {"C1R": hc.TRIGGER["C1R"], "C1R2": hc.TRIGGER["C1R"], "NNBSP": hc.TRIGGER["NNBSP"]}
ZWNJ, ZWJ = chr(0x200C), chr(0x200D)
KINDS = ("zwnj", "zwj")


def has_joiner(s):
    return ZWNJ in s or ZWJ in s


def side(cp):
    return f"U+{cp:04X}" if cp else "edge"


def rule_part(rule, pack, rows, strips):
    """The rule alone on rows: (counts, [(row, the rule's output)] for the rows it changes)."""
    out = {"docs": len(rows), "changed": 0, "changed_with_a_joiner": 0,
           **{f"{w}_{k}": 0 for w in ("strip", "span", "added") for k in KINDS}, "added": []}
    changed = []
    for r in rows:                              # the rule works on one document at a time
        a = r["text"]
        b = cr.RULES[rule](a)[1]
        if b == a:
            continue
        out["changed"] += 1
        changed.append((r, b))
        if not (has_joiner(a) or has_joiner(b)):
            continue
        out["changed_with_a_joiner"] += 1
        for offset, kind, strip, lc, rc in jt.removed_joiners(a, b):
            out[f"{'strip' if strip else 'span'}_{kind}"] += 1
            if strip:
                strips.append({"rule": rule, "pack": pack, "doc_id": r["doc_id"], "step": rule, "joiner": kind,
                               "offset": offset, "left": side(lc), "right": side(rc)})
        for offset, kind, _, lc, rc in jt.removed_joiners(b, a):   # joiners of the output not in the input
            out[f"added_{kind}"] += 1
            out["added"].append({"doc_id": r["doc_id"], "joiner": kind, "offset": offset, "left": side(lc),
                                 "right": side(rc)})
    return out, changed


def clean_part(clean, rule, pack, changed, strips):
    """clean() after the rule, against clean() alone, on the documents the rule changes."""
    out = {"docs": len(changed), "action_changes": collections.Counter(), "kept_by_both": 0,
           **{f"{w}_{k}": 0 for w in ("v13", "rule_then_v13") for k in KINDS}, "docs_where_joiners_differ": []}
    trace = {"docs": 0, "match_clean": 0, "kept_before_zwnj": 0, "kept_before_zwj": 0, "kept_after_zwnj": 0,
             "kept_after_zwj": 0, "rules": {}}
    found = []
    for r, b in changed:                        # the cleaner is per document by design
        a0, t0 = clean.clean(r)
        a1, t1 = clean.clean(dict(r, text=b))
        if a0 != a1:
            out["action_changes"][f"{a0}->{a1}"] += 1
        if a0 != "drop" and a1 != "drop":
            out["kept_by_both"] += 1
            j0, j1 = jt.joiner_counts(t0), jt.joiner_counts(t1)
            for k in KINDS:
                out[f"v13_{k}"] += j0[k]
                out[f"rule_then_v13_{k}"] += j1[k]
            if j0 != j1:
                out["docs_where_joiners_differ"].append({"doc_id": r["doc_id"], "v13": j0, "rule_then_v13": j1})
        if has_joiner(b):
            jt.trace(clean, dict(r, text=b), trace, found)
    for s in found:
        strips.append({"rule": rule, "pack": pack, "doc_id": s["doc_id"], "step": f"v1.3 {s['rule']}",
                       "joiner": s["joiner"], "offset": s["offset"], "left": s["left"], "right": s["right"]})
    out["action_changes"] = dict(out["action_changes"])
    out["trace_on_rule_output"] = trace
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    clean_path, root, out_path = argv
    spec = importlib.util.spec_from_file_location("clean_v13_copy", clean_path)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    t0, result, strips, rows_of = time.monotonic(), {}, [], {}
    for rule, packs in PACKS.items():
        for pack in packs:
            key = (pack, TRIGGER[rule])
            if key not in rows_of:
                rows_of[key] = hc.sample_docs(root, pack, TRIGGER[rule])
            rows = rows_of[key]
            if not rows:
                continue
            alone, changed = rule_part(rule, pack, rows, strips)
            after = clean_part(clean, rule, pack, changed, strips)
            result.setdefault(rule, {})[pack] = {"rule_alone": alone, "after_clean": after}
            t = after["trace_on_rule_output"]
            print(f"{rule} {pack}: {alone['docs']} docs, {alone['changed']} changed ({alone['changed_with_a_joiner']} "
                  f"with a joiner); rule alone strip/span/added zwnj {alone['strip_zwnj']}/{alone['span_zwnj']}/"
                  f"{alone['added_zwnj']}, zwj {alone['strip_zwj']}/{alone['span_zwj']}/{alone['added_zwj']}; "
                  f"after clean() kept by both {after['kept_by_both']}, joiners v13 "
                  f"{after['v13_zwnj']}/{after['v13_zwj']} vs rule then v13 {after['rule_then_v13_zwnj']}/"
                  f"{after['rule_then_v13_zwj']}, docs differing {len(after['docs_where_joiners_differ'])}, actions "
                  f"{after['action_changes']}; trace {t['docs']} docs, equal to clean() {t['match_clean']}, "
                  f"{json.dumps(t['rules'])}", flush=True)
    meta = {"clean_py_sha256": hc.sha256(clean_path), "candidate_rules_sha256": hc.sha256(HERE / "candidate_rules.py"),
            "joiner_trace_sha256": hc.sha256(HERE / "joiner_trace.py"), "seconds": round(time.monotonic() - t0, 1),
            "strips": len(strips)}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "rules": result, "strips": strips}, fh, indent=1)
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
