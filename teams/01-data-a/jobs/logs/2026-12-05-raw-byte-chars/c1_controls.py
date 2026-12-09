"""Positive and negative regression controls for the C1 repair of #1463 (candidate_rules.py: C1R, option 1; C1R2,
option 2), taken from real sample-v0 documents and kept as IDs, offsets and sha256 hashes: no document text.

A control is a span [start, end) of one document and what each rule must do with it:
  repair  the rule's output holds, at the span's place, the text whose sha256 is given (for a repair, also its code
          points, one or two characters);
  keep    the rule's output holds the span as it is.
The output offsets are those of the rule run on the whole document. Each document also pins, for each rule, the sha256
of the rule's whole output and the action and sha256 of cleaner v1.3's clean() on that output, so any change in what
the rule or the rule followed by v1.3 does to the document shows.

Kinds (up to PER documents each, the first by doc_id that qualify):
  positive    p_cp1252_punct (en-dclm), p_cp1252 (en-nemotroncc), p_read_as_greek_math_letter (math-finemath, a
              U+1D400 to U+1D7FF letter read as Greek), p_read_as_thai (math-finemath, any character read as Thai),
              p_emoji_zwj (math-finemath, a broken ZWJ): a sequence with a C1 control that both rules repair;
  option 2    d_no_c1_cp874 (math-finemath), d_no_c1_cp1252 (en-dclm): a sequence with no C1 control, in a document
              option 2 finds broken under that reading, that C1R keeps and C1R2 repairs;
  negative    n_lone_c1 (en-dclm, math-finemath): a C1 control in no sequence; n_not_decoded (en-dclm, math-finemath): a
              sequence with a C1 control that is not repaired (not strict UTF-8, or it would give a control character
              or an unassigned code point); n_greek_run (en-nemotroncc): a run of 4 or more Greek
              letters in a document with C1 controls; n_thai_run (en-dclm): a run of 4 or more Thai letters in a
              document with none. Both rules keep them.
A document broken more than once (after C1R2, it still holds a sequence that decodes under a reading C1R2 found broken,
made by its own repairs, as in a document encoded twice) gives no positive or option 2 control.

  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1_controls.py build \
      teams/01-data-a/spec_v1_3/clean.py <sample v0> c1_controls.json
  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1_controls.py check \
      teams/01-data-a/spec_v1_3/clean.py <sample v0> c1_controls.json

check maps each control's span through each rule again, on the whole document, so each control passes or fails on its
own (the output offsets in the file show where the span was at build time); it prints PASS or FAIL for each control and
document pin, and exits 1 if any fails. The rules and clean() run one
document at a time, as they work; documents are selected with pyarrow.
"""
import glob
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.dont_write_bytecode = True
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import candidate_rules as cr  # noqa: E402

RULES = ("C1R", "C1R2")
PER = 2
C1_RE = r"[\x{80}-\x{9F}]"
THAI_RUN = r"[\x{E01}-\x{E3A}\x{E40}-\x{E4E}]{4,}"     # RE2, to select documents with pyarrow
ZWJ = chr(0x200D)
KINDS = {   # kind: (pack, documents selected by, what the kind is, C1R, C1R2)
    "p_cp1252_punct": ("en-dclm", C1_RE, "positive", "repair", "repair"),
    "p_cp1252": ("en-nemotroncc", C1_RE, "positive", "repair", "repair"),
    "p_read_as_greek_math_letter": ("math-finemath", C1_RE, "positive", "repair", "repair"),
    "p_read_as_thai": ("math-finemath", C1_RE, "positive", "repair", "repair"),
    "p_emoji_zwj": ("math-finemath", C1_RE, "positive", "repair", "repair"),
    "d_no_c1_cp874": ("math-finemath", C1_RE, "option 2", "keep", "repair"),
    "d_no_c1_cp1252": ("en-dclm", C1_RE, "option 2", "keep", "repair"),
    "n_lone_c1_en": ("en-dclm", C1_RE, "negative", "keep", "keep"),
    "n_lone_c1_math": ("math-finemath", C1_RE, "negative", "keep", "keep"),
    "n_not_decoded_en": ("en-dclm", C1_RE, "negative", "keep", "keep"),
    "n_not_decoded_math": ("math-finemath", C1_RE, "negative", "keep", "keep"),
    "n_greek_run": ("en-nemotroncc", C1_RE, "negative", "keep", "keep"),
    "n_thai_run": ("en-dclm", THAI_RUN, "negative", "keep", "keep"),
}


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def docs(root, pack, pattern=None, ids=None):
    """[(split folder, row)] of a pack's sample-v0 documents that hold the pattern, or whose doc_id is in ids."""
    out = []
    for f in sorted(glob.glob(os.path.join(root, pack, "*", "*.parquet"))):
        t = pq.read_table(f)
        if pattern:
            mask = pc.match_substring_regex(t.column("text"), pattern)
        else:
            mask = pc.is_in(t.column("doc_id"), value_set=pa.array(sorted(ids), t.schema.field("doc_id").type))
        out.extend((Path(f).parent.name, r) for r in t.filter(mask).to_pylist())
    return out


def broken_twice(text):
    """Whether C1R2's output still holds a sequence that decodes under a reading C1R2 found broken (C1R2 repairs every
    such sequence it finds, so one left was made by its repairs: the text was broken more than once)."""
    parts = cr.c1_repair_document_parts(text)[0]
    broken = {src[0] for _, src in parts if src is not None and src[2]}
    out = "".join(p for p, _ in parts)
    return any(cr.decode(m.group(), r) is not None for r in broken for m in cr.SEQUENCES[r].finditer(out))


def candidates(kind, text):
    """Spans (start, end, reading) of text that may be a control of this kind, in order."""
    if kind.startswith(("p_", "d_", "n_not_decoded")):
        for reading in cr.READINGS:
            for m in cr.SEQUENCES[reading].finditer(text):
                seq, has_c1 = m.group(), bool(cr.C1.search(m.group()))
                out = cr.decode(seq, reading)
                if kind == "p_cp1252_punct":
                    ok = reading == "cp1252" and has_c1 and out is not None and len(out) == 1 \
                        and unicodedata.category(out).startswith("P")
                elif kind == "p_cp1252":
                    ok = reading == "cp1252" and has_c1 and out is not None
                elif kind == "p_read_as_greek_math_letter":
                    ok = reading == "iso8859_7" and has_c1 and out is not None and len(out) == 1 \
                        and 0x1D400 <= ord(out) <= 0x1D7FF
                elif kind == "p_read_as_thai":
                    ok = reading == "cp874" and has_c1 and out is not None
                elif kind == "p_emoji_zwj":
                    ok = has_c1 and out == ZWJ
                elif kind == "d_no_c1_cp874":
                    ok = reading == "cp874" and not has_c1 and out is not None
                elif kind == "d_no_c1_cp1252":
                    ok = reading == "cp1252" and not has_c1 and out is not None
                else:                                   # n_not_decoded
                    ok = has_c1 and out is None
                if ok:
                    yield m.start(), m.end(), reading
    elif kind.startswith("n_lone_c1"):
        covered = set()
        for reading in cr.READINGS:
            for m in cr.SEQUENCES[reading].finditer(text):
                covered.update(range(m.start(), m.end()))
        for m in cr.C1.finditer(text):
            if m.start() not in covered:
                yield m.start(), m.end(), None
    else:                                               # n_greek_run, n_thai_run
        for m in RUN[kind].finditer(text):
            yield m.start(), m.end(), None


def run_of_4(*ranges):
    return re.compile("[" + "".join(chr(a) + ("-" + chr(b) if b != a else "") for a, b in ranges) + "]{4,}")


RUN = {"n_greek_run": run_of_4((0x386, 0x386), (0x388, 0x38A), (0x38C, 0x38C), (0x38E, 0x3A1), (0x3A3, 0x3CE)),
       "n_thai_run": run_of_4((0xE01, 0xE3A), (0xE40, 0xE4E))}


def c1r_span(text, s, e):
    """(output start, output end, output text) of [s, e) under C1R on the whole text, or None if C1R on the whole text
    is not C1R on the text before, the span and the text after (a sequence crosses the span's edges)."""
    rule = cr.RULES["C1R"]
    pre, mid, post = rule(text[:s])[1], rule(text[s:e])[1], rule(text[e:])[1]
    if rule(text)[1] != pre + mid + post:
        return None
    return len(pre), len(pre) + len(mid), mid


def c1r2_span(text, s, e):
    """The same under C1R2, from its parts; None if [s, e) cuts into a repair, or the parts are not C1R2's output."""
    parts = cr.c1_repair_document_parts(text)[0]
    if "".join(p for p, _ in parts) != cr.RULES["C1R2"](text)[1]:
        return None

    def where(x):
        i = o = 0
        for piece, src in parts:
            n_in = len(piece) if src is None else len(src[1])
            if src is None and i <= x <= i + n_in:
                return o + x - i
            if src is not None and x in (i, i + n_in):
                return o if x == i else o + len(piece)
            i, o = i + n_in, o + len(piece)
        return None
    so, eo = where(s), where(e)
    if so is None or eo is None:
        return None
    out = "".join(p for p, _ in parts)
    return so, eo, out[so:eo]


SPAN = {"C1R": c1r_span, "C1R2": c1r2_span}


def control(kind, pack, split, row, s, e, reading):
    """The control for this span, or None if a rule does not do with it what the kind says."""
    text = row["text"]
    rec = {"kind": kind, "class": KINDS[kind][2], "pack": pack, "split_folder": split, "doc_id": row["doc_id"],
           "start": s, "end": e, "reading": reading, "before_sha256": sha(text[s:e]), "rules": {}}
    for rule, want in zip(RULES, KINDS[kind][3:]):
        got = SPAN[rule](text, s, e)
        if got is None:
            return None
        so, eo, out = got
        outcome = "keep" if out == text[s:e] else "repair"
        if outcome != want:
            return None
        rec["rules"][rule] = {"outcome": outcome, "start": so, "end": eo, "after_sha256": sha(out)}
        if outcome == "repair":
            rec["rules"][rule]["after_codepoints"] = [f"U+{ord(c):04X}" for c in out]
    return rec


def pin(clean, row):
    out = {"doc_sha256": sha(row["text"])}
    for rule in RULES:
        new = cr.RULES[rule](row["text"])[1]
        action, cleaned = clean.clean(dict(row, text=new))
        out[rule] = {"out_sha256": sha(new), "v13_action": action, "v13_sha256": sha(cleaned)}
    return out


def build(clean, root):
    controls, pins, by_pack = [], {}, {}
    for kind, (pack, pattern, *_) in KINDS.items():
        key = (pack, pattern)
        if key not in by_pack:
            rows = docs(root, pack, pattern)
            if pattern == THAI_RUN:
                rows = [(sp, r) for sp, r in rows if not cr.C1.search(r["text"])]
            by_pack[key] = sorted(rows, key=lambda x: x[1]["doc_id"])
        found = 0
        for split, row in by_pack[key]:          # the rules work on one document at a time
            if kind.startswith(("p_", "d_")) and broken_twice(row["text"]):
                continue
            for s, e, reading in candidates(kind, row["text"]):
                rec = control(kind, pack, split, row, s, e, reading)
                if rec:
                    controls.append(rec)
                    pins.setdefault(f"{pack}/{row['doc_id']}", (split, row))
                    found += 1
                    break
            if found == PER:
                break
    doc_pins = {}
    for key, (split, row) in pins.items():
        doc_pins[key] = {"split_folder": split, **pin(clean, row)}
    return controls, doc_pins


def check(clean, root, spec):
    """[(name, ok, detail)] for every control and document pin."""
    want_ids = {}
    for key in spec["documents"]:
        pack, doc_id = key.split("/", 1)
        want_ids.setdefault(pack, set()).add(doc_id)
    rows = {}
    for pack, ids in want_ids.items():
        for split, r in docs(root, pack, ids=ids):
            if spec["documents"].get(f"{pack}/{r['doc_id']}", {}).get("split_folder") == split:
                rows[f"{pack}/{r['doc_id']}"] = r
    results, as_built = [], set()
    for key, p in spec["documents"].items():
        r = rows.get(key)
        if r is None or sha(r["text"]) != p["doc_sha256"]:
            results.append((f"document {key}", False, "not found" if r is None else "text differs"))
            continue
        as_built.add(key)
        got = pin(clean, r)
        for rule in RULES:
            bad = [f for f in ("out_sha256", "v13_action", "v13_sha256") if got[rule][f] != p[rule][f]]
            results.append((f"document {key} {rule}", not bad, ", ".join(bad)))
    for i, c in enumerate(spec["controls"]):     # each control on its own: its span mapped through the rule again
        key = f"{c['pack']}/{c['doc_id']}"
        name = f"control {i} {c['kind']} {key} {c['start']}-{c['end']}"
        if key not in as_built:
            results.append((name, False, "document not as built"))
            continue
        text, bad = rows[key]["text"], []
        for rule in RULES:
            got = SPAN[rule](text, c["start"], c["end"])
            if got is None or sha(got[2]) != c["rules"][rule]["after_sha256"]:
                bad.append(rule)
        results.append((name, not bad, ", ".join(bad)))
    return results


def load_clean(path):
    spec = importlib.util.spec_from_file_location("clean_v13_copy", path)
    clean = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clean)
    return clean


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    mode, clean_path, root, path = argv
    clean, t0 = load_clean(clean_path), time.monotonic()
    meta = {"clean_py_sha256": hashlib.sha256(Path(clean_path).read_bytes()).hexdigest(),
            "candidate_rules_sha256": hashlib.sha256((HERE / "candidate_rules.py").read_bytes()).hexdigest()}
    if mode == "build":
        controls, documents = build(clean, root)
        counts = {}
        for c in controls:
            counts[c["kind"]] = counts.get(c["kind"], 0) + 1
        meta.update(controls=len(controls), documents=len(documents), by_kind=counts,
                    seconds=round(time.monotonic() - t0, 1))
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"meta": meta, "controls": controls, "documents": documents}, fh, indent=1)
        print(json.dumps(meta))
        return 0
    with open(path, encoding="utf-8") as fh:
        spec = json.load(fh)
    if spec["meta"]["candidate_rules_sha256"] != meta["candidate_rules_sha256"]:
        print("note: candidate_rules.py differs from the one the controls were built with")
    results = check(clean, root, spec)
    for name, ok, detail in results:
        print(("PASS " if ok else "FAIL ") + name + (f" ({detail})" if detail else ""))
    failed = sum(not ok for _, ok, _ in results)
    print(json.dumps({"checked": len(results), "failed": failed, "seconds": round(time.monotonic() - t0, 1)}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
