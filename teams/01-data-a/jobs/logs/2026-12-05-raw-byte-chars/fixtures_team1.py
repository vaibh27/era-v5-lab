"""Targeted before/after fixtures of #1463's candidate rules (candidate_rules.py) on Team 1's packs, for an independent
reader: the harm test question 6 proposes where the gold sets hold none of these characters.

Rows. For each rule and pack, up to --per sample-v0 documents the rule changes, taken in the order of the sha256 of their
doc_id (a fixed spread, not the first rows of a file), and one change in each, also picked by that hash:
  C1R    a sequence with a C1 control that C1R repairs;
  C1R2   a sequence with no C1 control that C1R2 repairs and C1R leaves (option 2's repairs beyond option 1);
  NNBSP  a U+202F that NNBSP maps to a space.
Then one row for every document, of those packs, whose cleaner v1.3 action changes to or from drop when the rule runs
first: there the reader sees the start of the document and the first place the rule changes it. Last, one row (rule
C1R) for every ZWJ (U+200D) that the C1 repair TSAI chose (C1RP, c1_repair_option1.py) puts back in C1R's packs, in
the order of the packs' files: before marks the broken sequence, after the ZWJ.

build writes two files:
  the reading sheet (CSV, UTF-8; keep it out of the repository, it holds document text): row, rule, pack, doc_id, the
  change, the text before and after the rule with CONTEXT characters each side and the change between U+27E6 and
  U+27E7 (characters the documents do not hold; build stops if one does), invisible characters as <XXXX>, line breaks
  as a return sign, v1.3's action without and with the rule, and empty label and note columns. The label is right
  (the marked text after is what the writer meant), harm (the rule damaged the text) or unsure;
  the fixtures file (JSON, for the repository): for each row the doc_id, split folder, offsets in the document and in
  the rule's output, and the sha256 of the text before and after. No text.
labels copies the readers' labels (only the label, not the note) into the fixtures file and counts them. Each sheet is
given as the sheet sent to the reader, the sheet the reader returned, the reviewer's GitHub handle and the review date
(YYYY-MM-DD). A sheet may hold only some of the rows (the reading sheets are split by family); a row on none of the
sheets given, or left blank on its sheet, keeps the label it has. So a second reader can label only the rows sent back
to them on the first sheet, and their label replaces the first (TSAI's pass rule: the second reader's label stands).
Before any label is copied, every returned row must equal its sent row in every column but label and note (cells
compared as parsed, so a spreadsheet's or the reading tool's quoting does not matter), with no row missing or added,
and every sent row must be a fixtures row with the same rule and doc_id. The fixtures meta then records, per sent sheet
and reviewer: the review date, the sha256 of the sent and of the returned file, the row ids, the label of each row the
reviewer labelled, the label counts, and the sha256 of the fixtures rows the labels were copied onto (their fields
without the label, so it stays the same from one import to the next). A sheet imported again by the same reviewer
replaces that reviewer's record; another reviewer's record of the same sheet is added, so both readers stay recorded.
With --record-only the sheets are checked and recorded the same way, each record marked record_only, and no row's
label changes: for a reading beyond the one the pass rule counts, as the second reader's label stands.
compare shows what an import changed, from a copy of the fixtures file before it to the file after it: the sha256 of
the rows without their labels on both sides, the rows whose label changed, the meta keys that changed, the rows
labelled unsure or harm after, and the label counts by v1.4 card on both sides.
check reads sample v0 again and confirms every row gives the same text before and after (by sha256).

  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.py build \
      teams/01-data-a/spec_v1_3/clean.py <sample v0> fixtures_team1.json <reading sheet.csv> [--per 20]
  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.py check \
      teams/01-data-a/spec_v1_3/clean.py <sample v0> fixtures_team1.json
  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.py labels fixtures_team1.json \
      [--record-only] --sheet <sent sheet.csv> <returned sheet.csv> <reviewer> <YYYY-MM-DD> [--sheet ...]
  python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/fixtures_team1.py compare \
      <fixtures file before.json> <fixtures file after.json>

The rules and clean() run one document at a time, as they work, on documents selected with pyarrow.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c1_controls as cc  # noqa: E402
import c1_repair_option1 as c1p  # noqa: E402
import candidate_rules as cr  # noqa: E402
import harm_candidates as hc  # noqa: E402

PER = 20
CONTEXT = 60
HEAD = 400                       # characters shown of the start of a document whose drop action changes
PACKS = {"C1R": hc.PACKS["C1R"], "C1R2": hc.PACKS["C1R"], "NNBSP": hc.PACKS["NNBSP"]}
TRIGGER = {"C1R": cc.C1_RE, "C1R2": cc.C1_RE, "NNBSP": r"\x{202F}"}
NNBSP_RE = re.compile(chr(0x202F))
OPEN, CLOSE = chr(0x27E6), chr(0x27E7)   # around the change on the sheet
ZWJ = chr(0x200D)
ZWJ_CHANGE = "ZWJ restored"
LABELS = ("right", "harm", "unsure")
READER_COLUMNS = ("label", "note")              # the only columns a reader fills in
HANDLE_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")   # a GitHub handle, not a name
COLUMNS = ["row", "rule", "pack", "doc_id", "change", "before", "after", "v13_action", "rule_then_v13_action",
           "label", "note"]


def order(doc_id):
    return hashlib.sha256(doc_id.encode("utf-8")).hexdigest()


def shown(s):
    """s for the sheet: line breaks as a return sign, other invisible characters (controls, format characters, spaces
    other than U+0020) as <XXXX>."""
    out = []
    for c in s:
        if c == "\n":
            out.append(chr(0x23CE))
        elif c != " " and unicodedata.category(c) in ("Cc", "Cf", "Zs", "Zl", "Zp", "Co", "Cn"):
            out.append(f"<{ord(c):04X}>")
        else:
            out.append(c)
    return "".join(out)


def view(text, s, e, head=0):
    """text around [s, e) for the sheet, CONTEXT characters each side, the change between OPEN and CLOSE; with head,
    the document's first head characters too (joined by an ellipsis when they do not reach the context)."""
    a, lead = max(0, s - CONTEXT), ""
    if head and a > head:
        lead = shown(text[:head]) + " " + chr(0x2026) + " "
    elif head:
        a = 0
    return lead + shown(text[a:s]) + OPEN + shown(text[s:e]) + CLOSE + shown(text[e:e + CONTEXT])


def changes(rule, text):
    """[(start, end, what)]: the places in text of the kind the rule's rows show, in order."""
    if rule == "NNBSP":
        return [(m.start(), m.end(), "U+202F") for m in NNBSP_RE.finditer(text)]
    want_c1 = rule == "C1R"
    return [(m.start(), m.end(), f"{reading}, {'with a' if want_c1 else 'no'} C1 control")
            for reading in cr.READINGS for m in cr.SEQUENCES[reading].finditer(text)
            if bool(cr.C1.search(m.group())) == want_c1 and cr.decode(m.group(), reading) is not None]


def span(rule, text, s, e):
    """(output start, output end, output text) of [s, e) under the rule on the whole text, or None."""
    if rule == "NNBSP":                         # the mapping keeps every offset
        return s, e, cr.RULES["NNBSP"](text)[1][s:e]
    return cc.SPAN[rule](text, s, e)


def pick(rule, doc_id, text):
    """One change the rule makes in text, picked by the doc_id's hash: (start, end, what, out start, out end, out)."""
    places = changes(rule, text)
    if not places:
        return None
    first = int(order(doc_id), 16) % len(places)
    for s, e, what in places[first:] + places[:first]:
        got = span(rule, text, s, e)
        if got is None or got[2] == text[s:e]:
            continue
        if rule == "C1R2":                      # beyond option 1: C1R leaves it
            one = cc.c1r_span(text, s, e)
            if one is None or one[2] != text[s:e]:
                continue
        return (s, e, what) + got
    return None


def first_change(rule, text):
    """The first place the rule changes text: (start, end, out start, out end, out), or None."""
    places = changes(rule, text) if rule == "NNBSP" else changes("C1R", text) + (
        changes("C1R2", text) if rule == "C1R2" else [])
    for s, e, _ in sorted(places):
        got = span(rule, text, s, e)
        if got is not None and got[2] != text[s:e]:
            return (s, e) + got
    return None


def zwj_rows(clean, pack, split, r):
    """One row for each ZWJ that C1RP puts back in the document r, as built rows (without the row id)."""
    text = r["text"]
    parts = c1p.c1_repair_protected_parts(text)[0]
    if not any(done is not None and ZWJ in piece for piece, done in parts):
        return []
    new = "".join(piece for piece, _ in parts)
    (a0, _), (a1, _) = clean.clean(r), clean.clean(dict(r, text=new))
    rows, i, o = [], 0, 0
    for piece, done in parts:
        n = len(piece) if done is None else len(done[1])
        if done is not None and ZWJ in piece:
            rows.append({"rule": "C1R", "pack": pack, "split_folder": split, "doc_id": r["doc_id"],
                         "change": f"{done[0]}, with a C1 control, {ZWJ_CHANGE}", "start": i, "end": i + n,
                         "out_start": o, "out_end": o + len(piece), "before_sha256": cc.sha(text[i:i + n]),
                         "after_sha256": cc.sha(piece), "v13_action": a0, "rule_then_v13_action": a1,
                         "_before": view(text, i, i + n), "_after": view(new, o, o + len(piece))})
        i, o = i + n, o + len(piece)
    return rows


def build(clean, root, per=PER):
    rows, cache, files = [], {}, {}
    for rule, packs in PACKS.items():
        for pack in packs:
            key = (pack, TRIGGER[rule])
            if key not in cache:
                files[key] = cc.docs(root, pack, TRIGGER[rule])
                cache[key] = sorted(files[key], key=lambda x: order(x[1]["doc_id"]))
            taken, drops = 0, []
            for split, r in cache[key]:         # the rule and the cleaner work on one document at a time
                text = r["text"]
                new = cr.RULES[rule](text)[1]
                if new == text:
                    continue
                if OPEN in text or CLOSE in text:
                    raise ValueError(f"{pack}/{r['doc_id']} holds U+27E6 or U+27E7, the sheet's change markers")
                (a0, _), (a1, t1) = clean.clean(r), clean.clean(dict(r, text=new))
                base = {"rule": rule, "pack": pack, "split_folder": split, "doc_id": r["doc_id"],
                        "v13_action": a0, "rule_then_v13_action": a1}
                if a0 != a1 and "drop" in (a0, a1):
                    first = first_change(rule, text)
                    if first is None:
                        raise ValueError(f"{pack}/{r['doc_id']}: {rule} changes the text at no place it reports")
                    s, e, so, eo, _ = first
                    drops.append(dict(base, change=f"v1.3 action {a0} -> {a1}", start=None, end=None, out_start=None,
                                      out_end=None, before_sha256=cc.sha(text),
                                      after_sha256=cc.sha("" if a1 == "drop" else t1),
                                      _before=view(text, s, e, HEAD), _after=view(new, so, eo, HEAD)))
                if taken == per:
                    continue
                got = pick(rule, r["doc_id"], text)
                if got is None:
                    continue
                s, e, what, so, eo, out = got
                rows.append(dict(base, change=what, start=s, end=e, out_start=so, out_end=eo,
                                 before_sha256=cc.sha(text[s:e]), after_sha256=cc.sha(out),
                                 _before=view(text, s, e), _after=view(new, so, eo)))
                taken += 1
            rows.extend(drops)
    for pack in PACKS["C1R"]:                   # the restored joiners last, in file order
        for split, r in files[(pack, TRIGGER["C1R"])]:
            if OPEN in r["text"] or CLOSE in r["text"]:
                raise ValueError(f"{pack}/{r['doc_id']} holds U+27E6 or U+27E7, the sheet's change markers")
            rows.extend(zwj_rows(clean, pack, split, r))
    for i, row in enumerate(rows, 1):
        row["row"] = f"R{i:03d}"
        row["label"] = None
    return rows


def write_sheet(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({"row": r["row"], "rule": r["rule"], "pack": r["pack"], "doc_id": r["doc_id"],
                        "change": r["change"], "before": r["_before"], "after": r["_after"],
                        "v13_action": r["v13_action"], "rule_then_v13_action": r["rule_then_v13_action"],
                        "label": "", "note": ""})


FIELDS = ["row", "rule", "pack", "split_folder", "doc_id", "change", "start", "end", "out_start", "out_end",
          "before_sha256", "after_sha256", "v13_action", "rule_then_v13_action", "label"]


def check(clean, root, spec):
    """[(row, ok, detail)]."""
    ids = collections.defaultdict(set)
    for r in spec["rows"]:
        ids[r["pack"]].add(r["doc_id"])
    docs = {}
    for pack, want in ids.items():
        for split, d in cc.docs(root, pack, ids=want):
            docs[(pack, split, d["doc_id"])] = d
    out = []
    for r in spec["rows"]:
        d = docs.get((r["pack"], r["split_folder"], r["doc_id"]))
        if d is None:
            out.append((r["row"], False, "document not found"))
            continue
        text = d["text"]
        new = cr.RULES[r["rule"]](text)[1]
        (a0, _), (a1, t1) = clean.clean(d), clean.clean(dict(d, text=new))
        bad = [k for k, v in (("v13_action", a0), ("rule_then_v13_action", a1)) if r[k] != v]
        if r["start"] is None:                  # an action row
            if cc.sha(text) != r["before_sha256"]:
                bad.append("document")
            if cc.sha("" if a1 == "drop" else t1) != r["after_sha256"]:
                bad.append("output after v1.3")
        else:
            got = span(r["rule"], text, r["start"], r["end"])
            if cc.sha(text[r["start"]:r["end"]]) != r["before_sha256"]:
                bad.append("before")
            if got is None or cc.sha(got[2]) != r["after_sha256"]:
                bad.append("after")
        out.append((r["row"], not bad, ", ".join(bad)))
    return out


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_sha256(spec):
    """sha256 of the fixtures rows without their labels: the rows a sheet's labels are copied onto."""
    rows = [{k: r[k] for k in FIELDS if k != "label"} for r in spec["rows"]]
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_rows(path):
    """(columns, [row dicts]) of a sheet, as parsed."""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def review(spec, sent, returned, reviewer, date):
    """Checks one returned sheet against the sheet sent out and against spec; returns ({row: label or None}, record).
    Raises ValueError on any difference."""
    if not HANDLE_RE.fullmatch(reviewer or ""):
        raise ValueError(f"reviewer {reviewer!r} is not a GitHub handle")
    try:
        datetime.date.fromisoformat(date)
    except (TypeError, ValueError):
        raise ValueError(f"review date {date!r} is not YYYY-MM-DD") from None
    name = Path(sent).name
    sent_cols, sent_rows = read_rows(sent)
    back_cols, back_rows = read_rows(returned)
    if set(back_cols) != set(sent_cols):
        raise ValueError(f"{name}: the returned sheet's columns are not the sent sheet's")
    by_id, back = {r["row"]: r for r in spec["rows"]}, {}
    for f in back_rows:
        if f["row"] in back:
            raise ValueError(f"{name}: {f['row']} is twice in the returned sheet")
        back[f["row"]] = f
    if set(back) != {s["row"] for s in sent_rows} or len(sent_rows) != len(back):
        raise ValueError(f"{name}: the returned sheet's rows are not the sent sheet's")
    got = {}
    for s in sent_rows:
        r, f = by_id.get(s["row"]), back[s["row"]]
        if r is None or s["rule"] != r["rule"] or s["doc_id"] != r["doc_id"]:
            raise ValueError(f"{s['row']}: the sheet's row does not match the fixtures file")
        changed = [c for c in sent_cols if c not in READER_COLUMNS and f[c] != s[c]]
        if changed:
            raise ValueError(f"{s['row']}: the returned sheet changes {', '.join(changed)}")
        label = (f.get("label") or "").strip().lower()
        if label and label not in LABELS:
            raise ValueError(f"{s['row']}: label {label!r} is not one of {', '.join(LABELS)}")
        got[s["row"]] = label or None
    record = {"sheet": name, "reviewer": reviewer, "review_date": date, "sent_sha256": file_sha256(sent),
              "returned_sha256": file_sha256(returned), "fixtures_rows_sha256": rows_sha256(spec),
              "rows": [s["row"] for s in sent_rows], "row_labels": {k: v for k, v in got.items() if v},
              "labels": dict(collections.Counter(v or "not read" for v in got.values()))}
    return got, record


def labels(spec, sheets, record_only=False):
    """Copies the labels of the returned sheets into spec. sheets: [(sent, returned, reviewer, date)]. Every sheet is
    checked (review) before any label is copied; a row on two sheets stops it too. A row on none of the sheets, or left
    blank, keeps its label. Records each sheet in spec["meta"]["reviews"], in place of an earlier record of the same
    sent sheet by the same reviewer, or after the others, and returns the label counts over all of spec's rows. With
    record_only no label is copied, and each record is marked record_only."""
    got, records = {}, []
    for sent, returned, reviewer, date in sheets:
        one, record = review(spec, sent, returned, reviewer, date)
        twice = sorted(set(one) & set(got))
        if twice:
            raise ValueError(f"{twice[0]}: on two sheets")
        got.update(one)
        if record_only:
            record["record_only"] = True
        records.append(record)
    by_id = {r["row"]: r for r in spec["rows"]}
    for row, label in got.items():
        if label and not record_only:           # a row left blank was not read on this sheet
            by_id[row]["label"] = label
    reviews = list(spec["meta"].get("reviews") or [])
    for record in records:
        key = (record["sheet"], record["reviewer"])
        same = [i for i, r in enumerate(reviews) if (r["sheet"], r["reviewer"]) == key]
        if same:
            reviews[same[0]] = record
        else:
            reviews.append(record)
    spec["meta"]["reviews"] = reviews
    return dict(collections.Counter(r["label"] or "not read" for r in spec["rows"]))


CARDS = {("NNBSP", "en"): "DA-A1-007", ("NNBSP", "math"): "DA-A1-008", ("NNBSP", "sci"): "DA-A1-009",
         ("C1R", "en"): "DA-A3-003", ("C1R", "math"): "DA-A3-004"}


def by_card(spec):
    """{card: {label: rows}} over spec's rows; the C1R2 rows (option 2, not adopted) are under no card."""
    out = collections.defaultdict(collections.Counter)
    for r in spec["rows"]:
        name = CARDS.get((r["rule"], r["pack"].split("-")[0]), r["rule"] + " (no card)")
        out[name][r["label"] or "not read"] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def compare(before, after):
    """What an import changed from the fixtures file before (a copy) to the file after it."""
    if [r["row"] for r in before["rows"]] != [r["row"] for r in after["rows"]]:
        raise ValueError("the two files do not hold the same row ids")
    was = {r["row"]: r["label"] for r in before["rows"]}
    keys = sorted(set(before["meta"]) | set(after["meta"]))
    return {"rows": len(after["rows"]), "rows_sha256": [rows_sha256(before), rows_sha256(after)],
            "labels_changed": {r["row"]: [was[r["row"]], r["label"]] for r in after["rows"]
                               if r["label"] != was[r["row"]]},
            "meta_changed": [k for k in keys if before["meta"].get(k) != after["meta"].get(k)],
            "other_keys_changed": sorted(k for k in set(before) | set(after)
                                         if k not in ("meta", "rows") and before.get(k) != after.get(k)),
            "unsure_after": [r["row"] for r in after["rows"] if r["label"] == "unsure"],
            "harm_after": [r["row"] for r in after["rows"] if r["label"] == "harm"],
            "by_card": {"before": by_card(before), "after": by_card(after)}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("clean_py")
    b.add_argument("sample_v0")
    b.add_argument("fixtures")
    b.add_argument("sheet")
    b.add_argument("--per", type=int, default=PER)
    c = sub.add_parser("check")
    c.add_argument("clean_py")
    c.add_argument("sample_v0")
    c.add_argument("fixtures")
    lb = sub.add_parser("labels")
    lb.add_argument("fixtures")
    lb.add_argument("--sheet", nargs=4, action="append", required=True,
                    metavar=("SENT", "RETURNED", "REVIEWER", "DATE"))
    lb.add_argument("--record-only", action="store_true",
                    help="record the sheets and change no row's label (a reading beyond the one the pass rule counts)")
    cp = sub.add_parser("compare")
    cp.add_argument("before")
    cp.add_argument("after")
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    if a.mode == "compare":
        specs = []
        for path in (a.before, a.after):
            with open(path, encoding="utf-8") as fh:
                specs.append(json.load(fh))
        got = compare(*specs)
        for name in got["by_card"]["after"]:
            print(f"{name}: {json.dumps(got['by_card']['before'].get(name))} -> "
                  f"{json.dumps(got['by_card']['after'][name])}")
        print(json.dumps(dict({k: v for k, v in got.items() if k != "by_card"},
                              seconds=round(time.monotonic() - t0, 2))))
        return 0
    if a.mode == "labels":
        with open(a.fixtures, encoding="utf-8") as fh:
            spec = json.load(fh)
        counts = labels(spec, [tuple(s) for s in a.sheet], a.record_only)
        spec["meta"]["labels"] = counts
        with open(a.fixtures, "w", encoding="utf-8") as fh:
            json.dump(spec, fh, indent=1)
        print(json.dumps({"labels": counts, "reviews": [{k: r[k] for k in ("sheet", "reviewer", "review_date",
                                                                          "labels")} for r in spec["meta"]["reviews"]],
                          "seconds": round(time.monotonic() - t0, 2)}))
        return 0
    clean = cc.load_clean(a.clean_py)
    if a.mode == "check":
        with open(a.fixtures, encoding="utf-8") as fh:
            spec = json.load(fh)
        results = check(clean, a.sample_v0, spec)
        for row, ok, detail in results:
            print(("PASS " if ok else "FAIL ") + row + (f" ({detail})" if detail else ""))
        failed = sum(not ok for _, ok, _ in results)
        print(json.dumps({"checked": len(results), "failed": failed, "seconds": round(time.monotonic() - t0, 1)}))
        return 1 if failed else 0
    rows = build(clean, a.sample_v0, a.per)
    write_sheet(rows, a.sheet)
    counts = collections.Counter(f"{r['rule']} {r['pack']}" + (" action" if r["start"] is None else " ZWJ"
                                 if r["change"].endswith(ZWJ_CHANGE) else "") for r in rows)
    meta = {"clean_py_sha256": hc.sha256(a.clean_py), "candidate_rules_sha256": hc.sha256(HERE / "candidate_rules.py"),
            "per": a.per, "context": CONTEXT, "rows": len(rows), "by_rule_and_pack": dict(counts), "labels": None,
            "seconds": round(time.monotonic() - t0, 1)}
    with open(a.fixtures, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "rows": [{k: r[k] for k in FIELDS} for r in rows]}, fh, indent=1)
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
