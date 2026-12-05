#!/usr/bin/env python3
"""ke2_misspell_bn.py - KE2's R6 for Bengali: misspellings as wrong/right pairs (ke2_misspell_bn_v1.csv).

Input: the marks file (350 candidate pairs mined from the two bn packs of sample v0 by bn_word_sheets.py (#969), each
with a model-proposed mark, `ke2_misspell_bn_marks_v1.csv`). Output: the R6 file, in the layout of Rajiv's #1013
(`ke2_misspell_hi_sa_mr_v1.csv`) with #1013's last two columns: `spot_checked` (`y` when the Bengali reader read the row, else blank) and `reader` (who read
the row, in words, as #1013 does for Marathi: "unreviewed: needs ... reader").

Rules (all in this file, no other input):
  1. Only `ke2_kind` = misspelling or real_word_confusion rows are kept. `needs_reader` (unsure) and `drop` rows are
     left out. The four group rulings of the reader check (29 Nov 2026) are already in the marks (see the .md).
  2. #1013's caps, applied to both kinds together: at most MAX_PER_RIGHT rows per `right` word, then at most
     MAX_PER_PATTERN rows per pattern, misspellings and real-word confusions counted together. When a cap
     must choose: a row the reader read comes first, then a misspelling before a real-word confusion, then a row of a
     pattern with fewer candidates (so a cap on a big pattern does not cost a small one a row), then the more
     frequent `wrong` form (count), then the id.
  3. Drops after the caps: a row whose `reader_ruling` (last column of the marks file) starts with "drop after caps" is
     removed from the capped result, and nothing takes its slot (no refill). These are the reader's rulings of 30 Nov 2026
     on Rajiv's check of #1042. The earlier re-marks are `drop` in `ke2_kind` and act before the caps.
  4. The `kind` cell: `old_spelling` for the rows of the reader's group ruling 1 (old spellings that are no longer
     standard; marks file: `category` = `old-orthography`, kind `misspelling`), else the mark's kind (`misspelling` or
     `real_word_confusion`). This is KE2's request of 30 Nov 2026 (a column to filter on). It changes only the cell: the caps,
     their priority and the order treat `old_spelling` as `misspelling`, so the same rows come out in the same order.
  5. Order of the output: misspellings, then real-word confusions; inside a kind by `wrong_count` (high to low), then id.
  6. Text is NFC (never NFKC).

Usage:  python ke2_misspell_bn.py --marks ke2_misspell_bn_marks_v1.csv --out ke2_misspell_bn_v1.csv
"""
import argparse
import csv
import hashlib
import json
import sys
import unicodedata

KINDS = ("misspelling", "real_word_confusion")           # the marks' kinds: they decide membership, caps and order
OLD_SPELLING = "old_spelling"
OLD_CATEGORY = "old-orthography"                         # `category` in the marks file of the 17 ids of group ruling 1
OUT_KINDS = ("misspelling", OLD_SPELLING, "real_word_confusion")   # the values of the `kind` column
MAX_PER_RIGHT = 2
MAX_PER_PATTERN = 36
LANG = "bn"
SOURCE = "bn packs of sample v0 word counts (ind-bn-fw2 + ind-bn-sangraha-v)"
LICENCE = "ODC-By-1.0 AND CC-BY-4.0"
COLUMNS = ["wrong", "right", "lang", "kind", "pattern", "wrong_count", "right_count", "source", "licence",
           "spot_checked", "reader"]
# Text of the `reader` column (#1013 writes one free-text value per language, e.g. `unreviewed: needs Marathi reader (19 rows
# spot-checked)`). No Bengali row has been read by a second Bengali reader, so none is cleared for training or scoring.
READER_ONE = "read by one Bengali reader (sourav-dhar); needs a second Bengali reader"
READER_NONE = "unreviewed: model-proposed; needs a Bengali reader (15 rows spot-checked)"

# The 30 rows sourav-dhar (Bengali reader) read on 29 Nov 2026: the 13 low-confidence rows and 17 random rows
# (random.Random(20261129).sample(<ids of the non-low rows, in file order>, 17)). He accepted every proposed mark.
READER_LOW = ("p031 p076 p091 p108 p138 p228 p239 p244 p246 p247 p261 p316 p342").split()
READER_RANDOM = ("p011 p013 p023 p027 p041 p075 p082 p083 p102 p126 p156 p161 p198 p207 p222 p257 p332").split()
READER_IDS = frozenset(READER_LOW + READER_RANDOM)
SEED = 20261129
AFTER_CAPS_DROP = "drop after caps"      # prefix of the `reader_ruling` value that removes a row after the caps, with no refill


def nfc(s):
    return unicodedata.normalize("NFC", s)


def read_marks(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["wrong"], r["right"] = nfc(r["wrong"]), nfc(r["right"])
    return rows


def apply_caps(rows):
    """Caps of #1013, over all rows given: <= MAX_PER_RIGHT per right word, then <= MAX_PER_PATTERN per pattern."""
    size = {}
    for r in rows:
        size[r["pattern"]] = size.get(r["pattern"], 0) + 1
    priority = lambda r: (r["id"] not in READER_IDS, KINDS.index(r["ke2_kind"]), size[r["pattern"]],
                          -int(r["count_wrong"]), r["id"])
    per_right, kept = {}, []
    for r in sorted(rows, key=priority):
        if per_right.get(r["right"], 0) < MAX_PER_RIGHT:
            per_right[r["right"]] = per_right.get(r["right"], 0) + 1
            kept.append(r)
    per_pattern, out = {}, []
    for r in kept:                                   # `kept` is still in priority order
        if per_pattern.get(r["pattern"], 0) < MAX_PER_PATTERN:
            per_pattern[r["pattern"]] = per_pattern.get(r["pattern"], 0) + 1
            out.append(r)
    return out


def out_kind(r):
    """The `kind` cell of a row: old spellings (group ruling 1) are marked, the mark's kind otherwise."""
    return OLD_SPELLING if r["ke2_kind"] == "misspelling" and r["category"] == OLD_CATEGORY else r["ke2_kind"]


def drop_after_caps(rows):
    """Remove the rows the reader ruled `drop after caps`; the caps have already run, so no other row takes the slot."""
    return [r for r in rows if not r.get("reader_ruling", "").startswith(AFTER_CAPS_DROP)]


def build(marks):
    """Return the output rows (dicts with COLUMNS) and a stats dict."""
    accepted = [r for r in marks if r["ke2_kind"] in KINDS]
    capped = apply_caps(accepted)
    final = sorted(drop_after_caps(capped), key=lambda r: (KINDS.index(r["ke2_kind"]), -int(r["count_wrong"]), r["id"]))
    out = [{"wrong": r["wrong"], "right": r["right"], "lang": LANG, "kind": out_kind(r), "pattern": r["pattern"],
            "wrong_count": r["count_wrong"], "right_count": r["count_right"], "source": SOURCE, "licence": LICENCE,
            "spot_checked": "y" if r["id"] in READER_IDS else "",
            "reader": READER_ONE if r["id"] in READER_IDS else READER_NONE} for r in final]
    cnt = lambda rows, key: {k: sum(1 for r in rows if r[key] == k) for k in sorted({r[key] for r in rows})}
    stats = {
        "candidates": len(marks),
        "excluded_by_mark": {k: sum(1 for r in marks if r["ke2_kind"] == k) for k in ("needs_reader", "drop")},
        "accepted_before_caps": {k: sum(1 for r in accepted if r["ke2_kind"] == k) for k in KINDS},
        "by_pattern": cnt(out, "pattern"),
        "rows": len(out),
        "by_kind": cnt(out, "kind"),
        "by_kind_pattern": {k: cnt([r for r in out if r["kind"] == k], "pattern") for k in OUT_KINDS},
        "dropped_after_caps": sorted(r["id"] for r in capped if r not in final),
        "reader_checked_included": sum(1 for r in out if r["spot_checked"] == "y"),
        "reader_ids_not_included": sorted(READER_IDS - {r["id"] for r in final}),
    }
    return out, stats


def write(out, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--marks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out, stats = build(read_marks(a.marks))
    write(out, a.out)
    with open(a.out, "rb") as f:
        data = f.read()
    stats["bytes"], stats["sha256"] = len(data), hashlib.sha256(data).hexdigest()
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
