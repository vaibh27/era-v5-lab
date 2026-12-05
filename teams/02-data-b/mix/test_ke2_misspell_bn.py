#!/usr/bin/env python3
"""Tests of ke2_misspell_bn.py: the committed ke2_misspell_bn_v1.csv against its committed marks file.
No network, no packs needed. Run: python -m unittest test_ke2_misspell_bn (from teams/02-data-b/mix)."""
import csv
import hashlib
import io
import random
import re
import tempfile
import unicodedata
import unittest
from pathlib import Path

import ke2_misspell_bn as m

HERE = Path(__file__).resolve().parent
MARKS = HERE / "ke2_misspell_bn_marks_v1.csv"
OUT = HERE / "ke2_misspell_bn_v1.csv"
NOTE = HERE / "ke2_misspell_bn_v1.md"

# The reader's group rulings of 29 Nov 2026 (ids in the marks file).
OLD_SPELLINGS = "p000 p004 p016 p021 p024 p040 p005 p013 p038 p105 p191 p234 p330 p202 p220 p224 p249".split()
ISLAMIC = "p076 p091 p244 p246 p247".split()
NAME_TYPOS = "p008 p063 p072 p165".split()
NAME_VARIANTS = "p120 p331".split()
POLIS = "p108 p138".split()
# Re-marked `drop` after a separate recheck (a fresh run of the same model; names, foreign forms, a backwards pair); the md lists the reasons.
RECHECK_DROPS = "p329 p347 p213 p262 p204 p037 p248 p206 p348 p101 p018".split()
# Dropped on 29 Nov 2026 (23:25 IST) after the reader's ruling (p102 was one of the 30 he read: reader ruled drop after the recheck).
READER_DROPS = "p328 p290 p344 p102 p200".split()
# Rulings on Rajiv's check of #1042 (30 Nov 2026): dropped AFTER the caps (no refill), and kept one-akshara rows.
OLD_SPELLING_IN_FILE = [i for i in OLD_SPELLINGS if i != "p021"]       # p021 বিষয়টী is cut by a cap
AFTER_CAPS_DROPS = "p211 p245 p324".split()
KEPT_ONE_AKSHARA = "p016 p310 p300 p203".split()
REFILL = "p221"                                          # would take p211's slot if the drop came before the caps


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mk(i, wrong, right, pattern="vowel_length", kind="misspelling", count="1", conf="high"):
    return {"id": f"p{i:03d}", "wrong": wrong, "right": right, "proposed": "good", "category": "x",
            "confidence": conf, "pattern": pattern, "ke2_kind": kind, "count_wrong": str(count), "count_right": "1000"}


class Rebuild(unittest.TestCase):
    def test_build_reproduces_the_committed_csv_byte_for_byte(self):
        out, _ = m.build(m.read_marks(MARKS))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.csv"
            m.write(out, p)
            self.assertEqual(p.read_bytes(), OUT.read_bytes())

    def test_command_line_prints_the_hash_of_the_committed_file(self):
        import contextlib
        import json
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as buf:
            m.main(["--marks", str(MARKS), "--out", str(Path(d) / "o.csv")])
        self.assertEqual(json.loads(buf.getvalue())["sha256"], hashlib.sha256(OUT.read_bytes()).hexdigest())

    def test_the_marks_file_has_the_350_candidates_in_order(self):
        marks = rows(MARKS)
        self.assertEqual([r["id"] for r in marks], [f"p{i:03d}" for i in range(350)])


class Caps(unittest.TestCase):
    def test_caps_hold_over_both_kinds_together_and_are_in_use(self):
        capped = m.apply_caps([r for r in m.read_marks(MARKS) if r["ke2_kind"] in m.KINDS])
        self.assertEqual(len(capped), 208)
        by = {}
        for r in capped:
            by[r["pattern"]] = by.get(r["pattern"], 0) + 1
        self.assertEqual(sorted(by.values()), [28, 36, 36, 36, 36, 36])   # the cap cuts five of the six patterns
        self.assertEqual(by["chandrabindu"], 28)                          # the one pattern under the cap
        out = rows(OUT)
        right, pattern = {}, {}
        for r in out:
            right[r["right"]] = right.get(r["right"], 0) + 1
            pattern[r["pattern"]] = pattern.get(r["pattern"], 0) + 1
        self.assertLessEqual(max(right.values()), 2)
        self.assertLessEqual(max(pattern.values()), 36)
        self.assertEqual(sorted(pattern.values()), [27, 34, 36, 36, 36, 36])   # after the three drops after the caps
        self.assertEqual((pattern["chandrabindu"], pattern["ja_ya"]), (27, 34))
        kinds = [r["kind"] for r in out]
        self.assertEqual((len(out), kinds.count("misspelling"), kinds.count("old_spelling"), kinds.count("real_word_confusion")),
                         (205, 155, 16, 34))

    def test_constants_are_those_of_1013(self):
        self.assertEqual((m.MAX_PER_RIGHT, m.MAX_PER_PATTERN), (2, 36))

    def test_per_right_cap_on_made_up_rows(self):
        r = [mk(i, f"w{i}", "R", count=10 - i) for i in range(5)]
        self.assertEqual([x["id"] for x in m.apply_caps(r)], ["p000", "p001"])   # the two most frequent

    def test_caps_count_both_kinds_together_on_made_up_rows(self):
        r = [mk(i, f"w{i}", "R", kind="misspelling" if i % 2 else "real_word_confusion", count=10 - i) for i in range(4)]
        self.assertEqual(len(m.apply_caps(r)), 2)                       # 2 per right word over both kinds
        r = [mk(i, f"w{i}", f"R{i}", kind="misspelling" if i < 20 else "real_word_confusion") for i in range(40)]
        out, _ = m.build(r)
        self.assertEqual(len(out), 36)                                  # 36 per pattern over both kinds

    def test_a_misspelling_wins_a_cap_over_a_real_word_confusion(self):
        r = [mk(0, "a", "R", kind="real_word_confusion", count=900), mk(1, "b", "R", count=1),
             mk(2, "c", "R", count=2)]
        self.assertEqual(sorted(x["id"] for x in m.apply_caps(r)), ["p001", "p002"])   # not the frequent real word
        r = [mk(i, f"w{i}", f"R{i}", kind="real_word_confusion", count=900) for i in range(36)] + \
            [mk(100 + i, f"v{i}", f"S{i}", count=1) for i in range(3)]
        kept = m.apply_caps(r)
        self.assertEqual(len(kept), 36)
        self.assertEqual(sum(x["ke2_kind"] == "misspelling" for x in kept), 3)           # all 3 misspellings kept

    def test_per_pattern_cap_on_made_up_rows(self):
        r = [mk(i, f"w{i}", f"R{i}") for i in range(40)]
        self.assertEqual(len(m.apply_caps(r)), 36)

    def test_a_read_row_survives_a_cap_and_a_small_pattern_is_kept_first(self):
        old = m.READER_IDS
        m.READER_IDS = frozenset({"p000"})
        try:
            r = [mk(0, "a", "R", count=1), mk(1, "b", "R", count=50), mk(2, "c", "R", count=60)]
            self.assertEqual(sorted(x["id"] for x in m.apply_caps(r)), ["p000", "p002"])   # read row first, then count
        finally:
            m.READER_IDS = old
        r = [mk(0, "a", "R", pattern="big"), mk(1, "b", "R", pattern="big"), mk(2, "c", "R", pattern="small"),
             mk(3, "d", "S", pattern="big")]
        self.assertIn("p002", [x["id"] for x in m.apply_caps(r)])    # R keeps its small-pattern row


class AfterCaps(unittest.TestCase):
    """The reader's rulings on Rajiv's check: `drop after caps` in the last column of the marks file, no refill."""

    def test_marks_file_has_the_last_column_and_three_rulings(self):
        with open(MARKS, encoding="utf-8", newline="") as f:
            self.assertEqual(next(csv.reader(f))[-1], "reader_ruling")
        marks = rows(MARKS)
        ruled = [r["id"] for r in marks if r["reader_ruling"]]
        self.assertEqual(ruled, AFTER_CAPS_DROPS)
        for r in marks:
            if r["reader_ruling"]:
                self.assertTrue(r["reader_ruling"].startswith(m.AFTER_CAPS_DROP), r["id"])
                self.assertNotIn(",", r["reader_ruling"])
                self.assertIn(r["ke2_kind"], m.KINDS, r["id"])          # they are accepted rows: the drop comes after the caps

    def test_the_three_are_capped_in_then_removed_and_nothing_takes_their_slot(self):
        marks = m.read_marks(MARKS)
        accepted = [r for r in marks if r["ke2_kind"] in m.KINDS]
        capped = {r["id"] for r in m.apply_caps(accepted)}
        self.assertTrue(set(AFTER_CAPS_DROPS) <= capped)               # they survive the caps ...
        out, st = m.build(marks)
        self.assertEqual(st["dropped_after_caps"], AFTER_CAPS_DROPS)   # ... and are removed after them
        self.assertEqual(len(out), len(capped) - 3)                    # no refill: 208 - 3
        in_file = {(r["wrong"], r["right"]) for r in out}
        by_id = {r["id"]: r for r in marks}
        for i in AFTER_CAPS_DROPS + [REFILL]:
            self.assertNotIn((by_id[i]["wrong"], by_id[i]["right"]), in_file, i)
        # the refill: had p211 been `drop` before the caps, p221 would take its slot
        before = [dict(r, ke2_kind="drop") if r["id"] == "p211" else r for r in marks]
        refilled, _ = m.build(before)
        self.assertIn((by_id[REFILL]["wrong"], by_id[REFILL]["right"]), {(r["wrong"], r["right"]) for r in refilled})

    def test_the_kept_one_akshara_rows_are_not_counted_as_read(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        out = {(r["wrong"], r["right"]): r for r in rows(OUT)}
        for i in KEPT_ONE_AKSHARA:
            row = out[(marks[i]["wrong"], marks[i]["right"])]
            self.assertEqual((row["spot_checked"], row["reader"]), ("", m.READER_NONE), i)
            self.assertNotIn(i, m.READER_IDS)
            self.assertEqual(marks[i]["reader_ruling"], "")
        self.assertEqual({out[(marks[i]["wrong"], marks[i]["right"])]["kind"] for i in ("p310", "p300", "p203")},
                         {"real_word_confusion"})

    def test_drop_after_caps_on_made_up_rows(self):
        r = [dict(mk(i, f"w{i}", f"R{i}"), reader_ruling="") for i in range(40)]      # 40 rows, one pattern: the cap keeps 36
        r[0]["reader_ruling"] = m.AFTER_CAPS_DROP + " (x)"
        out, st = m.build(r)
        self.assertEqual((len(out), st["dropped_after_caps"]), (35, ["p000"]))          # 36 - 1, and p036 does not refill
        self.assertNotIn("w36", [x["wrong"] for x in out])
        self.assertEqual(len(m.build([mk(i, f"w{i}", f"R{i}") for i in range(40)])[0]), 36)   # a marks list without the column works
        r2 = [dict(mk(0, "a", "A"), reader_ruling="drop"), dict(mk(1, "b", "B"), reader_ruling="")]   # other text does not drop
        self.assertEqual(len(m.build(r2)[0]), 2)


class OldSpelling(unittest.TestCase):
    """KE2's request of 30 Nov 2026: `kind` = `old_spelling` for the rows of group ruling 1; membership and order do not change."""
    PREVIOUS_SHA = "b0996ee7ab52fc8fe38ce31d9b9efa204cd35112cb039e940c6d210c42538e9c"      # the file before this change

    def test_the_17_ids_are_recorded_in_the_marks_file_by_category(self):
        marks = rows(MARKS)
        self.assertEqual(sorted(r["id"] for r in marks if r["category"] == m.OLD_CATEGORY), sorted(OLD_SPELLINGS))
        self.assertEqual({r["ke2_kind"] for r in marks if r["category"] == m.OLD_CATEGORY}, {"misspelling"})

    def test_sixteen_rows_in_the_file_carry_the_value_and_p021_is_cut(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        out = {(r["wrong"], r["right"]): r for r in rows(OUT)}
        got = sorted(i for i in OLD_SPELLINGS if (marks[i]["wrong"], marks[i]["right"]) in out)
        self.assertEqual(got, sorted(OLD_SPELLING_IN_FILE))
        for i in got:
            self.assertEqual(out[(marks[i]["wrong"], marks[i]["right"])]["kind"], "old_spelling", i)
        self.assertEqual(sum(r["kind"] == "old_spelling" for r in out.values()), 16)

    def test_membership_and_order_are_those_of_the_previous_file_and_only_16_kind_cells_differ(self):
        out = rows(OUT)
        previous = [dict(r, kind="misspelling" if r["kind"] == "old_spelling" else r["kind"]) for r in out]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "prev.csv"
            m.write(previous, p)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), self.PREVIOUS_SHA)   # the same 205 rows, same order, same cells
        self.assertEqual(sum(a["kind"] != b["kind"] for a, b in zip(out, previous)), 16)
        for a, b in zip(out, previous):
            self.assertEqual({k: v for k, v in a.items() if k != "kind"}, {k: v for k, v in b.items() if k != "kind"})

    def test_old_spelling_is_treated_as_misspelling_by_the_caps_on_made_up_rows(self):
        r = [dict(mk(0, "a", "R", count=1), category=m.OLD_CATEGORY), mk(1, "b", "R", count=5), mk(2, "c", "R", count=9),
             mk(3, "d", "S", kind="real_word_confusion", count=900), dict(mk(4, "e", "S", count=1), category=m.OLD_CATEGORY)]
        kept = {x["id"] for x in m.apply_caps(r)}
        self.assertEqual(kept, {"p001", "p002", "p003", "p004"})       # per right word: the more frequent; per S: a misspelling first
        out, _ = m.build(r)
        self.assertEqual({x["wrong"]: x["kind"] for x in out}, {"b": "misspelling", "c": "misspelling", "d": "real_word_confusion", "e": "old_spelling"})
        self.assertEqual([x["wrong"] for x in out], ["c", "b", "e", "d"])     # misspelling and old_spelling sort alike: by count, then id
        self.assertEqual(m.out_kind(dict(mk(0, "a", "A", kind="real_word_confusion"), category=m.OLD_CATEGORY)), "real_word_confusion")


class Kinds(unittest.TestCase):
    def test_only_accepted_kinds_and_none_left_out_comes_back(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        out = rows(OUT)
        self.assertEqual({r["kind"] for r in out}, set(m.OUT_KINDS))
        left_out = {(r["wrong"], r["right"]) for r in marks.values() if r["ke2_kind"] not in m.KINDS}
        self.assertEqual(len(left_out), 53)                           # 12 needs_reader + 41 drop
        self.assertFalse(left_out & {(r["wrong"], r["right"]) for r in out})

    def test_every_output_row_is_a_marked_pair_of_its_kind(self):
        marks = {(r["wrong"], r["right"]): r for r in rows(MARKS)}
        for r in rows(OUT):
            k = marks[(r["wrong"], r["right"])]
            self.assertEqual(m.out_kind(k), r["kind"])
            self.assertEqual(k["pattern"], r["pattern"])
            self.assertEqual((k["count_wrong"], k["count_right"]), (r["wrong_count"], r["right_count"]))

    def test_group_rulings(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        kind = lambda ids: {marks[i]["ke2_kind"] for i in ids}
        self.assertEqual(kind(OLD_SPELLINGS), {"misspelling"})        # ruling 1: old spellings count
        self.assertEqual(len(OLD_SPELLINGS), 17)
        self.assertEqual(kind(ISLAMIC), {"needs_reader"})             # ruling 2: left out
        self.assertEqual(kind(NAME_TYPOS), {"misspelling"})           # ruling 3: clear name typos stay
        self.assertEqual(kind(NAME_VARIANTS), {"drop"})               # ruling 3: established spellings are not slips
        self.assertEqual(kind(POLIS), {"needs_reader"})               # ruling 4: left out
        out = {(r["wrong"], r["right"]) for r in rows(OUT)}
        for i in ISLAMIC + NAME_VARIANTS + POLIS:
            self.assertNotIn((marks[i]["wrong"], marks[i]["right"]), out, i)

    def test_rows_dropped_after_the_recheck(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        self.assertEqual(len(RECHECK_DROPS), 11)
        self.assertEqual({marks[i]["ke2_kind"] for i in RECHECK_DROPS}, {"drop"})
        out = {(r["wrong"], r["right"]) for r in rows(OUT)}
        for i in RECHECK_DROPS:
            self.assertNotIn((marks[i]["wrong"], marks[i]["right"]), out, i)
        self.assertEqual({marks[i]["ke2_kind"] for i in READER_DROPS}, {"drop"})
        for i in READER_DROPS:
            self.assertNotIn((marks[i]["wrong"], marks[i]["right"]), out, i)

    def test_unsure_and_drop_marks_on_made_up_rows(self):
        marks = [mk(0, "a", "A"), mk(1, "b", "B", kind="needs_reader"), mk(2, "c", "C", kind="drop"),
                 mk(3, "d", "D", kind="real_word_confusion")]
        out, st = m.build(marks)
        self.assertEqual([(r["wrong"], r["kind"]) for r in out], [("a", "misspelling"), ("d", "real_word_confusion")])
        self.assertEqual(st["excluded_by_mark"], {"needs_reader": 1, "drop": 1})


class Layout(unittest.TestCase):
    def test_columns_and_constant_fields(self):
        with open(OUT, encoding="utf-8", newline="") as f:
            self.assertEqual(next(csv.reader(f)), ["wrong", "right", "lang", "kind", "pattern", "wrong_count",
                                                   "right_count", "source", "licence", "spot_checked", "reader"])
        for r in rows(OUT):
            self.assertEqual((r["lang"], r["source"], r["licence"]), ("bn", m.SOURCE, m.LICENCE))
            self.assertIn(r["pattern"], {"vowel_length", "sibilant", "na_nna", "ja_ya", "ra_rra", "chandrabindu"})
            self.assertIn(r["spot_checked"], {"y", ""})
            self.assertEqual(r["reader"], m.READER_ONE if r["spot_checked"] == "y" else m.READER_NONE)
            self.assertTrue(r["wrong_count"].isdigit() and r["right_count"].isdigit())
            self.assertNotEqual(r["wrong"], r["right"])
            self.assertGreaterEqual(int(r["wrong_count"]), 1)

    def test_no_duplicate_pair_and_misspellings_come_first(self):
        out = rows(OUT)
        self.assertEqual(len({(r["wrong"], r["right"]) for r in out}), len(out))
        kinds = ["misspelling" if r["kind"] == "old_spelling" else r["kind"] for r in out]   # old spellings sort as misspellings
        self.assertEqual(kinds, sorted(kinds, key=m.KINDS.index))

    def test_licence_names_both_packs_in_spdx_style(self):
        self.assertEqual(m.LICENCE, "ODC-By-1.0 AND CC-BY-4.0")


class Unicode(unittest.TestCase):
    def test_every_cell_is_nfc(self):
        for path in (OUT, MARKS):
            for r in rows(path):
                for v in r.values():
                    self.assertTrue(unicodedata.is_normalized("NFC", v), (path.name, v))

    def test_read_marks_puts_text_in_nfc(self):
        decomposed = "\u0997\u09be\u09a1\u09bc\u09bf"   # ড + nukta stays two code points in NFC
        composed = "\u0997\u09be\u09dc\u09bf"      # U+09DC: a composition exclusion, NFC splits it
        self.assertEqual(unicodedata.normalize("NFC", composed), decomposed)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.csv"
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(mk(0, "a", "b")))
                w.writeheader()
                w.writerow(mk(0, composed, "e\u0301"))
            got = m.read_marks(p)[0]
        self.assertEqual(got["wrong"], decomposed)
        self.assertEqual(got["right"], "\u00e9")

    def test_code_never_uses_nfkc(self):
        text = (HERE / "ke2_misspell_bn.py").read_text(encoding="utf-8").replace("never NFKC", "")
        self.assertNotIn("NFKC", text)
        self.assertIn('"NFC"', text)


class ReaderCheck(unittest.TestCase):
    def test_thirty_ids_13_low_and_17_random(self):
        marks = rows(MARKS)
        self.assertEqual((len(m.READER_LOW), len(m.READER_RANDOM), len(m.READER_IDS)), (13, 17, 30))
        low = [r["id"] for r in marks if r["confidence"] == "low"]
        self.assertEqual(sorted(m.READER_LOW), sorted(low))
        rest = [r["id"] for r in marks if r["confidence"] != "low"]
        self.assertEqual(sorted(random.Random(m.SEED).sample(rest, 17)), sorted(m.READER_RANDOM))

    def test_reader_checked_flag_is_exactly_the_reader_ids_that_are_included(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        flagged = {(r["wrong"], r["right"]) for r in rows(OUT) if r["spot_checked"] == "y"}
        expect = {(marks[i]["wrong"], marks[i]["right"]) for i in m.READER_IDS if marks[i]["ke2_kind"] in m.KINDS}
        self.assertEqual(flagged, expect)
        self.assertEqual(len(flagged), 15)

    def test_reader_column_says_who_read_each_row(self):
        out = rows(OUT)
        count = lambda v: sum(r["reader"] == v for r in out)
        self.assertEqual((count(m.READER_ONE), count(m.READER_NONE), len(out)), (15, 190, 205))
        self.assertEqual(m.READER_ONE, "read by one Bengali reader (sourav-dhar); needs a second Bengali reader")
        self.assertEqual(m.READER_NONE, "unreviewed: model-proposed; needs a Bengali reader (15 rows spot-checked)")
        self.assertIn("15 rows", m.READER_NONE)                      # the count of rows read, in the file
        self.assertEqual(sum(r["spot_checked"] == "y" for r in out), 15)
        self.assertTrue(all("second" in r["reader"] or "unreviewed" in r["reader"] for r in out))  # no row is cleared

    def test_reader_column_on_made_up_rows(self):
        old = m.READER_IDS
        m.READER_IDS = frozenset({"p000"})
        try:
            out, _ = m.build([mk(0, "a", "A"), mk(1, "b", "B")])
        finally:
            m.READER_IDS = old
        self.assertEqual([(r["spot_checked"], r["reader"]) for r in out],
                         [("y", m.READER_ONE), ("", m.READER_NONE)])

    def test_the_other_15_reader_rows_are_left_out_by_their_marks(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        left = sorted(i for i in m.READER_IDS if marks[i]["ke2_kind"] not in m.KINDS)
        self.assertEqual(len(left), 15)
        self.assertEqual({marks[i]["ke2_kind"] for i in left}, {"needs_reader", "drop"})
        self.assertEqual(sum(marks[i]["ke2_kind"] == "needs_reader" for i in left), 12)
        _, st = m.build(rows(MARKS))
        self.assertEqual(st["reader_ids_not_included"], left)
        self.assertEqual(st["reader_checked_included"], 15)


class Note(unittest.TestCase):
    def test_note_holds_the_hash_and_the_counts_of_the_csv(self):
        text = NOTE.read_text(encoding="utf-8")
        self.assertIn(hashlib.sha256(OUT.read_bytes()).hexdigest(), text)
        self.assertIn(hashlib.sha256(MARKS.read_bytes()).hexdigest(), text)
        out = rows(OUT)
        self.assertIn(f"{len(out)} rows", text)
        self.assertEqual(len(out), 205)
        self.assertIn("python ke2_misspell_bn.py --marks ke2_misspell_bn_marks_v1.csv --out ke2_misspell_bn_v1.csv", text)


class Status(unittest.TestCase):
    """The md carries TSAI's asks (review of 29 Nov, ruling of 30 Nov 2026) in words that a reader cannot miss."""
    text = NOTE.read_text(encoding="utf-8")

    def test_status_sentence_and_top_status(self):
        sentence = ("**All 205 marks were proposed by a model; 190 of the 205 rows have not been read by a Bengali reader, and "
                    "no row has been read by a second Bengali reader. Do not use this file for training or scoring until a "
                    "second Bengali reader has checked it.**")
        self.assertIn(sentence, self.text)
        self.assertLess(self.text.index(sentence), self.text.index("## Files"))
        top = self.text[:self.text.index("## How these were checked")]
        self.assertIn("not for training or scoring use yet", top)
        self.assertIn("All 205 marks were proposed by a model; 190 of the 205 rows have not been read by a Bengali reader", top)
        self.assertNotIn("TSAI decides", self.text[:self.text.index("## Changes after TSAI's review")])   # the ruling of 30 Nov replaced it

    def test_generator_section_before_licences(self):
        t = self.text
        self.assertLess(t.index("## Generator (model-proposed marks)"), t.index("## Licences"))
        gen = t[t.index("## Generator (model-proposed marks)"):t.index("## Licences")]
        for need in ("Claude Opus 5.5", "`claude-opus-5-5`", "Anthropic", "29 Nov 2026", "17:02 UTC", "extra-high",
                     "https://www.anthropic.com/legal/consumer-terms", "effective 8 Oct 2025",
                     "https://www.anthropic.com/legal/aup", "effective 12 Nov 2026",
                     "Subject to your compliance with our Terms, we assign to you all of our right, title, and interest\u2014"
                     "if any\u2014in Outputs.",
                     "Use outputs to train an AI model (e.g., \u201cmodel scraping\u201d or \u201cmodel distillation\u201d) "
                     "without prior authorization from Anthropic",
                     "Section 3, \"Use of our Services\", after its lead-in \"You may not access or use, or help another person "
                     "to access or use, our Services in the following ways:\", item 2: \"To develop any products or services "
                     "that compete with our Services, including to develop or train any artificial intelligence or machine "
                     "learning algorithms or models or resell the Services.\"",
                     "(account: an individual Claude subscription, under Anthropic's Consumer Terms)",
                     "on the generator question raised on #1009)",
                     "TSAI on #1009 (30 Nov 2026, comment of 03:22 UTC): \"text generated by closed models (OpenAI, Anthropic, "
                     "Google, and models under the Llama licence) is ALLOWED in the lab's data, pre-training included, because "
                     "the lab models are not for commercial use.\"",
                     "TSAI ruled on 30 Nov, on #1009 and on this PR (both quoted above), that text generated by closed models, "
                     "and model-proposed rows, are allowed in the lab's data, because the lab models are not for commercial use. "
                     "We quote the clauses above because the licence rule asks for the terms of use of generated data; neither "
                     "the Consumer Terms \u00a73 item nor the Usage Policy clause has separate wording for non-commercial use "
                     "(our reading, not a legal opinion). The status above stands: not for training or scoring use until a "
                     "second Bengali reader has checked the file.",
                     "The separate recheck that proposed the 11 re-marks",
                     "was a fresh run of the same model, given the files, not the first run's conclusions; the re-marks were "
                     "then written into the marks file.",
                     "and Bangla Academy spelling rules (named in the prompt; the rest is the model's own knowledge). "
                     "No document text from the packs is in the files.",
                     "document counts of 6 forms in the same packs", "clean/train and clean/heldout",
                     "`.local/g2-bn/README.md`, which is not in the repo",
                     "No document text from the packs is in the files.",
                     "model-proposed rows are allowed, because the lab models are not for commercial use. The other two "
                     "points stand: record the model name, version and terms in the md, and the Bengali reader check "
                     "before the rows are used.",
                     "up to 4 random hits"):
            self.assertIn(need, gen)
        order = [gen.index(k) for k in ("The marks of all", "- **Model:**", "- **Terms of use**", "Section 3,", "section 4:",
                                        "Usage Policy, effective", "- **TSAI's ruling**", "  - TSAI on #1009",
                                        "- **What the model saw:**", "TSAI ruled on 30 Nov")]
        self.assertEqual(order, sorted(order))                       # the section's parts are in this order
        self.assertNotIn("that TSAI raised", t)                      # #1009 is another author's PR, the question was his
        self.assertNotIn("independent", t)                           # the recheck was a fresh run of the same model
        bullets = gen[gen.index("- **Model:**"):gen.index("TSAI ruled on 30 Nov")]
        self.assertNotIn("\n\n", bullets.rstrip("\n"))              # the list is tight: no blank line inside it
        self.assertTrue(gen.rstrip().endswith("has checked the file."))
        self.assertIn("\n\nTSAI ruled on 30 Nov", gen)               # one blank line before the paragraph after the list
        self.assertIn("claude-opus-5-5", t[:t.index("## Files")])    # the Model-prepared bullet names the model
        self.assertIn("Generator (model-proposed marks)", t[:t.index("## Files")])

    def test_pin_of_bn_word_sheets(self):
        t = self.text
        self.assertNotIn("Merge order", t)
        self.assertNotIn("not merged yet", t)                        # #969 merged on 4 Dec
        self.assertIn("`bn_word_sheets.py` of #969 (merged 4 Dec, `339f629f`)", t)
        self.assertIn("`f60fdc96`", t)
        sha = "629763be1b6c987014a06ee4d9356a554ef67eda4bb227eefd760d70f35ef575"
        self.assertIn(sha, t)
        f = Path(__file__).with_name("bn_word_sheets.py")
        self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), sha)  # the pin is the file in main

    def test_note_documents_the_reader_column_and_its_values(self):
        self.assertIn("| `reader` |", self.text)
        self.assertIn(m.READER_ONE, self.text)
        self.assertIn(m.READER_NONE, self.text)
        self.assertIn(f"{len(OUT.read_bytes()):,} bytes", self.text)

    def test_no_draft_marker_and_no_30_nov_for_the_readers_ruling(self):
        self.assertNotIn("DRAFT", self.text)
        for line in self.text.splitlines():
            if "30 Nov" in line:
                self.assertTrue("TSAI" in line or "Rajiv" in line or "KE2" in line, line)   # 30 Nov is TSAI's ruling, Rajiv's check or KE2's request, never the reader's 29 Nov rulings
        for i in READER_DROPS:
            self.assertIn(i, self.text)
        self.assertIn("29 Nov 2026 at 23:25 IST", self.text)

    def test_section_after_rajivs_check(self):
        t = self.text
        i = t.index("## Changes after Rajiv's check (30 Nov 2026)")
        self.assertLess(t.index("## Changes after TSAI's review"), i)
        self.assertLess(i, t.index("## Source"))
        sec = t[i:t.index("## Source")]
        for need in (AFTER_CAPS_DROPS + KEPT_ONE_AKSHARA + [REFILL]) + ["Jane, Gen Z, Zen", "Jacques", "a single hit",
                     "the old spelling of the classifier", "no refill", "not counted as reader-checked",
                     "`reader_ruling`", "`apply_caps`", "208 rows became 205"]:
            self.assertIn(need, sec)
        self.assertIn("on up to 8 hits of each `wrong` form and 2 of each `right` form, drawn from the packs with "
                      "`random.Random(20261130)` (p324 has only 1 hit in all)", sec)
        self.assertIn("proposed by the model and accepted by the Bengali reader", sec)
        pd = t[t.index("## Personal data"):t.index("## R4 names")]
        self.assertTrue("জেন" in pd and "জাক" in pd)                      # the two name or foreign forms are not in the file
        self.assertIn("did not change (then 208 rows)", t)
        mining = t[t.index("6. **Names and loans**"):t.index("Fixes: minimum")]
        self.assertIn("জেন", mining)
        self.assertIn("none is in the\n   file", mining)                 # item 6 agrees with the file
        out = {r["wrong"] for r in rows(OUT)}
        self.assertFalse({"জেন", "জাক", "মাঁ"} & out)                    # the three drops are out, the four kept rows are in
        self.assertTrue({"টী", "বাঁ", "ওঁ", "জা"} <= out)

    def test_csv_has_no_quote_characters_and_eleven_fields_per_line(self):
        raw = OUT.read_text(encoding="utf-8")
        self.assertNotIn('"', raw)                                   # as in #1013's file
        self.assertNotIn(",", m.READER_ONE + m.READER_NONE)
        self.assertEqual({line.count(",") + 1 for line in raw.splitlines()}, {11})


class NoteNumbers(unittest.TestCase):
    """The numbers the md states about the CSV and the marks file are computed from them and matched to the sentence:
    row counts (in total, read, unread, by kind), the counts table's total row, the reader-checked rows by kind, the
    rows with wrong_count 1, the unread rows of the 350, the column count, byte counts and the hash. Not computed
    here: the 254 rows of the first version and the counts of the packs. The counts table is computed row by row."""
    text = NOTE.read_text(encoding="utf-8")

    def setUp(self):
        raw = OUT.read_bytes()
        out = rows(OUT)
        self.n = len(out)
        self.read = sum(r["spot_checked"] == "y" for r in out)
        self.other = self.n - self.read
        self.size = len(raw)
        self.sha = hashlib.sha256(raw).hexdigest()
        self.out = out
        self.marks = rows(MARKS)
        _, st = m.build(m.read_marks(MARKS))
        self.dropped = [r for r in self.marks if r["id"] in st["dropped_after_caps"]]
        with open(OUT, encoding="utf-8", newline="") as f:
            self.columns = len(next(csv.reader(f)))
        self.kind_in_file = lambda k, only_read=False: sum(r["kind"] == k and (r["spot_checked"] == "y" or not only_read)
                                                           for r in out)

    def found(self, pattern, count=1):
        hits = re.findall(pattern, self.text, re.S)
        self.assertGreaterEqual(len(hits), count, pattern)           # the sentence is there, so a rewording fails loudly
        return hits

    def test_computed_numbers_are_the_known_ones(self):
        self.assertEqual((self.n, self.read, self.other, self.size), (205, 15, 190, 47584))

    def test_column_table_row_count_of_reader_rows(self):
        for k in self.found(r"`y` if the Bengali reader read this row \((\d+) rows\)"):
            self.assertEqual(int(k), self.read)

    def test_how_checked_sentence(self):
        for n, k, o in self.found(r"Of the (\d+) rows in the file, (\d+) are reader-checked\s+\(`spot_checked` = `y`\) and (\d+) are not"):
            self.assertEqual((int(n), int(k), int(o)), (self.n, self.read, self.other))

    def test_generator_intro(self):
        for n, k, o in self.found(r"The marks of all (\d+) rows were proposed by a model \(all 350 candidates were\); (\d+) of the "
                                  r"\1 were then read by one Bengali reader, who accepted them, and (\d+) have not been read by a "
                                  r"Bengali reader"):
            self.assertEqual((int(n), int(k), int(o)), (self.n, self.read, self.other))

    def test_the_other_n_say_and_the_other_n_colon(self):
        for o in self.found(r"the other (\d+) say"):
            self.assertEqual(int(o), self.other)
        for o in self.found(r"The other (\d+): `unreviewed"):
            self.assertEqual(int(o), self.other)
        for k in self.found(r"the (\d+) rows the reader read say"):
            self.assertEqual(int(k), self.read)

    def test_status_lines(self):
        for n, o in self.found(r"All (\d+) marks were proposed by a model;\s+(\d+) of the \1 rows have not been read by a "
                               r"Bengali reader, and no row has been read by a second Bengali reader", 2):   # top status, bold status
            self.assertEqual((int(n), int(o)), (self.n, self.other))
        for k in self.found(r"\*\*(\d+) in the file\*\*"):
            self.assertEqual(int(k), self.read)

    def test_the_first_bullet_counts_the_350_marks_and_the_rows_not_read(self):
        words = {"three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
        dropped = [i for i in READER_DROPS if i not in m.READER_IDS] + AFTER_CAPS_DROPS   # ruled `drop` outside the 30: 4 on 29 Nov, 3 on 30 Nov
        for m350, rest, seven, ids, four in self.found(
                r"All (\d+) marks were model-proposed\.\*\* The reader did not read the other (\d+) rows, except (\w+) he ruled "
                r"`drop` \(([^)]*)\), none in the file; on 30 Nov he also kept (\w+) flagged rows"):
            self.assertEqual((int(m350), int(rest)), (len(self.marks), len(self.marks) - len(m.READER_IDS)))   # 350, 350 - 30 = 320
            self.assertEqual((words[seven], words[four]), (len(dropped), len(KEPT_ONE_AKSHARA)))
            self.assertEqual(set(re.findall(r"p\d{3}", ids)), set(dropped))
        marks = {r["id"]: r for r in self.marks}
        self.assertTrue(all(marks[i]["ke2_kind"] == "drop" for i in dropped if i not in AFTER_CAPS_DROPS))
        in_file = {(r["wrong"], r["right"]) for r in self.out}
        for i in dropped:                                                              # none of the seven is in the file
            self.assertNotIn((marks[i]["wrong"], marks[i]["right"]), in_file, i)
        for k in self.found(r"Apart from (\w+) rows he ruled `drop`"):
            self.assertEqual(words[k], len(dropped))

    def test_reader_rows_with_spot_checked_y(self):
        for k in self.found(r"The (\d+) rows with `spot_checked` = `y`"):
            self.assertEqual(int(k), self.read)

    def test_counts_table_total_row(self):
        marked = lambda k: sum(r["ke2_kind"] == k for r in self.marks)
        for cells in self.found(r"\| \*\*all\*\* \| \*\*(\d+)\*\* \| \*\*(\d+)\*\* \| \*\*(\d+)\*\* \| \*\*(\d+)\*\* \| "
                                r"\*\*(\d+)\*\* \| \*\*(\d+)\*\* \| \*\*(\d+)\*\* \| \*\*(\d+)\*\* \|"):
            self.assertEqual(tuple(map(int, cells)),
                             (marked("misspelling"), marked("real_word_confusion"), self.n + len(self.dropped), len(self.dropped),
                              self.kind_in_file("misspelling"), self.kind_in_file("old_spelling"),
                              self.kind_in_file("real_word_confusion"), self.n))

    def test_counts_table_row_per_pattern(self):
        marked = lambda k, pat: sum(r["ke2_kind"] == k and r["pattern"] == pat for r in self.marks)
        infile = lambda k, pat: sum(r["kind"] == k and r["pattern"] == pat for r in self.out)
        cut = lambda pat: sum(r["pattern"] == pat for r in self.dropped)
        for pat in ("vowel_length", "na_nna", "sibilant", "ja_ya", "ra_rra", "chandrabindu"):
            cells = self.found(r"\| " + pat + r" \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|")
            self.assertEqual(len(cells), 1, pat)
            a, b, c, d, e, o, f, g = map(int, cells[0])
            self.assertEqual((a, b, d, e, o, f, g), (marked("misspelling", pat), marked("real_word_confusion", pat), cut(pat),
                                                    infile("misspelling", pat), infile("old_spelling", pat),
                                                    infile("real_word_confusion", pat),
                                                    sum(infile(k, pat) for k in m.OUT_KINDS)), pat)
            self.assertEqual(c, g + d, pat)                               # after the caps = in the file + removed after them

    def test_rows_became(self):
        for n in self.found(r"\d+ rows became (\d+) \(3 more are removed after the caps, below: (\d+) in the file\)"):
            self.assertEqual((int(n[0]), int(n[1])), (self.n + len(self.dropped), self.n))
        self.assertEqual(len(self.dropped), 3)
        for a, b in self.found(r"\*\*Result:\*\* (\d+) rows became (\d+) \("):
            self.assertEqual((int(a), int(b)), (self.n + len(self.dropped), self.n))

    def test_rows_with_wrong_count_one(self):
        ones = [r for r in self.out if r["wrong_count"] == "1"]
        self.assertLessEqual({r["kind"] for r in ones}, {"misspelling", "old_spelling"})   # "(all misspellings)": no real word
        for k, n in self.found(r"(\d+) of the (\d+) rows have `wrong_count` = 1 \(all misspellings\)"):
            self.assertEqual((int(k), int(n)), (len(ones), self.n))

    def test_reader_checked_rows_in_the_file_by_kind(self):
        for read, k, a, o, b in self.found(r"Reader-checked rows: (\d+) read, \*\*(\d+) in the file\*\* \((\d+) `misspelling`, "
                                           r"(\d+) `old_spelling`, (\d+) `real_word_confusion`\)"):
            self.assertEqual((int(read), int(k), int(a), int(o), int(b)),
                             (len(m.READER_IDS), self.read, self.kind_in_file("misspelling", True),
                              self.kind_in_file("old_spelling", True), self.kind_in_file("real_word_confusion", True)))

    def test_result_bullet_of_the_new_section(self):
        for n, a, b, ja, cb, read, other in self.found(r"Result:\*\* \d+ rows became (\d+) \((\d+) `misspelling` rows, 16 of them now `old_spelling`, (\d+) `real_word_confusion`; "
                                                       r"`ja_ya` (\d+), `chandrabindu` (\d+), the other patterns as before\)\. (\d+) rows are reader-checked and (\d+) are not"):
            pat = lambda p: sum(r["pattern"] == p for r in self.out)
            self.assertEqual(tuple(map(int, (n, a, b, ja, cb, read, other))),
                             (self.n, self.kind_in_file("misspelling") + self.kind_in_file("old_spelling"),
                              self.kind_in_file("real_word_confusion"), pat("ja_ya"), pat("chandrabindu"), self.read, self.other))

    def test_kind_counts_of_the_ke2_section_and_the_column_table(self):
        counts = (self.kind_in_file("misspelling"), self.kind_in_file("old_spelling"), self.kind_in_file("real_word_confusion"))
        for cells in self.found(r"Counts in the file:\*\* (\d+) `misspelling`, (\d+) `old_spelling`, (\d+) `real_word_confusion`"):
            self.assertEqual(tuple(map(int, cells)), counts)
        for k in self.found(r"the reader's group ruling 1, (\d+) rows\)"):
            self.assertEqual(int(k), counts[1])
        for k, of in self.found(r"\((\d+) of the (\d+) are in the file; p021"):
            self.assertEqual((int(k), int(of)), (counts[1], len(OLD_SPELLINGS)))
        for k in self.found(r"Only (\d+) `kind` cells differ"):
            self.assertEqual(int(k), counts[1])
        self.assertNotIn("if KE2 wants careless slips only", self.text)   # the column now lets KE2 filter them out
        self.assertIn("For careless slips only, drop the rows with `kind` = `old_spelling`", self.text)

    def test_marks_sha_and_rows_in_the_files_table(self):
        sha = hashlib.sha256(MARKS.read_bytes()).hexdigest()
        for n, s in self.found(r"\| `ke2_misspell_bn_marks_v1\.csv` [^|]*\| (\d+) \| `([0-9a-f]{64})` \|"):
            self.assertEqual((int(n), s), (len(self.marks), sha))

    def test_real_word_rows_in_the_file(self):
        for k in self.found(r"\((\d+) rows in the file\)"):
            self.assertEqual(int(k), self.kind_in_file("real_word_confusion"))

    def test_column_count(self):
        for c in self.found(r"The file has (\d+) columns now"):
            self.assertEqual(int(c), self.columns)

    def test_every_byte_count(self):
        hits = self.found(r"([\d,]+) bytes", 2)
        for h in hits:
            self.assertEqual(int(h.replace(",", "")), self.size, h)

    def test_hash_and_rows_in_the_file_table_and_the_rebuild_line(self):
        for n, sha in self.found(r"\| `ke2_misspell_bn_v1\.csv` \| (\d+) \| `([0-9a-f]{64})` \|"):
            self.assertEqual((int(n), sha), (self.n, self.sha))
        for n, size, prefix in self.found(r"(\d+) rows, ([\d,]+) bytes, `([0-9a-f]{8})\u2026`"):
            self.assertEqual((int(n), int(size.replace(",", "")), prefix), (self.n, self.size, self.sha[:8]))
        self.assertEqual(self.text.count(self.sha), 1)


if __name__ == "__main__":
    unittest.main()
