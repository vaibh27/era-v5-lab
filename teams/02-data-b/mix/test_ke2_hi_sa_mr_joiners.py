#!/usr/bin/env python3
"""Tests of ke2_hi_sa_mr_joiners.py restore (offline) and of ke2_validate.py on names with joiners. No network.
Run from this folder:  python3 -I test_ke2_hi_sa_mr_joiners.py
Joiners are written as escapes; this file holds no raw U+200C or U+200D."""
import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ke2_hi_sa_mr_joiners as J  # noqa: E402
import ke2_validate as V  # noqa: E402

ZWNJ, ZWJ = "\u200c", "\u200d"
COLS = ["name_deva", "name_latin", "lang", "kind", "source", "source_id", "licence", "form", "checked", "wd_class", "reader"]


class RestoreOne(unittest.TestCase):
    def test_joiner_only_difference_is_restored(self):
        label = "रा" + "ज्" + ZWJ + "दीप सरदेसाई"
        self.assertEqual(J.restore_one("राज्दीप सरदेसाई", label), (label, "restored"))
        self.assertEqual(J.restore_one("क्" + "ष", "क्" + ZWNJ + "ष"), ("क्" + ZWNJ + "ष", "restored"))

    def test_trailing_note_is_stripped_first(self):
        label = "राम्" + ZWJ + "पुर (उत्तर प्रदेश)"
        self.assertEqual(J.restore_one("राम्पुर", label), ("राम्" + ZWJ + "पुर", "restored"))

    def test_constituency_cut_keeps_the_joiners_of_the_kept_words(self):
        label = "राम्" + ZWJ + "पुर विधानसभा निर्वाचन क्षेत्र"
        self.assertEqual(J.restore_one("राम्पुर", label), ("राम्" + ZWJ + "पुर", "restored_cut"))
        # a joiner right after the last kept letter belongs to the cut-off part
        self.assertEqual(J.restore_one("राम", "राम" + ZWNJ + " विधानसभा"), ("राम", "same"))

    def test_other_differences_are_left_alone(self):
        self.assertEqual(J.restore_one("राजदीप", "राज्" + ZWJ + "दीप"), ("राजदीप", "differs"))   # a virama more
        self.assertEqual(J.restore_one("किन्नर", "किन्" + ZWJ + " नर"), ("किन्नर", "differs"))   # a space more
        self.assertEqual(J.restore_one("अनु मलिक", "अनु मालिक"), ("अनु मलिक", "differs"))
        self.assertEqual(J.restore_one("अनु", ""), ("अनु", "no_label"))
        self.assertEqual(J.restore_one("अनु", "अनु"), ("अनु", "same"))
        self.assertEqual(J.restore_one("क्" + ZWNJ + "ष", "क्" + ZWJ + "ष"), ("क्" + ZWNJ + "ष", "has_joiner"))


class RestoreFile(unittest.TestCase):
    def test_only_joiners_of_name_deva_change(self):
        rows = [["राज्दीप सरदेसाई", "Rajdeep Sardesai", "hi", "person", "wikidata", "Q1", "CC0-1.0", "main", "rule", "", "x"],
                ["अनु मलिक", "Anu Malik", "mr", "person", "wikidata", "Q2", "CC0-1.0", "main", "rule", "", "y"],
                ["राम्पुर", "Rampur", "hi", "place", "wikidata", "Q3", "CC0-1.0", "main", "rule", "village", "x"]]
        labels = [("Q1", "hi", "राज्" + ZWJ + "दीप सरदेसाई"), ("Q2", "mr", "अनु मालिक"),
                  ("Q3", "hi", "राम्" + ZWNJ + "पुर विधानसभा निर्वाचन क्षेत्र")]
        with tempfile.TemporaryDirectory() as d:
            names, tsv, out = (os.path.join(d, n) for n in ("n.csv", "l.tsv", "o.csv"))
            with open(names, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n"); w.writerow(COLS); w.writerows(rows)
            with open(tsv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter="\t", lineterminator="\n"); w.writerow(["qid", "lang", "label"]); w.writerows(labels)
            counts, changed = J.restore(names, tsv, out)
            with open(out, encoding="utf-8", newline="") as f:
                got = list(csv.reader(f))
        self.assertEqual(got[0], COLS)
        self.assertEqual([r[0] for r in got[1:]], ["राज्" + ZWJ + "दीप सरदेसाई", "अनु मलिक", "राम्" + ZWNJ + "पुर"])
        for old, new in zip(rows, got[1:]):
            self.assertEqual(old[1:], new[1:])
            self.assertEqual(J.bare(new[0]), old[0])
        self.assertEqual([c[3] for c in changed], ["restored", "restored_cut"])
        self.assertEqual(counts[("mr", "differs")], 1)

    def test_missing_label_row_stops(self):
        with tempfile.TemporaryDirectory() as d:
            names, tsv = os.path.join(d, "n.csv"), os.path.join(d, "l.tsv")
            with open(names, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n"); w.writerow(COLS)
                w.writerow(["अनु", "Anu", "hi", "person", "wikidata", "Q9", "CC0-1.0", "main", "rule", "", "x"])
            with open(tsv, "w", encoding="utf-8") as f:
                f.write("qid\tlang\tlabel\n")
            with self.assertRaises(SystemExit):
                J.restore(names, tsv, os.path.join(d, "o.csv"))


class Validator(unittest.TestCase):
    def test_joiners_pass_the_script_check(self):
        for s in ("राज्" + ZWJ + "दीप", "क्" + ZWNJ + "ष"):
            self.assertNotIn("non-Devanagari character", V.hygiene_errors(s, True))

    def test_other_invisible_or_latin_characters_still_fail(self):
        self.assertIn("non-Devanagari character", V.hygiene_errors("राज\u200bदीप", True))   # zero width space
        self.assertIn("Latin letter in Devanagari", V.hygiene_errors("राजa", True))

    def test_crime_word_with_a_joiner_is_still_caught(self):
        self.assertTrue(V.crime("हत्" + ZWJ + "या", "x"))

    def test_alignment_ignores_joiners(self):
        self.assertTrue(V.aligned("राज्" + ZWJ + "दीप सरदेसाई", "Rajdeep Sardesai"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
