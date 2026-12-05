"""Tests of spec_v1_3/clean.py, the cleaner built from the sheet sheets/specv1_3.md (ported from spec_v1_1/tests/test_clean.py).

  python3 -m unittest discover -s spec_v1_3/tests      (from teams/01-data-a)

All text is made up.
"""
import importlib.util
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

DATA_A = Path(__file__).resolve().parents[2]
SPEC = DATA_A / "spec_v1_3"
CLEAN = SPEC / "clean.py"
SHEET = SPEC / "sheets" / "specv1_3.md"
ADDITIONS = DATA_A / "spec_v1_1" / "sheets" / "specv1_1_additions.md"  # the 24 spec v1.1 rules, as they were added; not copied
BUILD = SPEC / "build" / "build_clean.py"

_spec = importlib.util.spec_from_file_location("clean_v1_3_ported", CLEAN)
c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c)

# the 24 spec v1.1 rules and their packs, from the additions sheet
V11 = dict(re.findall(r'^RULE_ID = "([^"]+)"\n(?:.*\n)*?ORIGIN = "([^"]+)"', ADDITIONS.read_text(encoding="utf-8"), re.M))


def doc(pack, text, lang="en"):
    return {"doc_id": "0" * 16, "text": text, "url": "", "lang_label": lang, "pack_id": pack}


def pipeline(family):
    return [c._ID[make] for make in c._PIPELINES[family]]


class Build(unittest.TestCase):
    def test_clean_py_is_built_from_the_combined_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "clean.py"
            subprocess.run([sys.executable, "-I", str(BUILD), "--sheet", str(SHEET), "--out", str(out)],
                           check=True, capture_output=True)
            self.assertEqual(out.read_bytes(), CLEAN.read_bytes(),
                             "spec_v1_3/clean.py is out of date: rebuild it from sheets/specv1_3.md")

    def test_clean_py_carries_the_cleaner_version_of_the_build(self):
        stamped = re.search(r'^CLEANER_VERSION = "([^"]+)"', BUILD.read_text(encoding="utf-8"), re.M).group(1)
        self.assertEqual(c.CLEANER_VERSION, stamped)
        self.assertEqual(c.CLEANER_VERSION, "1.3")

    def test_247_rules_the_shared_f1_the_key_card_and_the_email_card(self):
        self.assertEqual(len(c._RULE), 248)  # 245 rules of spec v1.1, DA-E3-005, DA-F1-007, and the shared F1
        self.assertIn("f1_rule.py", c._RULE)
        self.assertIn("DA-E3-005", c._RULE)
        self.assertIn("DA-F1-007", c._RULE)
        counts = {family: len(rules) for family, rules in c._PIPELINES.items()}
        self.assertEqual(counts, {"code": 24, "english": 23, "math": 21, "sci": 24, "indic": 153, "code-adjacent": 0})

    def test_da_a5_002_is_deferred_by_the_build_with_tsais_reason(self):
        self.assertNotIn("DA-A5-002", c._RULE)
        self.assertNotIn("DA-A5-002", c.SCOPE)
        self.assertIn("NFC only, never NFKC", c.DEFERRED_RULES["DA-A5-002"])

    def test_every_v1_1_rule_runs_on_its_origin_packs_only(self):
        self.assertEqual(len(V11), 24)
        for rid, origin in V11.items():
            self.assertEqual(set(c.SCOPE[rid]), set(origin.split(", ")), rid)


class Order(unittest.TestCase):
    def test_each_family_runs_spec_v1_first_then_spec_v1_3(self):
        for family in c._PIPELINES:
            ids = [rid for rid in pipeline(family) if rid != "DA-F1-005"]
            new = [rid in V11 for rid in ids]
            if any(new):
                first = new.index(True)
                self.assertTrue(all(new[first:]), f"{family}: a spec v1 rule runs after a v1.1 rule")

    def test_english_ends_with_the_instructors_f1(self):
        ids = pipeline("english")
        self.assertEqual(ids[-1], "DA-F1-005")
        self.assertEqual(ids[-4:-1], ["DA-A8-003", "DA-D7-001", "DA-A8-004"])

    def test_the_shared_f1_covers_code_math_sci_and_indic(self):
        packs = c.SCOPE["f1_rule.py"]
        registered = {"ind-ml-fw2", "ind-or-fw2", "ind-ta-fw2", "ind-ta-sangraha-s"}  # v1.3: Indic packs with no rules of their own, not in F1
        for family in ("code", "math", "sci", "indic"):
            for pack in {p for p, f in c._FAMILY.items() if f == family} - registered:
                self.assertIn(pack, packs, pack)
        self.assertFalse(registered & set(packs))
        self.assertFalse({p for p, f in c._FAMILY.items() if f == "english"} & set(packs))


class Routing(unittest.TestCase):
    def test_a_v1_1_rule_fires_through_clean(self):
        action, text = c.clean(doc("en-nemotroncc", "You can import your fileEdit with ease."))
        self.assertEqual(action, "fix")
        self.assertIn("file Edit", text)

    def test_a_v1_1_rule_is_off_on_other_packs(self):
        for pack in ("en-dclm", "en-fineweb-edu", "en-nemotroncc-synth"):
            self.assertIn("fileEdit", c.clean(doc(pack, "You can import your fileEdit with ease."))[1], pack)

    def test_the_indic_rule_fires_only_on_its_pack(self):
        text = "అతను వచ్చాడు .. తర్వాత వెళ్ళాడు"
        self.assertIn("...", c.clean(doc("ind-te-sangraha-v", text, "tel_Telu"))[1])
        self.assertNotIn("...", c.clean(doc("ind-te-fw2", text, "tel_Telu"))[1])

    def test_a_code_rule_fires_on_lang_label_code(self):
        text = "﻿import os\nprint(os.getcwd())\n"
        for pack in ("code-cpp", "code-go", "code-java", "code-js-ts", "code-python", "code-rust"):
            self.assertNotIn("﻿", c.clean(doc(pack, text, "code"))[1], pack)

    def test_the_cadj_packs_pass_unchanged_and_unknown_packs_are_refused(self):
        text = "You can import your fileEdit with ease .. \ufeff"
        for pack in ("cadj-commits", "cadj-notebooks", "cadj-stackexchange"):
            self.assertEqual(c.clean(doc(pack, text)), ("keep", text), pack)
        for pack in ("no-such-pack", None):
            with self.assertRaises(c.UnknownPackError, msg=str(pack)):
                c.clean(doc(pack, text))


class NormalForm(unittest.TestCase):
    """The lab rule (TSAI, 28 Nov 2026; Data Task Handbook steps 8 and 9, Gate 1 checklist): text is normalised to NFC
    only, never NFKC, and ZWJ/ZWNJ are never removed. ftfy's mojibake repair (DA-A3-002) is the one place a fold may
    happen. A ligature (U+FB00-U+FB06) and a fullwidth letter (U+FF01-U+FF5E) are left as they are.

    Issue theschoolofai/era-v5-lab#915: DA-A5-002 folded to NFKC (clean.py d275556e lines 3398 and 3405). The build now
    defers it (build_clean.py DEFER_AT_BUILD), so these tests pass."""

    FOLDS = ('normalize("NFKC"', "normalize('NFKC'", 'normalize("NFKD"', "normalize('NFKD'", "0xFEE0")
    MATH = ("math-finemath", "math-megamath")

    def test_no_rule_applies_nfkc_or_a_fullwidth_fold(self):
        lines = CLEAN.read_text(encoding="utf-8").splitlines()
        hits = [f"line {n}: {line.strip()}" for n, line in enumerate(lines, 1) if any(f in line for f in self.FOLDS)]
        self.assertEqual(hits, [], "clean.py folds text to compatibility forms (NFKC); the lab rule is NFC only")

    def test_ligatures_survive_cleaning_on_the_math_packs(self):
        text = "Lemma 2. The ﬁrst coeﬃcient of the series is positive, and the second one is negative.\n"
        for pack in self.MATH:
            action, out = c.clean(doc(pack, text))
            self.assertNotEqual(action, "drop", pack)
            self.assertIn("ﬁrst", out, pack)
            self.assertIn("coeﬃcient", out, pack)

    def test_fullwidth_letters_survive_cleaning_on_the_math_packs(self):
        text = "In the triangle ＡＢＣ the angle at Ｂ is a right angle, so the area is half the product.\n"
        for pack in self.MATH:
            action, out = c.clean(doc(pack, text))
            self.assertNotEqual(action, "drop", pack)
            self.assertIn("ＡＢＣ", out, pack)


if __name__ == "__main__":
    unittest.main()
