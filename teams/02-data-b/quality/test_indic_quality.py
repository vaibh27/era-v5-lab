#!/usr/bin/env python3
"""Tests of indic_quality.py. Synthetic data only: no corpus, no language-ID model, no download.

  python3 -m unittest test_indic_quality -v        (needs numpy, pyarrow, tokenizers)

The purity test compares with #1061's own letter counting (lang_id.py of c4989164); it is skipped, with a message,
when that folder is absent. Set IQ_1061_DIR to its teams/02-data-b/audit folder.
"""
import csv
import hashlib
import importlib.util
import json
import os
import random
import shutil
import sys
import tempfile
import unicodedata
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import indic_quality as iq  # noqa: E402

CFG = iq.load_config()
K_DIR = Path(os.environ.get("IQ_1061_DIR", Path.home() / "Workspace/wt-g2-1061/teams/02-data-b/audit"))
ZWJ, ZWNJ = "‍", "‌"
BN_WORDS = ["আমি", "তুমি", "বই", "পড়ি", "ভাত", "খাই", "স্কুলে", "যাই", "নদী", "গ্রাম", "সুন্দর", "দেশ", "মানুষ", "কাজ",
            "করে", "ভালো", "আজ", "কাল", "সকালে", "বিকেলে"]
FOOTER = "সর্বস্বত্ব সংরক্ষিত ১২৩"


def indic_chars_in(text):
    return [c for c in text if 0x0900 <= ord(c) <= 0x0DFF]


# ---------------------------------------------------------------- script purity
class TestPurity(unittest.TestCase):
    def p(self, text, script="Bengali"):
        return iq.script_purity(text, script)

    def test_pure_script_is_one(self):
        self.assertEqual(self.p("কখগঘ"), 1.0)

    def test_digits_dandas_spaces_punctuation_are_in_neither(self):
        self.assertEqual(self.p("কখগ ১২৩৪ । ॥ , . ! 99"), 1.0)

    def test_latin_counts_against(self):
        self.assertAlmostEqual(self.p("কখ abcd"), 2 / 6)

    def test_zwj_and_zwnj_are_in_neither(self):
        self.assertAlmostEqual(self.p("ক" + ZWJ + "খ" + ZWNJ + " abc"), 2 / 5)

    def test_other_indic_script_counts_against(self):
        self.assertAlmostEqual(self.p("কখ" + "कख"), 0.5)

    def test_combining_signs_count_as_letters_on_both_sides(self):
        self.assertEqual(self.p("কি"), 1.0)  # ক + vowel sign i
        self.assertAlmostEqual(self.p("কি e"), 2 / 3)

    def test_no_letters(self):
        self.assertEqual(self.p("123 ।"), 0.0)
        self.assertEqual(self.p(""), 0.0)

    def test_other_pack_scripts(self):
        self.assertEqual(self.p("कखग", "Devanagari"), 1.0)
        self.assertEqual(self.p("கசட", "Tamil"), 1.0)
        self.assertEqual(self.p("কখ", "Tamil"), 0.0)

    def test_text_is_nfc_not_nfkc(self):
        own, total, latin = iq.letter_stats("ﬁ কখ", "Bengali")
        self.assertEqual((own, total, latin), (2, 3, 0))  # U+FB01 stays one non-Latin letter: not folded to f + i

    def test_script_fail_line(self):
        self.assertFalse(iq.script_fails(20, 0.5, CFG))  # p must be under 0.5
        self.assertTrue(iq.script_fails(20, 0.4999, CFG))
        self.assertFalse(iq.script_fails(19, 0.0, CFG))  # under 20 letters: not judged
        self.assertTrue(iq.script_fails(20, 0.0, CFG))

    @unittest.skipUnless((K_DIR / "lang_id.py").exists(), f"#1061 lang_id.py not found in {K_DIR}: set IQ_1061_DIR")
    def test_purity_equals_1061_script_share(self):
        spec = importlib.util.spec_from_file_location("lang_id_1061", K_DIR / "lang_id.py")
        lid = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lid)
        cfg1061 = lid.load_config(K_DIR / "lang_label_config.json")
        cases = [("bn", "Bengali", ["আমি ভাত খাই।", "আমি ভাত খাই। I eat rice every day at noon", "ক" + ZWJ + "খ" + ZWNJ + "গ abc",
                                  "১২৩ ।। , — কখগ", "কখ" + "कख" + "ab", "", "123", "hello world", "ক্ষ্ম ৰ ৱ ঽ", "কি কী কু"]),
                 ("hi", "Devanagari", ["यह एक वाक्य है।", "यह एक वाक्य है। 123 ॥ ok", "कख" + "কখ", "ॐ ॥ ०१२३ abc", "क्षत्र ज्ञ" + ZWJ]),
                 ("ta", "Tamil", ["இது ஒரு வாக்கியம்", "இது ஒரு வாக்கியம் ௧௨௩ x"])]

        def never(texts):
            return ["hin_Deva"] * len(texts)
        n = 0
        for lang, script, texts in cases:
            for t in texts:
                mine = iq.script_purity(t, script)
                theirs = lid.judge(t, lang, never, cfg1061)["script_share"]
                self.assertAlmostEqual(mine, theirs, delta=1e-4, msg=repr(t))
                own, total = lid.letter_counts(unicodedata.normalize("NFC", t), script)
                self.assertEqual(iq.letter_stats(t, script)[:2], (own, total), msg=repr(t))
                self.assertAlmostEqual(iq.letter_stats(t, script)[2] / total if total else 0.0, lid.latin_share(t), delta=1e-4)
                n += 1
        self.assertEqual(n, 17)


# ---------------------------------------------------------------- language ID
def lid_row(lid_lang, share, lid2_lang, share2, verdict="agree"):
    return {"verdict": verdict, "lid_lang": lid_lang, "vote_share": share, "lid2_lang": lid2_lang, "lid2_share": share2}


class TestLid(unittest.TestCase):
    def e(self, row, lang="bn"):
        return iq.lid_eval(row, lang, CFG)

    def test_both_name_the_same_other_language_with_enough_share_fail(self):
        conf, judged, fail, split = self.e(lid_row("hi", "0.9", "hi", "0.7"))
        self.assertEqual((judged, fail, split), (True, True, False))
        self.assertAlmostEqual(conf, 0.1)  # reported score: min(1 - 0.9, 1 - 0.7)

    def test_share_line_is_inclusive_for_both_models(self):
        self.assertTrue(self.e(lid_row("hi", "0.6", "hi", "0.6"))[2])
        self.assertFalse(self.e(lid_row("hi", "0.6", "hi", "0.59"))[2])
        self.assertFalse(self.e(lid_row("hi", "0.59", "hi", "0.99"))[2])

    def test_a_model_naming_the_pack_language_never_fails_whatever_its_share(self):
        self.assertEqual(self.e(lid_row("bn", "0.2", "bn", "0.2"))[1:], (True, False, False))  # judged, passes
        self.assertEqual(self.e(lid_row("bn", "0.9", "hi", "0.95"))[1:], (True, False, True))  # one model alone: split
        self.assertEqual(self.e(lid_row("hi", "0.95", "bn", "0.3"))[1:], (True, False, True))

    def test_models_naming_different_other_languages_are_split_not_removed(self):
        self.assertEqual(self.e(lid_row("hi", "0.9", "mr", "0.9"))[1:], (True, False, True))

    def test_either_model_abstaining_is_not_judged(self):
        conf, judged, fail, split = self.e(lid_row("other:doi_Deva", "1.0", "hi", "0.9"))
        self.assertEqual((judged, fail, split), (False, False, False))
        self.assertAlmostEqual(conf, 0.1)  # still reported, from the model that voted
        self.assertEqual(self.e(lid_row("hi", "0.9", "other:abc", "0.9"))[1:], (False, False, False))
        self.assertIsNone(self.e(lid_row("other:a", "0.9", "other:b", "0.9"))[0])

    def test_verdicts_that_are_not_judged(self):
        for v in ("short", "other_script", "short_disagree"):
            self.assertEqual(self.e(lid_row("hi", "0.9", "hi", "0.9", verdict=v)), (None, False, False, False), v)

    def test_empty_glotlid_result_on_an_unjudged_verdict_does_not_raise(self):
        # real #1061 rows: lid2_lang is empty when the verdict is short or other_script; those documents are not judged
        for v in ("short", "other_script"):
            self.assertEqual(self.e(lid_row("", "", "", "", verdict=v)), (None, False, False, False), v)
            self.assertEqual(self.e(lid_row("bn", "0.9", "", "", verdict=v)), (None, False, False, False), v)

    def test_conf_is_the_min_of_the_votes(self):
        self.assertAlmostEqual(iq.lid_conf(lid_row("bn", "0.9", "bn", "0.8"), "bn", CFG), 0.8)
        self.assertAlmostEqual(iq.lid_conf(lid_row("bn", "0.9", "hi", "0.7"), "bn", CFG), 0.3)

    def test_missing_glotlid_result_is_an_error_not_a_pass(self):
        with self.assertRaises(iq.RunError):
            self.e(lid_row("bn", "0.9", "", ""))
        with self.assertRaises(iq.RunError):
            iq.lid_conf({"verdict": "agree", "lid_lang": "bn", "vote_share": "0.9"}, "bn", CFG)
        with self.assertRaises(iq.RunError):
            self.e(lid_row("", "", "bn", "0.9"))

    def test_csv_without_the_glotlid_columns_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ind-bn-fw2_lang.csv"
            f.write_text("doc_id,part,verdict,lid_lang,vote_share\nx,Part_1,agree,bn,0.9\n", encoding="utf-8")
            with self.assertRaises(iq.RunError) as cm:
                iq.load_lid(f)
            self.assertIn("lid2_lang", str(cm.exception))


# ---------------------------------------------------------------- line keys and boilerplate
class TestLineKeys(unittest.TestCase):
    def key(self, line):
        return iq.line_key(line)

    def test_zwnj_only_difference_gives_distinct_keys(self):
        self.assertNotEqual(self.key("ক" + ZWNJ + "খ গ"), self.key("কখ গ"))
        self.assertNotEqual(self.key("ক" + ZWJ + "খ গ"), self.key("কখ গ"))

    def test_ligature_is_not_folded(self):
        self.assertNotEqual(self.key("ﬁne"), self.key("fine"))

    def test_digits_all_map_to_zero(self):
        self.assertEqual(self.key("পৃষ্ঠা ১২৩"), self.key("পৃষ্ঠা ৪৫৬"))
        self.assertEqual(self.key("পৃষ্ঠা ১২৩"), self.key("পৃষ্ঠা 789"))
        self.assertEqual(self.key("page १२"), self.key("page 00"))
        self.assertNotEqual(self.key("পৃষ্ঠা ১২৩"), self.key("পৃষ্ঠা ১২৩৪"))

    def test_whitespace_collapsed_and_latin_lowercased(self):
        self.assertEqual(self.key("Read   More\t Now"), self.key("read more now"))
        self.assertNotEqual(self.key("কখ"), self.key("কখ" + " ."))

    def test_lines_need_a_letter(self):
        lines = iq.lines_of("১২৩\n।। ,\n\nকখ\n  \nab 12")
        self.assertEqual([n for _, n in lines], [2, 5])  # "কখ" and "ab 12"

    def test_line_chars_are_collapsed_length(self):
        self.assertEqual(iq.lines_of("ক   খ")[0][1], 3)

    def test_text_is_nfc(self):
        a = "ক়"  # ক + nukta
        b = unicodedata.normalize("NFC", a)
        self.assertEqual(iq.lines_of(a), iq.lines_of(b))


def df_of(texts):
    return iq.df_from_texts(texts)


class TestBoilerplate(unittest.TestCase):
    def setUp(self):
        self.shared = "এই লাইন সব পাতায় আছে"
        self.texts = [f"{self.shared}\nউপরের ভিন্ন কথা {w}\n" for w in ["ক", "খ", "গ", "ঘ", "ঙ"]]

    def test_line_in_enough_other_docs_is_boilerplate(self):
        df = df_of(self.texts)  # the shared line is in 5 distinct docs
        bp = iq.bp_of_text(self.texts[0], df, in_df=True, cfg=CFG)
        shared = len(self.shared)
        other = len("উপরের ভিন্ন কথা ক")
        self.assertAlmostEqual(bp, shared / (shared + other))

    def test_self_is_excluded(self):
        # shared line is in exactly 3 docs (A, B, C): for A the others are 2 -> not boilerplate; for an outside doc 3 -> is
        texts = [f"{self.shared}\nভিন্ন {w}\n" for w in "কখগ"] + ["অন্য কথা\n", "আরও অন্য কথা\n"]
        df = df_of(texts)
        self.assertEqual(iq.bp_of_text(texts[0], df, in_df=True, cfg=CFG), 0.0)
        outside = iq.bp_of_text(f"{self.shared}\nনতুন লাইন\n", df, in_df=False, cfg=CFG)
        self.assertAlmostEqual(outside, len(self.shared) / (len(self.shared) + len("নতুন লাইন")))

    def test_exactly_three_others_is_enough(self):
        texts = [f"{self.shared}\nভিন্ন {w}\n" for w in "কখগঘ"]  # 4 docs: three others for each
        df = df_of(texts)
        self.assertGreater(iq.bp_of_text(texts[0], df, in_df=True, cfg=CFG), 0.0)

    def test_duplicate_texts_count_once(self):
        a = f"{self.shared}\nএকটি নিজস্ব লাইন\n"
        b = f"{self.shared}\nআরেকটি লাইন\n"
        df = df_of([a, b, b, b, b])  # three copies of b more: distinct texts are a and b only
        self.assertEqual(iq.bp_of_text(a, df, in_df=True, cfg=CFG), 0.0)  # one other doc (b), not four
        # and the table says df = 2 for the shared line
        key = iq.lines_of(a)[0][0]
        self.assertEqual(int(df.count(np.array([key], dtype=np.uint64))[0]), 2)

    def test_repeated_line_in_one_doc_counts_each_time_but_df_once(self):
        doc = f"{self.shared}\n{self.shared}\nভিন্ন কথা\n"
        texts = [doc] + [f"{self.shared}\nঅন্য {w}\n" for w in "কখগ"]
        df = df_of(texts)
        key = iq.lines_of(doc)[0][0]
        self.assertEqual(int(df.count(np.array([key], dtype=np.uint64))[0]), 4)
        bp = iq.bp_of_text(doc, df, in_df=True, cfg=CFG)
        self.assertAlmostEqual(bp, 2 * len(self.shared) / (2 * len(self.shared) + len("ভিন্ন কথা")))

    def test_no_counted_lines_is_zero(self):
        df = df_of(self.texts)
        self.assertEqual(iq.bp_of_text("১২৩\n।", df, in_df=False, cfg=CFG), 0.0)

    def test_fail_line_is_at_or_above_half(self):
        self.assertTrue(iq.bp_fails(0.5, CFG))
        self.assertFalse(iq.bp_fails(0.4999, CFG))


# ---------------------------------------------------------------- Kneser-Ney
def toks(*seqs):
    return [np.array(s, dtype=np.int32) for s in seqs]


class TestKneserNey(unittest.TestCase):
    V = 6

    def model(self, docs=None, vocab=None):
        docs = docs or toks([0, 1], [0, 2], [0, 1])
        return iq.train_kn(docs, vocab or self.V, CFG)

    def p(self, m, prev, cur):
        return float(m.prob(np.array([prev]), np.array([cur]))[0])

    def test_hand_computed_probabilities(self):
        m = self.model()
        # bigrams: (BOS,0)x3 (0,1)x2 (0,2)x1; B = 3 types; Pcont(w) = (N1+(.w) + 1) / (B + V)
        self.assertAlmostEqual(self.p(m, 0, 1), 1.25 / 3 + 0.75 * 2 / 3 * (2 / 9))
        self.assertAlmostEqual(self.p(m, 0, 2), 0.25 / 3 + 0.75 * 2 / 3 * (2 / 9))
        self.assertAlmostEqual(self.p(m, 0, 3), 0.75 * 2 / 3 * (1 / 9))
        self.assertAlmostEqual(self.p(m, 3, 1), 2 / 9)  # unseen context: P_cont
        self.assertAlmostEqual(self.p(m, iq_bos(), 0), 2.25 / 3 + 0.75 * 1 / 3 * (2 / 9))

    def test_sums_to_one_for_seen_and_unseen_contexts(self):
        m = self.model(toks([0, 1, 2, 3], [1, 2, 2], [4, 5, 0, 1], [0, 1]))
        for prev in [iq_bos(), 0, 1, 2, 3, 4, 5]:  # BOS and seen contexts; 3 and 5 are only followed once or never
            total = sum(self.p(m, prev, w) for w in range(self.V))
            self.assertAlmostEqual(total, 1.0, msg=f"context {prev}")
        m2 = self.model(toks([0, 1]))
        for prev in [2, 3, 4, 5]:  # never seen as a context
            self.assertAlmostEqual(sum(self.p(m2, prev, w) for w in range(self.V)), 1.0)

    def test_p_cont_sums_to_one(self):
        m = self.model(toks([0, 1, 2], [3, 3, 4]))
        self.assertAlmostEqual(float(m.pcont[:self.V].sum()), 1.0)

    def test_empty_training_is_uniform(self):
        m = iq.train_kn([], self.V, CFG)
        self.assertAlmostEqual(self.p(m, 0, 1), 1 / self.V)

    def test_ln_ppl_is_minus_mean_log_prob(self):
        m = self.model()
        doc = np.array([0, 1] * 15, dtype=np.int32)
        prev = np.concatenate([[iq_bos()], doc[:-1]])
        expect = -float(np.mean(np.log(m.prob(prev, doc))))
        self.assertAlmostEqual(iq.ln_ppl(m, doc, CFG), expect)

    def test_short_doc_has_no_perplexity(self):
        m = self.model()
        self.assertTrue(np.isnan(iq.ln_ppl(m, np.array([0, 1] * 9, dtype=np.int32), CFG)))  # 18 tokens < 20
        self.assertFalse(np.isnan(iq.ln_ppl(m, np.array([0, 1] * 10, dtype=np.int32), CFG)))  # exactly 20

    def test_chunked_counting_equals_one_pass(self):
        rng = np.random.default_rng(1)
        docs = [rng.integers(0, self.V, size=int(rng.integers(1, 30))).astype(np.int32) for _ in range(50)]
        a = iq.bigram_counts(docs, CFG, chunk_tokens=10 ** 9)
        b = iq.bigram_counts(docs, CFG, chunk_tokens=40)
        self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
        self.assertEqual(int(a[1].sum()), sum(len(d) for d in docs))


def iq_bos():
    return CFG["tokenizer"]["bos_id"]


class TestFolds(unittest.TestCase):
    def test_fold_rule(self):
        for d in ["a", "doc-1", "0123456789abcdef", "বাংলা"]:
            want = int(hashlib.sha256(d.encode("utf-8")).hexdigest()[:16], 16) % 2
            self.assertEqual(iq.fold_of(d, 2), want)
        folds = {iq.fold_of(f"id{i}", 2) for i in range(50)}
        self.assertEqual(folds, {0, 1})

    def test_no_doc_is_scored_by_its_own_fold_model(self):
        # fold 0 learns the pattern 0 1 0 1 ..., fold 1 learns 3 4 3 4 ...
        a = np.array([0, 1] * 30, dtype=np.int32)
        b = np.array([3, 4] * 30, dtype=np.int32)
        models = [iq.train_kn([a] * 5, 6, CFG), iq.train_kn([b] * 5, 6, CFG)]
        docs = [a, b, a, b]
        folds = np.array([0, 1, 0, 1])
        T = np.concatenate(docs)
        off = np.concatenate([[0], np.cumsum([len(d) for d in docs])])
        got, _ = iq.cross_fit_ppl(models, folds, T, off, CFG)
        for i, (d, f) in enumerate(zip(docs, folds)):
            other = iq.ln_ppl(models[1 - f], d, CFG)
            own = iq.ln_ppl(models[f], d, CFG)
            self.assertAlmostEqual(got[i], other)
            self.assertGreater(got[i], own + 1.0)  # the other fold's model fits it much worse

    def test_cross_fit_handles_empty_and_short_docs(self):
        models = [iq.train_kn([np.array([0, 1] * 30, dtype=np.int32)], 6, CFG)] * 2
        docs = [np.array([], dtype=np.int32), np.array([0, 1] * 5, dtype=np.int32), np.array([0, 1] * 12, dtype=np.int32)]
        T = np.concatenate(docs)
        off = np.concatenate([[0], np.cumsum([len(d) for d in docs])])
        got, _ = iq.cross_fit_ppl(models, np.array([0, 1, 0]), T, off, CFG)
        self.assertTrue(np.isnan(got[0]) and np.isnan(got[1]))
        self.assertFalse(np.isnan(got[2]))


class TestZ(unittest.TestCase):
    def test_median_mad_and_z(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 8)  # median 3, MAD 1
        st = iq.fit_z(scores, CFG)
        self.assertAlmostEqual(st["median"], 3.0)
        self.assertAlmostEqual(st["mad"], 1.0)
        self.assertAlmostEqual(iq.z_of(3 + 3 * 1.4826, st, CFG), 3.0, places=6)
        self.assertFalse(iq.ppl_fails(4.0, CFG))  # exactly the line does not fail
        self.assertTrue(iq.ppl_fails(iq.z_of(9.0, st, CFG), CFG))  # z = 4.05
        self.assertFalse(iq.ppl_fails(iq.z_of(8.9, st, CFG), CFG))  # z = 3.98
        self.assertFalse(iq.ppl_fails(iq.z_of(7.5, st, CFG), CFG))  # z = 3.03: the line is 4

    def test_sensitivity_counts_strictly_above_each_line(self):
        def row(z, keep_other=0):
            return {"n_tokens": "10", "fail_lid": "0", "fail_script": str(keep_other), "fail_bp": "0", "judged_ppl": "1", "z_ppl": z}
        rows = [row("3.0000"), row("4.0000"), row("4.0001"), row("5.0000"), row("6.5"), row("0.1", keep_other=1)]
        got = {r["z_line"]: r for r in iq.z_sensitivity(rows, "bn", "all", CFG)}
        self.assertEqual([int(got[t]["removed_docs"]) for t in ("3", "4", "5")], [5, 4, 2])  # the script fail is in every line
        self.assertEqual([int(got[t]["fail_ppl_docs"]) for t in ("3", "4", "5")], [4, 3, 1])
        self.assertEqual(int(got["4"]["removed_tokens"]), 40)

    def test_too_few_docs_or_zero_mad_not_judged(self):
        self.assertIsNone(iq.fit_z(np.array([1.0, 2.0, 3.0]), CFG))
        self.assertIsNone(iq.fit_z(np.array([2.0] * 40), CFG))
        self.assertFalse(iq.ppl_fails(None, CFG))

    def test_nan_scores_are_ignored(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 8 + [float("nan")] * 10)
        self.assertAlmostEqual(iq.fit_z(scores, CFG)["median"], 3.0)




# ---------------------------------------------------------------- scored positions: the own-script mask
class TestMask(unittest.TestCase):
    def test_bytes_own_script(self):
        self.assertTrue(iq.bytes_own_script("কি".encode("utf-8"), "Bengali"))
        self.assertTrue(iq.bytes_own_script(" ক".encode("utf-8"), "Bengali"))
        self.assertFalse(iq.bytes_own_script("कि".encode("utf-8"), "Bengali"))
        self.assertFalse(iq.bytes_own_script(b" hello 123", "Bengali"))
        self.assertFalse(iq.bytes_own_script("১২৩ ।".encode("utf-8"), "Bengali"))  # digits and danda are no letters
        self.assertFalse(iq.bytes_own_script(ZWJ.encode("utf-8"), "Bengali"))

    def test_character_cut_at_the_end_of_a_token(self):
        k = "ক".encode("utf-8")  # E0 A6 95
        self.assertTrue(iq.bytes_own_script(b"ab" + k[:2], "Bengali"))   # E0 A6: Bengali block
        self.assertFalse(iq.bytes_own_script(b"ab" + k[:2], "Tamil"))
        self.assertFalse(iq.bytes_own_script(b"ab" + k[:1], "Bengali"))  # a lone lead byte cannot be told
        self.assertTrue(iq.bytes_own_script("கசட".encode("utf-8")[:-1] , "Tamil"))
        self.assertFalse(iq.bytes_own_script(k[2:], "Bengali"))          # starts mid-character

    def test_ln_ppl_over_masked_positions_only(self):
        m = iq.train_kn(toks([0, 1, 2, 3], [0, 1, 2, 4]), 6, CFG)
        doc = np.array([0, 1, 2, 3] * 10, dtype=np.int32)
        mask = np.zeros(CFG["tokenizer"]["key_base"], dtype=bool)
        mask[[1, 2]] = True
        prev = np.concatenate([[iq_bos()], doc[:-1]])
        lp = np.log(m.prob(prev, doc))
        self.assertAlmostEqual(iq.ln_ppl(m, doc, CFG, mask), -float(lp[np.isin(doc, [1, 2])].mean()))
        self.assertAlmostEqual(iq.ln_ppl(m, doc, CFG), -float(lp.mean()))
        self.assertTrue(np.isnan(iq.ln_ppl(m, doc[:30], CFG, mask)))  # 15 scored positions < 20
        got, n = iq.cross_fit_ppl([m, m], np.array([0]), doc, np.array([0, len(doc)]), CFG, mask)
        self.assertAlmostEqual(got[0], iq.ln_ppl(m, doc, CFG, mask))
        self.assertEqual(int(n[0]), 20)

    def test_context_token_is_kept_even_when_it_is_not_scored(self):
        m = iq.train_kn(toks([0, 1], [0, 1], [3, 1]), 6, CFG)
        doc = np.array([0, 1, 3, 1] * 12, dtype=np.int32)
        mask = np.zeros(CFG["tokenizer"]["key_base"], dtype=bool)
        mask[1] = True
        want = -np.mean([np.log(m.prob(np.array([a]), np.array([1]))[0]) for a in [0, 3] * 12])
        self.assertAlmostEqual(iq.ln_ppl(m, doc, CFG, mask), float(want))


# ---------------------------------------------------------------- joiners through the whole path
class TestJoiners(unittest.TestCase):
    def test_zwj_zwnj_survive_nfc_and_reach_the_line_key(self):
        raw = "ক" + ZWNJ + "খ গ\nক" + ZWJ + "ষ"
        plain = raw.replace(ZWNJ, "").replace(ZWJ, "")
        self.assertEqual(iq.nfc(raw), raw)
        self.assertEqual(sum(c in (ZWJ, ZWNJ) for c in iq.nfc(raw)), 2)
        self.assertNotEqual(iq.lines_of(raw), iq.lines_of(plain))
        self.assertNotEqual([k for k, _ in iq.lines_of(raw)], [k for k, _ in iq.lines_of(plain)])
        self.assertNotEqual(iq.text_hash(raw), iq.text_hash(plain))
        self.assertEqual(iq.letter_stats(raw, "Bengali")[:2], iq.letter_stats(plain, "Bengali")[:2])  # in no letter count
        self.assertEqual(iq.lines_of(raw)[0][1], len("ক" + ZWNJ + "খ গ"))  # and kept in the line's characters


# ---------------------------------------------------------------- output guards
class TestWriters(unittest.TestCase):
    def refuses(self, rows, cols):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                iq.write_csv(Path(d) / "x.csv", rows, cols)
            self.assertFalse((Path(d) / "x.csv").exists())

    def test_refuses_text_column(self):
        self.refuses([{"doc_id": "a", "text": "t"}], ["doc_id", "text"])
        self.refuses([{"doc_id": "a", "text": "t"}], ["doc_id"])  # not even through an extra key

    def test_refuses_text_columns_by_other_names_and_spaces(self):
        self.refuses([{"doc_id": "a", " text": "abc"}], ["doc_id", " text"])
        self.refuses([{"doc_id": "a", "excerpt": "abc"}], ["doc_id", "excerpt"])
        self.refuses([{"doc_id": "a", "Text ": "abc"}], ["doc_id"])

    def test_refuses_indic_script_in_any_cell(self):
        self.refuses([{"doc_id": "a", "note": "আমি"}], ["doc_id", "note"])
        self.refuses([{"doc_id": "a", " text": "আমি"}], ["doc_id", " text"])
        self.refuses([{"doc_id": "a", "excerpt": "आम"}], ["doc_id", "excerpt"])
        self.refuses([{"doc_id": "আমি"}], ["doc_id"])  # even an id column
        self.refuses([{"doc_id": "a", "n": "\ua8e5"}], ["doc_id", "n"])  # Devanagari Extended
        self.refuses([{"doc_id": "a", "n": "\u1cd5"}], ["doc_id", "n"])  # Vedic Extensions
        self.refuses([{"doc_id": "আমি"}], ["doc_id"])

    def test_refuses_a_long_cell_except_in_id_and_code_columns(self):
        self.refuses([{"doc_id": "a", "note": "x" * 121}], ["doc_id", "note"])
        with tempfile.TemporaryDirectory() as d:
            iq.write_csv(Path(d) / "ok.csv", [{"doc_id": "a" * 200, "failed": "lid;script", "note": "x" * 120}], ["doc_id", "failed", "note"])
            iq.write_csv(Path(d) / "ok2.csv", [{"removed_top_disease_codes": "C1:1; " * 30}], ["removed_top_disease_codes"])

    def test_md_table_refuses_too(self):
        for rows, cols in (([{"a": "আমি"}], ["a"]), ([{"text": "t"}], ["text"]), ([{"a": "x" * 130}], ["a"])):
            with self.assertRaises(ValueError):
                iq.md_table(rows, cols)
        self.assertIn("| 1 |", iq.md_table([{"a": 1}], ["a"]))

    def test_writes_plain_rows(self):
        with tempfile.TemporaryDirectory() as d:
            iq.write_csv(Path(d) / "x.csv", [{"doc_id": "a", "n": 1, "lid_lang": "other:doi_Deva"}], ["doc_id", "n", "lid_lang"])
            self.assertEqual(iq.read_csv(Path(d) / "x.csv"), [{"doc_id": "a", "n": "1", "lid_lang": "other:doi_Deva"}])

    def test_excerpts_go_to_a_scratch_folder_only(self):
        with tempfile.TemporaryDirectory() as d:
            iq.write_private_excerpt(Path(d) / "read_bn", "abc", "pack=x", "আমি ভাত", 1500)
            self.assertIn("আমি", (Path(d) / "read_bn" / "abc.txt").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            iq.write_private_excerpt(HERE / "read_bn", "abc", "pack=x", "আমি", 10)
        self.assertFalse((HERE / "read_bn").exists())


# ---------------------------------------------------------------- the #1061 fixture
LID_1061_COLS = ["doc_id", "part", "script_share", "letters", "latin_share", "lid_lang", "lid_label", "vote_share",
                 "marker_lang", "verdict", "found_lang", "sign_letters", "lid2_lang", "lid2_label", "lid2_share"]


def purity_class(r, lang):
    """The five classes of lang_label_check.purity_class (#1061, c4989164), copied so the test needs no checkout."""
    if r["verdict"] in ("short", "other_script"):
        return r["verdict"]
    if r["lid_lang"] == r["lid2_lang"] == lang:
        return "both_say_pack"
    if r["lid_lang"] == r["lid2_lang"]:
        return "both_say_other"
    return "models_split"


class TestFixture1061(unittest.TestCase):
    def test_lid_fails_are_exactly_both_say_other_with_enough_share(self):
        rows = [
            ("d1", "agree", "hi", "hin_Deva", "0.95", "hi", "hin_Deva", "0.92"),
            ("d2", "agree", "hi", "hin_Deva", "0.30", "hi", "hin_Deva", "0.30"),          # both say pack, low share: passes
            ("d3", "mislabelled", "mr", "mar_Deva", "0.90", "mr", "mar_Deva", "0.85"),   # both say other: fails
            ("d4", "uncertain", "hi", "hin_Deva", "0.70", "mr", "mar_Deva", "0.90"),      # models split: reported only
            ("d5", "uncertain", "mr", "mar_Deva", "0.65", "hi", "hin_Deva", "0.60"),      # split
            ("d6", "short", "", "", "", "", "", ""),
            ("d7", "other_script", "", "", "", "", "", ""),
            ("d8", "agree", "other:doi_Deva", "doi_Deva", "0.9", "hi", "hin_Deva", "0.9"),  # one abstains: not judged
            ("d9", "agree", "hi", "hin_Deva", "0.55", "mr", "mar_Deva", "0.50"),          # split
            ("d10", "uncertain", "mr", "mar_Deva", "0.55", "mr", "mar_Deva", "0.90"),     # both say other, one share < 0.6: passes
            ("d11", "short_disagree", "mr", "mar_Deva", "0.9", "mr", "mar_Deva", "0.9"),   # not judged
            ("d12", "uncertain", "mr", "mar_Deva", "0.60", "mr", "mar_Deva", "0.60"),     # exactly 0.6: fails
        ]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ind-hi-fw2_lang.csv"
            with open(f, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(LID_1061_COLS)
                for doc, verdict, l1, lab1, s1, l2, lab2, s2 in rows:
                    w.writerow([doc, "Part_1", "0.99", "100", "0.01", l1, lab1, s1, "unknown", verdict, "", "", l2, lab2, s2])
            table = iq.load_lid(f)
            data = iq.read_csv(f)
        self.assertEqual(list(data[0]), LID_1061_COLS)
        ev = {d: iq.lid_eval(r, "hi", CFG) for d, r in table.items()}
        self.assertEqual({d for d, e in ev.items() if e[2]}, {"d3", "d12"})
        self.assertEqual({d for d, e in ev.items() if not e[1]}, {"d6", "d7", "d8", "d11"})
        self.assertEqual({d for d, e in ev.items() if e[3]}, {"d4", "d5", "d9"})
        for r in data:
            cls = purity_class(r, "hi")
            if ev[r["doc_id"]][2]:
                self.assertEqual(cls, "both_say_other", r["doc_id"])
            if cls == "models_split":
                self.assertFalse(ev[r["doc_id"]][2], r["doc_id"])


# ---------------------------------------------------------------- the whole pipeline on synthetic parquet
def make_docs(n, seed, footer_every=5):
    rng = random.Random(seed)
    docs = []
    for i in range(n):
        lines = [" ".join(rng.choice(BN_WORDS) for _ in range(8)) for _ in range(rng.randint(3, 7))]
        if footer_every and i % footer_every == 0:
            lines.append(FOOTER)
        docs.append("\n".join(lines))
    return docs


def odd_docs(n, seed):
    """Real Bengali letters in no real words: far from what the models saw."""
    rng = random.Random(seed)
    letters = "কখগঘচছজঝটঠডঢতথদধনপফবভমযরলশষসহ"
    return ["\n".join(" ".join("".join(rng.choice(letters) for _ in range(5)) for _ in range(8)) for _ in range(4)) for _ in range(n)]


EN = "the quick brown fox jumps over the lazy dog again and again " * 3
SHARED3 = "তিনটি পাতায় এই লাইন আছে"
HELD_LINE = "শুধু হেল্ডআউট লাইন এখানে আছে"


def byte_tokenizer(texts, path, vocab=600):
    """A tiny byte-level BPE with the NFC normaliser, like the real p1536 tokenizer."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=vocab, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[]))
    tok.save(str(path))
    return tok


def write_pack(cap1, pack, part, ids, texts):
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = Path(cap1) / pack / part
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"doc_id": ids, "text": texts, "url": [""] * len(ids)}), d / "part-00000.parquet")


def make_cfg(tok_path, tok):
    cfg = iq.load_config()
    cfg["tokenizer"] = dict(cfg["tokenizer"], path=str(tok_path), sha256=None, vocab_size=tok.get_vocab_size())
    return cfg


def write_lid_csv(path, rows):
    """rows: (doc_id, part, verdict, lid_lang, share, lid2_lang, share2) in #1061's layout."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(LID_1061_COLS)
        for d, part, verdict, l1, s1, l2, s2 in rows:
            w.writerow([d, part, "1.0", "50", "0.0", l1, "", s1, "unknown", verdict, "", "", l2, "", s2])


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="iq_test_"))
        cls.cap1, cls.lid, cls.work, cls.out = (cls.tmp / n for n in ("cap1", "lid", "work", "out"))
        cls.lid.mkdir()
        part1 = make_docs(160, 1)
        for i in (1, 2, 3):
            part1[i] += "\n" + SHARED3  # in exactly three Part_1 documents
        english = [EN for _ in range(6)]
        mixed = [" ".join(["আমি ভাত খাই", "this is a sentence in english"] * 6)]
        short = ["আমি", "১২৩ ।"]
        held = make_docs(12, 2) + [english[0], short[0]]
        held += [HELD_LINE + "\n" + t for t in make_docs(5, 7, footer_every=None)]                 # 14..18: a line only Heldout has, in 5 documents
        held += [SHARED3 + "\n" + make_docs(1, 8, footer_every=None)[0]]                           # 19: a line in exactly 3 Part_1 documents
        held += odd_docs(40, 9)                                                 # 20..59
        cls.part1, cls.held = part1 + english + mixed + short, held
        cls.ids1 = [f"p1-{i:04d}" for i in range(len(cls.part1))]
        cls.ids2 = [f"ho-{i:04d}" for i in range(len(held))]
        write_pack(cls.cap1, "ind-bn-fw2", "Part_1", cls.ids1, cls.part1)
        write_pack(cls.cap1, "ind-bn-fw2", "Heldout", cls.ids2, held)
        cls.tok_path = cls.tmp / "tokenizer.json"
        cls.tok = byte_tokenizer(cls.part1 + held, cls.tok_path)
        cls.cfg = make_cfg(cls.tok_path, cls.tok)
        # language-ID rows in #1061's layout: Hindi by both models for two documents; the others say bn
        cls.lid_other = {cls.ids1[3], cls.ids1[7]}
        cls.lid_split, cls.lid_abstain, cls.lid_lowother, cls.lid_lowpack = cls.ids1[11], cls.ids1[13], cls.ids1[15], cls.ids1[17]
        lid_rows = []
        for part, ids, texts in (("Part_1", cls.ids1, cls.part1), ("Heldout", cls.ids2, held)):
            for d, t in zip(ids, texts):
                own = sum(0x0980 <= ord(c) <= 0x09FF and unicodedata.category(c)[0] in "LM" for c in t)
                if own < 20:
                    lid_rows.append((d, part, "short", "", "", "", ""))
                elif d in cls.lid_other:
                    lid_rows.append((d, part, "mislabelled", "hi", "0.9", "hi", "0.9"))
                elif d == cls.lid_split:
                    lid_rows.append((d, part, "uncertain", "bn", "0.9", "hi", "0.9"))
                elif d == cls.lid_abstain:
                    lid_rows.append((d, part, "agree", "other:doi_Deva", "1.0", "bn", "0.9"))
                elif d == cls.lid_lowother:
                    lid_rows.append((d, part, "uncertain", "hi", "0.5", "hi", "0.9"))
                elif d == cls.lid_lowpack:
                    lid_rows.append((d, part, "agree", "bn", "0.3", "bn", "0.3"))
                else:
                    lid_rows.append((d, part, "agree", "bn", "0.95", "bn", "0.9"))
        write_lid_csv(cls.lid / "ind-bn-fw2_lang.csv", lid_rows)
        iq.run(cls.cfg, cls.cap1, cls.lid, cls.work, ["ind-bn-fw2"], procs=1, no_lid=False)
        iq.table(cls.cfg, cls.work, cls.out, packs=["ind-bn-fw2"])
        cls.rows = {r["doc_id"]: r for r in iq.read_csv(cls.work / "ind-bn-fw2_quality.csv")}
        cls.stats_json = json.loads((cls.work / "bn_stats.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def load_models(self):
        return [iq.KNModel.load(self.work / f"bn_f{k}.npz", self.cfg) for k in (0, 1)]

    def test_every_doc_has_a_row_once(self):
        self.assertEqual(sorted(self.rows), sorted(self.ids1 + self.ids2))
        self.assertEqual(len(iq.read_csv(self.work / "ind-bn-fw2_quality.csv")), len(self.ids1) + len(self.ids2))

    def test_columns(self):
        r = next(iter(self.rows.values()))
        self.assertEqual(list(r), iq.QUALITY_COLS)
        self.assertIn("all_letters", r)
        self.assertNotIn("letters", r)

    def test_english_docs_fail_script_and_have_no_perplexity(self):
        for d in self.ids1[160:166]:
            self.assertEqual(self.rows[d]["fail_script"], "1", d)
            self.assertEqual(self.rows[d]["keep"], "0")
            self.assertEqual((self.rows[d]["ppl_tokens"], self.rows[d]["ln_ppl"], self.rows[d]["judged_ppl"]), ("0", "", "0"))

    def test_clean_docs_pass_script_and_mostly_kept(self):
        clean = self.ids1[:160]
        self.assertTrue(all(self.rows[d]["fail_script"] == "0" for d in clean))
        self.assertGreater(sum(self.rows[d]["keep"] == "1" for d in clean), 120)

    def test_lid_failures_are_the_two_hindi_docs(self):
        self.assertEqual({d for d, r in self.rows.items() if r["fail_lid"] == "1"}, self.lid_other)
        for d in self.lid_other:
            self.assertAlmostEqual(float(self.rows[d]["lid_conf"]), 0.1)
            self.assertEqual(self.rows[d]["lid_verdict"], "mislabelled")

    def test_split_abstain_and_low_share_docs_are_not_removed_for_lid(self):
        r = self.rows[self.lid_split]
        self.assertEqual((r["lid_split"], r["fail_lid"], r["judged_lid"]), ("1", "0", "1"))
        r = self.rows[self.lid_abstain]
        self.assertEqual((r["lid_split"], r["fail_lid"], r["judged_lid"]), ("0", "0", "0"))
        r = self.rows[self.lid_lowother]  # both say hi, but one share is 0.5
        self.assertEqual((r["fail_lid"], r["judged_lid"]), ("0", "1"))
        r = self.rows[self.lid_lowpack]  # both say the pack's language with a low share: no longer a fail
        self.assertEqual((r["fail_lid"], r["judged_lid"], r["lid_split"]), ("0", "1", "0"))

    def test_short_docs_not_judged_by_lid(self):
        short = [d for d, r in self.rows.items() if r["lid_verdict"] == "short"]
        self.assertGreaterEqual(len(short), 3)
        for d in short:
            self.assertEqual((self.rows[d]["judged_lid"], self.rows[d]["fail_lid"]), ("0", "0"))

    def test_footer_is_boilerplate_in_part1_but_below_half(self):
        with_footer = [self.ids1[i] for i in range(0, 160, 5)]
        self.assertTrue(all(0 < float(self.rows[d]["bp"]) < 0.5 for d in with_footer))
        others = [self.ids1[i] for i in range(1, 160) if i % 5]  # includes the three documents with the shared line
        self.assertTrue(all(float(self.rows[d]["bp"]) == 0.0 for d in others))

    def test_heldout_lines_never_enter_the_line_counts(self):
        key = iq.lines_of(HELD_LINE)[0][0]
        keys = np.load(self.work / "ind-bn-fw2_df.npz")["keys"]
        self.assertNotIn(np.uint64(key), keys)  # in 5 Heldout documents, and still not counted
        for d in self.ids2[14:19]:
            self.assertEqual(float(self.rows[d]["bp"]), 0.0, d)

    def test_a_heldout_doc_does_not_subtract_itself(self):
        # SHARED3 is in exactly three Part_1 documents: for a Heldout document that is three OTHER documents
        r = self.rows[self.ids2[19]]
        line = len(SHARED3)
        self.assertGreater(float(r["bp"]), 0.0)
        # while for the Part_1 documents that hold it, the other two are not enough
        self.assertEqual(float(self.rows[self.ids1[1]]["bp"]), 0.0)

    def test_non_reference_part1_docs_still_get_a_score(self):
        mixed = self.rows[self.ids1[166]]  # p < 0.9: not a training document
        self.assertLess(float(mixed["p"]), 0.9)
        self.assertNotEqual(mixed["ln_ppl"], "")
        for d in self.lid_other | {self.lid_split, self.lid_abstain}:  # not training documents either
            self.assertNotEqual(self.rows[d]["ln_ppl"], "", d)

    def test_rows_have_no_text_and_no_indic_chars_in_any_csv(self):
        for r in self.rows.values():
            self.assertNotIn("text", r)
        files = list(self.work.glob("*.csv")) + list(self.out.glob("*.csv"))
        self.assertGreaterEqual(len(files), 6)
        for f in files:
            self.assertEqual(indic_chars_in(f.read_text(encoding="utf-8")), [], f.name)

    def test_by_lang_equals_sum_of_by_pack(self):
        by_pack = iq.read_csv(self.out / "indic_quality_by_pack.csv")
        by_lang = iq.read_csv(self.out / "indic_quality_by_lang.csv")
        self.assertEqual({r["part"] for r in by_lang}, {"Part_1", "Heldout", "all"})
        for r in by_lang:
            mine = [p for p in by_pack if p["lang"] == r["lang"] and p["part"] == r["part"]]
            for col in ("docs", "tokens_p1536", "removed_docs", "removed_tokens", "fail_lid_docs", "fail_script_docs",
                        "fail_ppl_docs", "fail_bp_docs", "only_script_docs", "lid_split_docs"):
                self.assertEqual(int(r[col]), sum(int(p[col]) for p in mine), col)
        allrow = [r for r in by_lang if r["part"] == "all"][0]
        self.assertEqual(int(allrow["lid_split_docs"]), 1)

    def test_removed_ids_are_exactly_the_removed_docs(self):
        ids = iq.read_csv(self.out / "indic_quality_removed_ids.csv")
        removed = {d for d, r in self.rows.items() if r["keep"] == "0"}
        self.assertEqual({r["doc_id"] for r in ids}, removed)
        self.assertEqual(list(ids[0]), ["pack", "part", "doc_id", "n_tokens", "lid_conf", "lid_lang", "lid2_lang", "p", "z_ppl", "bp", "failed"])

    def test_counts_by_part(self):
        by_pack = {r["part"]: r for r in iq.read_csv(self.out / "indic_quality_by_pack.csv")}
        self.assertEqual(int(by_pack["Part_1"]["docs"]), len(self.ids1))
        self.assertEqual(int(by_pack["Heldout"]["docs"]), len(self.ids2))
        self.assertEqual(int(by_pack["all"]["docs"]), len(self.ids1) + len(self.ids2))

    def test_z_sensitivity_matches_the_line_and_is_monotone(self):
        sens = iq.read_csv(self.out / "indic_quality_z_sensitivity.csv")
        by_lang = {r["part"]: r for r in iq.read_csv(self.out / "indic_quality_by_lang.csv")}
        for part in ("Part_1", "Heldout", "all"):
            rows = {r["z_line"]: r for r in sens if r["part"] == part}
            self.assertEqual(set(rows), {"3", "4", "5"})
            n = [int(rows[t]["removed_docs"]) for t in ("3", "4", "5")]
            self.assertTrue(n[0] >= n[1] >= n[2], n)
            self.assertEqual(rows["4"]["removed_docs"], by_lang[part]["removed_docs"])  # the configured line
            self.assertEqual(rows["4"]["removed_tokens"], by_lang[part]["removed_tokens"])
        z = [float(r["z_ppl"]) for r in self.rows.values() if r["z_ppl"] != ""]
        self.assertTrue(any(3 < v <= 4 for v in z) or any(v > 4 for v in z))

    def test_lid_by_verdict_table(self):
        rows = [r for r in iq.read_csv(self.out / "indic_quality_lid_by_verdict.csv") if r["part"] == "all"]
        by = {r["lid_verdict"]: r for r in rows}
        self.assertEqual(int(by["mislabelled"]["fail_lid_docs"]), 2)
        self.assertEqual(int(by["agree"]["fail_lid_docs"]), 0)
        self.assertGreaterEqual(int(by["uncertain"]["lid_split_docs"]), 1)

    def test_summary_json_has_per_pack_not_judged_ppl_and_no_errors(self):
        info = self.stats_json["packs_info"]["ind-bn-fw2"]
        nj = sum(r["judged_ppl"] == "0" for r in self.rows.values())
        self.assertEqual(info["not_judged_ppl"], nj)
        self.assertAlmostEqual(info["not_judged_ppl_pct"], 100 * nj / len(self.rows), places=2)
        self.assertEqual(self.stats_json["errors"], [])
        self.assertEqual(self.stats_json["z_fail"], 4.0)

    def test_reference_set_excludes_lid_failures_and_low_purity(self):
        self.assertGreater(min(self.stats_json["ref_docs"]), 10)
        self.assertEqual(sum(self.stats_json["ref_docs"]), self.stats_json["ref_docs_total"])
        self.assertLessEqual(self.stats_json["ref_docs_total"], 160 - 5)  # two Hindi, split, abstain, low-share-other

    def test_saved_models_equal_a_recount_of_the_fold_reference_docs(self):
        z = iq.load_stage1(self.work / "ind-bn-fw2_stage1.npz")
        bos, base = self.cfg["tokenizer"]["bos_id"], self.cfg["tokenizer"]["key_base"]
        for k in (0, 1):
            want = Counter()
            n_ref = 0
            for i, d in enumerate(z["doc_id"]):
                r = self.rows[str(d)]
                if (z["part"][i] == "Part_1" and z["fold"][i] == k and float(r["p"]) >= 0.9 and float(r["bp"]) < 0.5
                        and z["n_tokens"][i] >= 20 and r["lid_lang"] == "bn" and r["lid2_lang"] == "bn"):
                    n_ref += 1
                    prev = bos
                    for x in z["T"][z["off"][i]:z["off"][i + 1]].tolist():
                        want[prev * base + x] += 1
                        prev = x
            m = np.load(self.work / f"bn_f{k}.npz")
            got = dict(zip(m["ukeys"].tolist(), m["ucnt"].astype(int).tolist()))
            self.assertEqual(got, dict(want), k)
            self.assertEqual(n_ref, self.stats_json["ref_docs"][k])
            self.assertGreater(len(want), 100)

    def test_every_ln_ppl_is_the_other_folds_model_over_script_positions(self):
        z = iq.load_stage1(self.work / "ind-bn-fw2_stage1.npz")
        models = self.load_models()
        mask = iq.own_token_mask(self.tok, "Bengali", self.cfg)
        for s_, i_ in self.tok.get_vocab().items():  # the mask against an independent reading of the vocabulary
            text = self.tok.decode([i_])
            if "�" not in text:
                self.assertEqual(bool(mask[i_]), any(unicodedata.category(c)[0] in "LM" and 0x0980 <= ord(c) <= 0x09FF for c in text), s_)
        differs = 0
        for i, d in enumerate(z["doc_id"]):
            r, doc = self.rows[str(d)], z["T"][z["off"][i]:z["off"][i + 1]]
            self.assertEqual(int(r["ppl_tokens"]), int(mask[doc].sum()))
            want = iq.ln_ppl(models[1 - int(z["fold"][i])], doc, self.cfg, mask)
            if np.isnan(want):
                self.assertEqual(r["ln_ppl"], "")
                continue
            self.assertAlmostEqual(float(r["ln_ppl"]), want, places=3, msg=str(d))
            differs += abs(iq.ln_ppl(models[int(z["fold"][i])], doc, self.cfg, mask) - want) > 1e-3
        self.assertGreater(differs, 50)  # scoring by the own fold's model would have been visibly different

    def test_z_statistics_come_from_part1_only(self):
        z = self.stats_json["z_stats"]
        p1 = np.array([float(r["ln_ppl"]) for r in self.rows.values() if r["part"] == "Part_1" and r["ln_ppl"] != ""])
        every = np.array([float(r["ln_ppl"]) for r in self.rows.values() if r["ln_ppl"] != ""])
        med = float(np.median(p1))
        self.assertAlmostEqual(z["median"], med, delta=1e-3)
        self.assertAlmostEqual(z["mad"], float(np.median(np.abs(p1 - med))), delta=1e-3)
        self.assertEqual(z["n"], len(p1))
        self.assertGreater(abs(float(np.median(every)) - med), 2e-3)  # the Heldout documents would have moved it
        r = self.rows[self.ids2[30]]
        self.assertAlmostEqual(float(r["z_ppl"]), (float(r["ln_ppl"]) - z["median"]) / (1.4826 * z["mad"]), delta=1e-2)

    def test_apply_scores_a_new_set_with_the_saved_models(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        diag = self.tmp / "diag"
        diag.mkdir(exist_ok=True)
        base = make_docs(6, 3)
        diluted = []
        for t in base:  # the same Bengali, then English until Latin letters are about a third of the letters
            extra = ""
            while iq.letter_stats(t + "\n" + extra, "Bengali")[2] / iq.letter_stats(t + "\n" + extra, "Bengali")[1] < 0.3:
                extra += "the quick brown fox jumps over the lazy dog "
            diluted.append(t + "\n" + extra)
        texts = base + diluted + [EN]
        ids = [f"dg-{i}" for i in range(len(texts))]
        for i in range(6, 12):  # the same fold as the document it was made from, so the same model scores both
            k = 0
            while iq.fold_of(ids[i], 2) != iq.fold_of(ids[i - 6], 2):
                k += 1
                ids[i] = f"dg-{i}-{k}"
        pq.write_table(pa.table({"doc_id": ids, "text": texts}), diag / "ind-bn-fw2.parquet")
        iq.apply(self.cfg, self.work, diag, "diag", None, True, ["ind-bn-fw2"])
        rows = iq.read_csv(self.work / "ind-bn-fw2_diag_quality.csv")
        self.assertEqual([r["doc_id"] for r in rows], ids)
        self.assertEqual(rows[-1]["fail_script"], "1")
        self.assertTrue(all(r["part"] == "diag" and r["judged_lid"] == "0" for r in rows))
        for a, b in zip(rows[:6], rows[6:12]):  # English added: the perplexity does not move with the Latin share
            self.assertGreaterEqual(float(b["latin_share"]), 0.3)
            self.assertLess(float(a["latin_share"]), 0.01)
            self.assertAlmostEqual(float(a["ln_ppl"]), float(b["ln_ppl"]), places=3)
            self.assertEqual(a["z_ppl"], b["z_ppl"])
            self.assertEqual(a["fail_ppl"], b["fail_ppl"])

    def test_apply_reads_the_pack_part_folder_layout_too(self):
        import shutil
        import pyarrow as pa
        import pyarrow.parquet as pq
        flat = self.work / "diag_flat"
        flat.mkdir(exist_ok=True)
        base = make_docs(4, 3)
        ids = [f"lay-{i}" for i in range(len(base))]
        pq.write_table(pa.table({"doc_id": ids, "text": base}), flat / "ind-bn-fw2.parquet")
        iq.apply(self.cfg, self.work, flat, "diag", None, True, ["ind-bn-fw2"])
        a = (self.work / "ind-bn-fw2_diag_quality.csv").read_text(encoding="utf-8")
        nested = self.work / "diag_nested" / "ind-bn-fw2" / "Part_1"
        nested.mkdir(parents=True)
        shutil.copy(flat / "ind-bn-fw2.parquet", nested / "part-00000.parquet")
        (self.work / "ind-bn-fw2_diag_quality.csv").unlink()
        iq.apply(self.cfg, self.work, self.work / "diag_nested", "diag", None, True, ["ind-bn-fw2"])
        self.assertEqual(a, (self.work / "ind-bn-fw2_diag_quality.csv").read_text(encoding="utf-8"))

    def test_apply_reads_every_part_file_of_a_pack(self):
        import shutil as sh
        import pyarrow as pa
        import pyarrow.parquet as pq
        a, b = make_docs(4, 3), make_docs(3, 5)
        ids_a, ids_b = [f"mp-a{i}" for i in range(4)], [f"mp-b{i}" for i in range(3)]
        flat = self.tmp / "mp_flat"
        flat.mkdir(exist_ok=True)
        pq.write_table(pa.table({"doc_id": ids_a + ids_b, "text": a + b}), flat / "ind-bn-fw2.parquet")
        iq.apply(self.cfg, self.work, flat, "diag", None, True, ["ind-bn-fw2"])
        want = (self.work / "ind-bn-fw2_diag_quality.csv").read_text(encoding="utf-8")
        (self.work / "ind-bn-fw2_diag_quality.csv").unlink()
        two = self.tmp / "mp_two"
        for part, ids, texts in (("Part_1", ids_a, a), ("Part_2", ids_b, b)):
            (two / "ind-bn-fw2" / part).mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"doc_id": ids, "text": texts}), two / "ind-bn-fw2" / part / "part-00000.parquet")
        iq.apply(self.cfg, self.work, two, "diag", None, True, ["ind-bn-fw2"])
        got = iq.read_csv(self.work / "ind-bn-fw2_diag_quality.csv")
        self.assertEqual([r["doc_id"] for r in got], ids_a + ids_b)  # the documents of both part files, none dropped
        self.assertEqual((self.work / "ind-bn-fw2_diag_quality.csv").read_text(encoding="utf-8"), want)

    def test_apply_with_a_missing_parquet_is_an_error(self):
        empty = self.tmp / "mp_empty"
        empty.mkdir(exist_ok=True)
        with self.assertRaises(iq.RunError) as cm:
            iq.apply(self.cfg, self.work, empty, "diag", None, True, ["ind-bn-fw2"])
        self.assertIn("ind-bn-fw2", str(cm.exception))

    def test_harm_rule(self):
        self.assertEqual(iq.harm_allowed(50, self.cfg), 1)
        self.assertEqual(iq.harm_allowed(100, self.cfg), 1)
        self.assertEqual(iq.harm_allowed(300, self.cfg), 3)
        self.assertEqual(iq.harm_result(1, 50, self.cfg), "PASS")
        self.assertEqual(iq.harm_result(2, 50, self.cfg), "FAIL")
        self.assertEqual(iq.harm_result(3, 300, self.cfg), "PASS")
        self.assertEqual(iq.harm_result(4, 300, self.cfg), "FAIL")

    def test_sample_is_seeded_and_capped_per_signal(self):
        a = iq.pick_sample(self.work, ["ind-bn-fw2"], "bn", self.cfg, seed=1234, per_signal=1)
        b = iq.pick_sample(self.work, ["ind-bn-fw2"], "bn", self.cfg, seed=1234, per_signal=1)
        c = iq.pick_sample(self.work, ["ind-bn-fw2"], "bn", self.cfg, seed=1234, per_signal=5)
        self.assertEqual(a, b)
        self.assertLessEqual(len(a), 4)
        self.assertEqual(len({d for _, d in a}), len(a))
        for sig in ("lid", "script", "ppl", "bp"):
            self.assertLessEqual(sum(s == sig for s, _ in c), 5)
        for sig, d in c:
            self.assertEqual(self.rows[d]["fail_" + sig], "1")
            self.assertEqual(self.rows[d]["part"], "Part_1")


# ---------------------------------------------------------------- errors, and the run without language ID
class TestHarm(unittest.TestCase):
    """harm() on a temp work dir, gold folder and reader-labels tree (the layout of the repo: <pack>/<reader>/labels.csv)."""

    PACK = "ind-bn-fw2"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="iq_harm_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.work, self.gold, self.labels, self.out = (self.tmp / n for n in ("work", "gold", "labels", "out"))
        for d in (self.work, self.gold, self.labels):
            d.mkdir()
        rows = []
        for i in range(10):  # d0 and d1 removed, the others kept
            r = {"doc_id": f"d{i}", "keep": "0" if i < 2 else "1"}
            r.update({f"fail_{s}": "0" for s in iq.SIGNALS})
            if i < 2:
                r["fail_ppl"] = "1"
            rows.append(r)
        with open(self.work / f"{self.PACK}_diag_quality.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def write_gold(self, ids):
        (self.gold / f"{self.PACK}_gold.csv").write_text("doc_id\n" + "".join(f"{d}\n" for d in ids), encoding="utf-8")

    def write_labels(self, reader, rows):
        d = self.labels / self.PACK / reader
        d.mkdir(parents=True)
        (d / "labels.csv").write_text("doc_id,read,verdict,diseases\n" + "".join(f"{a},full,{b},{c}\n" for a, b, c in rows), encoding="utf-8")

    def run_harm(self):
        return iq.harm(CFG, self.work, self.gold, self.labels, self.out, [self.PACK])

    def test_counts_pass_fail_and_reader_labels(self):
        self.write_gold(["d0", "d2", "d3", "d4", "d5"])  # 5 gold docs, d0 removed: allowed max(1, 0.05) = 1
        self.write_labels("r1", [("d0", "drop", "C1;D3"), ("d1", "fix", "D3"), ("d5", "clean", "")])
        self.write_labels("r2", [("d1", "drop", "C1")])
        (row,) = self.run_harm()
        self.assertEqual((row["scored_docs"], row["removed_docs"], row["gold_scored"], row["gold_removed"]), (10, 2, 5, 1))
        self.assertEqual(row["result"], "PASS")
        self.assertEqual(row["gold_removed_ppl"], 1)
        self.assertEqual((row["labelled_docs"], row["labelled_removed_docs"]), (3, 2))  # d0, d1, d5; removed: d0, d1
        self.assertEqual(row["removed_reader_verdicts"], "drop:2; fix:1")
        self.assertEqual(row["removed_top_disease_codes"], "C1:2; D3:2")
        self.assertTrue((self.out / "indic_quality_harm.csv").exists())

    def test_fail_when_more_than_the_allowance_of_gold_is_removed(self):
        self.write_gold(["d0", "d1", "d2"])
        self.write_labels("r1", [("d0", "drop", "")])
        self.assertEqual(self.run_harm()[0]["result"], "FAIL")

    def test_no_gold_file_is_reported_not_an_error(self):
        self.write_labels("r1", [("d0", "drop", "")])
        (row,) = self.run_harm()
        self.assertEqual(row["result"], "no gold set")

    def test_missing_gold_dir_is_an_error(self):
        self.write_gold(["d0"])
        self.write_labels("r1", [("d0", "drop", "")])
        with self.assertRaises(iq.RunError):
            iq.harm(CFG, self.work, self.tmp / "nope", self.labels, self.out, [self.PACK])
        self.assertFalse((self.out / "indic_quality_harm.csv").exists())

    def test_missing_labels_dir_is_an_error(self):
        self.write_gold(["d0"])
        with self.assertRaises(iq.RunError):
            iq.harm(CFG, self.work, self.gold, self.tmp / "nope", self.out, [self.PACK])

    def test_a_gold_pack_with_no_label_files_is_an_error(self):
        self.write_gold(["d0"])
        with self.assertRaises(iq.RunError) as cm:
            self.run_harm()
        self.assertIn(self.PACK, str(cm.exception))
        self.assertFalse((self.out / "indic_quality_harm.csv").exists())

    def test_default_gold_and_labels_dirs_exist(self):
        a = iq.build_parser().parse_args(["harm", "--work-dir", "w"])
        self.assertTrue(a.gold_dir.is_dir(), a.gold_dir)
        self.assertTrue(a.labels_dir.is_dir(), a.labels_dir)
        self.assertEqual(a.labels_dir.parts[-2:], ("diagnosis", "submissions"))
        self.assertTrue(any(a.labels_dir.glob("*/*/labels.csv")))
        self.assertTrue((a.gold_dir / "ind-bn-fw2_gold.csv").exists())


class TestRunErrors(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="iq_err_"))
        self.texts = make_docs(60, 5) + [EN]
        self.ids = [f"x{i}" for i in range(len(self.texts))]
        write_pack(self.tmp / "cap1", "ind-bn-fw2", "Part_1", self.ids, self.texts)
        self.tok_path = self.tmp / "t.json"
        self.cfg = make_cfg(self.tok_path, byte_tokenizer(self.texts, self.tok_path, 400))
        self.lid = self.tmp / "lid"
        self.lid.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_(self, **kw):
        return iq.run(kw.pop("cfg", self.cfg), self.tmp / "cap1", kw.pop("lid", self.lid), self.tmp / "work", ["ind-bn-fw2"], procs=1, **kw)

    def good_lid(self):
        write_lid_csv(self.lid / "ind-bn-fw2_lang.csv", [(d, "Part_1", "agree", "bn", "0.9", "bn", "0.9") for d in self.ids])

    def test_no_lid_run_judges_no_lid_and_keeps_other_signals(self):
        self.run_(no_lid=True)
        rows = iq.read_csv(self.tmp / "work" / "ind-bn-fw2_quality.csv")
        self.assertTrue(all(r["judged_lid"] == "0" and r["fail_lid"] == "0" and r["lid_conf"] == "" and r["lid_verdict"] == "" for r in rows))
        self.assertEqual(rows[-1]["fail_script"], "1")
        self.assertEqual(sum(r["fail_script"] == "1" for r in rows), 1)

    def test_lang_csv_without_glotlid_columns_stops_the_run(self):
        (self.lid / "ind-bn-fw2_lang.csv").write_text("doc_id,part,verdict,lid_lang,vote_share\n" + "".join(f"{d},Part_1,agree,bn,0.9\n" for d in self.ids), encoding="utf-8")
        with self.assertRaises(iq.RunError):
            self.run_()

    def test_missing_lang_csv_or_missing_rows_stop_the_run(self):
        with self.assertRaises(FileNotFoundError):
            self.run_()
        write_lid_csv(self.lid / "ind-bn-fw2_lang.csv", [(d, "Part_1", "agree", "bn", "0.9", "bn", "0.9") for d in self.ids[:-1]])
        with self.assertRaises(iq.RunError):
            self.run_()

    def test_empty_reference_set_stops_the_run_but_is_a_warning_without_lid(self):
        write_lid_csv(self.lid / "ind-bn-fw2_lang.csv", [(d, "Part_1", "agree", "hi", "0.9", "hi", "0.9") for d in self.ids])  # nobody says bn
        with self.assertRaises(iq.RunError) as cm:
            self.run_()
        self.assertIn("no reference documents", str(cm.exception))
        self.assertTrue(json.loads((self.tmp / "work" / "bn_stats.json").read_text())["errors"])
        self.assertFalse((self.tmp / "work" / "ind-bn-fw2_quality.csv").exists())
        # without the language-ID signal the reference set is not filtered by it: the run goes through
        self.run_(no_lid=True)
        self.assertEqual(json.loads((self.tmp / "work" / "bn_stats.json").read_text())["warnings"], [])

    def test_no_z_statistics_stops_the_run_and_is_a_warning_without_lid(self):
        self.good_lid()
        cfg = json.loads(json.dumps({k: v for k, v in self.cfg.items()}))
        cfg["ppl"]["min_docs_for_z"] = 10 ** 6
        with self.assertRaises(iq.RunError) as cm:
            self.run_(cfg=cfg)
        self.assertIn("MAD of 0", str(cm.exception))
        self.run_(cfg=cfg, no_lid=True)
        self.assertTrue(json.loads((self.tmp / "work" / "bn_stats.json").read_text())["warnings"])
        rows = iq.read_csv(self.tmp / "work" / "ind-bn-fw2_quality.csv")
        self.assertTrue(all(r["judged_ppl"] == "0" for r in rows))

    def test_main_exits_non_zero_with_a_clear_message(self):
        (self.lid / "ind-bn-fw2_lang.csv").write_text("doc_id,verdict,lid_lang,vote_share\nx0,agree,bn,0.9\n", encoding="utf-8")
        conf = self.tmp / "config.json"
        conf.write_text(json.dumps({k: v for k, v in self.cfg.items() if k != "_dir"}), encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            iq.main(["--config", str(conf), "run", "--cap1-dir", str(self.tmp / "cap1"), "--lid-dir", str(self.lid),
                     "--work-dir", str(self.tmp / "w2"), "--packs", "ind-bn-fw2", "--procs", "1"])
        self.assertIn("GlotLID", str(cm.exception.code))

    def test_no_lid_needs_no_lid_dir_but_lid_needs_it(self):
        with self.assertRaises(SystemExit):
            iq.run(self.cfg, self.tmp / "cap1", None, self.tmp / "work", ["ind-bn-fw2"], procs=1)


if __name__ == "__main__":
    unittest.main()
