#!/usr/bin/env python3
"""Unit tests of ke2_names_bn.py and bn_word_sheets.py, on made-up data only (no network: the Wikidata answers are
written into the cache folder first). Run: python -m unittest test_ke2_names_bn (from teams/02-data-b/mix)."""
import collections
import csv
import io
import json
import sys
import tempfile
import unicodedata
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

import bn_word_sheets as sheets
import ke2_names_bn as names
import ke2_names_bn_checks as checks


def write_parquet(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"doc_id": [str(i) for i in range(len(texts))], "text": texts}), path)


def binding(qid, bn, en, sl):
    return {"item": {"value": f"http://www.wikidata.org/entity/{qid}"}, "bn": {"value": bn},
            "en": {"value": en}, "sl": {"value": str(sl)}}


def write_cache(cache, answers):
    """answers: query name -> list of bindings; every other query gets an empty answer."""
    cache.mkdir(parents=True, exist_ok=True)
    for name in names.queries():
        rows = answers.get(name, [])
        (cache / f"{name}.json").write_text(json.dumps({"results": {"bindings": rows}}, ensure_ascii=False),
                                            encoding="utf-8")


def write_screen_cache(cache, info):
    """info: Wikidata id -> (P31 class labels, English description). One batch file, as the script's p31_000.json."""
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for qid, (classes, desc) in info.items():
        for k, c in enumerate(classes or [None]):
            b = {"item": {"value": f"http://www.wikidata.org/entity/{qid}"}}
            if c:
                label, cq = c if isinstance(c, tuple) else (c, f"Q{9000 + k}")          # a class may come with its own QID
                b["c"] = {"value": f"http://www.wikidata.org/entity/{cq}"}
                b["cl"] = {"value": label}
            if desc:
                b["d"] = {"value": desc}
            rows.append(b)
    (cache / "p31_000.json").write_text(json.dumps({"results": {"bindings": rows}}, ensure_ascii=False), encoding="utf-8")


def labels_of(answers):
    """qid -> {"bn", "en"} labels of every binding of the sampling answers (what wbgetentities would return if nothing changed)."""
    out = {}
    for key in ("person", "place") + tuple(k for k in answers if k.startswith("org_")):
        for b in answers.get(key, []):
            out[b["item"]["value"].rsplit("/", 1)[1]] = {"bn": b["bn"]["value"], "en": b["en"]["value"]}
    return out


def write_label_cache(cache, labels):
    """labels: qid -> {"bn": ..., "en": ...} (a missing language is left out). One file, as the script's labels_000.json."""
    cache.mkdir(parents=True, exist_ok=True)
    ents = {q: {"type": "item", "id": q, "labels": {lg: {"language": lg, "value": v} for lg, v in l.items() if v}}
            for q, l in labels.items()}
    (cache / "labels_000.json").write_text(json.dumps({"entities": ents}, ensure_ascii=False), encoding="utf-8")


def write_review_cache(cache, persons=(), places=()):
    """persons: (qid, "P1196"|"P1399"|"P157", value qid); places: (qid, structure class qid). As person_000.json and closure_000.json."""
    cache.mkdir(parents=True, exist_ok=True)
    ent = lambda q: {"value": f"http://www.wikidata.org/entity/{q}"}
    (cache / "person_000.json").write_text(json.dumps({"results": {"bindings": [
        {"item": ent(q), "kind": {"value": k}, "v": ent(v)} for q, k, v in persons]}}), encoding="utf-8")
    (cache / "closure_000.json").write_text(json.dumps({"results": {"bindings": [
        {"item": ent(q), "s": ent(c)} for q, c in places]}}), encoding="utf-8")


def write_zip(path, train, valid):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("ben_train.json", "\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n")
        z.writestr("ben_valid.json", "\n".join(json.dumps(r, ensure_ascii=False) for r in valid) + "\n")
        z.writestr("ben_test.json", "")


def ak(uid, bn, lat, source="Wikidata"):
    return {"unique_identifier": uid, "native word": bn, "english word": lat, "source": source}


class NameFilters(unittest.TestCase):
    def test_bengali_name(self):
        self.assertTrue(names.is_bengali_name("রবীন্দ্রনাথ ঠাকুর"))
        self.assertTrue(names.is_bengali_name("জাতিসংঘ সদর দপ্তর"))
        self.assertFalse(names.is_bengali_name("রবি Tagore"))          # Latin letters inside
        self.assertFalse(names.is_bengali_name("রবি ২"))                # a digit
        self.assertFalse(names.is_bengali_name("রবি (লেখক)"))          # a disambiguator
        self.assertFalse(names.is_bengali_name("आमि"))                 # another script
        self.assertFalse(names.is_bengali_name(""))
        self.assertFalse(names.is_bengali_name("রাষ্ট্ৰীয় সংস্থা"))     # Assamese ৰ
        self.assertEqual(names.clean("বাঁকুড়া  জেলা "), "বাঁকুড়া জেলা")

    def test_latin_name(self):
        self.assertTrue(names.is_latin_name("Rabindranath Tagore"))
        self.assertTrue(names.is_latin_name("Ōe Kenzaburō"))
        self.assertFalse(names.is_latin_name("রবি"))
        self.assertFalse(names.is_latin_name("Tagore (writer)"))
        self.assertFalse(names.is_latin_name("1984"))
        self.assertTrue(names.is_latin_name("Bah\u00e1\u02bcu'll\u00e1h"))     # modifier letter ʼ
        self.assertTrue(names.is_latin_name("\u02bbAl\u012b"))


class LatinIsSpelling(unittest.TestCase):
    def test_translated_generic_word_is_false(self):
        # The six pairs of Rajiv's spot check (PR #969), and a few more of the same kind.
        for bn, en in [("শুভ্রাশ্ব মন্দির", "White Horse Temple"), ("ফকল্যান্ডস যুদ্ধ", "Falklands War"),
                       ("কিয়েভ বিশ্ববিদ্যালয়ের লাল ভবন", "Red University Building"),
                       ("সিন্ধুবিদ্যা শিক্ষালয়", "Institute of Sindhology"),
                       ("বিডিআর কল্যাণ পরিষদ", "Bangladesh Rifles Welfare Council"),
                       ("ডার্টমাউথ মহাবিদ্যালয়", "Dartmouth College"),
                       ("ঢাকা বিশ্ববিদ্যালয়", "University of Dhaka"), ("বাদুলা জেলা", "Badulla District"),
                       ("কাল্পনিক ব্যক্তির হত্যাকাণ্ড", "assassination of a made-up person"),
                       ("ফ্রাঙ্কফুর্ট পুস্তকমেলা", "Frankfurt Book Fair")]:
            self.assertFalse(names.latin_is_spelling(bn, en), en)

    def test_spelled_out_word_is_true(self):
        # Bengali spells these words out (loanwords), so the pair is a spelling.
        for bn, en in [("ঢাকা রেলওয়ে স্টেশন", "Dhaka Railway Station"), ("নটরডেম কলেজ", "Notre Dame College"),
                       ("সিটি মন্টেসরি স্কুল", "City Montessori School"), ("মোহনবাগান ক্লাব", "Mohun Bagan Club"),
                       ("স্টেডিয়াম পার্ক", "Stadium Park"), ("ময়মনসিংহ ইউনিয়ন", "Mymensingh Union"),
                       ("নিউ ইয়র্ক", "New York"), ("রবীন্দ্রনাথ ঠাকুর", "Rabindranath Tagore"),
                       ("কলকাতা", "Kolkata")]:
            self.assertTrue(names.latin_is_spelling(bn, en), en)

    def test_needs_both_sides(self):
        self.assertTrue(names.latin_is_spelling("টাইম", "Temple Time"))           # English word only: kept as spelling
        self.assertTrue(names.latin_is_spelling("মন্দির", "Mandir"))              # Bengali word only
        self.assertFalse(names.latin_is_spelling("মন্দির", "Temple"))

    def test_whole_bengali_word_and_case_endings(self):
        self.assertTrue(names.latin_is_spelling("দলিল", "Party"))                  # দলিল is not দল + suffix
        self.assertFalse(names.latin_is_spelling("কংগ্রেস দলের", "Congress Party"))   # দল + ের
        self.assertTrue(names.latin_is_spelling("সুবিদ্যালয়", "School"))        # an unrelated longer word
        self.assertFalse(names.latin_is_spelling("বিদ্যালয়, ঢাকা", "School, Dhaka"))   # punctuation around the word

    def test_compound_end_for_a_few_words(self):
        self.assertFalse(names.latin_is_spelling("কালীমন্দির", "Kali Temple"))       # mandir at the end of a compound
        self.assertFalse(names.latin_is_spelling("শিবমন্দিরের", "Shiva Temple"))
        self.assertTrue(names.latin_is_spelling("আমবিদ্যালয়", "Am School"))         # বিদ্যালয় is not in the compound set

    def test_more_translated_word_pairs(self):
        # pairs added after the reviewer's read of the first version: each is a real translation
        for bn, en in [("কানাডার ভূগোল", "Geography of Canada"), ("রেলওয়ে ফুটবল দল", "Railways football team"),
                       ("চেরনোবিল পারমাণবিক বিদ্যুৎ কেন্দ্র", "Chernobyl Nuclear Power Plant"),
                       ("ঢাকা বিদ্যুৎ বিতরণ কর্তৃপক্ষ", "Dhaka Electric Supply Authority"),
                       ("ইনকা সাম্রাজ্য", "Inca Empire"), ("আফগানিস্তান প্রজাতন্ত্র", "Republic of Afghanistan"),
                       ("অপরাধ তদন্ত বিভাগ", "Criminal Investigation Department"),
                       ("বাংলাদেশ জাতীয়তাবাদী আন্দোলন", "Bangladesh Nationalist Movement"),
                       ("ভারতীয় পারমাণবিক শক্তি নিগম", "Nuclear Power Corporation of India")]:
            self.assertFalse(names.latin_is_spelling(bn, en), en)
        # the same Latin words with the Bengali spelled out stay true
        self.assertTrue(names.latin_is_spelling("ইনকা এম্পায়ার", "Inca Empire"))
        self.assertTrue(names.latin_is_spelling("আসাম ফুটবল টিম", "Assam football team"))

    def test_irregular_and_ies_plurals(self):
        self.assertFalse(names.latin_is_spelling("মানবাধিকারের জন্য নারী", "Women for Human Rights"))
        self.assertFalse(names.latin_is_spelling("কেমব্রিজ বিশ্ববিদ্যালয় শ্রমিক ক্লাব", "Cambridge Universities Labour Club"))
        self.assertFalse(names.latin_is_spelling("দুটি গির্জা", "Two Churches"))                    # -es
        self.assertEqual(names._latin_generic("Women Universities Churches Mosques"),
                         ["woman", "university", "church", "mosque"])
        self.assertEqual(names._latin_generic("Boss News Texas"), [])                             # no false singulars

    def test_news_is_not_new(self):
        self.assertTrue(names.latin_is_spelling("নতুন নিউজ", "Artage News"))
        self.assertFalse(names.latin_is_spelling("নতুন নিউজ", "New News"))

    def test_plural_and_case_of_the_latin_word(self):
        self.assertFalse(names.latin_is_spelling("ফকল্যান্ড দ্বীপপুঞ্জ", "Falkland ISLANDS"))
        self.assertFalse(names.latin_is_spelling("দুই মসজিদ", "Two Mosques"))
        self.assertTrue(names.latin_is_spelling("বসন্ত", "Boss"))                  # "boss": no generic word "bos"

    def test_every_entry_works_alone(self):
        # each English word with each of its Bengali words, alone, is a translation; with a Bengali spelling it is not
        for en, bns in names.GENERIC.items():
            for b in bns:
                self.assertFalse(names.latin_is_spelling(b, en), (en, b))
                self.assertFalse(names.latin_is_spelling("ক " + b + "ের খ", en + " of X"), (en, b))
            self.assertTrue(names.latin_is_spelling("ক খ", en), en)

    def test_list_holds_nfc_bengali_only(self):
        for en, bns in names.GENERIC.items():
            self.assertTrue(en.isascii() and en.islower() and not en.endswith("s"), en)      # singular keys only
            for b in bns:
                self.assertEqual(b, unicodedata.normalize("NFC", b), b)
                self.assertTrue(names.is_bengali_name(b), b)


class CountInParts(unittest.TestCase):
    def test_whole_words_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ind-bn-x" / "part-00000.parquet"
            write_parquet(p, ["আমি কলকাতা যাব। কলকাতা শহর সুন্দর।", "নিউ ইয়র্ক বড়। কলকাতার রাস্তা।", None])
            got = names.count_in_parts(["কলকাতা", "নিউ ইয়র্ক", "ঢাকা", "ইয়র্ক"], [p])
        self.assertEqual(got, {"কলকাতা": 2, "নিউ ইয়র্ক": 1, "ঢাকা": 0, "ইয়র্ক": 1})

    def test_name_at_document_end_counts_once(self):
        # A longer name in the list must not make a name that ends a document count more than once.
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ind-bn-x" / "part-00000.parquet"
            write_parquet(p, ["আমি কলকাতা যাব", "আমি যাব কলকাতা"])
            got = names.count_in_parts(["কলকাতা", "ক খ গ ঘ ঙ"], [p])
        self.assertEqual(got, {"কলকাতা": 2, "ক খ গ ঘ ঙ": 0})


class Aksharantar(unittest.TestCase):
    def test_wikidata_pairs_only_dedup_and_filter(self):
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "ben.zip"
            write_zip(z, [ak("ben1", "ভরদ্বাজ", "bhardwaj"), ak("ben2", "ভরদ্বাজ", "bhardwaj"),
                          ak("ben3", "কলম", "kalam", source="IndicCorp"), ak("ben4", "রবি2", "robi"),
                          ak("ben5", "ব", "b"), ak("ben6", "হিউস", "c")],                  # misaligned: dropped
                      [ak("ben1", "গগৈ", "gogoi")])
            pairs, pool = names.aksharantar_pairs(z)
        self.assertEqual(pool, 2)
        self.assertEqual(sorted(p[1:] for p in pairs), [("গগৈ", "gogoi"), ("ভরদ্বাজ", "bhardwaj")])
        self.assertIn(("train:ben1", "ভরদ্বাজ", "bhardwaj"), pairs)      # first id wins for a duplicate
        self.assertIn(("valid:ben1", "গগৈ", "gogoi"), pairs)             # ids keep their split


class Sampling(unittest.TestCase):
    def test_half_from_region_and_repeatable(self):
        pool = {f"Q{i}": ("ক", "Ka", 1) for i in range(1, 41)}
        region = {f"Q{i}" for i in range(1, 11)}
        with mock.patch.dict(names.SAMPLE, {"person": 8}, clear=True):
            a = names.sample_entities({"person": pool}, region)
            b = names.sample_entities({"person": pool}, region)
        self.assertEqual(a, b)
        self.assertEqual(len(a["person"]), 8)
        self.assertEqual(sum(q in region for q in a["person"]), 4)

    def test_small_region_fills_from_the_rest(self):
        pool = {f"Q{i}": ("ক", "Ka", 1) for i in range(1, 11)}
        with mock.patch.dict(names.SAMPLE, {"person": 6}, clear=True):
            got = names.sample_entities({"person": pool}, {"Q1"})
        self.assertEqual(len(got["person"]), 6)
        self.assertIn("Q1", got["person"])


ANSWERS = {
    "region_P27": [{"item": {"value": "http://www.wikidata.org/entity/Q1"}}],
    "region_P17": [{"item": {"value": "http://www.wikidata.org/entity/Q20"}}],
    "person": [binding("Q1", "রবীন্দ্রনাথ ঠাকুর", "Rabindranath Tagore", 200),
               binding("Q2", "ল্যারি হাগমেন", "Larry Hagman", 60),
               binding("Q3", "রবি (লেখক)", "Robi", 2)],                           # dropped: disambiguator
    "org_Q3918": [binding("Q20", "ঢাকা বিশ্ববিদ্যালয়", "University of Dhaka", 50),
                  binding("Q2", "ল্যারি হাগমেন", "Larry Hagman", 60)],             # a person: stays a person
    "place": [binding("Q30", "কলকাতা", "Kolkata", 300),
              binding("Q20", "ঢাকা বিশ্ববিদ্যালয়", "University of Dhaka", 50),    # an org: stays an org
              binding("Q40", "ফকল্যান্ডস যুদ্ধ", "Falklands War", 94),            # an occurrence: retagged event
              binding("Q41", "পানিপথ", "Panipat", 20)],                           # an occurrence: retagged event
    "event_Q1190554": [{"item": {"value": "http://www.wikidata.org/entity/Q40"}},
                       {"item": {"value": "http://www.wikidata.org/entity/Q41"}},
                       {"item": {"value": "http://www.wikidata.org/entity/Q20"}},     # an org: never retagged
                       {"item": {"value": "http://www.wikidata.org/entity/Q999"}}],   # not in the pool: ignored
}


# P31 class labels and English descriptions of the sampled entities, as the screen queries return them
SCREEN = {"Q1": (["human"], "Bengali poet"), "Q2": (["human"], "American actor"),
          "Q20": (["public university"], "university in Dhaka"), "Q30": (["big city"], "capital of West Bengal"),
          "Q40": (["war"], "war of 1982"), "Q41": (["battle"], "battle in India")}


class ArticleRule(unittest.TestCase):
    def test_every_entity_query_needs_a_bengali_wikipedia_article(self):
        """Only entities with a Bengali Wikipedia article are used: every query that returns entities asks for one."""
        qs = names.queries()
        self.assertEqual(sorted(k for k in qs if not k.startswith("region_")),
                         sorted(["person", "place", "event_Q1190554"] + [f"org_{q}" for q in names.ORG_CLASSES]))
        for name, text in qs.items():
            self.assertIn("?a schema:about ?item; schema:isPartOf <https://bn.wikipedia.org/>.", text, name)


class EventQuery(unittest.TestCase):
    def test_event_query_runs_on_qlever_and_the_others_on_wikidata(self):
        calls = []

        def fake(text, tries=4, endpoint=names.ENDPOINT):
            calls.append((endpoint, "Q1190554" in text))
            return b'{"results": {"bindings": []}}'

        self.assertEqual(names.QLEVER, "https://qlever.dev/api/wikidata")
        self.assertEqual(names.ENDPOINT, "https://query.wikidata.org/sparql")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(names, "run_query", fake), \
                mock.patch.object(names.time, "sleep"), mock.patch("sys.stdout", new=io.StringIO()):
            names.wikidata_entities(Path(d))
        self.assertEqual(len(calls), len(names.queries()))
        self.assertEqual([e for e, ev in calls if ev], [names.QLEVER])
        self.assertTrue(all(e == names.ENDPOINT for e, ev in calls if not ev))

    def test_occurrence_minus_structures(self):
        q = names.event_query()
        self.assertIn("?item wdt:P31/wdt:P279* wd:Q1190554.", q)            # occurrence
        self.assertIn("FILTER NOT EXISTS { ?item wdt:P31 wd:Q5 }", q)       # not a person
        for qid in ("Q811979", "Q41176", "Q5503", "Q124835105"):            # structures, lines, proposed tower
            self.assertIn(f"wd:{qid}", names.NOT_EVENT)
            self.assertIn(f"wd:{qid}", q)


class WikidataAndMain(unittest.TestCase):
    def test_types_are_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            write_cache(Path(d), ANSWERS)
            by_type, region, shas, drops, events = names.wikidata_entities(Path(d))
        self.assertEqual(sorted(by_type["person"]), ["Q1", "Q2"])
        self.assertEqual(sorted(by_type["org"]), ["Q20"])
        self.assertEqual(sorted(by_type["place"]), ["Q30", "Q40", "Q41"])
        self.assertEqual(events, {"Q40", "Q41", "Q20", "Q999"})
        self.assertEqual(region, {"Q1", "Q20"})
        self.assertEqual(set(shas), set(names.queries()))
        self.assertEqual(drops, {"bengali label": 1})                     # Q3, the disambiguator

    def run_main(self, d, answers=None, screen=None, ak_pairs=None, persons=(), places=(), labels=None, text=None):
        cache, z, part = d / "cache", d / "ben.zip", d / "ind-bn-x" / "part-00000.parquet"
        write_cache(cache, answers or ANSWERS)
        write_screen_cache(d / "screen", screen or SCREEN)
        write_zip(z, ak_pairs or [ak("ben1", "গগৈ", "gogoi")], [])
        write_parquet(part, [text or "কলকাতা শহরে রবীন্দ্রনাথ ঠাকুর থাকতেন। কলকাতা বড়।"])
        labels = labels if labels is not None else labels_of(answers or ANSWERS)
        out, summ, log = d / "names.csv", d / "summary.json", d / "dropped.csv"
        argv = ["ke2_names_bn.py", "--cache", str(cache), "--screen-cache", str(d / "screen"),
                "--review-cache", str(d / "review"), "--aksharantar-zip", str(z), "--bn-parts", str(part),
                "--out", str(out), "--dropped", str(log), "--summary", str(summ)]
        ent = lambda q: {"value": f"http://www.wikidata.org/entity/{q}"}

        def fake_query(text, tries=4, endpoint=names.ENDPOINT):          # the review answers, by what the query asks for
            if "wdt:P1196" in text:
                rows = [{"item": ent(q), "kind": {"value": k}, "v": ent(v)} for q, k, v in persons]
            else:
                rows = [{"item": ent(q), "s": ent(c)} for q, c in places]
            return json.dumps({"results": {"bindings": rows}}).encode()

        def fake_labels(ids, tries=4):                                    # wbgetentities, from the labels given
            return json.dumps({"entities": {q: ({"type": "item", "id": q, "labels": {
                lg: {"language": lg, "value": v} for lg, v in labels[q].items() if v}} if q in labels else {"id": q, "missing": ""})
                for q in ids}}, ensure_ascii=False).encode()

        with mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout", new=io.StringIO()), \
                mock.patch.object(names, "run_query", fake_query), mock.patch.object(names, "fetch_labels", fake_labels), \
                mock.patch.object(names.time, "sleep"):
            names.main()
        self.last_log = log.read_bytes()
        return out.read_bytes(), json.loads(summ.read_text(encoding="utf-8"))

    def test_main_rows_and_repeatable(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            a, summary = self.run_main(Path(d1))
            log1 = self.last_log
            b, _ = self.run_main(Path(d2))
        self.assertEqual(a, b)
        self.assertEqual(log1, self.last_log)
        rows = list(csv.DictReader(io.StringIO(a.decode("utf-8"))))
        self.assertEqual(list(rows[0])[:6], ["name", "lang", "script", "type", "source", "licence"])
        # 7 pairs are sampled (6 entities and 1 Aksharantar pair); the 2 translated ones (Q40, Q20) are dropped, none refilled
        self.assertEqual(len(rows), 2 * 5)
        by = {(r["id"], r["script"]): r for r in rows}
        self.assertEqual(by[("Q1", "Beng")]["count_bn_sample"], "1")
        self.assertEqual(by[("Q30", "Beng")]["count_bn_sample"], "2")
        self.assertEqual(by[("Q30", "Latn")]["count_bn_sample"], "")
        self.assertEqual(by[("Q1", "Beng")]["region"], "in_bd")
        self.assertEqual(by[("Q2", "Beng")]["region"], "other")
        self.assertEqual(by[("Q1", "Latn")]["lang"], "en")
        self.assertEqual(by[("train:ben1", "Latn")]["lang"], "bn")
        self.assertEqual(list(rows[0]), ["name", "lang", "script", "type", "source", "licence", "id", "sitelinks",
                                         "region", "count_bn_sample", "latin_is_spelling"])
        self.assertEqual(by[("train:ben1", "Beng")]["licence"], "CC0-1.0 (inferred)")   # Aksharantar: inferred CC0
        self.assertEqual(by[("train:ben1", "Latn")]["licence"], "CC0-1.0 (inferred)")
        self.assertEqual(by[("Q1", "Beng")]["licence"], "CC0-1.0")                       # Wikidata: CC0
        self.assertEqual(by[("Q41", "Latn")]["licence"], "CC0-1.0")
        # events: retagged after the sampling, names unchanged; an org that the event query also returns stays an org
        self.assertEqual((by[("Q41", "Beng")]["type"], by[("Q41", "Latn")]["type"]), ("event", "event"))
        self.assertEqual(by[("Q41", "Latn")]["name"], "Panipat")
        self.assertEqual(by[("Q30", "Beng")]["type"], "place")
        self.assertEqual(sum(r["type"] == "event" for r in rows), 2)
        # latin_is_spelling stays a column, and every kept row is "true" (the "false" pairs are dropped)
        self.assertEqual({r["latin_is_spelling"] for r in rows}, {"true"})
        # the translated pairs (Falklands War, University of Dhaka) are dropped, both rows, and not replaced
        self.assertNotIn(("Q40", "Beng"), by)
        self.assertNotIn(("Q40", "Latn"), by)
        self.assertNotIn(("Q20", "Beng"), by)
        self.assertEqual(sorted(by), sorted([("Q1", "Beng"), ("Q1", "Latn"), ("Q2", "Beng"), ("Q2", "Latn"),
                                             ("Q30", "Beng"), ("Q30", "Latn"), ("Q41", "Beng"), ("Q41", "Latn"),
                                             ("train:ben1", "Beng"), ("train:ben1", "Latn")]))
        self.assertEqual(summary["pairs_before_checks"], {"event": 2, "name_word": 1, "org": 1, "person": 2, "place": 1})
        self.assertEqual(summary["pairs_kept"], {"event": 1, "name_word": 1, "person": 2, "place": 1})
        self.assertEqual(summary["pairs_dropped"], {"event": 1, "org": 1})
        self.assertEqual(summary["latin_is_spelling_false_pairs_before_checks"], {"event": 1, "org": 1})
        self.assertEqual(summary["failed_checks_pairs_by_type"]["translated_word"], {"event": 1, "org": 1})
        self.assertEqual(summary["rows"], len(rows))
        self.assertEqual(summary["bengali_forms_seen_in_sample"], 2)
        self.assertEqual(summary["dropped_log"]["rows"], 2)
        self.assertIn("wikidata_screen_query_sha256", summary["inputs"])

    def test_dropped_log_has_no_name_text(self):
        """The log holds qid, type and the failed checks only: no Bengali or Latin name of any pair, dropped or kept."""
        with tempfile.TemporaryDirectory() as d:
            data, summary = self.run_main(Path(d))
        text = self.last_log.decode("utf-8")
        log = list(csv.reader(io.StringIO(text)))
        self.assertEqual(log[0], ["qid", "type", "reason"])
        self.assertEqual({(r[0], r[1]) for r in log[1:]}, {("Q20", "org"), ("Q40", "event")})
        for row in log[1:]:
            self.assertEqual(len(row), 3)
            self.assertTrue(set(row[2].split("+")) <= set(checks.CHECKS), row)
            self.assertIn("translated_word", row[2].split("+"))
        for r in csv.DictReader(io.StringIO(data.decode("utf-8"))):          # no name of any row
            self.assertNotIn(r["name"], text)
        for name in ("ফকল্যান্ডস যুদ্ধ", "Falklands War", "ঢাকা বিশ্ববিদ্যালয়", "University of Dhaka"):
            self.assertNotIn(name, text)
        self.assertFalse(any(ord(c) > 127 for c in text))                    # no Bengali letter at all

    def test_checks_run_on_aksharantar_pairs_and_the_later_duplicate_is_dropped(self):
        answers = dict(ANSWERS)
        answers["person"] = ANSWERS["person"] + [binding("Q60", "মোশাররফ হোসেন", "Mosharraf Hossain", 6),
                                                 binding("Q61", "মোশাররফ হোসেন", "Mosharraf Hossain", 3)]
        screen = dict(SCREEN, Q60=(["human"], "Bangladeshi politician"), Q61=(["human"], "Bangladeshi actor"))
        pairs = [ak("ben1", "গগৈ", "gogoi"), ak("ben2", "কলকাতা", "delhi")]
        with tempfile.TemporaryDirectory() as d:
            data, summary = self.run_main(Path(d), answers, screen, pairs)
        log = {r[0]: r[1:] for r in csv.reader(io.StringIO(self.last_log.decode("utf-8")))}
        self.assertNotIn("Q60", log)                                                  # the first of two equal pairs is kept
        self.assertEqual(log["Q61"], ["person", "duplicate"])                        # the later one is dropped
        self.assertEqual(log["train:ben2"], ["name_word", "not_word_aligned"])       # Aksharantar pairs are checked too
        self.assertNotIn("train:ben1", log)                                          # the clean word pair is kept
        ids = {r["id"] for r in csv.DictReader(io.StringIO(data.decode("utf-8")))}
        self.assertFalse(ids & {"Q61", "train:ben2"})
        self.assertIn("Q60", ids)
        self.assertIn("train:ben1", ids)
        self.assertEqual(summary["failed_checks_pairs_by_type"]["duplicate"], {"person": 1})

    def test_a_structure_class_qid_in_the_cache_drops_a_place_row(self):
        answers = dict(ANSWERS)
        answers["place"] = ANSWERS["place"] + [binding("Q70", "রংপুর", "Rangpur", 5), binding("Q71", "খুলনা", "Khulna", 5)]
        screen = dict(SCREEN, Q70=([("city", "Q515"), ("settlement-like label", "Q32815")], "town"), Q71=([("city", "Q515")], "town"))
        with tempfile.TemporaryDirectory() as d:
            data, summary = self.run_main(Path(d), answers, screen)
        log = {r[0]: r[1:] for r in csv.reader(io.StringIO(self.last_log.decode("utf-8")))}
        self.assertEqual(log["Q70"], ["place", "not_a_place"])                      # class QID Q32815 (mosque), whatever the label
        self.assertNotIn("Q71", log)

    def test_crime_rows_are_dropped_and_logged_by_id_and_reason_only(self):
        answers = dict(ANSWERS)
        answers["person"] = ANSWERS["person"] + [binding("Q50", "আহমেদ আলী", "Ahmed Ali", 5)]
        answers["place"] = ANSWERS["place"] + [binding("Q51", "রংপুর", "Rangpur", 5), binding("Q52", "খুলনা", "Khulna", 5)]
        answers["event_Q1190554"] = ANSWERS["event_Q1190554"] + [
            {"item": {"value": "http://www.wikidata.org/entity/Q51"}}]
        screen = dict(SCREEN, Q50=(["human"], "invented convicted terrorist"), Q51=(["village massacre"], "event"),
                      Q52=(["railway station"], "railway station in Bangladesh"))
        with tempfile.TemporaryDirectory() as d:
            data, summary = self.run_main(Path(d), answers, screen)
        log = {r[0]: r[1:] for r in csv.reader(io.StringIO(self.last_log.decode("utf-8")))}
        self.assertEqual(log["Q50"], ["person", "crime_person"])
        self.assertEqual(log["Q51"], ["event", "crime_event"])
        self.assertEqual(log["Q52"], ["place", "not_a_place"])
        text = self.last_log.decode("utf-8")
        for name in ("আহমেদ আলী", "Ahmed Ali", "রংপুর", "Rangpur", "খুলনা", "Khulna"):
            self.assertNotIn(name, text)
            self.assertNotIn(name, data.decode("utf-8"))                      # and no row of these pairs is kept
        self.assertEqual(summary["failed_checks_pairs_by_type"]["crime_person"], {"person": 1})
        self.assertEqual(summary["failed_checks_pairs_by_type"]["crime_event"], {"event": 1})
        self.assertEqual(summary["failed_checks_pairs_by_type"]["not_a_place"], {"place": 1})
        self.assertEqual(summary["not_a_place_by_kind_pairs"], {"structure": 1})


def pair(bn, latin, ty="person", spell="true", qid="Q1"):
    return {"type": ty, "bn": bn, "latin": latin, "spell": spell, "id": qid}


def failures(bn, latin, ty="person", spell="true", qid="Q1", info=None, first_seen=None):
    """The checks that a pair fails; info: P31 labels and description of the item (a plain place or person by default)."""
    wd = {qid: info or {"classes": ["city"] if ty == "place" else ["human"], "desc": ""}}
    return checks.pair_failures(pair(bn, latin, ty, spell, qid), wd, first_seen or {})


# Rajiv's examples from his validator run on the first checked file (PR #969, comment of 30 Nov 2026): (Bengali, Latin)
ALIGN_FAIL = [("সুন্দা প্রণালী", "Sunda Strait"), ("পিনাটুবো পর্বত", "Pinatubo"),
              ("জে. ডি. বার্নাল", "John Desmond Bernal"), ("মোবারকগঞ্জ চিনি কল লিমিটেড", "Mobarakgonj Sugar Mills Ltd."),
              ("ঝিনাইদহ সরকারি টেকনিক্যাল স্কুল ও কলেজ", "Technical Education Institute of Bangladesh"),
              ("আফগানিস্তান ইসলামী আমিরাত", "Islamic Emirate of Afghanistan"), ("কৌমুদী শিক্ষক", "Kaumudi Teacher")]
SPELLINGS = [("রবীন্দ্রনাথ ঠাকুর", "Rabindranath Tagore"), ("মোশাররফ হোসেন", "Mosharraf Hossain"),
             ("ল্যারি হাগমেন", "Larry Hagman"), ("কলকাতা", "Kolkata"), ("ঢাকা", "Dhaka"), ("গগৈ", "gogoi"),
             ("জে. ডি. বার্নাল", "J. D. Bernal"), ("আল-ইদ্রিসি", "al-Idrisi")]


class PortedChecks(unittest.TestCase):
    """One test per check of ke2_names_bn_checks.py (ported from #1013's ke2_validate.py), on Rajiv's examples."""

    def test_checks_are_listed_once_in_order(self):
        self.assertEqual(checks.CHECKS, ["translated_word", "not_word_aligned", "hygiene", "length_ratio", "person_of_text",
                                         "regnal_number", "duplicate", "not_a_place", "crime_event", "crime_person", "crime_person_wd", "crime_org", "crime_words",
                                         "tsai_review_2dec"])

    # 1. words that do not line up
    def test_alignment_fails_on_rajivs_seven_examples(self):
        for bn, la in ALIGN_FAIL:
            self.assertFalse(checks.aligned(bn, la), la)
            self.assertIn("not_word_aligned", failures(bn, la, "place"), la)

    def test_alignment_holds_for_spellings(self):
        for bn, la in SPELLINGS:
            self.assertTrue(checks.aligned(bn, la), la)
            self.assertNotIn("not_word_aligned", failures(bn, la), la)

    def test_alignment_thresholds(self):
        """One word against two joined words needs MERGE_TH, one against one needs TH (#1013's values)."""
        self.assertEqual((checks.TH, checks.MERGE_TH), (0.66, 0.9))
        self.assertFalse(checks.aligned("পিনাটুবো পর্বত", "Pinatubo"))      # a dropped word: 0.67 < MERGE_TH
        self.assertTrue(checks.aligned("পিনাটুবো পর্বত", "Pinatubo Parbat"))
        self.assertTrue(checks.aligned("রাজাপুর", "Raja Pur"))               # joined words 1:2
        self.assertFalse(checks.aligned("জে. ডি. বার্নাল", "John Desmond Bernal"))   # a Latin initial must match an initial
        self.assertFalse(checks.aligned("", "Dhaka"))
        self.assertFalse(checks.aligned("মুখোপাধ্যায়", "Mukherji"))             # a different transliteration: 0.5 < TH
        self.assertEqual(checks.tsim("মুখোপাধ্যায়", "Mukherji"), 0.5)
        self.assertTrue(checks.aligned("জে. ডি.", "J. D."))                     # initials match initials
        self.assertFalse(checks.aligned("জে. ডি.", "J. X."))
        self.assertFalse(checks.aligned("জে", "D"))

    def test_alignment_spelling_variants_of_english_sounds(self):
        """Pairs that were dropped as misaligned although the Bengali spells the English name (measured on the first file)."""
        for bn, la in [("হাউজ", "House"), ("নিউজ", "News"), ("লিজা", "Lisa"),                    # s said as z, written জ
                       ("দাউদ", "Dowd"),                                                            # w as a vowel (ow, aw, ew)
                       ("লুচিও", "Lucio"), ("রিচি", "ricci"),                                      # Italian c before i
                       ("হারিস", "Harith"), ("ইবনুল হারিস", "ibnul Harith"),                        # th written স
                       ("টেকনোলজি", "Technology"), ("হিউ জ্যাকম্যান", "Hugh Jackman"), ("হু", "Who"),
                       ("হোরাশিও", "horatio"), ("লোগান ফন বীক", "Logan van Beek"), ("জুম করপোরেশন", "Xoom Corporation")]:
            self.assertTrue(checks.aligned(bn, la), la)
        self.assertEqual(checks.lskel("Lisa", 64), checks.lskel("Lija"))
        self.assertEqual(checks.lskel("Dowd", 128), checks.lskel("Dod"))
        self.assertEqual(checks.lskel("Harith", 256), checks.lskel("Haris"))
        self.assertEqual(checks.lskel("Lucio", 512), checks.lskel("Luchio"))
        self.assertEqual(checks.lskel("Biology", 2), checks.lskel("Bioloji"))             # g before y, e or i
        self.assertEqual(checks.lskel("George", 2), checks.lskel("Jorje"))
        self.assertEqual(checks.lskel("Hugh", 2048), checks.lskel("Hu"))
        self.assertEqual(checks.lskel("Who", 4096), checks.lskel("Ho"))
        self.assertEqual(checks.lskel("Technology", 1024), checks.lskel("Teknology"))
        self.assertEqual(checks.lskel("Horatio", 8192), checks.lskel("Horasio"))
        self.assertEqual(checks.lskel("van", 65536), checks.lskel("fan"))
        self.assertEqual(checks.lskel("Xoom", 131072), checks.lskel("Zoom"))
        self.assertIn(checks.bskel("হারিস"), checks.lskel_variants("Harith"))
        self.assertIn(checks.bskel("হাউজ"), checks.lskel_variants("House"))
        for bn, la in [("লিজা", "Mark"), ("দাউদ", "Dilip"), ("নিউজ", "Paper")]:           # the variants do not match anything
            self.assertFalse(checks.aligned(bn, la), la)

    def test_alignment_of_and_the(self):
        self.assertTrue(checks.aligned("পোর্ট অব স্পেন", "Port of Spain"))
        self.assertTrue(checks.aligned("ব্যাংক অব ইংল্যান্ড", "Bank of England"))
        self.assertTrue(checks.aligned("ভয়েস অফ জিহাদ", "Voice of Jihad"))
        self.assertFalse(checks.aligned("পোর্ট স্পেন", "Port of Spain"))                    # "of" not written: a missing word
        self.assertFalse(checks.aligned("পোর্ট ঘর স্পেন", "Port of Spain"))
        self.assertTrue(checks.aligned("দ্য হু", "The Who"))
        self.assertTrue(checks.aligned("দি ইন্ডিয়ান এক্সপ্রেস", "The Indian Express"))
        self.assertFalse(checks.aligned("ইন্ডিয়ান এক্সপ্রেস", "The Indian Express"))

    def test_alignment_persian_e_is_written_on_the_word_before_it(self):
        self.assertTrue(checks.aligned("জমিয়ত উলামায়ে হিন্দ", "Jamiat Ulema-e-Hind"))
        self.assertTrue(checks.aligned("খেলাফতে রব্বানী পার্টি", "Khilafat-e-Rabbani Party"))
        self.assertFalse(checks.aligned("জমিয়ত হিন্দ", "Jamiat Ulema-e-Hind"))
        self.assertTrue(checks.aligned("কালা-ই-জঙ্গি", "Qala-i-Jangi"))

    def test_alignment_of_an_initialism_against_the_letter_names(self):
        for bn, la in [("এইচএসবিসি", "HSBC"), ("জিপিএইচ ইস্পাত লিমিটেড", "GPH Ispat Limited"), ("এইচ. এস. বি. সি.", "HSBC"),
                       ("পিডব্লিউডি স্পোর্টস ক্লাব", "PWD Sports Club"), ("ইস্টবেঙ্গল এফসি", "East Bengal FC"),
                       ("এইচএসবিসি ব্যাংক", "HSBC Bank"), ("এইচ এস বি সি", "HSBC"), ("এইচএসবিসি", "H.S.B.C.")]:
            self.assertTrue(checks.aligned(bn, la), la)
        for bn, la in [("এইচএসবিডি", "HSBC"), ("এইচএস", "HSBC"), ("এইচএসবিসিএ", "HSBC"), ("কলকাতা", "HSBC")]:
            self.assertFalse(checks.aligned(bn, la), (bn, la))
        self.assertTrue(checks.is_initialism("HSBC") and checks.is_initialism("FC"))
        self.assertFalse(checks.is_initialism("Hsbc") or checks.is_initialism("A") or checks.is_initialism("H2O"))
        self.assertTrue(checks.initialism_re("HSBC").fullmatch("এইচএসবিসি"))
        self.assertTrue(checks.initialism_re("WWW").fullmatch("ডব্লিউডাব্লিউডব্লু"))

    def test_alignment_a_bengali_vowel_letter_is_an_initial(self):
        self.assertTrue(checks.aligned("আ ফ ম খালিদ হোসেন", "A F M Khalid Hossain"))
        self.assertEqual(checks.tsim("আ", "B"), 0.0)
        self.assertEqual(checks.tsim("আ", "A"), 1.0)
        self.assertFalse(checks.aligned("আ ফ ম", "B F M"))

    def test_alignment_a_bengali_initial_is_no_match_for_a_whole_name(self):
        self.assertFalse(checks.aligned("জে জে থমসন", "Joseph John Thomson"))
        self.assertTrue(checks.aligned("জে জে থমসন", "J J Thomson"))
        self.assertEqual(checks.tsim("জে", "Joseph"), 0.0)

    def test_alignment_a_regnal_numeral_may_stand_on_either_side(self):
        self.assertTrue(checks.aligned("দ্বিতীয় চন্দ্রগুপ্ত", "Chandragupta II"))
        self.assertTrue(checks.aligned("তৃতীয় ইয়াজিদ", "Yazid III"))
        self.assertFalse(checks.aligned("তৃতীয় ইয়াজিদ", "Yazid IV"))                      # the numerals disagree: nothing is removed
        self.assertFalse(checks.aligned("দ্বিতীয় চন্দ্রগুপ্ত", "Chandragupta"))

    def test_precomposed_nukta_letters_are_read_as_letter_plus_nukta(self):
        """U+09DC ড় U+09DD ঢ় U+09DF য় decompose (NFC leaves them decomposed), so the skeleton and the checks see ড+nukta."""
        for pre, dec in [("\u09dc", "\u09a1\u09bc"), ("\u09dd", "\u09a2\u09bc"), ("\u09df", "\u09af\u09bc")]:
            self.assertEqual(checks.bskel("ক" + pre + "ক"), checks.bskel("ক" + dec + "ক"))
            self.assertEqual(names.clean("ক" + pre), "ক" + dec)
            self.assertIn("not NFC", checks.hygiene_errors("ক" + pre, True))            # the raw precomposed form is not NFC
            self.assertEqual(checks.hygiene_errors("ক" + dec, True), [])
        self.assertEqual(checks.bskel("ব\u09dc"), "br")
        self.assertEqual(checks.bskel("ব\u09dc", 1), "bd")
        self.assertEqual(checks.bskel("হ\u09df"), "")                                      # য় is y, dropped
        self.assertTrue(checks.aligned("বা\u09dcি", "Bari"))
        self.assertTrue(checks.aligned("বা\u09a1\u09bcি", "Bari"))
        self.assertTrue(checks.aligned("ময়মনসিংহ", "Mymensingh"))
        self.assertTrue(checks.aligned("ম\u09dfমনসিংহ", "Mymensingh"))

    def test_skeletons(self):
        self.assertEqual(checks.bskel("রবীন্দ্রনাথ"), checks.lskel("Rabindranath"))
        self.assertEqual(checks.bskel("যশোর"), checks.lskel("Jessore"))
        self.assertEqual(checks.bskel("বড়"), "br")
        self.assertEqual(checks.bskel("বড়", 1), "bd")                        # ড় can be written d in Latin
        self.assertEqual(checks.bskel("প্রণালী"), "prnl")
        self.assertEqual(checks.bskel("ব্যাংক"), "bnk")                      # ya-phala is no j
        self.assertEqual(checks.bskel("কৃষ্ণ"), checks.lskel("Krishna"))
        self.assertEqual(checks.bskel("লক্ষ্মী"), checks.lskel("Lakshmi"))
        self.assertEqual(checks.bskel("a\u200dক"), "k")                      # ZWJ ignored
        self.assertEqual(checks.lskel("Washington", 16), checks.lskel("Ashington"))
        self.assertEqual(checks.lskel("Rangpur", 32), checks.lskel("Ranpur"))

    # 2. hygiene
    def test_hygiene_fails_on_rajivs_examples(self):
        self.assertIn("comma", checks.hygiene_errors("চতুর্থ চার্লস, পবিত্র রোমান সম্রাট", True))
        self.assertIn("comma", checks.hygiene_errors("Robert Baden-Powell, 1st Baron Baden-Powell", False))
        self.assertIn("apostrophe", checks.hygiene_errors("পাচায়াপ্পা'স কলেজ", True))
        self.assertIn("ampersand", checks.hygiene_errors("Marks & Spencer", False))
        self.assertIn("dash", checks.hygiene_errors("Delhi\u2013Meerut Expressway", False))
        self.assertTrue(checks.hygiene_errors("দিল্লি\u2013মিরাট", True))     # an en dash in the Bengali
        for bn, la in [("চতুর্থ চার্লস, পবিত্র রোমান সম্রাট", "Charles IV"), ("কলেজ", "Baden, Powell"),
                       ("পাচায়াপ্পা'স", "Pachaiyappa"), ("মার্কস", "Marks & Spencer")]:
            self.assertIn("hygiene", failures(bn, la), la)

    def test_hygiene_other_errors(self):
        self.assertIn("double space", checks.hygiene_errors("ঢাকা  শহর", True))
        self.assertIn("leading/trailing space", checks.hygiene_errors("ঢাকা ", True))
        self.assertIn("not NFC", checks.hygiene_errors("Cafe\u0301", False))
        self.assertIn("double dot", checks.hygiene_errors("A..B", False))
        self.assertIn("Latin letter in Bengali", checks.hygiene_errors("ঢাকা Dhaka", True))
        self.assertIn("danda in name", checks.hygiene_errors("ঢাকা\u0964", True))
        self.assertIn("space before a dot", checks.hygiene_errors("এস . এম", True))
        self.assertIn("zero used as a dot", checks.hygiene_errors("এস\u09e6 এম", True))
        self.assertIn("non-Bengali character", checks.hygiene_errors("ঢাকা (শহর)", True))
        self.assertIn("non-Latin character", checks.hygiene_errors("Dhaka (city)", False))
        self.assertIn("non-Latin character", checks.hygiene_errors("Dhaka 2", False))

    def test_hygiene_accepts_what_the_filters_accept(self):
        for s in ["আল-ইদ্রিসি", "এস. এম. মজিবুর রহমান", "কি\u200cন্তু", "র\u200d্য"]:      # hyphen, dots, ZWNJ, ZWJ
            self.assertEqual(checks.hygiene_errors(s, True), [], s)
        for s in ["Al-Idrisi", "Ōe Kenzaburō", "Ḥabīb al-Raḥmān", "Bah\u00e1\u02bcu'll\u00e1h", "Chelsea F.C.", "M.A. Jalil"]:
            self.assertEqual(checks.hygiene_errors(s, False), [], s)

    # 3. length ratio
    def test_length_ratio_fails_on_rajivs_examples(self):
        for bn, la in [("রাজা পুরুষোত্তম", "Poros"),
                       ("আল-ইদ্রিসি", "Abu Abdullah Muhammad al-Idrisi al-Qurtubi al-Hasani as-Sabti")]:
            self.assertFalse(checks.ratio_ok(bn, la), la)
            self.assertIn("length_ratio", failures(bn, la), la)

    def test_length_ratio_band_is_closed_at_both_ends(self):
        self.assertEqual((checks.RATIO_MIN, checks.RATIO_MAX), (0.6, 2.6))
        bn = "ক" * 10
        self.assertTrue(checks.ratio_ok(bn, "a" * 6))                           # 0.6
        self.assertFalse(checks.ratio_ok(bn, "a" * 5))
        self.assertTrue(checks.ratio_ok(bn, "a" * 26))                          # 2.6
        self.assertFalse(checks.ratio_ok(bn, "a" * 27))
        self.assertEqual(checks.ratio("ক ক", "ab c"), 1.5)                       # spaces do not count

    def test_length_ratio_exempts_glued_initials(self):
        self.assertFalse(checks.ratio_ok("টা", "Tata Sons Limited Company"))        # out of band
        self.assertTrue(checks.ratio_ok("টা", "TATA Sons Limited Company"))         # 2 to 4 capitals in a row: exempt
        self.assertTrue(checks.ratio_ok("টা", "JRD Tata Sons Limited Company"))
        self.assertFalse(checks.ratio_ok("টা", "ABCDE Sons Limited Company"))       # 5 capitals: not glued initials
        self.assertFalse(checks.ratio_ok("টা", "A Sons Limited Company"))           # one capital: not glued initials

    # 4. person " of " and regnal numbers
    def test_person_of_text_fails_on_rajivs_examples(self):
        for bn, la in [("চতুর্দশ লুই", "Louis XIV of France"), ("প্রথম ফয়সাল", "Faisal I of Iraq"),
                       ("মাইটিলিনের পিটাকাস", "Pittacus of Mytilene"),
                       ("ডেভিড হাওয়েল, গিল্ডফোর্ডের ব্যারন হাওয়েল", "David Howell, Baron Howell of Guildford")]:
            self.assertTrue(checks.has_of(la), la)
            self.assertIn("person_of_text", failures(bn, la, "person"), la)
        self.assertNotIn("person_of_text", failures("পানিপথের যুদ্ধ", "Battle of Panipat", "event"))   # persons only
        self.assertFalse(checks.has_of("Offord Roberts"))                          # a whole word

    def test_regnal_numbers_must_agree(self):
        self.assertTrue(checks.regnal_ok("চতুর্থ চার্লস", "Charles IV"))
        self.assertTrue(checks.regnal_ok("চতুর্দশ লুই", "Louis XIV of France"))
        self.assertTrue(checks.regnal_ok("প্রথম ফয়সাল", "Faisal I of Iraq"))       # the numerals agree (the "of" check flags it)
        self.assertFalse(checks.regnal_ok("চতুর্থ চার্লস", "Charles V"))
        self.assertFalse(checks.regnal_ok("চার্লস", "Charles IV"))                  # a number only in the Latin
        self.assertFalse(checks.regnal_ok("চতুর্থ চার্লস", "Charles"))              # a number only in the Bengali
        self.assertFalse(checks.regnal_ok("রবার্ট ব্যাডেন পাওয়েল", "Robert Baden-Powell, 1st Baron Baden-Powell"))
        self.assertEqual(checks.bn_nums("প্রথম ফয়সাল"), [1])
        self.assertEqual(checks.bn_nums("ষোড়শ লুই"), [16])
        self.assertEqual(checks.latin_nums("Louis XIV of France"), [14])
        self.assertEqual(checks.latin_nums("Faisal I of Iraq"), [1])
        self.assertEqual(checks.latin_nums("King Abdullah I Mosque"), [])           # an "I" before a word is an initial
        self.assertEqual(checks.latin_nums("I Ching"), [])                          # a numeral is never the first word
        self.assertEqual(checks.latin_nums("XIV Louis"), [])
        self.assertIn("regnal_number", failures("চতুর্থ চার্লস", "Charles V", "person"))
        self.assertNotIn("regnal_number", failures("চতুর্থ চার্লস", "Charles IV", "person"))

    # 5. duplicate pairs
    def test_duplicate_keeps_the_first_pair_and_drops_the_later_one(self):
        rows = []
        for qid, ty in [("Q16221336", "person"), ("Q84234161", "person"), ("Q5", "person")]:
            la = "Mosharraf Hossain" if qid != "Q5" else "Mohammad Hossain"
            bn = "মোশাররফ হোসেন" if qid != "Q5" else "মোহাম্মদ হোসেন"
            rows += [{"name": bn, "script": "Beng", "type": ty, "id": qid, "latin_is_spelling": "true"},
                     {"name": la, "script": "Latn", "type": ty, "id": qid, "latin_is_spelling": "true"}]
        res = checks.validate_rows(rows, {q: {"classes": ["human"], "desc": ""} for q in ("Q16221336", "Q84234161", "Q5")})
        self.assertEqual(res["duplicate"], [4])                                     # the Bengali row of the later pair only
        first = {("মোশাররফ হোসেন", "Mosharraf Hossain"): "Q16221336"}
        self.assertNotIn("duplicate", failures("মোশাররফ হোসেন", "Mosharraf Hossain", qid="Q16221336", first_seen=first))
        self.assertIn("duplicate", failures("মোশাররফ হোসেন", "Mosharraf Hossain", qid="Q84234161", first_seen=first))

    # 6. place rows whose Wikidata item is not a place
    def test_place_screen_on_rajivs_examples(self):
        for label, classes in [("Turkish language", ["modern language", "natural language"]),
                               ("Dnipro metro", ["rapid transit"]),
                               ("OPCW", ["intergovernmental organization"]),
                               ("Pachaiyappa's College", ["college"]),
                               ("Hollins University", ["private university"]),
                               ("Naogaon Zilla School", ["zilla school"]),
                               ("geography of a place", ["geography of geographic location"]),
                               ("a restaurant", ["restaurant"]), ("a shopping centre", ["shopping center"]),
                               ("a brothel", ["brothel"]), ("a nuclear plant", ["nuclear power plant"])]:
            self.assertFalse(checks.place_ok(classes), label)
            self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info={"classes": classes, "desc": ""}), label)

    def test_place_screen_structure_classes_of_1013(self):
        for c in ["road", "street", "dam", "museum", "art museum", "building", "office building", "railway station",
                  "metro station", "station located on surface", "road bridge", "airport", "tower", "monument", "palace",
                  "mausoleum", "sports venue", "built structure", "stepwell", "official residence"]:
            self.assertFalse(checks.place_ok([c]), c)
            self.assertFalse(checks.place_ok(["city", c]), c)                       # one such class is enough
            self.assertTrue(checks.class_is_hard_not_place(c), c)

    def test_place_screen_keeps_places(self):
        for classes in [["city"], ["big city"], ["union council of Bangladesh"], ["upazila of Bangladesh"],
                        ["village in India"], ["river"], ["college town"], ["sacred place"],
                        ["human settlement", "college"], ["pilgrimage site"], ["sovereign state"], ["thana of Bangladesh"],
                        ["union of Bangladesh"], ["mouza"], ["ward of Nepal"], ["district of India"], ["division of Bangladesh"],
                        ["municipality of Spain"], ["mahalle"], ["waterfall"], ["archaeological site"]]:
            self.assertTrue(checks.place_ok(classes), classes)
        self.assertFalse(checks.place_ok([]))                                       # no P31 at all, no description
        self.assertFalse(checks.place_ok(["college", "natural language"]))          # every class is a not-place class
        self.assertFalse(checks.place_ok(["historical period", "civilization"]))

    def test_place_screen_keeps_historical_states_and_countries(self):
        for classes in [["historical country"], ["personal union"], ["personal union", "state in the Holy Roman Empire", "historical country"],
                        ["ancient civilization"], ["kingdom"], ["empire"], ["former administrative territorial entity"],
                        ["historical unrecognized state"], ["South African bantustan"], ["successor state"], ["princely state"]]:
            self.assertTrue(checks.place_ok(classes), classes)
        self.assertFalse(checks.place_ok(["historical period"]))

    def test_place_gate_drops_a_class_that_is_in_no_list(self):
        """#1013's positive gate: a class that is not a place class does not pass, whatever it is."""
        for classes in [["lander"], ["trademark"], ["bottled water", "trademark"], ["West Midlands Metro tram stop"],
                        ["LGBT archive"], ["gravitational-wave detector"], ["flood barrier"], ["watermill"], ["geological formation"],
                        ["political police", "secret police"], ["hotel"], ["casino"], ["movie theater"], ["opera house"],
                        ["concert hall"], ["shopping center"], ["military base"], ["naval base"], ["fixed construction"]]:
            self.assertFalse(checks.place_ok(classes), classes)
            self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info={"classes": classes, "desc": ""}), classes)

    def test_place_gate_drops_stadiums_grounds_and_arenas(self):
        for classes in [["stadium"], ["multi-purpose stadium"], ["cricket field"], ["cricket ground"], ["association football pitch"],
                        ["indoor arena"], ["sports complex"], ["stadium", "sports venue"], ["stadium", "historic site"],
                        ["city", "stadium"], ["park", "arena"], ["park", "cricket ground"], ["park", "pitch"],
                        ["town", "sports complex"], ["park", "cricket field"]]:       # one structure class is enough
            self.assertFalse(checks.place_ok(classes), classes)
        self.assertEqual(checks.place_failure_kind(["stadium"]), "structure")

    def test_place_gate_a_class_with_a_not_place_word_is_no_place_class(self):
        for c in ["village football club", "river newspaper", "park festival", "town council office", "village school"]:
            self.assertFalse(checks.class_is_place(c), c)
            self.assertFalse(checks.place_ok([c]), c)
        for c in ["village", "river", "park", "union council of Bangladesh", "college town"]:
            self.assertTrue(checks.class_is_place(c), c)

    def test_place_gate_not_place_words_and_extra_classes_beat_place_words(self):
        for c in ["language of the region", "geography of a region", "city rapid transit", "international organization of cities",
                  "intergovernmental organization of states", "city restaurant", "city shopping district"]:
            self.assertFalse(checks.class_is_place(c), c)
        for classes in [["city", "brothel"], ["city", "nuclear power plant"], ["city", "madrasa"], ["city", "seminary"],
                        ["village", "trade union"], ["river", "power plant"]]:
            self.assertFalse(checks.place_ok(classes), classes)
        self.assertTrue(checks.place_ok(["union council of Bangladesh"]))             # "union" alone is no hard class

    def test_place_gate_structures_of_a_fort_or_gate_kind_fail(self):
        """The recheck's structure classes: not made places by #1013's city, fort or minaret words."""
        for c in ["city gate", "gate", "gateway", "city wall", "fort", "fortress", "fortification", "castle", "minaret", "tower",
                  "market cross", "buttercross", "cathedral", "Anglican or Episcopal cathedral"]:
            self.assertFalse(checks.place_ok([c]), c)
            self.assertFalse(checks.place_ok(["city", c]), c)                        # one structure class is enough
            self.assertEqual(checks.place_failure_kind([c]), "structure", c)
        for c in ["dzong in Tibet", "kasbah", "alcazar", "Sufi lodge", "imaret", "husayniyya", "ruin", "mahal"]:
            self.assertFalse(checks.place_ok([c]), c)                                # in no list: no place class
        self.assertFalse(checks.place_ok(["sanctuary", "Sufi lodge"]))
        self.assertFalse(checks.place_ok(["shrine", "castle", "archaeological site"]))   # a castle class is a structure

    RELIGIOUS = ["mosque", "masjid", "Jame Masjid", "Hindu temple", "Buddhist temple", "Chinese temple", "temple", "temple complex",
                 "mandir", "church", "Church of England parish church", "chapel", "cathedral", "Anglican or Episcopal cathedral", "basilica",
                 "shrine", "tomb", "mausoleum", "dargah", "gurdwara", "synagogue", "pagoda", "monastery", "matha", "stupa", "vihara"]

    def test_place_gate_religious_buildings_are_structures(self):
        """TSAI's review of 30 Nov on #969: a mosque, temple, church, shrine, tomb and the like is a built structure, not a place
        (this overrides #1013, whose PLACE_RE keeps them)."""
        for c in self.RELIGIOUS:
            self.assertFalse(checks.place_ok([c]), c)
            self.assertFalse(checks.place_ok(["city", c]), c)                        # one such class is enough
            self.assertFalse(checks.place_ok(["archaeological site", c]), c)
            self.assertTrue(checks.class_is_hard_not_place(c), c)
            self.assertIn(checks.place_failure_kind([c]), ("religious_building", "structure"), c)
            self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info={"classes": [c], "desc": ""}), c)
        self.assertEqual(checks.place_failure_kind(["mosque"]), "religious_building")
        self.assertFalse(checks.place_ok(["archaeological site", "Buddhist temple", "Hindu temple", "temple complex"]))
        self.assertFalse(checks.place_ok(["mosque", "tomb"]))
        self.assertFalse(checks.place_ok(["mosque", "educational institution"]))
        for c in ["sacred place", "pilgrimage site", "holy city", "city", "archaeological site"]:
            self.assertTrue(checks.place_ok([c]), c)                                 # a holy place that is no building stays a place

    def test_religious_buildings_are_dropped_in_every_plural_and_word_form(self):
        for c in ["mosques", "temples", "churches", "shrines", "tombs", "monasteries", "stupas", "pagodas", "synagogues", "dargahs"]:
            self.assertFalse(checks.place_ok(["village", c]), c)
        self.assertFalse(checks.place_ok(["village", "temple town"]))                # the word temple, whatever the rest says

    # the structure classes of #972 (the English R4), by label words and by class QID
    def test_place_gate_covers_the_structure_classes_of_972_by_label(self):
        for c in ["building", "road", "highway", "dam", "museum", "railway station", "station", "airport", "religious building", "mosque",
                  "abbey", "monument", "tower", "castle", "castle ruin", "fortification", "fortress", "fort", "city gate", "wall",
                  "separation barrier", "cordon", "concentration camp", "destroyed building or structure", "Nazi concentration camp",
                  "ecclesiastical district", "eparchy", "titular see", "military base", "naval base", "air base"]:
            self.assertFalse(checks.place_ok(["city", c]), c)
            self.assertFalse(checks.place_ok([c]), c)

    def test_place_gate_covers_the_structure_classes_of_972_by_qid(self):
        q972 = ("Q41176 Q34442 Q269949 Q12323 Q33506 Q55488 Q12819564 Q1248784 Q24398318 Q32815 Q160742 Q4989906 Q12518 Q23413 "
                "Q17715832 Q57821 Q57831 Q1785071 Q82117 Q42948 Q27627826 Q1784293 Q152081 Q19860854 Q811979 "
                "Q5 Q192350 Q15217609 Q245016 Q1492823").split()
        self.assertEqual(set(q972), set(checks.NOT_PLACE_QIDS))
        for q in q972:
            self.assertFalse(checks.place_ok(["city"], "", [q]), q)                  # a label that looks like a place, a structure QID
            self.assertFalse(checks.place_ok(["city", "town"], "", ["Q515", q]), q)
            info = {"classes": ["city"], "desc": "", "qids": ["Q515", q]}
            self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=info), q)
        self.assertTrue(checks.place_ok(["city"], "", ["Q515"]))
        self.assertTrue(checks.place_ok(["city"], "", []))
        self.assertTrue(checks.place_ok(["city"], "", None))
        info = {"classes": ["city"], "desc": ""}                                      # no "qids" key at all
        self.assertNotIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=info))

    def test_place_gate_festival_event_and_organisation_classes_are_not_places(self):
        for c in ["festival", "music festival", "Hindu festival", "fair", "book fair", "carnival", "recurring event", "recurring sporting event",
                  "annual event", "organization", "non-profit organization", "religious organization", "society", "learned society",
                  "nonprofit organisation"]:
            self.assertFalse(checks.place_ok(["city", c]), c)                        # one such class drops the item
            self.assertFalse(checks.place_ok([c]), c)
        self.assertEqual(checks.place_failure_kind(["festival"]), "event_or_organisation")
        self.assertEqual(checks.place_failure_kind(["recurring sporting event"]), "event_or_organisation")

    def test_place_gate_a_festival_or_society_description_is_no_place(self):
        for desc in ["Festival a temple in Kerala, South India", "festival held every year", "Annual fair in a town", "Carnival of an invented city",
                     "Pooram festival at an invented village", "Hindu society in an invented city", "Cultural association of an invented town",
                     "club of an invented city"]:
            self.assertTrue(checks.desc_is_event_or_org(desc), desc)
            self.assertFalse(checks.place_ok(["city"], desc), desc)
            self.assertFalse(checks.place_ok([], desc), desc)
        for desc in ["", None, "town in Kerala", "village development committee in Nepal", "city with a festival in spring",
                     "village in the Society Islands", "river near a fair", "village in Club Town", "town of Festival Road"]:
            self.assertFalse(checks.desc_is_event_or_org(desc), desc)
        self.assertTrue(checks.place_ok(["city"], "city with a festival in spring"))

    def test_place_gate_country_nation_quarter_are_whole_class_words(self):
        for c in ["headquarters", "country house", "country inn", "country pub", "country store", "country code", "country seat",
                  "country club", "religious denomination", "micronation", "country music venue"]:
            self.assertFalse(checks.place_ok([c]), c)
        for c in ["country", "island country", "landlocked country", "country sometimes considered transcontinental", "nation",
                  "quarter", "old quarter", "Mediterranean country"]:
            self.assertTrue(checks.place_ok([c]), c)

    def test_place_gate_seas_plateaus_trenches_and_islets_are_places(self):
        for c in ["sea", "adjacent sea", "plateau", "oceanic trench", "islet", "strait", "archipelago", "peninsula", "coral reef", "atoll"]:
            self.assertTrue(checks.place_ok([c]), c)
        self.assertFalse(checks.place_ok(["sea bank"]))                              # #1013's "bank" word (a known error of the gate)

    def test_place_gate_a_structure_class_wins_over_a_place_class(self):
        self.assertFalse(checks.place_ok(["archaeological site", "museum"]))        # a site with a museum class (#1013's rule)
        self.assertFalse(checks.place_ok(["city", "railway station"]))
        self.assertFalse(checks.place_ok(["mosque", "building"]))

    def test_place_fallback_reads_the_description_when_there_is_no_p31(self):
        for desc in ["Urban settlement in Bangladesh", "Urban settlement in Noakhali, Bangladesh", "cave in Tamil Nadu, India",
                     "waterfall in Rangamati District, Bangladesh", "archaeological site in Mainamati, Comilla, Bangladesh",
                     "village in Barisal", "union in Betagi Upazila", "pond in Dhaka", "lake in Kashmir", "island in the Bay of Bengal",
                     "forest beat under the Rajkandi Reserved Forest of Bangladesh", "mountain in Nepal", "park in Kolkata",
                     "locality in Dhaka"]:
            self.assertTrue(checks.place_ok([], desc), desc)
            self.assertTrue(checks.desc_is_place(desc), desc)
        for desc in ["", None, "shopping mall in Cairo, Egypt", "College in Jhenaidah", "Law College in Chittagong",
                     "brothel complex in Narayanganj, Bangladesh", "150 years old Zamindar Palace", "historical local market of Chittagong",
                     "A proposed economic zone in Cox's Bazar", "stadium in Dhaka", "hotel in the town of Cox's Bazar",
                     "educational institute of the Army Medical Corps", "Nestle trademark", "robotic lander on Mars",
                     "town hall building", "village museum", "shrine in a village of Tamil Nadu", "temple in a village of Tamil Nadu", "mosque in Dhaka", "church in a town", "tomb in a village", "monastery in a district", "fort in Delhi", "castle in a town", "village football club", "district court"]:
            self.assertFalse(checks.place_ok([], desc), desc)
        self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info={"classes": [], "desc": "Nestle trademark"}))
        self.assertNotIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info={"classes": [], "desc": "Urban settlement in Bangladesh"}))
        self.assertTrue(checks.place_ok(["city"], "shopping mall"))                 # with a P31 class the description is not read

    def test_place_failure_kinds(self):
        self.assertEqual(checks.place_failure_kind([]), "no_p31")
        self.assertEqual(checks.place_failure_kind(["railway station"]), "structure")
        self.assertEqual(checks.place_failure_kind(["college"]), "education")
        self.assertEqual(checks.place_failure_kind(["modern language"]), "language")
        self.assertEqual(checks.place_failure_kind(["geography of geographic location"]), "geography_of")
        self.assertEqual(checks.place_failure_kind(["rapid transit"]), "rapid_transit")
        self.assertEqual(checks.place_failure_kind(["shopping center"]), "restaurant_shopping_brothel")
        self.assertEqual(checks.place_failure_kind(["nuclear power plant"]), "power_plant")
        self.assertEqual(checks.place_failure_kind(["intergovernmental organization"]), "organisation_or_other")

    def test_place_screen_applies_to_place_rows_only(self):
        info = {"classes": ["college"], "desc": ""}
        self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=info))
        self.assertNotIn("not_a_place", failures("ঢাকা", "Dhaka", "org", info=info))
        self.assertNotIn("not_a_place", failures("ঢাকা", "Dhaka", "name_word"))

    # 7. crimes: events (P31 classes) and people (English description). Made-up names: the real ones are not in this repo.
    def test_crime_events_by_class(self):
        for classes in [["mass killing", "wartime sexual violence", "crime of war"],
                        ["filicide", "uxoricide", "massacre", "mass shooting", "siblicide"],
                        ["targeted murder", "contract murder", "assassination attempt"], ["bomb attack"],
                        ["suicide attack", "contract murder"], ["killing of a reporter"], ["feud killing", "murder"],
                        ["mass shooting"], ["aircraft hijacking"], ["village massacre"], ["lynching"]]:
            self.assertTrue(checks.crime_event(classes), classes)
            self.assertIn("crime_event", failures("পরীক্ষা", "Test", "event", info={"classes": classes, "desc": ""}))
        for c in ["massacre", "murder", "killing", "assassination", "attack", "armed attack", "bombing", "suicide bombing",
                  "hijacking", "mass shooting", "rape", "war crime", "lynching", "kidnapping", "riot", "regicide", "mass murder"]:
            self.assertTrue(checks.crime_event([c]), c)                              # each word works alone
        for classes in [["battle"], ["siege"], ["military campaign"], ["suicide"], ["natural death"], ["recurring tennis tournament"],
                        ["book fair"], ["civil war"], ["nuclear test series"], ["treaty"], []]:
            self.assertFalse(checks.crime_event(classes), classes)
            self.assertNotIn("crime_event", failures("পরীক্ষা", "Test", "event", info={"classes": classes, "desc": ""}))
        self.assertIn("crime_event", failures("পরীক্ষা", "Test", "place", info={"classes": ["village massacre"], "desc": ""}))
        self.assertNotIn("crime_event", failures("পরীক্ষা", "Test", "person", info={"classes": ["village massacre"], "desc": ""}))

    def test_crime_persons_by_description(self):
        """Made-up descriptions of the shape of Wikidata's: no real description of a crime or victim item is kept here."""
        for desc in ["invented 18th century serial killer", "invented murder victim from nowhere (1901\u20131950)",
                     "invented terrorist and plane hijacker (1950\u20132001)", "invented terrorist", "invented gangster and local councillor",
                     "invented war criminal and lecturer", "an invented person convicted of terrorism", "invented jihadist (1960\u20132006)",
                     "invented militant leader (1980\u20132020)", "invented insurgent commander", "invented mobster",
                     "invented soldier involved in the assassination of a minister", "convicted rapist, invented",
                     "invented businessman convicted of fraud", "invented victim of a murder in 1990", "invented mafia boss",
                     "invented MP killed by a bomb (1930\u20131990)", "invented sailor tried and executed for piracy",
                     "invented minister assassinated in 1999", "invented sailor tried and executed after a trial", "invented journalist murdered in 2001",
                     "invented clerk killed in an attack on a train", "invented man executed for a murder",
                     "invented clerk killed in a bomb blast"]:
            self.assertTrue(checks.crime_person(desc), desc)
            self.assertIn("crime_person", failures("আহমেদ আলী", "Ahmed Ali", "person", info={"classes": ["human"], "desc": desc}))
        for desc in ["American therapist", "advocate for sex trafficking victims (1983\u20132025)", "invented politician", "invented terrorism researcher",
                     "invented anarchist executed by a regime", "invented poet", "invented sailor who sailed the ocean", "", None,
                     "invented clerk who was killed accidentally", "invented minister accused of corruption"]:
            self.assertFalse(checks.crime_person(desc), desc)
        self.assertNotIn("crime_person", failures("আহমেদ আলী", "Ahmed Ali", "org",
                                                  info={"classes": ["human"], "desc": "invented gangster"}))

    def test_crime_persons_pirates_and_terror_suspects(self):
        for desc in ["invented pirates", "an invented pirate", "invented terror suspect", "invented terrorism suspect",
                     "invented suspected terrorist"]:
            self.assertTrue(checks.crime_person(desc), desc)
            self.assertIn("crime_person", failures("আহমেদ আলী", "Ahmed Ali", "person", info={"classes": ["human"], "desc": desc}))
        for desc in ["invented piracy historian", "invented suspect in a theft", "invented terrorism researcher"]:
            self.assertFalse(checks.crime_person(desc), desc)

    def test_crime_org_by_description(self):
        for desc in ["invented militant organization founded in 2099", "invented Islamist militant group", "invented terrorist organisation",
                     "invented insurgent group in a region", "invented armed group", "invented armed organization",
                     "invented separatist movement", "invented jihadist network", "invented guerrilla force"]:
            self.assertTrue(checks.crime_org(desc), desc)
            self.assertIn("crime_org", failures("ঢাকা", "Dhaka", "org", info={"classes": ["organization"], "desc": desc}), desc)
            self.assertNotIn("crime_org", failures("ঢাকা", "Dhaka", "person", info={"classes": ["human"], "desc": desc}), desc)
        for desc in ["invented football club", "invented political party", "", None, "invented armed forces of a country",
                     "invented charity for refugees", "invented newspaper", "invented paramilitary group",
                     "invented volunteer security wing of a legal mass organisation"]:
            self.assertFalse(checks.crime_org(desc), desc)
        self.assertEqual(checks.CHECKS.count("crime_org"), 1)

    def test_crime_org_does_not_reach_counter_forces_victims_and_the_liberation_war(self):
        for desc in ["invented anti-terrorism force", "invented counter-terrorism task force", "invented anti terrorism unit force",
                     "invented border guard force that fights terrorist groups", "invented victims of terrorism support group",
                     "invented anti-separatist movement", "invented counterinsurgency force", "invented police force against militant groups",
                     "invented army unit against insurgent groups", "invented liberation war freedom fighters group",
                     "invented freedom fighters organisation", "invented resistance movement in 1971", "invented armed group of the liberation war",
                     "invented armed group of 1971", "invented war of independence militant front",
                     "invented counterinsurgency force of insurgent groups", "invented task force of militant groups",
                     "invented armed forces including militant groups", "invented security forces fighting a terrorist group",
                     "invented law enforcement unit tracking militant groups", "invented militant group of the liberation war",
                     "invented freedom fighters militant group", "invented resistance militant group",
                     "invented victims of a separatist movement", "invented border guard of a separatist front"]:
            self.assertFalse(checks.crime_org(desc), desc)
            self.assertNotIn("crime_org", failures("ঢাকা", "Dhaka", "org", info={"classes": ["organization"], "desc": desc}), desc)
        for desc in ["invented terrorist group", "invented insurgent faction", "invented jihadist outfit", "invented guerrilla front",
                     "invented separatist network", "invented militant force", "invented terrorist movement"]:
            self.assertTrue(checks.crime_org(desc), desc)

    def test_pirate_does_not_reach_the_pirate_party_or_a_sports_team(self):
        for desc in ["invented politician of the Pirate Party", "invented Pirate Party member", "invented baseball player for the Pittsburgh Pirates",
                     "invented footballer (Orlando Pirates)", "invented Pirates midfielder"]:
            self.assertFalse(checks.crime_person(desc), desc)
        self.assertFalse(checks.crime_person("Pirate Party of a made-up country"))
        for desc in ["invented pirate captain", "invented pirates", "Pirate captain of a made-up sea"]:
            self.assertTrue(checks.crime_person(desc), desc)

    def test_crime_words_of_1013_on_every_row(self):
        """#1013's CRIME_DEVA and CRIME_LAT words, ported (Bengali words and the Latin regex), applied to every type."""
        for bn, la in [("পরীক্ষা হত্যাকাণ্ড", "Test"), ("গণহত্যা", "Test"), ("পরীক্ষা ধর্ষণ", "Test"), ("পরীক্ষা মামলা", "Test"),
                       ("পরীক্ষা অপহরণ", "Test"), ("খুন", "Test"), ("পরীক্ষা দাঙ্গা", "Test"),
                       ("পরীক্ষা", "A murder story"), ("পরীক্ষা", "Killings in town"), ("পরীক্ষা", "Death of a test"),
                       ("পরীক্ষা", "A test massacre"), ("পরীক্ষা", "The Test case"), ("পরীক্ষা", "Test victims"),
                       ("পরীক্ষা", "A lynching"), ("পরীক্ষা", "Test kidnapping"), ("পরীক্ষা", "Assassination of Test"),
                       ("পরীক্ষা", "Test riots"), ("পরীক্ষা", "Test rape")]:
            self.assertTrue(checks.crime_words(bn, la), (bn, la))
            for ty in ("person", "place", "org", "name_word"):
                self.assertIn("crime_words", failures(bn, la, ty), (bn, la, ty))
        for bn, la in [("পরীক্ষা", "Briefcase"), ("পরীক্ষা", "Cases"), ("পরীক্ষা", "Test"), ("ঢাকা", "Dhaka"), ("পরীক্ষা", "Rapeseed")]:
            self.assertFalse(checks.crime_words(bn, la), (bn, la))

    # translated words: the latin_is_spelling column
    def test_translated_word_pairs_are_dropped(self):
        self.assertIn("translated_word", failures("শুভ্রাশ্ব মন্দির", "White Horse Temple", "place", spell="false"))
        self.assertNotIn("translated_word", failures("শুভ্রাশ্ব মন্দির", "White Horse Temple", "place", spell="true"))

    def test_a_clean_pair_fails_nothing_and_several_checks_are_all_listed(self):
        self.assertEqual(failures("রবীন্দ্রনাথ ঠাকুর", "Rabindranath Tagore"), [])
        self.assertEqual(failures("চতুর্থ চার্লস, পবিত্র রোমান সম্রাট", "Charles IV"), ["not_word_aligned", "hygiene"])
        self.assertEqual(failures("প্রথম ফয়সাল", "Faisal I of Iraq"), ["not_word_aligned", "person_of_text"])

    def test_validate_rows_gives_csv_lines_of_the_bengali_rows(self):
        rows = [{"name": "ঢাকা", "script": "Beng", "type": "place", "id": "Q1", "latin_is_spelling": "true"},
                {"name": "Dhaka", "script": "Latn", "type": "place", "id": "Q1", "latin_is_spelling": "true"},
                {"name": "পিনাটুবো পর্বত", "script": "Beng", "type": "place", "id": "Q2", "latin_is_spelling": "true"},
                {"name": "Pinatubo", "script": "Latn", "type": "place", "id": "Q2", "latin_is_spelling": "true"}]
        wd = {"Q1": {"classes": ["city"], "desc": ""}, "Q2": {"classes": ["mountain"], "desc": ""}}
        res = checks.validate_rows(rows, wd)
        self.assertEqual(res["not_word_aligned"], [4])                              # line 1 is the header
        self.assertTrue(all(v == [] for k, v in res.items() if k != "not_word_aligned"))


def read_csv_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


ZWJ, ZWNJ = "\u200d", "\u200c"


class JoinerLabels(unittest.TestCase):
    """Shankar's review of 2 Dec: the SPARQL endpoints drop U+200C and U+200D from labels; wbgetentities keeps them."""
    run_main = WikidataAndMain.run_main

    def test_restore_joiners(self):
        sp = "র\u09cdযালি"                                         # the SPARQL label: the ZWNJ is gone
        wb = "র" + ZWNJ + "\u09cdযালি"
        self.assertEqual(names.restore_joiners(sp, wb), (wb, "joiner"))
        wb2 = "র" + ZWJ + "\u09cdযা"
        self.assertEqual(names.restore_joiners("র\u09cdযা", wb2), (wb2, "joiner"))
        self.assertEqual(names.restore_joiners(sp, sp), (sp, "same"))
        self.assertEqual(names.restore_joiners(sp, None), (sp, "missing"))
        self.assertEqual(names.restore_joiners(sp, "অন্য"), (sp, "other"))                      # another label: not changed
        self.assertEqual(names.restore_joiners("Wikimedia Bangladesh", "Wikimedia Bangladesh\u200e"),
                         ("Wikimedia Bangladesh", "other"))                                      # an LRM is no joiner
        self.assertEqual(names.restore_joiners("a b", "a" + ZWJ + " b"), ("a" + ZWJ + " b", "joiner"))

    def test_restore_joiners_normalises_both_labels_to_nfc_and_never_nfkc(self):
        pre = "ক" + "\u09dc"                                                    # precomposed ড় (U+09DC): NFC decomposes it
        dec = "ক" + "\u09a1\u09bc"
        self.assertEqual(names.restore_joiners(dec, pre), (dec, "same"))                         # equal after NFC: nothing to do
        self.assertEqual(names.restore_joiners(dec, "ক" + ZWNJ + "\u09dc"), ("ক" + ZWNJ + "\u09a1\u09bc", "joiner"))
        self.assertEqual(names.restore_joiners("a b", "a  b"), ("a b", "same"))                    # single spaces: cleaned first
        # compatibility forms are different characters, not joiners: the label is not changed (NFKC would have merged them)
        self.assertEqual(names.restore_joiners("ﬁ", "fi"), ("ﬁ", "other"))

    def test_main_applies_the_joiner_labels_and_recounts_and_rechecks(self):
        answers = dict(ANSWERS)
        answers["place"] = ANSWERS["place"] + [binding("Q80", "র\u09cdযালি", "Raleigh", 5)]
        screen = dict(SCREEN, Q80=(["city"], "city in North Carolina"))
        labels = labels_of(answers)
        labels["Q80"] = {"bn": "র" + ZWNJ + "\u09cdযালি", "en": "Raleigh"}
        labels["Q1"] = {"bn": "রবীন্দ্রনাথ" + ZWJ + " ঠাকুর", "en": "Rabindranath Tagore"}
        labels["Q2"] = {"bn": "ল্যারি হাগমেন", "en": "Larry Hagman\u200e"}                       # an LRM in the English label: reported only
        with tempfile.TemporaryDirectory() as d:
            data, summary = self.run_main(Path(d), answers, screen, labels=labels,
                                          text="র" + ZWNJ + "\u09cdযালি শহর। র" + ZWNJ + "\u09cdযালি বড়।")
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
        by = {(r["id"], r["script"]): r for r in rows}
        self.assertEqual(by[("Q80", "Beng")]["name"], "র" + ZWNJ + "\u09cdযালি")              # the joiner is back
        self.assertEqual(by[("Q80", "Beng")]["count_bn_sample"], "2")                           # counted with the joiner
        self.assertEqual(by[("Q1", "Beng")]["name"], "রবীন্দ্রনাথ" + ZWJ + " ঠাকুর")
        self.assertEqual(by[("Q2", "Latn")]["name"], "Larry Hagman")                            # not a joiner: not changed
        self.assertEqual(by[("Q30", "Beng")]["name"], "কলকাতা")
        jl = summary["joiner_labels"]
        self.assertEqual(jl["changed_ids"], ["Q1", "Q80"])
        self.assertEqual(jl["other_difference_ids"], [["Q2", "en"]])
        self.assertEqual(jl["bn"], {"joiner": 2, "missing": 0, "other": 0, "same": 3})                                    # only the Wikidata rows, not the word pair
        self.assertEqual(jl["en"], {"joiner": 0, "missing": 0, "other": 1, "same": 4})
        self.assertEqual(jl["missing_ids"], [])
        self.assertEqual(jl["failed_after_restore"], {})
        self.assertIn("wikidata_labels_sha256", summary["inputs"])
        self.assertIn("wikidata_review_query_sha256", summary["inputs"])
        for r in rows:                                                                          # NFC, joiners kept
            self.assertEqual(r["name"], unicodedata.normalize("NFC", r["name"]))

    def test_a_changed_label_is_checked_again(self):
        labels = labels_of(ANSWERS)
        labels["Q30"] = {"bn": "কলকাতা" + ZWJ, "en": "Kolkata"}                   # a trailing joiner: allowed by hygiene, kept
        with tempfile.TemporaryDirectory() as d:
            data, summary = self.run_main(Path(d), labels=labels)
        by = {(r["id"], r["script"]): r for r in csv.DictReader(io.StringIO(data.decode("utf-8")))}
        self.assertEqual(by[("Q30", "Beng")]["name"], "কলকাতা" + ZWJ)
        self.assertEqual(summary["joiner_labels"]["failed_after_restore"], {})
        # the skeleton and the hygiene check ignore or allow both joiners, so a joiner-only change cannot break a check
        self.assertEqual(checks.hygiene_errors("কলকাতা" + ZWJ, True), [])
        self.assertEqual(checks.hygiene_errors("র" + ZWNJ + "\u09cdযালি", True), [])
        self.assertTrue(checks.aligned("র" + ZWNJ + "\u09cdযালি", "Raleigh") == checks.aligned("র\u09cdযালি", "Raleigh"))

    def test_a_restored_label_is_checked_again_and_dropped_if_it_now_fails(self):
        """A joiner counts as a character in the length ratio: a pair at the edge of the band can fall out of it, and an English label
        with a joiner fails the Latin hygiene check; such a pair is dropped and reported."""
        answers = dict(ANSWERS)
        answers["person"] = ANSWERS["person"] + [binding("Q85", "ইয়ান", "Ian", 5), binding("Q86", "আহমেদ আলী", "Ahmed Ali", 5)]
        screen = dict(SCREEN, Q85=(["human"], "invented actor"), Q86=(["human"], "invented actor"))
        labels = labels_of(answers)
        labels["Q85"] = {"bn": "ইয়ান" + ZWNJ, "en": "Ian"}                          # ratio 3/5 = 0.6 becomes 3/6
        labels["Q86"] = {"bn": "আহমেদ আলী", "en": "Ahmed Ali" + ZWJ}                # a joiner in the English label
        with tempfile.TemporaryDirectory() as d:
            data, summary = self.run_main(Path(d), answers, screen, labels=labels)
        log = {r[0]: r[1:] for r in csv.reader(io.StringIO(self.last_log.decode("utf-8")))}
        self.assertEqual(log["Q85"], ["person", "length_ratio"])
        self.assertEqual(log["Q86"], ["person", "hygiene"])
        self.assertEqual(summary["joiner_labels"]["failed_after_restore"], {"hygiene": 1, "length_ratio": 1})
        ids = {r["id"] for r in csv.DictReader(io.StringIO(data.decode("utf-8")))}
        self.assertFalse(ids & {"Q85", "Q86"})                                           # both rows of each pair are gone

    def test_wikidata_labels_asks_for_50_ids_per_call_and_caches(self):
        calls = []

        def fake(ids, tries=4):
            calls.append(list(ids))
            return json.dumps({"entities": {q: {"id": q, "labels": {"bn": {"language": "bn", "value": "ক" + q}}} for q in ids}}).encode()

        ids = [f"Q{i}" for i in range(1, 121)]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(names, "fetch_labels", fake), mock.patch.object(names.time, "sleep"):
            out, shas = names.wikidata_labels(Path(d), ids)
            names.wikidata_labels(Path(d), ids)                                  # the second read uses the cache
            want = sorted(f"{names.batch_name('labels', ids[k:k + 50])}.json" for k in (0, 50, 100))
            self.assertEqual(sorted(p.name for p in Path(d).glob("labels_*.json")), want)      # named by the ids, not by a number
        self.assertEqual([len(c) for c in calls], [50, 50, 20])
        self.assertEqual(out["Q7"], {"bn": "কQ7", "en": None})
        self.assertEqual(set(shas), {w[:-5] for w in want})

    def test_the_cache_is_keyed_by_the_ids_of_the_batch(self):
        a, b = ["Q1", "Q2", "Q3"], ["Q1", "Q2", "Q4"]
        self.assertEqual(names.batch_name("labels", a), names.batch_name("labels", list(a)))
        self.assertNotEqual(names.batch_name("labels", a), names.batch_name("labels", b))
        self.assertNotEqual(names.batch_name("labels", a), names.batch_name("person", a))
        calls = []

        def fake(ids, tries=4):
            calls.append(list(ids))
            return json.dumps({"entities": {q: {"id": q, "labels": {"bn": {"language": "bn", "value": "ক"}}} for q in ids}}).encode()

        with tempfile.TemporaryDirectory() as d, mock.patch.object(names, "fetch_labels", fake), mock.patch.object(names.time, "sleep"):
            names.wikidata_labels(Path(d), a)
            names.wikidata_labels(Path(d), b)                                    # another set of ids: not read from the first file
            names.wikidata_labels(Path(d), a)
        self.assertEqual(calls, [a, b])
        # the stale case: a file left under the old batch-number name is never read
        with tempfile.TemporaryDirectory() as d, mock.patch.object(names, "fetch_labels", fake), mock.patch.object(names.time, "sleep"):
            (Path(d) / "labels_000.json").write_text(json.dumps({"entities": {"Q1": {"id": "Q1", "labels": {}}}}), encoding="utf-8")
            out, _ = names.wikidata_labels(Path(d), a)
        self.assertEqual(sorted(out), a)

    def test_a_kept_id_without_an_entity_in_the_label_cache_fails_the_build(self):
        def fake(ids, tries=4):
            ents = {q: {"id": q, "labels": {"bn": {"language": "bn", "value": "ক"}}} for q in ids if q != "Q2"}
            ents["Q2"] = {"id": "Q2", "missing": ""}                              # an item that no longer exists
            return json.dumps({"entities": ents}).encode()

        with tempfile.TemporaryDirectory() as d, mock.patch.object(names, "fetch_labels", fake), mock.patch.object(names.time, "sleep"):
            with self.assertRaises(SystemExit) as cm:
                names.wikidata_labels(Path(d), ["Q1", "Q2", "Q3"])
        self.assertIn("1 kept ids have no entity", str(cm.exception))
        self.assertIn("Q2", str(cm.exception))

    def test_main_stops_when_a_kept_id_has_no_label_entity(self):
        labels = labels_of(ANSWERS)
        del labels["Q30"]
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            self.run_main(Path(d), labels=labels)

    def test_wikidata_labels_url_is_wbgetentities_with_labels_only(self):
        seen = []

        class R:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b"{}"

        with mock.patch.object(names.urllib.request, "urlopen", lambda req, timeout=0: seen.append(req.full_url) or R()):
            names.fetch_labels(["Q1", "Q2"])
        self.assertIn("action=wbgetentities", seen[0])
        self.assertIn("ids=Q1%7CQ2", seen[0])
        self.assertIn("props=labels", seen[0])
        self.assertIn("languages=bn%7Cen", seen[0])


class ReviewRules(unittest.TestCase):
    """TSAI's review of 2 Dec: persons on homicide, murder or capital punishment, convicted, killed by; places with class building."""
    run_main = WikidataAndMain.run_main

    def test_crime_person_wd(self):
        for sig in ({"homicide": ["Q149086"]}, {"suicide": ["Q10737"]}, {"convicted": ["Q1"]}, {"killed_by": ["Q2"]},
                    {"homicide": ["Q1"], "convicted": ["Q2"], "killed_by": ["Q3"]}):
            self.assertTrue(checks.crime_person_wd(sig), sig)
            info = {"classes": ["human"], "desc": "invented politician", "qids": [], "signals": sig}
            self.assertEqual(failures("আহমেদ আলী", "Ahmed Ali", "person", info=info), ["crime_person_wd"])
        for sig in (None, {}, {"homicide": [], "suicide": [], "convicted": [], "killed_by": []}):
            self.assertFalse(checks.crime_person_wd(sig), sig)
        self.assertNotIn("crime_person_wd", failures("আহমেদ আলী", "Ahmed Ali", "org",
                                                     info={"classes": ["organization"], "desc": "", "signals": {"homicide": ["Q1"]}}))

    def test_a_city_is_exempt_from_the_monument_branch_of_the_closure(self):
        """Jericho-like: a city that is also a tell reaches monument through P279*; it is still a city. A thana or a cantonment town
        reaches building or military base and is dropped (TSAI, 2 Dec): the exemption is only for settlement classes against monument."""
        city_tell = {"classes": ["city", "tell"], "desc": "city", "qids": ["Q515", "Q755017"], "closure": ["Q4989906"]}
        self.assertEqual(failures("ঢাকা", "Dhaka", "place", info=city_tell), [])
        self.assertEqual(checks.place_qids(city_tell), ["Q515", "Q755017"])
        for settlement in sorted(checks.SETTLEMENT_QIDS):
            info = dict(city_tell, qids=[settlement, "Q755017"])
            self.assertEqual(failures("ঢাকা", "Dhaka", "place", info=info), [], settlement)
        tell_only = dict(city_tell, classes=["tell"], qids=["Q755017"])
        self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=tell_only))       # no settlement class: still dropped
        thana = {"classes": ["thana of Bangladesh"], "desc": "", "qids": ["Q19832617"], "closure": ["Q41176", "Q4989906"]}
        self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=thana))
        town_building = dict(city_tell, closure=["Q41176"])                                # a city that reaches building: dropped
        self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=town_building))
        cantonment = {"classes": ["cantonment town"], "desc": "", "qids": ["Q57178953"], "closure": ["Q245016", "Q41176", "Q4989906"]}
        self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=cantonment))
        direct = dict(city_tell, qids=["Q515", "Q4989906"], closure=[])                    # a direct monument class still counts
        self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=direct))
        self.assertTrue(checks.SETTLEMENT_QIDS.isdisjoint({"Q19832617", "Q57178953"}))

    def test_structure_via_subclass_is_its_own_group(self):
        self.assertEqual(checks.place_failure_kind(["thana of Bangladesh"], ["Q19832617", "Q41176"]), "structure_via_subclass")
        self.assertEqual(checks.place_failure_kind(["thana of Bangladesh"], ["Q19832617"]), "organisation_or_other")
        self.assertEqual(checks.place_failure_kind(["mosque"], ["Q32815"]), "religious_building")                     # a label kind first
        self.assertEqual(checks.place_failure_kind(["lander"], []), "organisation_or_other")
        self.assertEqual(checks.place_failure_kind([], ["Q41176"]), "no_p31")

    def test_the_closure_catches_a_place_whose_class_is_a_subclass_of_building(self):
        info = {"classes": ["thana of Bangladesh"], "desc": "thana in Dhaka Division", "qids": ["Q19832617"], "closure": ["Q41176"]}
        self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=info))
        info["closure"] = []
        self.assertNotIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=info))
        for q in ("Q41176", "Q4989906", "Q245016", "Q23413"):
            info["closure"] = [q]
            self.assertIn("not_a_place", failures("ঢাকা", "Dhaka", "place", info=info), q)

    def test_the_explicit_tsai_ids_are_only_a_fallback_for_a_row_no_rule_caught(self):
        self.assertEqual(len(checks.TSAI_REVIEW_2DEC_PERSONS), 22)                          # 19 of 2 Dec 08:24 and 3 suicides (15:36)
        self.assertEqual(len(checks.TSAI_REVIEW_2DEC_PLACES), 6)
        plain = {"classes": ["human"], "desc": "invented politician", "qids": []}
        self.assertEqual(failures("আহমেদ আলী", "Ahmed Ali", "person", qid="Q587593", info=plain), ["tsai_review_2dec"])
        self.assertEqual(failures("আহমেদ আলী", "Ahmed Ali", "person", qid="Q11903", info=dict(plain, signals={"homicide": ["Q1"]})),
                         ["crime_person_wd"])                                         # the rule caught it: no fallback reason
        self.assertEqual(failures("আহমেদ আলী", "Ahmed Ali", "person", qid="Q12345", info=plain), [])
        place = {"classes": ["city"], "desc": "", "qids": []}
        self.assertEqual(failures("ঢাকা", "Dhaka", "place", qid="Q958334", info=place), ["tsai_review_2dec"])
        self.assertEqual(failures("ঢাকা", "Dhaka", "place", qid="Q958334", info=dict(place, closure=["Q41176"])), ["not_a_place"])
        self.assertEqual(failures("ঢাকা", "Dhaka", "place", qid="Q777", info=place), [])
        self.assertEqual(failures("ঢাকা", "Dhaka", "org", qid="Q587593", info=plain), [])      # a person id on another type: no effect

    def test_add_review_rows_and_load_review(self):
        wd = {}
        ent = lambda q: {"value": f"http://www.wikidata.org/entity/{q}"}
        checks.add_review_rows(wd, [{"item": ent("Q1"), "kind": {"value": "P1196"}, "v": ent("Q149086")},
                                    {"item": ent("Q1"), "kind": {"value": "P1196"}, "v": ent("Q149086")},
                                    {"item": ent("Q1"), "kind": {"value": "P1399"}, "v": ent("Q2")},
                                    {"item": ent("Q1"), "kind": {"value": "P157"}, "v": ent("Q3")},
                                    {"item": ent("Q9"), "s": ent("Q41176")}, {"item": ent("Q9"), "s": ent("Q41176")}])
        self.assertEqual(wd["Q1"]["signals"], {"homicide": ["Q149086"], "convicted": ["Q2"], "killed_by": ["Q3"]})
        self.assertEqual(wd["Q9"]["closure"], ["Q41176"])
        with tempfile.TemporaryDirectory() as d:
            write_review_cache(Path(d), [("Q5", "P157", "Q8")], [("Q6", "Q811979")])
            got = checks.load_review({}, d)
        self.assertEqual(got["Q5"]["signals"], {"killed_by": ["Q8"]})
        self.assertEqual(got["Q6"]["closure"], ["Q811979"])

    def test_suicide_as_the_manner_of_death_is_dropped(self):
        """TSAI's re-check of 2 Dec 15:36, to match the #978 ruling: manner of death suicide (Q10737, or a subclass)."""
        sig = {"suicide": ["Q10737"]}
        self.assertTrue(checks.crime_person_wd(sig))
        info = {"classes": ["human"], "desc": "invented writer", "qids": [], "signals": sig}
        self.assertEqual(failures("আহমেদ আলী", "Ahmed Ali", "person", qid="Q777", info=info), ["crime_person_wd"])
        self.assertFalse(checks.crime_person_wd({"suicide": []}))
        self.assertEqual(failures("আহমেদ আলী", "Ahmed Ali", "person", qid="Q24334", info=dict(info, signals={})), ["tsai_review_2dec"])
        self.assertEqual(failures("আহমেদ আলী", "Ahmed Ali", "person", qid="Q24334", info=info), ["crime_person_wd"])   # the rule first
        for q in ("Q24334", "Q149136", "Q189147"):
            self.assertIn(q, checks.TSAI_REVIEW_2DEC_PERSONS)
        wd = {}
        ent = lambda q: {"value": f"http://www.wikidata.org/entity/{q}"}
        checks.add_review_rows(wd, [{"item": ent("Q1"), "kind": {"value": "P1196-suicide"}, "v": ent("Q10737")}])
        self.assertEqual(wd["Q1"]["signals"], {"suicide": ["Q10737"]})
        pq = names.person_query(["Q1"])
        self.assertIn("wd:Q10737", pq)
        self.assertIn("?v wdt:P279* wd:Q10737.", pq)                                      # suicide or a subclass
        self.assertIn("P1196-suicide", pq)
        self.assertEqual(names.SUICIDE_ROOT, "wd:Q10737")

    def test_main_drops_a_suicide_by_rule_and_the_cache_name_follows_the_query(self):
        answers = dict(ANSWERS)
        answers["person"] = ANSWERS["person"] + [binding("Q93", "আহমেদ আলী", "Ahmed Ali", 5)]
        screen = dict(SCREEN, Q93=(["human"], "invented writer"))
        with tempfile.TemporaryDirectory() as d:
            data, summary = self.run_main(Path(d), answers, screen, persons=[("Q93", "P1196-suicide", "Q10737")])
        log = {r[0]: r[1:] for r in csv.reader(io.StringIO(self.last_log.decode("utf-8")))}
        self.assertEqual(log["Q93"], ["person", "crime_person_wd"])
        self.assertEqual(summary["failed_checks_pairs_by_type"]["crime_person_wd"], {"person": 1})
        self.assertNotIn("আহমেদ আলী", self.last_log.decode("utf-8"))
        self.assertNotEqual(names.batch_name("person", ["Q1"], "a"), names.batch_name("person", ["Q1"], "b"))
        self.assertEqual(names.batch_name("labels", ["Q1"]), names.batch_name("labels", ["Q1"], ""))

    def test_review_cache_files_are_named_by_the_ids_and_the_query(self):
        ids = ["Q1", "Q2"]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(names, "run_query", lambda t, tries=4, endpoint=None: b'{"results": {"bindings": []}}'), \
                mock.patch.object(names.time, "sleep"), mock.patch("sys.stdout", new=io.StringIO()):
            shas = names.wikidata_review(Path(d), ids, ids, {})
            files = sorted(p.stem for p in Path(d).glob("*.json"))
        self.assertEqual(files, sorted([names.batch_name("person", ids, names.person_query(ids)),
                                        names.batch_name("closure", ids, names.closure_query(ids))]))
        self.assertEqual(set(shas), set(files))
        self.assertNotEqual(names.batch_name("person", ids, names.person_query(ids)), names.batch_name("person", ids))

    def test_review_queries(self):
        pq = names.person_query(["Q1", "Q2"])
        for needle in ("wdt:P1196", "wdt:P1399", "wdt:P157", "wdt:P279*", "wd:Q149086", "wd:Q132821", "wd:Q8454", "wd:Q1 wd:Q2"):
            self.assertIn(needle, pq)
        cq = names.closure_query(["Q1"])
        self.assertIn("wdt:P31/wdt:P279*", cq)
        self.assertIn("wd:Q41176", cq)
        self.assertIn("wd:Q4989906", cq)
        self.assertNotIn("wd:Q811979", cq)                                             # its tree holds parks and gardens
        self.assertIn("Q811979", checks.NOT_PLACE_QIDS)                                  # but a direct P31 of it still counts

    def test_main_drops_by_rule_and_by_fallback_and_reports_which(self):
        answers = dict(ANSWERS)
        answers["person"] = ANSWERS["person"] + [binding("Q90", "আহমেদ আলী", "Ahmed Ali", 5), binding("Q91", "করিম আলী", "Karim Ali", 5),
                                                 binding("Q587593", "রহিম আলী", "Rahim Ali", 5)]
        answers["place"] = ANSWERS["place"] + [binding("Q92", "রংপুর", "Rangpur", 5), binding("Q958334", "খুলনা", "Khulna", 5)]
        screen = dict(SCREEN, Q90=(["human"], "invented politician"), Q91=(["human"], "invented actor"),
                      Q587593=(["human"], "invented poet"), Q92=(["thana of Bangladesh"], "thana in Dhaka"),
                      Q958334=(["city"], "city"))
        with tempfile.TemporaryDirectory() as d:
            data, summary = self.run_main(Path(d), answers, screen, persons=[("Q90", "P1196", "Q149086"), ("Q91", "P1399", "Q2")],
                                          places=[("Q92", "Q41176")])
        log = {r[0]: r[1:] for r in csv.reader(io.StringIO(self.last_log.decode("utf-8")))}
        self.assertEqual(log["Q90"], ["person", "crime_person_wd"])
        self.assertEqual(log["Q91"], ["person", "crime_person_wd"])
        self.assertEqual(log["Q92"], ["place", "not_a_place"])
        self.assertEqual(log["Q587593"], ["person", "tsai_review_2dec"])
        self.assertEqual(log["Q958334"], ["place", "tsai_review_2dec"])
        t = summary["tsai_review_2dec"]
        self.assertEqual(t["only_by_fallback_list"], ["Q587593", "Q958334"])
        self.assertEqual(t["caught_by_rules"], [])
        self.assertEqual(summary["failed_checks_pairs_by_type"]["crime_person_wd"], {"person": 2})
        self.assertEqual(summary["failed_checks_pairs_by_type"]["tsai_review_2dec"], {"person": 1, "place": 1})
        text = self.last_log.decode("utf-8")
        for n in ("আহমেদ আলী", "Ahmed Ali", "করিম আলী", "রংপুর", "Rangpur", "খুলনা", "Khulna"):
            self.assertNotIn(n, text)


class CommandLine(unittest.TestCase):
    def run_cli(self, rows, info):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_screen_cache(d / "screen", info)
            with open(d / "n.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["name", "lang", "script", "type", "source", "licence", "id", "sitelinks", "region",
                            "count_bn_sample", "latin_is_spelling"])
                for name, script, ty, qid in rows:
                    w.writerow([name, "x", script, ty, "wikidata", "CC0-1.0", qid, "", "", "", "true"])
            out = io.StringIO()
            with mock.patch("sys.stdout", new=out):
                code = checks.main([str(d / "n.csv"), str(d / "screen")])
        return code, out.getvalue()

    def test_clean_file_exits_0_and_a_bad_pair_exits_1(self):
        clean = [("ঢাকা", "Beng", "place", "Q1"), ("Dhaka", "Latn", "place", "Q1")]
        code, out = self.run_cli(clean, {"Q1": (["big city"], "")})
        self.assertEqual(code, 0)
        self.assertIn("ok   not_a_place: 0", out)
        self.assertIn("rows 2, pairs 1", out)
        code, out = self.run_cli(clean, {"Q1": (["college"], "")})
        self.assertEqual(code, 1)
        self.assertIn("FAIL not_a_place: 1 (CSV lines [2]", out)
        bad = [("পিনাটুবো পর্বত", "Beng", "place", "Q1"), ("Pinatubo", "Latn", "place", "Q1")]
        self.assertEqual(self.run_cli(bad, {"Q1": (["mountain"], "")})[0], 1)

    def test_cli_reads_the_review_cache(self):
        rows = [("ঢাকা", "Beng", "place", "Q1"), ("Dhaka", "Latn", "place", "Q1"),
                ("আহমেদ আলী", "Beng", "person", "Q2"), ("Ahmed Ali", "Latn", "person", "Q2")]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_screen_cache(d / "screen", {"Q1": (["city"], ""), "Q2": (["human"], "invented politician")})
            write_review_cache(d / "review", [("Q2", "P1399", "Q9")], [("Q1", "Q41176")])
            with open(d / "n.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["name", "lang", "script", "type", "source", "licence", "id", "sitelinks", "region", "count_bn_sample",
                            "latin_is_spelling"])
                for name, script, ty, qid in rows:
                    w.writerow([name, "x", script, ty, "wikidata", "CC0-1.0", qid, "", "", "", "true"])
            outs = []
            for argv in ([str(d / "n.csv"), str(d / "screen")], [str(d / "n.csv"), str(d / "screen"), str(d / "review")]):
                out = io.StringIO()
                with mock.patch("sys.stdout", new=out):
                    code = checks.main(argv)
                outs.append((code, out.getvalue()))
        self.assertEqual(outs[0][0], 0)                                                  # without the review answers: clean
        self.assertEqual(outs[1][0], 1)
        self.assertIn("FAIL not_a_place: 1", outs[1][1])
        self.assertIn("FAIL crime_person_wd: 1", outs[1][1])

    def test_load_screen_reads_classes_and_description(self):
        with tempfile.TemporaryDirectory() as d:
            write_screen_cache(Path(d), {"Q1": (["a", "b"], "desc"), "Q2": ([], "")})
            (Path(d) / "p31_001.json").write_text(json.dumps({"results": {"bindings": [          # the same class again
                {"item": {"value": "http://www.wikidata.org/entity/Q1"}, "c": {"value": "http://www.wikidata.org/entity/Q9000"},
                 "cl": {"value": "a"}}]}}),
                encoding="utf-8")
            wd = checks.load_screen(d)
        self.assertEqual(wd, {"Q1": {"classes": ["a", "b"], "desc": "desc", "qids": ["Q9000", "Q9001"]},
                              "Q2": {"classes": [], "desc": "", "qids": []}})


class CommittedFile(unittest.TestCase):
    """The committed CSV and drop log, read as files (no network)."""
    HERE = Path(__file__).resolve().parent

    def test_csv_shape_and_every_row_true(self):
        rows = read_csv_rows(self.HERE / "ke2_names_bn_v1.csv")
        self.assertEqual(list(rows[0]), ["name", "lang", "script", "type", "source", "licence", "id", "sitelinks", "region",
                                         "count_bn_sample", "latin_is_spelling"])
        self.assertEqual({r["latin_is_spelling"] for r in rows}, {"true"})          # the column stays, every row is true
        self.assertEqual(set(collections.Counter(r["id"] for r in rows).values()), {2})   # both rows of a pair, or neither
        beng = [r for r in rows if r["script"] == "Beng"]
        self.assertEqual(len(rows), 2 * len(beng))
        self.assertEqual(dict(collections.Counter(r["type"] for r in beng)),
                         {"person": 1767, "place": 655, "event": 3, "org": 542, "name_word": 2991})

    def test_the_joiner_rows_are_in_the_file(self):
        rows = read_csv_rows(self.HERE / "ke2_names_bn_v1.csv")
        withj = [r["id"] for r in rows if r["script"] == "Beng" and (ZWJ in r["name"] or ZWNJ in r["name"])]
        self.assertEqual(sorted(withj, key=lambda q: int(q[1:])), ["Q16394", "Q34713", "Q41087", "Q103844", "Q171764", "Q173180",
                                                                    "Q203460", "Q319196", "Q5243751", "Q7564527", "Q13059204",
                                                                    "Q16078948", "Q70164032", "Q85852314"])
        for r in rows:
            self.assertEqual(r["name"], unicodedata.normalize("NFC", r["name"]))
        by = {r["id"]: r["name"] for r in rows if r["script"] == "Beng"}
        self.assertIn(ZWNJ, by["Q41087"])                                                 # র্যালি with its ZWNJ
        self.assertIn(ZWJ, by["Q5243751"])                                                # র্যান্ডলফ with its ZWJ

    def test_dropped_log_holds_ids_types_and_reasons_only(self):
        text = (self.HERE / "ke2_names_bn_v1_dropped.csv").read_text(encoding="utf-8")
        log = list(csv.reader(io.StringIO(text)))
        self.assertEqual(log[0], ["qid", "type", "reason"])
        self.assertFalse(any(ord(c) > 127 for c in text))
        kept = {r["id"] for r in read_csv_rows(self.HERE / "ke2_names_bn_v1.csv")}
        for qid, ty, reason in log[1:]:
            self.assertRegex(qid, r"^(Q\d+|(train|valid):ben\d+)$")
            self.assertIn(ty, {"person", "place", "event", "org", "name_word"})
            self.assertTrue(set(reason.split("+")) <= set(checks.CHECKS), reason)
            self.assertNotIn(qid, kept)                                              # a dropped pair has no row left
        self.assertEqual(len({r[0] for r in log[1:]}), len(log) - 1)                  # one line per pair

    def test_kept_pairs_pass_the_offline_checks(self):
        """The checks that need no Wikidata answer (words, hygiene, ratio, of, regnal, duplicate) on every kept pair."""
        rows = read_csv_rows(self.HERE / "ke2_names_bn_v1.csv")
        by = {}
        for r in rows:
            by.setdefault(r["id"], {})[r["script"]] = r
        prs = [pair(v["Beng"]["name"], v["Latn"]["name"], v["Beng"]["type"], v["Beng"]["latin_is_spelling"], q) for q, v in by.items()]
        dup = {}
        for p in prs:
            dup.setdefault((p["bn"], p["latin"]), p["id"])
        wd = {p["id"]: {"classes": ["city"], "desc": ""} for p in prs}                # neutral: place and crime need Wikidata
        bad = [(p["id"], f) for p in prs for f in [checks.pair_failures(p, wd, dup)] if f]
        self.assertEqual(bad, [])


class WordSheets(unittest.TestCase):
    def test_words_rule(self):
        self.assertEqual(sheets.words("আমি ভাত খাই। Rice 2 খাই২ কি\u200cন্তু-না"),
                         ["আমি", "ভাত", "খাই", "কি\u200cন্তু", "না"])

    def test_variants_keep_nukta_letters_whole(self):
        ra = sheets.RULES["ra/rra (র ড়)"]
        self.assertIn("বাড়ি", set(sheets.variants("বারি", ra)))
        self.assertIn("বারি", set(sheets.variants("বাড়ি", ra)))
        ja = sheets.RULES["ja/ya (জ য)"]
        self.assertEqual(set(sheets.variants("হয়", ja)), set())          # য় is not য: never turned into জ়
        self.assertIn("যাওয়া", set(sheets.variants("জাওয়া", ja)))

    def test_misspell_thresholds(self):
        tok = collections.Counter({"একটি": 1000, "একটী": 5, "দিন": 1000, "দীন": 300, "বিল": 10, "বীল": 1})
        rows = sheets.misspell_rows(tok)
        pairs = {(r[0], r[1]) for r in rows}
        self.assertIn(("একটী", "একটি"), pairs)
        self.assertNotIn(("দীন", "দিন"), pairs)                          # ratio 0.3 > MAX_RATIO
        self.assertNotIn(("বীল", "বিল"), pairs)                          # right word too rare
        self.assertTrue(all(r[6] == "" for r in rows))

    def test_main_sheets(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            part = d / "ind-bn-x" / "part-00000.parquet"
            write_parquet(part, ["এবং আমি একটি বই পড়ি।"] * 40 + ["এবং একটী বই।"])
            cfg = d / "cfg.json"
            cfg.write_text(json.dumps({"markers": {"bn": {"words": ["এবং"]}}}, ensure_ascii=False), encoding="utf-8")
            sw, ms = d / "sw.csv", d / "ms.csv"
            argv = ["x", "--parts", str(part), "--config", str(cfg), "--stopwords", str(sw), "--misspell", str(ms)]
            with mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout", new=io.StringIO()):
                sheets.main()
            with open(sw, encoding="utf-8") as f:
                top = list(csv.DictReader(f))
            with open(ms, encoding="utf-8") as f:
                miss = list(csv.DictReader(f))
        self.assertEqual(top[0]["word"], "এবং")
        self.assertEqual(top[0]["in_current_markers"], "yes")
        self.assertEqual(top[0]["doc_share_ind-bn-x"], "1.0")
        self.assertEqual([(m["wrong"], m["right"]) for m in miss], [("একটী", "একটি")])


if __name__ == "__main__":
    unittest.main()
